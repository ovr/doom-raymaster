// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Classic mode's palette index for the surface trace_cs found at each view pixel, from the
// software renderer's own math (r_segs.c, r_plane.c, r_draw.c), so the two images can be
// compared pixel by pixel. A group is one row of the view window.

#include "common.hlsli"
#include "classic.hlsli"
#include "world.hlsli"

[[vk::push_constant]] TracePush pc;

#define ML_DONTPEGTOP		8
#define ML_DONTPEGBOTTOM	16

#define HIT_MISS	RT_HIT_MISS
#define HIT_SKY		RT_HIT_SKY
#define HIT_FLAT	RT_HIT_FLAT
#define HIT_WALL	RT_HIT_WALL

groupshared int gs_height[RT_SCREEN_WIDTH];
groupshared uint gs_key[RT_SCREEN_WIDTH];
groupshared uint gs_scan[RT_SCREEN_WIDTH];

uint ViewWord(uint offset)
{
	return vk::RawBufferLoad<uint>(pc.view + offset);
}

uint ViewByte(uint offset)
{
	return (ViewWord(offset & ~3u) >> ((offset & 3u) * 8u)) & 0xffu;
}

uint Translate(uint texture)
{
	return vk::RawBufferLoad<uint>(pc.translation + texture * 4u);
}

GpuTexture LoadTexture(uint texture)
{
	return vk::RawBufferLoad<GpuTexture>(pc.textures + texture * 16u);
}

uint Texel(uint slot, uint x, uint y)
{
	return (uint)(g_textures[NonUniformResourceIndex(slot)].Load(int3(x, y, 0)).r * 255.0 + 0.5);
}

uint Shade(uint colormap, uint index)
{
	const uint i = colormap * 256u + index;
	return (vk::RawBufferLoad<uint>(pc.colormaps + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu;
}

// R_DrawColumn's row: frac runs from texturemid by iscale per row from the view's center.
uint ColumnRow(int texturemid, int dy, uint iscale)
{
	return (((uint)texturemid + (uint)dy * iscale) >> 16) & 127u;
}

[numthreads(RT_SCREEN_WIDTH, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
	const GpuView v = vk::RawBufferLoad<GpuView>(pc.view);
	const uint x = thread.x;
	const int y = (int)group.y;
	const bool active = (int)x < v.width;
	const uint xangle = ViewWord(RT_VIEW_XTOVIEWANGLE + min(x, 320u) * 4u);
	const uint angle = v.angle + xangle;

	uint hit = HIT_MISS;
	uint index = 0;
	int height = 0;
	uint key = 0xffffffffu;
	uint pic = 0, light = 0;

	if (active)
	{
		const uint stored = vk::RawBufferLoad<uint>(pc.hits + ((uint)y * RT_SCREEN_WIDTH + x) * 4u);
		if (stored != 0)
		{
			const uint surfaceIndex = stored - 1u;
			const GpuSurface surface = vk::RawBufferLoad<GpuSurface>(pc.surfaces + surfaceIndex * 16u);
			const Sector front = LoadSector(pc.sectors, surface.sector);

			if (surface.kind <= RT_SURF_CEILING)
			{
				const bool floor = surface.kind == RT_SURF_FLOOR;
				height = floor ? front.floorheight : front.ceilingheight;
				pic = (uint)(floor ? front.floorpic : front.ceilingpic);
				light = (uint)front.lightlevel;
				hit = pic == (uint)v.skyflatnum ? HIT_SKY : HIT_FLAT;
				if (hit == HIT_FLAT)
					key = (pic & 0xffffu) | (light << 16);
			}
			else
			{
				const GpuSeg seg = vk::RawBufferLoad<GpuSeg>(pc.segs + surface.index * 32u);
				const Side side = LoadSide(pc.sides, seg.sidedef);
				Sector back = front;
				if (surface.kind != RT_SURF_MID)
					back = LoadSector(pc.sectors, surface.back);
				const bool bothSky = front.ceilingpic == v.skyflatnum && back.ceilingpic == v.skyflatnum;

				if (surface.kind == RT_SURF_UPPER && bothSky)
					hit = HIT_SKY;
				else
				{
					hit = HIT_WALL;
					// R_StoreWallRange: the seg's distance, texture offset and light.
					const uint normal = seg.angle + ANG90;
					const int vx1 = (int)((uint)seg.v1x - (uint)v.x), vy1 = (int)((uint)seg.v1y - (uint)v.y);
					const uint angle1 = PointToAngle(pc.tables, vx1, vy1);
					const int hyp = PointToDist(pc.tables, vx1, vy1);
					const uint offsetangle = min((uint)abs((int)(normal - angle1)), ANG90);
					const int distance = FixedMul(hyp, FineSine(pc.tables, (ANG90 - offsetangle) >> ANGLETOFINESHIFT));

					uint texangle = normal - angle1;
					if (texangle > ANG180)
						texangle = 0u - texangle;
					int offset = FixedMul(hyp, FineSine(pc.tables, min(texangle, ANG90) >> ANGLETOFINESHIFT));
					if (normal - angle1 < ANG180)
						offset = -offset;
					offset += side.textureoffset + seg.offset;
					const uint centerangle = ANG90 + v.angle - normal;
					const int column = (offset - FixedMul(FineTangent(pc.tables,
						(centerangle + xangle) >> ANGLETOFINESHIFT), distance)) >> 16;

					// R_StoreWallRange steps the scale linearly over the seg's visible columns:
					// those where trace_cs saw the seg in some row.
					const uint64_t columns = pc.segColumns + surface.index * RT_SCREEN_WIDTH * 4u;
					uint start = x, stop = x;

					for (; start > 0; start--)
						if (vk::RawBufferLoad<uint>(columns + (start - 1u) * 4u) == 0)
							break;
					for (; (int)stop + 1 < v.width; stop++)
						if (vk::RawBufferLoad<uint>(columns + (stop + 1u) * 4u) == 0)
							break;
					int scale = ScaleFromGlobalAngle(pc.tables, v.angle + ViewWord(RT_VIEW_XTOVIEWANGLE + start * 4u),
						v.angle, normal, distance, v.centerx << 16, v.detailshift);
					if (stop > start)
					{
						const int scale2 = ScaleFromGlobalAngle(pc.tables, v.angle + ViewWord(RT_VIEW_XTOVIEWANGLE + stop * 4u),
							v.angle, normal, distance, v.centerx << 16, v.detailshift);
						scale += (int)(x - start) * ((scale2 - scale) / (int)(stop - start));
					}

					const int worldtop = (bothSky ? back.ceilingheight : front.ceilingheight) - v.z;
					uint texture;
					int texturemid;
					if (surface.kind == RT_SURF_MID)
					{
						texture = (uint)side.midtexture;
						texturemid = (seg.lineflags & ML_DONTPEGBOTTOM)
							? front.floorheight + LoadTexture(texture).heightfixed - v.z
							: front.ceilingheight - v.z;
					}
					else if (surface.kind == RT_SURF_UPPER)
					{
						texture = (uint)side.toptexture;
						texturemid = (seg.lineflags & ML_DONTPEGTOP)
							? worldtop
							: back.ceilingheight + LoadTexture(texture).heightfixed - v.z;
					}
					else
					{
						texture = (uint)side.bottomtexture;
						texturemid = (seg.lineflags & ML_DONTPEGBOTTOM) ? worldtop : back.floorheight - v.z;
					}
					texturemid += side.rowoffset;

					const GpuTexture t = LoadTexture(Translate(texture));
					const uint row = ColumnRow(texturemid, y - v.centery, 0xffffffffu / (uint)scale);
					const uint texel = Texel(t.columnsSlot, (uint)column & (uint)t.widthmask, row);

					uint colormap = (uint)v.fixedcolormap;
					if (colormap == 0)
					{
						int lightnum = (front.lightlevel >> 4) + v.extralight;
						if (seg.v1y == seg.v2y)
							lightnum--;
						else if (seg.v1x == seg.v2x)
							lightnum++;
						lightnum = clamp(lightnum, 0, 15);
						colormap = ViewByte(RT_VIEW_SCALELIGHT + lightnum * 48 + min(scale >> 12, 47));
					}
					index = Shade(colormap, texel);
				}
			}
		}

		if (hit == HIT_SKY)
		{
			// R_DrawPlanes' sky: a column per view angle, full bright, rows fixed to the screen.
			const GpuTexture t = LoadTexture((uint)v.skytexture);
			const uint iscale = (uint)((FRACUNIT * RT_SCREEN_WIDTH / v.width) >> v.detailshift);
			index = Shade(0, Texel(t.columnsSlot, (angle >> 22) & (uint)t.widthmask,
				ColumnRow(v.skytexturemid, y - v.centery, iscale)));
		}
	}

	// R_MakeSpans starts a span where a plane starts covering the row; the texture position
	// is stepped from that column, so find it: the latest run start at or left of x.
	gs_height[x] = height;
	gs_key[x] = key;
	GroupMemoryBarrierWithGroupSync();
	const bool flat = hit == HIT_FLAT;
	uint start = !flat || x == 0 || gs_key[x - 1] != key || gs_height[x - 1] != height ? x : 0;
	gs_scan[x] = start;
	[unroll]
	for (uint step = 1; step < RT_SCREEN_WIDTH; step <<= 1)
	{
		GroupMemoryBarrierWithGroupSync();
		const uint other = x >= step ? gs_scan[x - step] : 0;
		GroupMemoryBarrierWithGroupSync();
		start = max(start, other);
		gs_scan[x] = start;
	}

	if (!active)
		return;

	if (flat)
	{
		// R_MapPlane and R_DrawSpan from the span's first column x1.
		const int x1 = (int)start;
		const int distance = FixedMul(abs(height - v.z), asint(ViewWord(RT_VIEW_YSLOPE + y * 4)));
		const uint baseangle = (v.angle - ANG90) >> ANGLETOFINESHIFT;
		const int xstep = FixedMul(distance, FixedDiv(FineCosine(pc.tables, baseangle), v.centerx << 16));
		const int ystep = FixedMul(distance, -FixedDiv(FineSine(pc.tables, baseangle), v.centerx << 16));
		const int length = FixedMul(distance, asint(ViewWord(RT_VIEW_DISTSCALE + x1 * 4)));
		const uint a1 = (v.angle + ViewWord(RT_VIEW_XTOVIEWANGLE + x1 * 4)) >> ANGLETOFINESHIFT;
		const uint n = x - (uint)x1;
		const uint xfrac = (uint)v.x + (uint)FixedMul(FineCosine(pc.tables, a1), length) + n * (uint)xstep;
		const uint yfrac = (uint)-v.y - (uint)FixedMul(FineSine(pc.tables, a1), length) + n * (uint)ystep;

		const uint slot = vk::RawBufferLoad<uint>(pc.textures + pc.numtextures * 16u
			+ Translate(pc.numtextures + pic) * 4u);
		const uint texel = Texel(slot, (xfrac >> 16) & 63u, (yfrac >> 16) & 63u);
		uint colormap = (uint)v.fixedcolormap;
		if (colormap == 0)
		{
			const int lightnum = clamp((int)(light >> 4) + v.extralight, 0, 15);
			colormap = ViewByte(RT_VIEW_ZLIGHT + lightnum * 128 + min(distance >> 20, 127));
		}
		index = Shade(colormap, texel);
	}

	// The surface kind above the index is for -rtcompare's breakdown.
	const uint row = (uint)(v.windowy + y) * RT_SCREEN_WIDTH + (uint)v.windowx + (x << v.detailshift);
	vk::RawBufferStore<uint>(pc.dst + row * 4u, index | hit << 8);
	if (v.detailshift)
		vk::RawBufferStore<uint>(pc.dst + row * 4u + 4u, index | hit << 8);
}
