// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view: a ray per render pixel, textured with nearest texels and lit by id's COLORMAP
// from the sector's light and the distance at that pixel, into an RGBA8 image through the palette.

#include "common.hlsli"
#include "world.hlsli"
#include "view.hlsli"

[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
[[vk::push_constant]] ViewPush pc;

#define ML_DONTPEGTOP		8
#define ML_DONTPEGBOTTOM	16

uint ByteAt(uint64_t base, uint offset)
{
	return (vk::RawBufferLoad<uint>(base + (offset & ~3u)) >> ((offset & 3u) * 8u)) & 0xffu;
}

uint Texel(uint slot, int x, int y)
{
	return (uint)(g_textures[NonUniformResourceIndex(slot)].Load(int3(x, y, 0)).r * 255.0 + 0.5);
}

float3 Color(uint64_t palette, uint index)
{
	const uint rgb = vk::RawBufferLoad<uint>(palette + index * 4u);
	return float3((rgb >> 16) & 0xffu, (rgb >> 8) & 0xffu, rgb & 0xffu) / 255.0;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const ViewData d = vk::RawBufferLoad<ViewData>(pc.data);
	const int2 p = d.rect.xy + int2(id.xy);
	if (p.x >= d.rect.z || p.y >= d.rect.w)
		return;
	const GpuView v = vk::RawBufferLoad<GpuView>(d.frame);

	const RayDesc ray = ViewRay(d.camera, float2(p) + 0.5);
	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD, ray);
	q.Proceed();
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
	{
		g_images[d.dstImage][p] = float4(0, 0, 0, 1);	// out of the map: id's renderer would smear
		return;
	}

	const uint surfaceIndex = vk::RawBufferLoad<uint>(d.triSurface + q.CommittedPrimitiveIndex() * 4u);
	const GpuSurface surface = vk::RawBufferLoad<GpuSurface>(d.surfaces + surfaceIndex * 16u);
	const Sector front = LoadSector(d.sectors, surface.sector);
	const float3 hit = ray.Origin + q.CommittedRayT() * ray.Direction;
	// id's distance is the depth along the view; along the unpitched forward, so looking up or
	// down does not relight the room.
	const float depth = max(dot(hit.xy - ray.Origin.xy, d.camera.yaw), 0.0);

	bool sky = false;
	uint texel = 0, colormap = 0;
	if (surface.kind <= RT_SURF_CEILING)
	{
		const int pic = surface.kind == RT_SURF_FLOOR ? front.floorpic : front.ceilingpic;
		sky = pic == v.skyflatnum;
		if (!sky)
		{
			// R_DrawSpan: xfrac is the map's x, yfrac its -y.
			const uint flat = vk::RawBufferLoad<uint>(d.translation + (d.numtextures + (uint)pic) * 4u);
			const uint slot = vk::RawBufferLoad<uint>(d.textures + d.numtextures * 16u + flat * 4u);
			texel = Texel(slot, (int)floor(hit.x) & 63, (int)floor(-hit.y) & 63);
			const int lightnum = clamp((front.lightlevel >> 4) + v.extralight, 0, 15);
			colormap = ByteAt(d.frame, RT_VIEW_ZLIGHT + lightnum * 128 + (uint)min(depth / 16.0, 127.0));
		}
	}
	else
	{
		const GpuSeg seg = vk::RawBufferLoad<GpuSeg>(d.segs + surface.index * 32u);
		const Side side = LoadSide(d.sides, seg.sidedef);
		Sector back = front;
		if (surface.kind != RT_SURF_MID)
			back = LoadSector(d.sectors, surface.back);
		const bool bothSky = front.ceilingpic == v.skyflatnum && back.ceilingpic == v.skyflatnum;
		sky = surface.kind == RT_SURF_UPPER && bothSky;
		if (!sky)
		{
			// R_StoreWallRange's texturemid, as a map height: the texture's row 0 is there.
			const int worldtop = bothSky ? back.ceilingheight : front.ceilingheight;
			uint texture;
			int top;
			if (surface.kind == RT_SURF_MID)
			{
				texture = (uint)side.midtexture;
				top = (seg.lineflags & ML_DONTPEGBOTTOM)
					? front.floorheight + vk::RawBufferLoad<GpuTexture>(d.textures + texture * 16u).heightfixed
					: front.ceilingheight;
			}
			else if (surface.kind == RT_SURF_UPPER)
			{
				texture = (uint)side.toptexture;
				top = (seg.lineflags & ML_DONTPEGTOP)
					? worldtop
					: back.ceilingheight + vk::RawBufferLoad<GpuTexture>(d.textures + texture * 16u).heightfixed;
			}
			else
			{
				texture = (uint)side.bottomtexture;
				top = (seg.lineflags & ML_DONTPEGBOTTOM) ? worldtop : back.floorheight;
			}
			top += side.rowoffset;

			// The column: the distance along the seg from its v1, plus the seg's and the side's offsets.
			const float2 v1 = float2(seg.v1x, seg.v1y) / 65536.0;
			const float2 along = normalize(float2(seg.v2x, seg.v2y) / 65536.0 - v1);
			const float u = dot(hit.xy - v1, along) + (float)(seg.offset + side.textureoffset) / 65536.0;
			const GpuTexture t = vk::RawBufferLoad<GpuTexture>(d.textures
				+ vk::RawBufferLoad<uint>(d.translation + texture * 4u) * 16u);
			texel = Texel(t.columnsSlot, (int)floor(u) & t.widthmask, (int)floor((float)top / 65536.0 - hit.z) & 127);

			int lightnum = (front.lightlevel >> 4) + v.extralight;
			if (seg.v1y == seg.v2y)
				lightnum--;
			else if (seg.v1x == seg.v2x)
				lightnum++;
			lightnum = clamp(lightnum, 0, 15);
			// The wall scale at this distance, as R_ScaleFromGlobalAngle clamps it.
			const float scale = clamp(d.projection * 65536.0 / max(depth, 1.0 / 65536.0), 256.0, 64.0 * 65536.0);
			colormap = ByteAt(d.frame, RT_VIEW_SCALELIGHT + lightnum * 48 + min((uint)scale >> 12, 47u));
		}
	}

	if (sky)
	{
		// R_DrawPlanes' sky, full bright: a column per 1/1024 turn, rows by the slope over the
		// unpitched forward, 160 texels per unit as at screenblocks 11; above row 0 the top row stays.
		const GpuTexture t = vk::RawBufferLoad<GpuTexture>(d.textures + (uint)v.skytexture * 16u);
		const float turn = frac(atan2(ray.Direction.y, ray.Direction.x) * (0.5 / 3.14159265358979));
		const uint angle = (uint)(turn * 4294967296.0);
		const float run = max(dot(ray.Direction.xy, d.camera.yaw), 1.0e-6 * length(ray.Direction));
		const float row = clamp((float)v.skytexturemid / 65536.0 - ray.Direction.z / run * 160.0, 0.0, 1.0e6);
		texel = Texel(t.columnsSlot, (int)((angle >> 22) & (uint)t.widthmask), (int)row & 127);
		colormap = 0;
	}
	else if (v.fixedcolormap != 0)
		colormap = (uint)v.fixedcolormap;

	const uint index = ByteAt(d.colormaps, colormap * 256u + texel);
	g_images[d.dstImage][p] = float4(Color(d.palette, index), 1.0);
}
