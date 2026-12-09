// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Things, masked middles and the weapon over the shaded world (R_DrawMasked), one view column
// per group. A ray per pixel visits the things' AABBs and the masked middles' triangles without
// committing any: each candidate is tested as the software would draw it, and kept if nearer.
// Walls and planes in front hide a sprite by R_DrawSprite's rules, not by depth alone:
//
//   one-sided wall drawn in the column, in front (SegInFront)    the whole column
//   two-sided wall tier hit first, in front                      where its silhouette would clip
//   floor hit first, nearer than the sprite                      if that floor is above its feet
//   ceiling hit first, nearer than the sprite                    if lower than its sector's ceiling
//
// so sprites keep id's look where they reach into walls or below their floor.

#include "things.hlsli"
#include "world.hlsli"

#define RT_FILE RT_FILE_THINGS_CS

#ifndef RT_METAL
[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
#endif
[[vk::push_constant]] ThingsPush pc;

#define ML_DONTPEGBOTTOM	16
#define FUZZ_COLORMAP		6

static TracePush tp;
static GpuView v;

groupshared uint gs_solidDepth;		// the nearest one-sided wall in this column, as float bits
groupshared uint gs_solidSurface;	// its surface + 1
groupshared int gs_solidScale1, gs_solidScale2;

uint ViewByte(uint offset)
{
	return (ViewWordAt(tp.view, offset & ~3u) >> ((offset & 3u) * 8u)) & 0xffu;
}

uint Shade(uint colormap, uint index)
{
	const uint i = colormap * 256u + index;
	return (RT_LOAD(uint, tp.colormaps + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu;
}

uint ByteAt(uint64_t address, uint i)
{
	return (RT_LOAD(uint, address + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu;
}

GpuSurface LoadSurface(uint index)
{
	if (!RT_INDEX(index, g_limits.numsurfaces, RT_ERR_SURFACE))
		return (GpuSurface)0;
	return RT_LOAD(GpuSurface, tp.surfaces + index * 16u);
}

GpuSeg LoadSeg(uint index)
{
	if (!RT_INDEX(index, g_limits.numsegs, RT_ERR_SEG))
		return (GpuSeg)0;
	return RT_LOAD(GpuSeg, tp.segs + index * 32u);
}

uint ScreenPixel(uint x, int y)
{
	return (uint)(v.windowy + y) * RT_SCREEN_WIDTH + (uint)v.windowx + (x << v.detailshift);
}

// The seg's drawn range around x and its scales at the ends (ds->scale1, ds->scale2).
struct DrawSeg
{
	SegView view;
	uint start, stop;
	int scale1, scale2;
};

DrawSeg FindDrawSeg(uint seg, uint x)
{
	const GpuSeg g = LoadSeg(seg);
	DrawSeg d;
	d.view = ViewSeg(tp.tables, g, v, LoadSide(tp.sides, g.sidedef).textureoffset);
	SegRun(tp.segColumns, seg, x, v.width, d.start, d.stop);
	d.scale1 = SegScaleAt(tp.tables, tp.view, d.view, v, d.start);
	d.scale2 = SegScaleAt(tp.tables, tp.view, d.view, v, d.stop);
	return d;
}

// R_DrawFuzzColumn reads the pixel a row above or below through colormap 6; its table position
// runs on over every fuzz pixel of every frame, so this one is only a likeness.
static const int kFuzz[50] = {
	1, -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1,
	1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1 };

uint Fuzz(uint x, int y)
{
	const int other = clamp(y + kFuzz[(x * 7u + (uint)y) % 50u], 0, v.height - 1);
	return Shade(FUZZ_COLORMAP, RT_LOAD(uint, tp.dst + ScreenPixel(x, other) * 4u) & 0xffu);
}

// Whether the world in front hides this pixel of a sprite (see the top of the file).
bool SpriteClipped(Thing t, SpriteSample s, uint x, uint stored, float depth)
{
	if (gs_solidSurface != 0)
	{
		const GpuSurface solid = LoadSurface(gs_solidSurface - 1u);
		if (SegInFront(gs_solidScale1, gs_solidScale2, s.scale, t.x, t.y, LoadSeg(solid.index)))
			return true;
	}
	if (stored == 0)
		return false;
	const GpuSurface surface = LoadSurface(stored - 1u);
	const Sector front = LoadSector(tp.sectors, surface.sector);
	if (surface.kind <= RT_SURF_CEILING)
	{
		if (depth >= s.tz / 65536.0)
			return false;
		if (surface.kind == RT_SURF_FLOOR)
			return front.floorheight > t.z;
		return front.ceilingheight < LoadSector(tp.sectors, t.sector).ceilingheight;
	}

	const DrawSeg d = FindDrawSeg(surface.index, x);
	const GpuSeg seg = LoadSeg(surface.index);
	if (!SegInFront(d.scale1, d.scale2, s.scale, t.x, t.y, seg))
		return false;
	if (surface.kind == RT_SURF_MID)
		return true;

	// The tier's own silhouette (R_StoreWallRange), or a plane edge between it and the thing.
	const Sector back = LoadSector(tp.sectors, surface.back);
	const bool masked = LoadSide(tp.sides, seg.sidedef).midtexture != 0;
	const bool closed = back.ceilingheight <= front.floorheight || back.floorheight >= front.ceilingheight;
	if (surface.kind == RT_SURF_LOWER)
		return back.floorheight > t.z || back.floorheight > v.z || closed || masked;
	return back.ceilingheight < LoadSector(tp.sectors, t.sector).ceilingheight
		|| back.ceilingheight < v.z || closed || masked;
}

// R_RenderMaskedSegRange at one pixel: its palette index after the colormap.
bool MaskedPixel(GpuSurface surface, uint x, int y, out uint color, out int scale1, out int scale2)
{
	color = 0;
	scale1 = scale2 = 0;
	const GpuSeg seg = LoadSeg(surface.index);
	// R_AddLine draws a seg from its front only; the other side's seg has its own middle.
	if (PointOnSegSide(v.x, v.y, seg) != 0)
		return false;
	const Side side = LoadSide(tp.sides, seg.sidedef);
	const Sector front = LoadSector(tp.sectors, surface.sector);
	const Sector back = LoadSector(tp.sectors, surface.back);
	if (!RT_INDEX(side.midtexture, g_limits.numtextures, RT_ERR_TEXTURE))
		return false;
	const uint texnum = RT_LOAD(uint, tp.translation + (uint)side.midtexture * 4u);
	if (!RT_INDEX(texnum, g_limits.numtextures, RT_ERR_TEXTURE))
		return false;
	const GpuTexture tex = RT_LOAD(GpuTexture, tp.textures + texnum * 16u);

	const DrawSeg d = FindDrawSeg(surface.index, x);
	scale1 = d.scale1;
	scale2 = d.scale2;
	const int scale = SegScale(d.scale1, d.scale2, x, d.start, d.stop);
	const int column = SegColumn(tp.tables, d.view, v, ViewWordAt(tp.view, RT_VIEW_XTOVIEWANGLE + x * 4u))
		& tex.widthmask;

	int texturemid = (seg.lineflags & ML_DONTPEGBOTTOM)
		? max(front.floorheight, back.floorheight) + tex.heightfixed - v.z
		: min(front.ceilingheight, back.ceilingheight) - v.z;
	texturemid += side.rowoffset;

	uint width, height;
	g_textures[NonUniformResourceIndex(tex.compositeSlot)].GetDimensions(width, height);
	uint index;
	if (column >= (int)width
		|| !PostTexel(tex.compositeSlot, (int)height, column, y, v.centery, texturemid, scale,
			0xffffffffu / (uint)scale, index))
		return false;

	uint colormap = (uint)v.fixedcolormap;
	if (colormap == 0)
	{
		int lightnum = (front.lightlevel >> 4) + v.extralight;
		if (seg.v1y == seg.v2y)
			lightnum--;
		else if (seg.v1x == seg.v2x)
			lightnum++;
		colormap = ViewByte(RT_VIEW_SCALELIGHT + clamp(lightnum, 0, 15) * 48 + min(scale >> 12, 47));
	}
	color = Shade(colormap, index);
	return true;
}

// The weapon: R_DrawPSprite's vissprite over everything, no clipping but the view's.
bool WeaponPixel(uint i, uint x, int y, inout uint result)
{
	const uint64_t p = pc.psprites + i * RT_PSPRITE_BYTES;
	const int4 a = RT_LOAD(int4, p);
	const int4 b = RT_LOAD(int4, p + 16u);
	const int lump = a.x, x1 = a.y, x2 = a.z, startfrac = a.w;
	const int xiscale = b.x, texturemid = b.y, scale = b.z, colormap = b.w;
	if (lump < 0 || (int)x < max(x1, 0) || (int)x > x2)
		return false;
	const SpriteLump l = LoadSpriteLump(pc.lumps, (uint)lump);
	const int column = (startfrac + ((int)x - x1) * xiscale) >> 16;
	uint index;
	if (column < 0 || column >= l.width
		|| !PostTexel(l.slot, l.height, column, y, v.centery, texturemid, scale,
			(uint)abs(xiscale) >> v.detailshift, index))
		return false;
	if (colormap < 0)
	{
		if (y > 0 && y < v.height - 1)
			result = Fuzz(x, y) | RT_HIT_FUZZ << 8;
	}
	else
		result = Shade((uint)colormap, index) | RT_HIT_WEAPON << 8;
	return true;
}

void ResolvePixel(uint x, int y)
{
	g_checkThread = uint2(x, y);
	const uint pixel = (uint)y * RT_SCREEN_WIDTH + x;
	const uint screen = ScreenPixel(x, y);
	const uint stored = RT_LOAD(uint, tp.hits + pixel * 4u);
	const float depth = RT_LOAD(float, tp.depth + pixel * 4u);
	uint result = RT_LOAD(uint, tp.dst + screen * 4u);

	int bestScale = -1;
	uint bestThing = 0;
	SpriteSample best = (SpriteSample)0;
	float maskedDepth = depth;
	uint maskedColor = 0, maskedSeg = 0;
	int maskedScale1 = 0, maskedScale2 = 0;
	// The masked middle's own upper and lower tiers lie in its plane: they hide it at any depth.
	const uint hitSeg = stored != 0 ? LoadSurface(stored - 1u).index : 0xffffffffu;
	const bool hitWall = stored != 0 && LoadSurface(stored - 1u).kind >= RT_SURF_MID;

	RayQuery<RAY_FLAG_NONE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_THINGS | RT_MASK_MASKED, ClassicRay(v, tp.view, x, y));
	uint visits = 0;
	while (q.Proceed())
	{
		if (!RT_LOOP(visits))
			q.Abort();
		else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
		{
			const uint i = q.CandidatePrimitiveIndex();
			const Thing t = LoadThing(pc.things, i);
			SpriteSample s;
			// Drawn back to front by scale: the largest one wins.
			if (ProjectSprite(t, v, tp.tables, pc.frames, pc.lumps, (int)x, y, s) && s.scale > bestScale
				&& !SpriteClipped(t, s, x, stored, depth))
			{
				best = s;
				bestScale = s.scale;
				bestThing = i;
			}
		}
		else
		{
			const float t = q.CandidateTriangleRayT();
			const uint prim = q.CandidatePrimitiveIndex();
			uint surfaceIndex = 0;
			if (RT_INDEX(prim, g_limits.nummasked, RT_ERR_MASKED))
				surfaceIndex = RT_LOAD(uint, pc.maskedTriSurface + prim * 4u);
			const GpuSurface surface = LoadSurface(surfaceIndex);
			uint color;
			int scale1, scale2;
			if (t < maskedDepth && !(hitWall && hitSeg == surface.index)
				&& MaskedPixel(surface, x, y, color, scale1, scale2))
			{
				maskedDepth = t;
				maskedColor = color;
				maskedSeg = surface.index;
				maskedScale1 = scale1;
				maskedScale2 = scale2;
			}
		}
	}

	const bool masked = maskedDepth < depth;
	bool sprite = bestScale >= 0;
	Thing t = (Thing)0;
	if (sprite)
		t = LoadThing(pc.things, bestThing);
	// R_DrawSprite draws a masked middle in front of the sprite after it.
	if (sprite && masked && SegInFront(maskedScale1, maskedScale2, best.scale, t.x, t.y, LoadSeg(maskedSeg)))
		sprite = false;
	// R_DrawFuzzColumn leaves the view's first and last rows alone.
	if (sprite && (t.flags & THING_SHADOW) && (y == 0 || y == v.height - 1))
		sprite = false;
	if (sprite)
	{
		if (t.flags & THING_SHADOW)
			result = Fuzz(x, y) | RT_HIT_FUZZ << 8;
		else
		{
			uint index = best.index;
			const uint translation = (t.flags / THING_TRANSLATION) & 3u;
			if (translation != 0)
				index = ByteAt(pc.translations, (translation - 1u) * 256u + index);
			uint colormap = (uint)v.fixedcolormap;
			if (colormap == 0 && (t.flags & THING_FULLBRIGHT) == 0)
			{
				const int lightnum = clamp((LoadSector(tp.sectors, t.sector).lightlevel >> 4) + v.extralight, 0, 15);
				colormap = ViewByte(RT_VIEW_SCALELIGHT + lightnum * 48 + min(best.scale >> 12, 47));
			}
			result = Shade(colormap, index) | RT_HIT_THING << 8;
		}
	}
	else if (masked)
		result = maskedColor | RT_HIT_MASKED << 8;

	WeaponPixel(0, x, y, result);
	WeaponPixel(1, x, y, result);

	RT_STORE(uint, pc.dst + screen * 4u, result);
	if (v.detailshift)
		RT_STORE(uint, pc.dst + screen * 4u + 4u, result);
}

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
	CheckThread(uint2(group.x, thread.x));
	tp = RT_LOAD(TracePush, pc.trace);
	v = RT_LOAD(GpuView, tp.view);
	const uint x = group.x;
	if ((int)x >= v.width)
		return;

	// The one-sided wall R_RenderSegLoop ends this column with, if the column shows one.
	if (thread.x == 0)
	{
		gs_solidDepth = 0x7f800000u;
		gs_solidSurface = 0;
	}
	GroupMemoryBarrierWithGroupSync();
	for (int y = (int)thread.x; y < v.height; y += 64)
	{
		const uint stored = RT_LOAD(uint, tp.hits + ((uint)y * RT_SCREEN_WIDTH + x) * 4u);
		if (stored != 0 && LoadSurface(stored - 1u).kind == RT_SURF_MID)
			InterlockedMin(gs_solidDepth, asuint(RT_LOAD(float, tp.depth + ((uint)y * RT_SCREEN_WIDTH + x) * 4u)));
	}
	GroupMemoryBarrierWithGroupSync();
	for (int y = (int)thread.x; y < v.height; y += 64)
	{
		const uint pixel = (uint)y * RT_SCREEN_WIDTH + x;
		const uint stored = RT_LOAD(uint, tp.hits + pixel * 4u);
		if (stored != 0 && LoadSurface(stored - 1u).kind == RT_SURF_MID
			&& asuint(RT_LOAD(float, tp.depth + pixel * 4u)) == gs_solidDepth)
			gs_solidSurface = stored;
	}
	GroupMemoryBarrierWithGroupSync();
	if (thread.x == 0 && gs_solidSurface != 0)
	{
		const DrawSeg d = FindDrawSeg(LoadSurface(gs_solidSurface - 1u).index, x);
		gs_solidScale1 = d.scale1;
		gs_solidScale2 = d.scale2;
	}
	GroupMemoryBarrierWithGroupSync();

	for (int y = (int)thread.x; y < v.height; y += 64)
		ResolvePixel(x, y);
}

#undef RT_FILE
