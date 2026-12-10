// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Sprites as the software renderer projects and draws them (r_things.c), pixel by pixel:
// a thing's card is built where the ray query reports its AABB, from the view as the viewer.
// Classic mode's card lies in the view plane at the thing's depth (R_ProjectSprite), so the
// columns and rows match id's; its rotation is picked from the ray origin.

#ifndef RT_THINGS_HLSLI
#define RT_THINGS_HLSLI

#include "common.hlsli"
// The classic view's fixed point is 64-bit, which WGSL lacks: the modern view needs none of it.
#ifndef RT_WGPU
#include "classic.hlsli"
#endif

#define RT_FILE RT_FILE_THINGS_HLSLI

#define MINZ		(FRACUNIT * 4)
#define ANG45		0x20000000u

// rt_thing_t::flags, RT_THING_* in rt_api.h.
#define THING_FULLBRIGHT	1
#define THING_SHADOW		2
#define THING_TRANSLATION	4

struct Thing
{
	int x, y, z;
	uint angle;
	uint frame, sector, flags;
};

// LoadThing and LoadSpriteLump are macros below, so a failed check names the line that asked.
Thing LoadThingAt(rt_addr things, uint i, uint fileId, uint lineNo)
{
	uint4 a = 0, b = 0;
	if (CheckAt(i < g_limits.numthings, fileId, lineNo, RT_ERR_THING, i, g_limits.numthings))
	{
		a = CheckedLoad<uint4>(things + i * RT_THING_BYTES, fileId, lineNo);
		b = CheckedLoad<uint4>(things + i * RT_THING_BYTES + 16u, fileId, lineNo);
	}
	Thing t;
	t.x = asint(a.x);
	t.y = asint(a.y);
	t.z = asint(a.z);
	t.angle = a.w;
	t.frame = b.x;
	t.sector = b.y;
	t.flags = b.z;
	return t;
}

struct SpriteLump
{
	uint slot;
	int width, height, leftoffset, topoffset;
	uint maskLo, maskHi;
};

SpriteLump LoadSpriteLumpAt(rt_addr lumps, uint i, uint fileId, uint lineNo)
{
	uint4 a = 0, b = 0;
	if (CheckAt(i < g_limits.numlumps, fileId, lineNo, RT_ERR_LUMP, i, g_limits.numlumps))
	{
		a = CheckedLoad<uint4>(lumps + i * 32u, fileId, lineNo);
		b = CheckedLoad<uint4>(lumps + i * 32u + 16u, fileId, lineNo);
	}
	SpriteLump l;
	l.slot = a.x;
	l.width = asint(a.y);
	l.height = asint(a.z);
	l.leftoffset = asint(a.w);
	l.topoffset = asint(b.x);
	l.maskLo = b.y;
	l.maskHi = b.z;
	return l;
}

#define LoadThing(things, i) LoadThingAt((things), (i), RT_FILE, __LINE__)
#define LoadSpriteLump(lumps, i) LoadSpriteLumpAt((lumps), (i), RT_FILE, __LINE__)

// A sprite frame's word: 0 whether it rotates, 1 + r its lump for rotation r.
uint SpriteFrameWordAt(rt_addr frames, uint frame, uint word, uint fileId, uint lineNo)
{
	if (!CheckAt(frame < g_limits.numframes, fileId, lineNo, RT_ERR_FRAME, frame, g_limits.numframes))
		return 0;
	return CheckedLoad<uint>(frames + frame * RT_SPRITE_FRAME_BYTES + word * 4u, fileId, lineNo);
}

#define SpriteFrameWord(frames, frame, word) SpriteFrameWordAt((frames), (frame), (word), RT_FILE, __LINE__)

// The 8x8 coverage mask: an empty cell needs no texel read.
bool CellCovered(SpriteLump l, int column, int row)
{
	const uint bit = (uint)(row * 8 / l.height) * 8u + (uint)(column * 8 / l.width);
	return ((bit < 32u ? l.maskLo >> bit : l.maskHi >> (bit - 32u)) & 1u) != 0;
}

uint2 PatchTexel(uint slot, int column, int row)
{
	if (!RT_TEXTURE_SLOT(slot))
		return 0;
	const float2 t = TextureLoad(slot, int2(column, row)).rg;
	return uint2(t * 255.0 + 0.5);
}

#ifndef RT_WGPU

// The patch row whose post covers view row y: topscreen <= y << 16 < bottomscreen holds for
// the post holding row (y << 16 - sprtopscreen) / scale. -1 above the patch, height below.
int PostRow(int height, int y, int centery, int texturemid, int scale)
{
	const int sprtopscreen = (centery << 16) - FixedMul(texturemid, scale);
	const int64_t num = (int64_t)y * 65536 - sprtopscreen;
	if (num < 0)
		return -1;
	const int64_t row = num / (int64_t)scale;
	return row >= (int64_t)height ? height : (int)row;
}

// R_DrawMaskedColumn and R_DrawColumn at view row y: covered when PostRow's texel is, and the
// texel read is the row frac gives, inside the same post; past its end the pad byte repeats
// the last texel.
bool PostTexel(uint slot, int height, int column, int y, int centery, int texturemid, int scale, uint iscale,
	out uint index)
{
	index = 0;
	const int row = PostRow(height, y, centery, texturemid, scale);
	if (row < 0 || row >= height)
		return false;
	const uint2 texel = PatchTexel(slot, column, row);
	if (texel.y == 0)
		return false;
	index = texel.x;
	const int frac = (int)((uint)texturemid + (uint)(y - centery) * iscale) >> 16;
	if (frac != row && frac >= 0 && frac < height)
	{
		const uint2 other = PatchTexel(slot, column, frac);
		if (other.y != 0)
			index = other.x;
	}
	return true;
}

// What R_ProjectSprite and R_DrawVisSprite give one pixel of a thing.
struct SpriteSample
{
	int tz;			// distance along the view axis, fixed point
	int scale;		// vis->scale: the order sprites are drawn in
	int xscale;
	int gzt;
	uint index;		// palette index, before translation and colormap
};

bool ProjectSprite(Thing t, GpuView v, rt_addr tables, rt_addr frames, rt_addr lumps, int x, int y,
	out SpriteSample s)
{
	s = (SpriteSample)0;
	const int viewcos = FineCosine(tables, v.angle >> ANGLETOFINESHIFT);
	const int viewsin = FineSine(tables, v.angle >> ANGLETOFINESHIFT);
	const int trx = (int)((uint)t.x - (uint)v.x), trY = (int)((uint)t.y - (uint)v.y);
	s.tz = FixedMul(trx, viewcos) + FixedMul(trY, viewsin);
	if (s.tz < MINZ)
		return false;
	s.xscale = FixedDiv(v.centerx << 16, s.tz);
	int tx = -(FixedMul(trY, viewcos) - FixedMul(trx, viewsin));
	if (abs(tx) > (s.tz << 2))
		return false;

	// The rotation as seen from the ray origin, here the view.
	uint rot = 0;
	if (SpriteFrameWord(frames, t.frame, 0u) != 0)
		rot = (PointToAngle(tables, trx, trY) - t.angle + (ANG45 / 2) * 9) >> 29;
	const uint entry = SpriteFrameWord(frames, t.frame, 1u + rot);
	const SpriteLump l = LoadSpriteLump(lumps, entry & 0x7fffffffu);
	const bool flip = (entry >> 31) != 0;

	tx -= l.leftoffset << 16;
	const int x1 = ((v.centerx << 16) + FixedMul(tx, s.xscale)) >> 16;
	if (x1 > v.width)
		return false;
	tx += l.width << 16;
	const int x2 = (((v.centerx << 16) + FixedMul(tx, s.xscale)) >> 16) - 1;
	if (x2 < 0 || x < max(x1, 0) || x > min(x2, v.width - 1))
		return false;

	const int iscale = FixedDiv(FRACUNIT, s.xscale);
	const int xiscale = flip ? -iscale : iscale;
	const int frac = (flip ? (l.width << 16) - 1 : 0) + (x - x1) * xiscale;
	const int column = frac >> 16;
	if (column < 0 || column >= l.width)
		return false;

	s.scale = s.xscale << v.detailshift;
	s.gzt = t.z + (l.topoffset << 16);
	const int texturemid = s.gzt - v.z;
	const int row = PostRow(l.height, y, v.centery, texturemid, s.scale);
	if (row < 0 || row >= l.height || !CellCovered(l, column, row))
		return false;
	return PostTexel(l.slot, l.height, column, y, v.centery, texturemid, s.scale,
		(uint)abs(xiscale) >> v.detailshift, s.index);
}

// R_DrawSprite's test of a drawseg against a sprite: the seg's drawn range lies in front.
bool SegInFront(int scale1, int scale2, int sprscale, int gx, int gy, GpuSeg seg)
{
	if (max(scale1, scale2) < sprscale)
		return false;
	return min(scale1, scale2) >= sprscale || PointOnSegSide(gx, gy, seg) != 0;
}

#endif

#undef RT_FILE

#endif
