// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Sprites as the views read them: things, sprite lumps and frames from their buffers, the
// patches' texels and coverage. A thing's card is built where the ray query reports its AABB.

#ifndef RT_THINGS_HLSLI
#define RT_THINGS_HLSLI

#include "common.hlsli"

#define RT_FILE RT_FILE_THINGS_HLSLI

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

#undef RT_FILE

#endif
