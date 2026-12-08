// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The per-frame map state as rt_api.h lays it out: 16 bytes a sector, 16 a sidedef.

#ifndef RT_WORLD_HLSLI
#define RT_WORLD_HLSLI

#include "shared.h"

struct Sector
{
	int floorheight, ceilingheight;
	int floorpic, ceilingpic, lightlevel;
};

struct Side
{
	int textureoffset, rowoffset;
	int toptexture, bottomtexture, midtexture;
};

int Low16(uint v)
{
	return (int)(v << 16) >> 16;
}

int High16(uint v)
{
	return (int)v >> 16;
}

Sector LoadSector(uint64_t sectors, uint i)
{
	const uint4 v = vk::RawBufferLoad<uint4>(sectors + i * 16u);
	Sector s;
	s.floorheight = asint(v.x);
	s.ceilingheight = asint(v.y);
	s.floorpic = Low16(v.z);
	s.ceilingpic = High16(v.z);
	s.lightlevel = Low16(v.w);
	return s;
}

Side LoadSide(uint64_t sides, uint i)
{
	const uint4 v = vk::RawBufferLoad<uint4>(sides + i * 16u);
	Side s;
	s.textureoffset = asint(v.x);
	s.rowoffset = asint(v.y);
	s.toptexture = Low16(v.z);
	s.bottomtexture = High16(v.z);
	s.midtexture = Low16(v.w);
	return s;
}

#endif
