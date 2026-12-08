// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The per-frame map state as rt_api.h lays it out: 16 bytes a sector, 16 a sidedef.
// LoadSector and LoadSide are macros, so a failed check names the line that asked.

#ifndef RT_WORLD_HLSLI
#define RT_WORLD_HLSLI

#include "shared.h"
#include "check.hlsli"

#define RT_FILE RT_FILE_WORLD_HLSLI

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

Sector LoadSectorAt(uint64_t sectors, uint i, uint fileId, uint lineNo)
{
	uint4 v = 0;
	if (CheckAt(i < g_limits.numsectors, fileId, lineNo, RT_ERR_SECTOR, i, g_limits.numsectors))
		v = CheckedLoad<uint4>(sectors + i * 16u, fileId, lineNo);
	Sector s;
	s.floorheight = asint(v.x);
	s.ceilingheight = asint(v.y);
	s.floorpic = Low16(v.z);
	s.ceilingpic = High16(v.z);
	s.lightlevel = Low16(v.w);
	return s;
}

Side LoadSideAt(uint64_t sides, uint i, uint fileId, uint lineNo)
{
	uint4 v = 0;
	if (CheckAt(i < g_limits.numsides, fileId, lineNo, RT_ERR_SIDE, i, g_limits.numsides))
		v = CheckedLoad<uint4>(sides + i * 16u, fileId, lineNo);
	Side s;
	s.textureoffset = asint(v.x);
	s.rowoffset = asint(v.y);
	s.toptexture = Low16(v.z);
	s.bottomtexture = High16(v.z);
	s.midtexture = Low16(v.w);
	return s;
}

#define LoadSector(sectors, i) LoadSectorAt((sectors), (i), RT_FILE, __LINE__)
#define LoadSide(sides, i) LoadSideAt((sides), (i), RT_FILE, __LINE__)

#undef RT_FILE

#endif
