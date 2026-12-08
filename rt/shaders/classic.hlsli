// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The software renderer's fixed-point math (tables.c, r_main.c), bit for bit: classic mode
// lights and maps texels with the numbers R_RenderPlayerView would use.

#ifndef RT_CLASSIC_HLSLI
#define RT_CLASSIC_HLSLI

#include "shared.h"

#define ANG90		0x40000000u
#define ANG180		0x80000000u
#define ANG270		0xc0000000u
#define FRACUNIT	65536
#define ANGLETOFINESHIFT 19

int FixedMul(int a, int b)
{
	return (int)(((int64_t)a * (int64_t)b) >> 16);
}

int FixedDiv(int a, int b)
{
	if ((abs(a) >> 14) >= abs(b))
		return (a ^ b) < 0 ? asint(0x80000000u) : 0x7fffffff;
	return (int)(((int64_t)a << 16) / (int64_t)b);
}

int FineSine(uint64_t tables, uint i)
{
	return vk::RawBufferLoad<int>(tables + RT_TABLE_FINESINE + i * 4u);
}

int FineCosine(uint64_t tables, uint i)
{
	return FineSine(tables, i + 2048u);
}

// Past its 4096 entries the C array runs on into finesine, which follows it in memory.
int FineTangent(uint64_t tables, uint i)
{
	return i < 4096u ? vk::RawBufferLoad<int>(tables + RT_TABLE_FINETANGENT + i * 4u) : FineSine(tables, i - 4096u);
}

uint TanToAngle(uint64_t tables, uint i)
{
	return vk::RawBufferLoad<uint>(tables + RT_TABLE_TANTOANGLE + min(i, 2048u) * 4u);
}

uint SlopeDiv(uint num, uint den)
{
	if (den < 512u)
		return 2048u;
	return min((num << 3) / (den >> 8), 2048u);
}

// R_PointToAngle of a point already made relative to the view.
uint PointToAngle(uint64_t tables, int x, int y)
{
	if (x == 0 && y == 0)
		return 0;
	if (x >= 0)
	{
		if (y >= 0)
			return x > y ? TanToAngle(tables, SlopeDiv(y, x)) : ANG90 - 1u - TanToAngle(tables, SlopeDiv(x, y));
		y = -y;
		return x > y ? 0u - TanToAngle(tables, SlopeDiv(y, x)) : ANG270 + TanToAngle(tables, SlopeDiv(x, y));
	}
	x = -x;
	if (y >= 0)
		return x > y ? ANG180 - 1u - TanToAngle(tables, SlopeDiv(y, x)) : ANG90 + TanToAngle(tables, SlopeDiv(x, y));
	y = -y;
	return x > y ? ANG180 + TanToAngle(tables, SlopeDiv(y, x)) : ANG270 - 1u - TanToAngle(tables, SlopeDiv(x, y));
}

int PointToDist(uint64_t tables, int dx, int dy)
{
	dx = abs(dx);
	dy = abs(dy);
	if (dy > dx)
	{
		const int t = dx;
		dx = dy;
		dy = t;
	}
	const uint angle = (TanToAngle(tables, (uint)(FixedDiv(dy, dx) >> 5)) + ANG90) >> ANGLETOFINESHIFT;
	return FixedDiv(dx, FineSine(tables, angle));
}

int ScaleFromGlobalAngle(uint64_t tables, uint visangle, uint viewangle, uint normalangle,
	int distance, int projection, int detailshift)
{
	const int sinea = FineSine(tables, (ANG90 + (visangle - viewangle)) >> ANGLETOFINESHIFT);
	const int sineb = FineSine(tables, (ANG90 + (visangle - normalangle)) >> ANGLETOFINESHIFT);
	const int num = FixedMul(projection, sineb) << detailshift;
	const int den = FixedMul(distance, sinea);
	if (den > (num >> 16))
		return clamp(FixedDiv(num, den), 256, 64 * FRACUNIT);
	return 64 * FRACUNIT;
}

#endif
