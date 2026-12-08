// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The software renderer's fixed-point math (tables.c, r_main.c), bit for bit: classic mode
// lights and maps texels with the numbers R_RenderPlayerView would use.

#ifndef RT_CLASSIC_HLSLI
#define RT_CLASSIC_HLSLI

#include "shared.h"
#include "check.hlsli"

#define RT_FILE RT_FILE_CLASSIC_HLSLI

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

uint ViewWordAt(uint64_t view, uint offset)
{
	return vk::RawBufferLoad<uint>(view + offset);
}

// The ray of a view pixel: through the column's own angle, with the slope per unit of distance
// along the view that the wall scale gives (projection << detailshift), so t is the software's depth.
RayDesc ClassicRay(GpuView v, uint64_t view, uint x, int y)
{
	const uint xangle = ViewWordAt(view, RT_VIEW_XTOVIEWANGLE + x * 4u);
	const float kAngle = 6.28318530717958647 / 4294967296.0;
	const float ca = cos((float)(int)xangle * kAngle);
	const float angle = (float)(v.angle + xangle) * kAngle;
	RayDesc ray;
	ray.Origin = float3(v.x, v.y, v.z) / 65536.0;
	ray.Direction = float3(cos(angle) / ca, sin(angle) / ca,
		(float)(v.centery - y) / (float)(v.centerx << v.detailshift));
	ray.TMin = 0.0;
	ray.TMax = 1.0e7;
	return ray;
}

// R_StoreWallRange's view of a seg: its normal, distance and texture offset (rw_offset).
struct SegView
{
	uint normal;
	int distance;
	int offset;
};

SegView ViewSeg(uint64_t tables, GpuSeg seg, GpuView v, int textureoffset)
{
	SegView s;
	s.normal = seg.angle + ANG90;
	const int vx1 = (int)((uint)seg.v1x - (uint)v.x), vy1 = (int)((uint)seg.v1y - (uint)v.y);
	const uint angle1 = PointToAngle(tables, vx1, vy1);
	const int hyp = PointToDist(tables, vx1, vy1);
	const uint offsetangle = min((uint)abs((int)(s.normal - angle1)), ANG90);
	s.distance = FixedMul(hyp, FineSine(tables, (ANG90 - offsetangle) >> ANGLETOFINESHIFT));

	uint texangle = s.normal - angle1;
	if (texangle > ANG180)
		texangle = 0u - texangle;
	s.offset = FixedMul(hyp, FineSine(tables, min(texangle, ANG90) >> ANGLETOFINESHIFT));
	if (s.normal - angle1 < ANG180)
		s.offset = -s.offset;
	s.offset += textureoffset + seg.offset;
	return s;
}

// R_RenderSegLoop's texturecolumn at a view column.
int SegColumn(uint64_t tables, SegView s, GpuView v, uint xangle)
{
	const uint centerangle = ANG90 + v.angle - s.normal;
	return (s.offset - FixedMul(FineTangent(tables, (centerangle + xangle) >> ANGLETOFINESHIFT), s.distance)) >> 16;
}

// The run of columns around x where trace_cs saw the seg: R_StoreWallRange's start and stop.
void SegRun(uint64_t segColumns, uint seg, uint x, int width, out uint start, out uint stop)
{
	const uint64_t columns = segColumns + seg * RT_SCREEN_WIDTH * 4u;
	start = x;
	stop = x;
	if (!RT_INDEX(seg, g_limits.numsegs, RT_ERR_SEG))
		return;
	for (; start > 0; start--)
		if (RT_LOAD(uint, columns + (start - 1u) * 4u) == 0)
			break;
	for (; (int)stop + 1 < width; stop++)
		if (RT_LOAD(uint, columns + (stop + 1u) * 4u) == 0)
			break;
}

// The scale at the ends of a run (ds->scale1, ds->scale2).
int SegScaleAt(uint64_t tables, uint64_t view, SegView s, GpuView v, uint column)
{
	return ScaleFromGlobalAngle(tables, v.angle + ViewWordAt(view, RT_VIEW_XTOVIEWANGLE + column * 4u),
		v.angle, s.normal, s.distance, v.centerx << 16, v.detailshift);
}

// rw_scale at x, stepped linearly over the run as R_StoreWallRange steps it.
int SegScale(int scale1, int scale2, uint x, uint start, uint stop)
{
	if (stop > start)
		return scale1 + (int)(x - start) * ((scale2 - scale1) / (int)(stop - start));
	return scale1;
}

// R_PointOnSegSide: 1 behind the seg.
uint PointOnSegSide(int x, int y, GpuSeg seg)
{
	const int ldx = (int)((uint)seg.v2x - (uint)seg.v1x), ldy = (int)((uint)seg.v2y - (uint)seg.v1y);
	if (ldx == 0)
		return x <= seg.v1x ? (uint)(ldy > 0) : (uint)(ldy < 0);
	if (ldy == 0)
		return y <= seg.v1y ? (uint)(ldx < 0) : (uint)(ldx > 0);
	const int dx = (int)((uint)x - (uint)seg.v1x), dy = (int)((uint)y - (uint)seg.v1y);
	if ((uint)(ldy ^ ldx ^ dx ^ dy) & 0x80000000u)
		return ((uint)(ldy ^ dx) & 0x80000000u) ? 1u : 0u;
	const int left = FixedMul(ldy >> 16, dx);
	const int right = FixedMul(dy, ldx >> 16);
	return right < left ? 0u : 1u;
}

#undef RT_FILE

#endif
