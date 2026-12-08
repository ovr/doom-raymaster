// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world mesh's vertex positions from the sector heights: each vertex's rule names the
// sector plane it sits on (shared.h, RT_RULE_*). Walls that draw nothing collapse to zero height.

#include "world.hlsli"

[[vk::push_constant]] HeightsPush pc;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= pc.count)
		return;
	const float2 xy = vk::RawBufferLoad<float2>(pc.xy + id.x * 8u);
	const GpuRule rule = vk::RawBufferLoad<GpuRule>(pc.rules + id.x * 16u);
	const Sector a = LoadSector(pc.sectors, rule.a);

	int z = a.floorheight;
	if (rule.op == RT_RULE_CEILING)
		z = a.ceilingheight;
	else if (rule.op == RT_RULE_MID_TOP)
		z = LoadSide(pc.sides, rule.c).midtexture != 0 ? a.ceilingheight : a.floorheight;
	else if (rule.op >= RT_RULE_UPPER_BOTTOM)
	{
		const Sector b = LoadSector(pc.sectors, rule.b);
		const Side side = LoadSide(pc.sides, rule.c);
		const int upperBottom = min(max(b.ceilingheight, a.floorheight), a.ceilingheight);
		const bool sky = a.ceilingpic == (int)pc.skyflatnum && b.ceilingpic == (int)pc.skyflatnum;
		if (rule.op == RT_RULE_UPPER_BOTTOM)
			z = upperBottom;
		else if (rule.op == RT_RULE_UPPER_TOP)
			z = side.toptexture != 0 || sky ? a.ceilingheight : upperBottom;
		else if (side.bottomtexture != 0)
			z = max(min(b.floorheight, a.ceilingheight), a.floorheight);
	}
	vk::RawBufferStore<float3>(pc.vertices + id.x * 12u, float3(xy, z / 65536.0));
}
