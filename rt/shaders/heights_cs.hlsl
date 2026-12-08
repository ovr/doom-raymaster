// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world mesh's vertex positions from the sector heights: each vertex's rule names the
// sector plane it sits on (shared.h, RT_RULE_*). Walls that draw nothing collapse to zero height.

#include "world.hlsli"

#define RT_FILE RT_FILE_HEIGHTS_CS

[[vk::push_constant]] HeightsPush pc;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	if (id.x >= pc.count || !RT_INDEX(id.x, g_limits.numvertices, RT_ERR_VERTEX))
		return;
	const float2 xy = RT_LOAD(float2, pc.xy + id.x * 8u);
	const GpuRule rule = RT_LOAD(GpuRule, pc.rules + id.x * 16u);
	const Sector a = LoadSector(pc.sectors, rule.a);

	int z = a.floorheight;
	if (rule.op == RT_RULE_CEILING)
		z = a.ceilingheight;
	else if (rule.op == RT_RULE_MID_TOP)
		z = LoadSide(pc.sides, rule.c).midtexture != 0 ? a.ceilingheight : a.floorheight;
	else if (rule.op >= RT_RULE_MASKED_BOTTOM)
	{
		// The opening between both sides' planes, where R_RenderMaskedSegRange may draw.
		const Sector b = LoadSector(pc.sectors, rule.b);
		const int top = min(a.ceilingheight, b.ceilingheight);
		z = min(max(a.floorheight, b.floorheight), top);
		if (rule.op == RT_RULE_MASKED_TOP && LoadSide(pc.sides, rule.c).midtexture != 0)
			z = max(z, top);
	}
	else if (rule.op >= RT_RULE_UPPER_BOTTOM)
	{
		// A tier without a texture stays: shade_cs shows the plane behind it there (bleed).
		const Sector b = LoadSector(pc.sectors, rule.b);
		if (rule.op == RT_RULE_UPPER_BOTTOM)
			z = min(max(b.ceilingheight, a.floorheight), a.ceilingheight);
		else if (rule.op == RT_RULE_UPPER_TOP)
			z = a.ceilingheight;
		else
			z = max(min(b.floorheight, a.ceilingheight), a.floorheight);
	}
	RT_STORE(float3, pc.vertices + id.x * 12u, float3(xy, z / 65536.0));
}

#undef RT_FILE
