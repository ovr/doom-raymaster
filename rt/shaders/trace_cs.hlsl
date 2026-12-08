// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// A ray per view pixel through the world: the surface it hits (TracePush::hits, its index + 1,
// 0 for none) and how far (depth), and for walls which columns of their seg show (segColumns),
// as shade_cs and things_cs need.

#include "common.hlsli"
#include "classic.hlsli"

[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
[[vk::push_constant]] TracePush pc;

[numthreads(RT_SCREEN_WIDTH, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
	const GpuView v = vk::RawBufferLoad<GpuView>(pc.view);
	const uint x = thread.x;
	const int y = (int)group.y;
	if ((int)x >= v.width)
		return;

	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD, ClassicRay(v, pc.view, x, y));
	q.Proceed();

	uint stored = 0;
	float depth = 1.0e30;
	if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
	{
		const uint surfaceIndex = vk::RawBufferLoad<uint>(pc.triSurface + q.CommittedPrimitiveIndex() * 4u);
		const GpuSurface surface = vk::RawBufferLoad<GpuSurface>(pc.surfaces + surfaceIndex * 16u);
		// Every row writes the same 1: the races are harmless.
		if (surface.kind >= RT_SURF_MID)
			vk::RawBufferStore<uint>(pc.segColumns + (surface.index * RT_SCREEN_WIDTH + x) * 4u, 1u);
		stored = surfaceIndex + 1u;
		depth = q.CommittedRayT();
	}
	const uint pixel = (uint)y * RT_SCREEN_WIDTH + x;
	vk::RawBufferStore<uint>(pc.hits + pixel * 4u, stored);
	vk::RawBufferStore<float>(pc.depth + pixel * 4u, depth);
}
