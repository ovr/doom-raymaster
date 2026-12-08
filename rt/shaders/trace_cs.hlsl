// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// A ray per view pixel through the world: the surface it hits (TracePush::hits, its index + 1,
// 0 for none), and for walls which columns of their seg show (segColumns), as shade_cs needs.

#include "common.hlsli"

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

	// Through the column's own angle, with the slope per unit of distance along the view that
	// the wall scale gives (projection << detailshift), so t is the software's depth.
	const uint xangle = vk::RawBufferLoad<uint>(pc.view + RT_VIEW_XTOVIEWANGLE + x * 4u);
	const float kAngle = 6.28318530717958647 / 4294967296.0;
	const float ca = cos((float)(int)xangle * kAngle);
	const float angle = (float)(v.angle + xangle) * kAngle;
	RayDesc ray;
	ray.Origin = float3(v.x, v.y, v.z) / 65536.0;
	ray.Direction = float3(cos(angle) / ca, sin(angle) / ca,
		(float)(v.centery - y) / (float)(v.centerx << v.detailshift));
	ray.TMin = 0.0;
	ray.TMax = 1.0e7;
	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xff, ray);
	q.Proceed();

	uint stored = 0;
	if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
	{
		const uint surfaceIndex = vk::RawBufferLoad<uint>(pc.triSurface + q.CommittedPrimitiveIndex() * 4u);
		const GpuSurface surface = vk::RawBufferLoad<GpuSurface>(pc.surfaces + surfaceIndex * 16u);
		// Every row writes the same 1: the races are harmless.
		if (surface.kind >= RT_SURF_MID)
			vk::RawBufferStore<uint>(pc.segColumns + (surface.index * RT_SCREEN_WIDTH + x) * 4u, 1u);
		stored = surfaceIndex + 1u;
	}
	vk::RawBufferStore<uint>(pc.hits + ((uint)y * RT_SCREEN_WIDTH + x) * 4u, stored);
}
