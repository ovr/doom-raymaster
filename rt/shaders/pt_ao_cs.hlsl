// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The fill's occlusion, the only shadow id's directionless fill gets: at half size, a short ray
// from one of each 2x2's pixels in turn, averaged with the frames before where the motion lands
// at the same depth. pt_resolve_cs upsamples it by depth.

#include "path.hlsli"

#define RT_FILE RT_FILE_PT_AO_CS

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const int2 h = int2(id.xy);
	const int2 half = int2((P.width + 1) / 2, (P.height + 1) / 2);
	if (h.x >= half.x || h.y >= half.y || !RT_IMAGE_SLOT(P.aoImage))
		return;
	const uint phase = P.frameIndex & 3u;
	const int2 p = min(h * 2 + int2(phase & 1u, phase >> 1), int2(P.width, P.height) - 1);
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	// Cards cast it but take none: a moving sprite keeps too little history to lose the grain.
	// Voxel things take it, their own body included.
	const bool card = s.thing != 0 && (s.flags & PT_G_VOXEL) == 0;
	if ((s.flags & PT_G_HIT) == 0 || (s.flags & PT_G_SKY) != 0 || card)
	{
		ImageStore(P.aoImage, h, float4(1, 0, s.thing != 0 ? min(s.viewZ, 60000.0) : 60000.0, 0));
		return;
	}
	uint rng = Hash((uint)p.x + Hash((uint)p.y + Hash(P.frameIndex * 7919u + 13u)));
	const float3 x = SurfacePosition(p, s.viewZ);
	const float now = Occlusion(x, s.normal, s.thing != 0 ? s.thing - 1u : ~0u, P.aoRange, P.aoRays, rng);

	float history = now, frames = 0;
	if (P.aoHistory != ~0u)
	{
		const float2 size = float2(P.width, P.height);
		const int2 q = int2(floor((float2(p) + 0.5 + ImageLoad(P.motionImage, p).xy * size) * 0.5));
		if (q.x >= 0 && q.y >= 0 && q.x < half.x && q.y < half.y)
		{
			// The point's depth from the camera before, within a pixel's slope; a moving thing
			// only roughly keeps its own.
			const float4 old = ImageLoad(P.aoHistory, q);
			const float expected = dot(x - d.previous.origin, d.previous.forward);
			const bool same = abs(old.z - expected) < 0.06 * expected + 4.0
				|| (s.thing != 0 && abs(old.z - s.viewZ) < 0.1 * s.viewZ + 8.0);
			if (old.y > 0.0 && same)
			{
				history = old.x;
				frames = old.y;
			}
		}
	}
	frames = min(frames + 1.0, (float)P.aoMaxHistory);
	ImageStore(P.aoImage, h, float4(lerp(history, now, 1.0 / frames), frames, min(s.viewZ, 60000.0), 0));
}

#undef RT_FILE
