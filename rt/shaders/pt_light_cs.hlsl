// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// One path per pixel from the G-buffer's surface, its albedo divided out (the denoiser's input):
//
//   direct     RIS over the alias table's lights, one shadow ray (walls, masked texels, cards)
//   bounce     a cosine ray; an emitter or the sky it hits counts with MIS against direct;
//              where it lands, direct light again times that albedo (no fill: it does not bounce)
//
// The sector light's fill is not here: pt_resolve_cs adds it, noise-free.

#include "path.hlsli"

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	LoadPath();
	const int2 p = int2(id.xy);
	if (p.x >= (int)P.width || p.y >= (int)P.height)
		return;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	float3 light = 0;
	float hitDistance = 0;
	if ((s.flags & PT_G_HIT) != 0 && (s.flags & PT_G_SKY) == 0)
	{
		uint rng = Hash((uint)p.x + Hash((uint)p.y + Hash(P.frameIndex * 977u + pc.pass)));
		const float3 x = SurfacePosition(p, s.viewZ);
		const bool card = (s.flags & PT_G_CARD) != 0;
		const uint self = s.thing != 0 ? s.thing - 1u : ~0u;
		float normalisation;
		light = DirectLight(x, s.normal, card, self, P.candidates, rng, normalisation);

		// The bounce leaves the side the eye sees; things are left out of it.
		const float3 dir = CosineDirection(s.normal, rng);
		RayDesc ray;
		ray.Origin = x + s.normal * 0.25;
		ray.Direction = dir;
		ray.TMin = 0.0;
		ray.TMax = 1.0e5;
		const WorldHit h = TraceWorld(ray);
		if (h.hit)
		{
			hitDistance = h.t;
			const float cosX = dot(s.normal, dir);
			const float bsdfPdf = cosX / kPi;
			float3 emitted = h.sky ? SkyRadiance(dir) : HitEmission(h);
			if (any(emitted > 0.0))
			{
				const float lightPdf = DirectPdf(emitted, cosX, normalisation);
				light += emitted * (bsdfPdf * bsdfPdf / (bsdfPdf * bsdfPdf + lightPdf * lightPdf));
			}
			if (!h.sky)
			{
				float ignored;
				const float3 there = DirectLight(h.position, h.normal, false, ~0u, P.bounceCandidates, rng, ignored);
				light += Linear(h.texel) * there;
			}
		}
	}

	// Fireflies: a rare light seen through a crack can't be averaged away in time.
	const float peak = max(light.r, max(light.g, light.b));
	if (peak > 64.0)
		light *= 64.0 / peak;
	if (any(isnan(light)) || any(isinf(light)))
		light = 0;

	if ((P.flags & PT_F_REF) != 0)
	{
		const float4 sum = pc.pass == 0 ? float4(0, 0, 0, 0) : g_images[P.refImage][p];
		g_images[P.refImage][p] = sum + float4(light, hitDistance);
	}
	else
		g_images[P.lightImage][p] = float4(light, hitDistance);
}
