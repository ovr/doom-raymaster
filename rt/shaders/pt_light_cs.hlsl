// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// One path per pixel from the G-buffer's surface, its albedo divided out (the denoiser's input):
//
//   direct     RIS over the light grid's cell, one shadow ray (walls, masked texels, cards)
//   bounce     a cosine ray; an emitter or the sky it hits counts with MIS against direct;
//              where it lands, direct light again times that albedo (no fill: it does not bounce)
//
// The sector light's fill is not here: pt_resolve_cs adds it, noise-free. P.signal picks what the
// denoiser gets: both, one of them, or the shadow ray's outcome for the showcase's views.

#include "path.hlsli"

#define RT_FILE RT_FILE_PT_LIGHT_CS

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	// At half size a texel traces its 2x2's top left pixel, which NRD's guides also take.
	const bool halfSize = (P.flags & PT_F_HALF) != 0;
	const int2 o = int2(id.xy);
	if (halfSize ? o.x >= (int)(P.width + 1) / 2 || o.y >= (int)(P.height + 1) / 2
		: o.x >= (int)P.width || o.y >= (int)P.height)
		return;
	const int2 p = halfSize ? o * 2 : o;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	float3 direct = 0, bounce = 0;
	float hitDistance = 0, visible = -1, near = 0;
	if ((s.flags & PT_G_HIT) != 0 && (s.flags & PT_G_SKY) == 0)
	{
		uint rng = Hash((uint)p.x + Hash((uint)p.y + Hash(P.frameIndex * 977u + pc.pass)));
		const float3 x = SurfacePosition(p, s.viewZ);
		const bool card = (s.flags & PT_G_CARD) != 0;
		const uint self = s.thing != 0 ? s.thing - 1u : ~0u;
		float height;
		const float3 ns = LoadShading(p, s, height);
		float normalisation;
		direct = DirectLight(x, s.normal, ns, card, self, P.candidates, true, rng, normalisation, visible, near);

		// The bounce leaves the side the eye sees, by the relief's cosine; one that would enter the
		// surface is lost. Things are left out of it.
		const float3 dir = CosineDirection(ns, rng);
		RayDesc ray;
		ray.Origin = x + s.normal * 0.25;
		ray.Direction = dir;
		ray.TMin = 0.0;
		ray.TMax = 1.0e5;
		WorldHit h = (WorldHit)0;
		if (dot(dir, s.normal) > 0.0)
			h = TraceWorld(ray);
		if (h.hit)
		{
			hitDistance = h.t;
			const float cosX = dot(ns, dir);
			const float bsdfPdf = cosX / kPi;
			float3 emitted = h.sky ? SkyRadiance(dir) : HitEmission(h);
			if (any(emitted > 0.0))
			{
				// The emitter reached by the bounce is direct light, MIS-weighted.
				const float lightPdf = DirectPdf(emitted, cosX, normalisation);
				direct += emitted * (bsdfPdf * bsdfPdf / (bsdfPdf * bsdfPdf + lightPdf * lightPdf));
			}
			if (!h.sky)
			{
				float ignored, seen, nearThere;
				const float3 there = DirectLight(h.position, h.normal, h.normal, false, ~0u, P.bounceCandidates, false, rng, ignored,
					seen, nearThere);
				bounce = Linear(h.texel) * there;
			}
		}
	}

	float3 light = P.signal == PT_SIGNAL_DIRECT ? direct : P.signal == PT_SIGNAL_BOUNCE ? bounce : direct + bounce;
	if (P.signal == PT_SIGNAL_SHADOW)
		light = visible > 0.5 ? PT_SHADOW_LIT : visible > -0.5 ? PT_SHADOW_BLOCKED : float3(0, 0, 0);
	else if (P.signal == PT_SIGNAL_PICKS)
		light = float3(near, 0, 0);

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
		g_images[P.lightImage][o] = float4(light, hitDistance);
}

#undef RT_FILE
