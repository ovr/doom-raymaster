// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The denoiser without NRD, in space: an edge-stopping a-trous filter over pt_accum_cs's light
// (no albedo in it), pass pc.pass with its 3x3 taps 3x further apart. A tap weighs by its surface
// (filter.hlsli) and by its luminance's distance in the noise expected: the variance, kept in a.

#include "filter.hlsli"

#define RT_FILE RT_FILE_PT_FILTER_CS

static const float kKernel[2] = { 0.5, 0.25 };

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	// o is a texel of the light's images, p the pixel it stands for.
	const int k = LightStep();
	const int2 o = int2(id.xy), p = o * k;
	const int2 size = LightSize();
	if (any(o >= size))
		return;
	const bool first = pc.pass == 0, odd = (pc.pass & 1u) != 0;
	const uint src = first ? P.accumImage : odd ? P.lightImage : P.historyImage;
	const uint dst = odd ? P.historyImage : P.lightImage;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	float4 centre = ImageLoad(src, o);
	// pt_accum's image holds the frames: the noise left in their mean is the variance over them.
	const float frames = first ? centre.a : 0.0;
	if (first)
		centre.a = ImageLoad(P.momentsImage, o).y / max(frames, 1.0);
	float4 result = centre;

	// A lamp's own texels show their texture, not this light; at half size the 2x2 may take it.
	if (TakesLight(s) && (k > 1 || !EntryEmits(s.entry, s.texel)))
	{
		const Guide g = MakeGuide(p, s);
		int step = 1;
		for (uint i = 0; i < pc.pass; i++)
			step *= 3;

		// One loop fills and sums: FXC (WebGPU on Direct3D without DXC) rejects a second loop
		// under a branch over these arrays as reading them unset.
		float4 tap[9] = (float4[9])0;
		float alike[9] = (float[9])0;
		float nearSum = 0, nearWeight = 0;
		for (int i = 0; i < 9; i++)
		{
			const int2 off = int2(i % 3 - 1, i / 3 - 1) * step, q = o + off;
			alike[i] = i == 4 ? 1.0 : any(q < 0) || any(q >= size) ? 0.0
				: Alike(g, LoadSurfaceAt(P.gbuffer, q * k), off * k);
			tap[i] = i == 4 ? centre : float4(0, 0, 0, 0);
			if (i != 4 && alike[i] > 0.0)
			{
				tap[i] = ImageLoad(src, q);
				if (first)
					tap[i].a = ImageLoad(P.momentsImage, q).y / max(tap[i].a, 1.0);
			}
			const float w = kKernel[abs(i % 3 - 1)] * kKernel[abs(i / 3 - 1)] * (alike[i] > 0.0 ? 1.0 : 0.0);
			nearSum += w * tap[i].a;
			nearWeight += w;
		}

		// The variance is an estimate from a few frames: the first pass, whose taps are the pixels
		// around, steadies it with a 3x3 Gaussian.
		float variance = centre.a;
		if (first)
			variance = nearSum / nearWeight;
		// A history too young to tell: the spread of the light on the surface around instead.
		const bool young = first && frames < 4.0;
		if (young)
		{
			float sum = 0, squares = 0, weight = 0;
			for (int y = -3; y <= 3; y++)
				for (int x = -3; x <= 3; x++)
				{
					const int2 off = int2(x, y), q = o + off;
					if (any(q < 0) || any(q >= size))
						continue;
					const float w = Alike(g, LoadSurfaceAt(P.gbuffer, q * k), off * k);
					if (w <= 0.0)
						continue;
					const float l = Luminance(ImageLoad(src, q).rgb);
					sum += w * l;
					squares += w * l * l;
					weight += w;
				}
			variance = max(variance, squares / weight - sum * sum / (weight * weight));
		}

		const float tolerance = P.filterLuma * sqrt(max(variance, 0.0)) + 1.0e-4;
		const float luminance = Luminance(centre.rgb);
		float3 light = 0;
		float weight = 0, spread = 0;
		for (int i = 0; i < 9; i++)
		{
			const float w = alike[i] * kKernel[abs(i % 3 - 1)] * kKernel[abs(i / 3 - 1)]
				* exp(-abs(Luminance(tap[i].rgb) - luminance) / tolerance);
			light += w * tap[i].rgb;
			spread += w * w * (young ? variance : tap[i].a);
			weight += w;
		}
		result = float4(light / weight, spread / (weight * weight));
	}

	ImageStore(dst, o, result);
}

#undef RT_FILE
