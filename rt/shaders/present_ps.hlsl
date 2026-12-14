// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

#include "common.hlsli"

RT_PUSH(PresentPush);

// Sharp bilinear: nearest up to the whole scale, bilinear only in the last output pixel of a
// texel. 200 rows to 1440 is 7.2x, where plain nearest gives rows of 7 and 8 pixels.
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target
{
	float2 texel = uv * pc.srcSize;
	float2 offset = frac(texel) - 0.5;
	float2 flat = 0.5 - 0.5 / pc.prescale;
	float2 f = (offset - clamp(offset, -flat, flat)) * pc.prescale + 0.5;
	// Kept inside the shown corner: past it the image holds older frames.
	float2 coord = clamp(floor(texel) + f, 0.5, pc.srcSize - 0.5) / pc.srcSize * pc.srcScale;
#ifdef RT_WGPU
	float3 rgb = g_shown.SampleLevel(g_shownSampler, coord, 0).rgb;
#else
	float3 rgb = g_textures[pc.srcTexture].SampleLevel(g_samplers[RT_SAMPLER_LINEAR_CLAMP], coord, 0).rgb;
#endif
	return float4(rgb, 1.0);
}
