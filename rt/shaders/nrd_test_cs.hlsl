// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// -rtnrdtest: NRD's inputs for a camera over a flat floor, and the output shown (nrd_test.h).

#include "common.hlsli"
#include "nrd_test.h"
#include "NRD.hlsli"

[[vk::push_constant]] NrdTestPush pc;

static const float kPeriod = 128.0;	// world units of the pattern
static const float kHitDistance = 64.0;
static const float kNoise = 0.8;	// the radiance times 1 + [-kNoise, kNoise]

uint Hash(uint x)
{
	uint state = x * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

// Two colours in soft squares: smooth enough that a blur of a few dozen pixels keeps it.
float3 Pattern(float2 p)
{
	float2 s = sin(p * (2.0 * 3.14159265 / kPeriod));
	return lerp(float3(0.85, 0.45, 0.15), float3(0.15, 0.35, 0.80), 0.5 + 0.5 * s.x * s.y);
}

void Fill(uint2 id)
{
	if (id.x >= pc.width || id.y >= pc.height)
		return;
	float2 ndc = float2((id.x + 0.5) / pc.width * 2.0 - 1.0, 1.0 - (id.y + 0.5) / pc.height * 2.0);
	float3 dir = pc.forward + ndc.x * pc.right + ndc.y * pc.up;
	// The camera looks down far enough to see the floor in every pixel; dot(forward, dir) is 1.
	float t = -pc.origin.z / dir.z;
	float3 clean = Pattern(pc.origin.xy + t * dir.xy);
	float noise = (Hash(id.x + Hash(id.y + Hash(pc.seed))) >> 8) * (2.0 / 16777216.0) - 1.0;

	g_images[pc.viewZ][id] = float4(t, 0, 0, 0);
	g_images[pc.normalRoughness][id] = NRD_FrontEnd_PackNormalAndRoughness(float3(0, 0, 1), 1.0, 0.0);
	g_images[pc.motion][id] = float4(0, 0, 0, 0);
	g_images[pc.diffuse][id] = RELAX_FrontEnd_PackRadianceAndHitDist(clean * (1.0 + kNoise * noise), kHitDistance, true);
	g_images[pc.clean][id] = float4(clean, 1.0);
}

// The display is the largest picture letterboxed to 4:3; a smaller one is repeated into it.
void Show(uint2 id)
{
	if (id.x >= NRD_TEST_MAX_WIDTH || id.y >= NRD_TEST_DISPLAY_HEIGHT)
		return;
	const uint top = (NRD_TEST_DISPLAY_HEIGHT - NRD_TEST_MAX_HEIGHT) / 2;
	float3 rgb = 0;
	if (id.y >= top && id.y < top + NRD_TEST_MAX_HEIGHT)
	{
		uint2 p = uint2(id.x * pc.width / NRD_TEST_MAX_WIDTH, (id.y - top) * pc.height / NRD_TEST_MAX_HEIGHT);
		rgb = RELAX_BackEnd_UnpackRadiance(g_textures[pc.output].Load(int3(p, 0))).rgb;
		rgb = pow(saturate(rgb), 1.0 / 2.2);
	}
	g_images[pc.display][id] = float4(rgb, 1.0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (pc.mode == NRD_TEST_SHOW)
		Show(id.xy);
	else
		Fill(id.xy);
}
