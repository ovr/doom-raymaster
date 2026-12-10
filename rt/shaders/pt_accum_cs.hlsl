// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The denoiser without NRD: the path's light averaged over the frames before, found through the
// motion vectors, and dropped where the surface there is another (depth, normal, thing). A 3x3
// cross-bilateral blur takes the worst of the noise while the history is young.

#include "path.hlsli"

#define RT_FILE RT_FILE_PT_ACCUM_CS

bool SameSurface(Surface a, Surface b)
{
	return (b.flags & PT_G_HIT) != 0 && (b.flags & PT_G_SKY) == 0 && a.thing == b.thing
		&& abs(a.viewZ - b.viewZ) < 0.05 * a.viewZ + 2.0 && dot(a.normal, b.normal) > 0.9;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const int2 p = int2(id.xy);
	if (p.x >= (int)P.width || p.y >= (int)P.height)
		return;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	const float4 now = ImageLoad(P.lightImage, p);
	if ((s.flags & PT_G_HIT) == 0 || (s.flags & PT_G_SKY) != 0)
	{
		ImageStore(P.denoisedImage, p, float4(0, 0, 0, 0));
		return;
	}

	float frames = 0;
	float3 history = 0;
	if ((P.flags & PT_F_HISTORY) != 0)
	{
		const float2 motion = ImageLoad(P.motionImage, p).xy;
		const int2 q = int2(floor((float2(p) + 0.5) + motion * float2(P.width, P.height)));
		if (q.x >= 0 && q.y >= 0 && q.x < (int)P.width && q.y < (int)P.height)
		{
			Surface before = LoadSurfaceAt(P.prevGbuffer, q);
			// viewZ moves with the camera: compare where the point is now.
			if (SameSurface(s, before) || (before.thing == s.thing && abs(before.viewZ - s.viewZ) < 0.1 * s.viewZ + 8.0
				&& dot(before.normal, s.normal) > 0.9))
			{
				const float4 h = ImageLoad(P.historyImage, q);
				history = h.rgb;
				frames = h.a;
			}
		}
	}

	// Young history: the light of the neighbours on the same surface helps.
	float3 light = now.rgb;
	if (frames < 4.0)
	{
		float3 sum = now.rgb;
		float weight = 1.0;
		for (int y = -1; y <= 1; y++)
			for (int x = -1; x <= 1; x++)
			{
				const int2 q = p + int2(x, y) * 2;
				if ((x == 0 && y == 0) || q.x < 0 || q.y < 0 || q.x >= (int)P.width || q.y >= (int)P.height)
					continue;
				if (!SameSurface(s, LoadSurfaceAt(P.gbuffer, q)))
					continue;
				sum += ImageLoad(P.lightImage, q).rgb;
				weight += 1.0;
			}
		light = sum / weight;
	}

	frames = min(frames + 1.0, (float)P.maxHistory);
	const float3 result = lerp(history, light, 1.0 / frames);
	ImageStore(P.denoisedImage, p, float4(result, frames));
}

#undef RT_FILE
