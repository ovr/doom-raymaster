// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The frame at its render size: the 2D canvas (screens[0] in the 4:3 area, the border flat
// beside it) in sharp bilinear over the 3D view, or over the screen melt of two frames.

#include "common.hlsli"
#include "view.h"

RT_PUSH(CompositePush);

float4 Canvas(float2 texel)
{
	// Sharp bilinear, as present_ps: nearest up to the whole scale, a blend in a texel's last pixel.
	const float2 offset = frac(texel) - 0.5;
	const float2 flat = 0.5 - 0.5 / pc.prescale;
	const float2 f = (offset - clamp(offset, -flat, flat)) * pc.prescale + 0.5;
#ifdef RT_WGPU
	// The canvas lies in the heap: the four texels by hand, the weights in 1/256 as a sampler's.
	const float2 at = floor(texel) + f - 0.5;
	const int2 lo = int2(floor(at)), top = int2(pc.canvasSize) - 1;
	const float2 w = floor(frac(at) * 256.0 + 0.5) / 256.0;
	const int2 a = clamp(lo, int2(0, 0), top), b = clamp(lo + 1, int2(0, 0), top);
	return lerp(lerp(TextureLoad(pc.canvas, a), TextureLoad(pc.canvas, int2(b.x, a.y)), w.x),
		lerp(TextureLoad(pc.canvas, int2(a.x, b.y)), TextureLoad(pc.canvas, b), w.x), w.y);
#else
	const float2 coord = (floor(texel) + f) / pc.canvasSize;
	return g_textures[pc.canvas].SampleLevel(g_samplers[RT_SAMPLER_LINEAR_CLAMP], coord, 0);
#endif
}

// f_wipe.c's melt: a column pair of 320-space slides the start frame down by its offset and
// shows the end frame above it. Columns wrap past the 4:3 area; rows span the whole height.
float3 Melt(int2 p)
{
	const float x320 = ((float)p.x + 0.5 - (float)pc.areaX) * 320.0 / (float)pc.areaW;
	int column = (int)floor(x320 * 0.5) % 160;
	if (column < 0)
		column += 160;
	const int offset = max(RT_READ(int, pc.melt + (uint)column * 4u), 0);
	const int edge = (int)round((float)offset * (float)pc.height / 200.0);
	if (p.y < edge)
		return ImageLoad(pc.end, p).rgb;
	return ImageLoad(pc.start, int2(p.x, p.y - edge)).rgb;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int2 p = int2(id.xy);
	if (p.x >= pc.width || p.y >= pc.height)
		return;

	float3 back = 0;
	if (pc.melt != 0)
		back = Melt(p);
	else if (pc.view != ~0u && all(p >= pc.viewRect.xy) && all(p < pc.viewRect.zw))
		back = ImageLoad(pc.view, p).rgb;

	float4 front = 0;
	const float u = ((float)p.x + 0.5 - (float)pc.areaX) * 320.0 / (float)pc.areaW + pc.canvasX0;
	const float v = ((float)p.y + 0.5 - (float)pc.areaY) * 200.0 / (float)pc.areaH;
	if (u >= 0.0 && u < pc.canvasSize.x && v >= 0.0 && v < pc.canvasSize.y)
		front = Canvas(float2(u, v));
	ImageStore(pc.dstImage, p, float4(front.rgb + (1.0 - front.a) * back, 1.0));
}
