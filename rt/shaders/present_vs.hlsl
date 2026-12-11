// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

#ifdef RT_METAL
#include "common.hlsli"
#endif

struct VSOut
{
	float4 pos : SV_Position;
	float2 uv : TEXCOORD0;
};

// One triangle over the whole viewport, uv 0..1 across it (Vulkan's y points down, Metal's and
// WebGPU's up).
VSOut main(uint id : SV_VertexID)
{
	VSOut o;
	o.uv = float2((id << 1) & 2, id & 2);
	o.pos = float4(o.uv * 2.0 - 1.0, 0.0, 1.0);
#if defined(RT_METAL) || defined(RT_WGPU)
	o.pos.y = -o.pos.y;
#endif
	return o;
}
