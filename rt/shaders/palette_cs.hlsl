// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The game's 8-bit screen through the palette into a 320x200 RGBA8 image. In the view window
// the traced indices show wherever the game's screenmask leaves the 3D view uncovered.

#include "common.hlsli"

[[vk::push_constant]] PalettePush pc;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint i = id.y * RT_SCREEN_WIDTH + id.x;
	uint index = (vk::RawBufferLoad<uint>(pc.screen + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu;
	if (pc.view != 0 && id.x - pc.viewX < pc.viewW && id.y - pc.viewY < pc.viewH)
	{
		if (((vk::RawBufferLoad<uint>(pc.mask + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu) == 0)
			index = vk::RawBufferLoad<uint>(pc.view + i * 4u) & 0xffu;
	}
	uint rgb = vk::RawBufferLoad<uint>(pc.palette + index * 4u);
	g_images[pc.dstImage][id.xy] = float4((rgb >> 16) & 0xffu, (rgb >> 8) & 0xffu, rgb & 0xffu, 255u) / 255.0;
}
