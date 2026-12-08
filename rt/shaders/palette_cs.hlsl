// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// screens[0] through the palette into an RGBA8 canvas, premultiplied. Where the screenmask is 0
// the classic view's traced indices show, or (no traced view) the canvas is transparent for the
// modern view or the melt. Beside id's 320 columns the modern canvas has the border flat or nothing.

#include "common.hlsli"

[[vk::push_constant]] PalettePush pc;

uint ByteAt(uint64_t base, uint i)
{
	return (vk::RawBufferLoad<uint>(base + (i & ~3u)) >> ((i & 3u) * 8u)) & 0xffu;
}

float4 Color(uint index)
{
	uint rgb = vk::RawBufferLoad<uint>(pc.palette + index * 4u);
	return float4((rgb >> 16) & 0xffu, (rgb >> 8) & 0xffu, rgb & 0xffu, 255u) / 255.0;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= pc.canvasWidth)
		return;
	const int x = (int)id.x - (int)pc.canvasX0;
	float4 color = 0;
	if (x >= 0 && x < RT_SCREEN_WIDTH)
	{
		uint i = id.y * RT_SCREEN_WIDTH + (uint)x;
		uint index = ByteAt(pc.screen, i);
		bool covered = true;
		if (pc.mask != 0 && ByteAt(pc.mask, i) == 0)
		{
			if (pc.view == 0)
				covered = false;
			else if ((uint)x - pc.viewX < pc.viewW && id.y - pc.viewY < pc.viewH)
				index = vk::RawBufferLoad<uint>(pc.view + i * 4u) & 0xffu;
		}
		if (covered)
			color = Color(index);
	}
	else if (pc.sides == RT_SIDES_FLAT || (pc.sides == RT_SIDES_STATUSBAR && id.y >= RT_STATUSBAR_Y))
	{
		// R_FillBackScreen's tiling from the screen's corner, continued past its edges.
		const float index = g_textures[pc.flatTexture].Load(int3(x & 63, id.y & 63, 0)).r * 255.0 + 0.5;
		color = Color((uint)index);
	}
	g_images[pc.dstImage][id.xy] = color;
}
