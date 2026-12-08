// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Included by both the HLSL and the C++: bindless slots and push constant blocks.
// Shaders use the scalar layout (-fvk-use-scalar-layout), so the C++ structs match as written.

#ifndef RT_SHARED_H
#define RT_SHARED_H

#ifndef __HLSL_VERSION
#include <cstdint>
namespace rt {
using uint = uint32_t;
struct float2 { float x, y; };
#endif

#define RT_SCREEN_WIDTH		320
#define RT_SCREEN_HEIGHT	200

// Set 0, the same in every pipeline.
#define RT_BINDING_SAMPLERS	0	// immutable, RT_SAMPLER_*
#define RT_BINDING_IMAGES	1	// storage images, any format
#define RT_BINDING_TEXTURES	2	// sampled images

#define RT_SAMPLER_POINT_CLAMP	0
#define RT_SAMPLER_LINEAR_CLAMP	1
#define RT_SAMPLER_POINT_WRAP	2
#define RT_SAMPLER_LINEAR_WRAP	3
#define RT_SAMPLER_COUNT	4

struct PalettePush
{
	uint64_t screen;	// device address of 320x200 palette indices
	uint64_t palette;	// device address of 256 x 0x00RRGGBB
	uint dstImage;		// RT_BINDING_IMAGES slot
};

struct PresentPush
{
	float2 srcSize;
	float2 prescale;	// whole part of the scale per axis, at least 1
	uint srcTexture;	// RT_BINDING_TEXTURES slot
};

#ifndef __HLSL_VERSION
}
#endif

#endif
