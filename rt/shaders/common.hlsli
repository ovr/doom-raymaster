// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Set 0 of every pipeline. Buffers have no binding: they come as device addresses in the
// push constants and are read with vk::RawBufferLoad.

#ifndef RT_COMMON_HLSLI
#define RT_COMMON_HLSLI

#include "shared.h"
#include "check.hlsli"

[[vk::binding(RT_BINDING_SAMPLERS, 0)]] SamplerState g_samplers[RT_SAMPLER_COUNT];

// One array for every storage format: the device reads and writes without a declared format.
[[vk::binding(RT_BINDING_IMAGES, 0)]] [[vk::image_format("unknown")]] RWTexture2D<float4> g_images[];

[[vk::binding(RT_BINDING_TEXTURES, 0)]] Texture2D<float4> g_textures[];

#endif
