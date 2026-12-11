// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Set 0 of every pipeline. Buffers have no binding: they come as device addresses in the
// push constants and are read with vk::RawBufferLoad.

#ifndef RT_COMMON_HLSLI
#define RT_COMMON_HLSLI

#include "shared.h"
#include "check.hlsli"

// The push constant block of a pass, as pc.
#ifdef RT_WGPU
#define RT_PUSH(T) [[vk::binding(RT_BINDING_PUSH, 0)]] ConstantBuffer<T> pc
#else
#define RT_PUSH(T) [[vk::push_constant]] T pc
#endif

#ifdef RT_WGPU

// WebGPU: the shown image is the one real texture. Every other image is texels in the heap behind
// its GpuSlot, a slot's format picking how they are packed.
[[vk::binding(RT_BINDING_TARGET, 0)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> g_target;
[[vk::binding(RT_BINDING_SHOWN, 0)]] Texture2D<float4> g_shown;
[[vk::binding(RT_BINDING_SHOWN_SAMPLER, 0)]] SamplerState g_shownSampler;

uint HeapByte(uint at)
{
	return (g_heap.Load<uint>(at & ~3u) >> ((at & 3u) * 8u)) & 0xffu;
}

float4 HeapTexel(GpuSlot s, int2 p)
{
	const uint i = (uint)p.y * s.width + (uint)p.x;
	switch (s.format)
	{
	case RT_SLOT_R8:
		return float4(HeapByte(s.offset + i) / 255.0, 0.0, 0.0, 1.0);
	case RT_SLOT_RG8:
		return float4(HeapByte(s.offset + i * 2u) / 255.0, HeapByte(s.offset + i * 2u + 1u) / 255.0, 0.0, 1.0);
	case RT_SLOT_RGBA8:
	{
		const uint v = g_heap.Load<uint>(s.offset + i * 4u);
		return float4(v & 0xffu, (v >> 8) & 0xffu, (v >> 16) & 0xffu, v >> 24) / 255.0;
	}
	case RT_SLOT_RGB10A2:
	{
		const uint v = g_heap.Load<uint>(s.offset + i * 4u);
		return float4(float3(v & 0x3ffu, (v >> 10) & 0x3ffu, (v >> 20) & 0x3ffu) / 1023.0, (v >> 30) / 3.0);
	}
	case RT_SLOT_R32F:
		return float4(g_heap.Load<float>(s.offset + i * 4u), 0.0, 0.0, 1.0);
	case RT_SLOT_RG16F:
	{
		const uint v = g_heap.Load<uint>(s.offset + i * 4u);
		return float4(f16tof32(v & 0xffffu), f16tof32(v >> 16), 0.0, 1.0);
	}
	case RT_SLOT_RGBA16F:
	{
		const uint2 v = g_heap.Load<uint2>(s.offset + i * 8u);
		return float4(f16tof32(v.x & 0xffffu), f16tof32(v.x >> 16), f16tof32(v.y & 0xffffu), f16tof32(v.y >> 16));
	}
	default:
		return g_heap.Load<float4>(s.offset + i * 16u);
	}
}

// Whole 4-byte texels only: threads writing bytes of one word would race.
void HeapStoreTexel(GpuSlot s, int2 p, float4 value)
{
	const uint i = (uint)p.y * s.width + (uint)p.x;
	// A half ends at 65504: Tint rejects a constant past it, which is infinity elsewhere.
	const float4 h = clamp(value, -65504.0, 65504.0);
	switch (s.format)
	{
	case RT_SLOT_RGBA8:
	{
		const uint4 v = (uint4)(saturate(value) * 255.0 + 0.5);
		g_heap.Store<uint>(s.offset + i * 4u, v.x | v.y << 8 | v.z << 16 | v.w << 24);
		break;
	}
	case RT_SLOT_RGB10A2:
	{
		const uint4 v = (uint4)(saturate(value) * float4(1023.0, 1023.0, 1023.0, 3.0) + 0.5);
		g_heap.Store<uint>(s.offset + i * 4u, v.x | v.y << 10 | v.z << 20 | v.w << 30);
		break;
	}
	case RT_SLOT_R32F:
		g_heap.Store<float>(s.offset + i * 4u, value.x);
		break;
	case RT_SLOT_RG16F:
		g_heap.Store<uint>(s.offset + i * 4u, f32tof16(h.x) | f32tof16(h.y) << 16);
		break;
	case RT_SLOT_RGBA16F:
		g_heap.Store<uint2>(s.offset + i * 8u, uint2(f32tof16(h.x) | f32tof16(h.y) << 16,
			f32tof16(h.z) | f32tof16(h.w) << 16));
		break;
	case RT_SLOT_RGBA32F:
		g_heap.Store<float4>(s.offset + i * 16u, value);
		break;
	}
}

float4 TextureLoad(uint slot, int2 p)
{
	return HeapTexel(g_heap.Load<GpuSlot>(RT_HEAP_TEXTURES + slot * 16u), p);
}

uint2 TextureSize(uint slot)
{
	return g_heap.Load<uint2>(RT_HEAP_TEXTURES + slot * 16u + 4u);
}

float4 ImageLoad(uint slot, int2 p)
{
	return HeapTexel(g_heap.Load<GpuSlot>(RT_HEAP_IMAGES + slot * 16u), p);
}

void ImageStore(uint slot, int2 p, float4 value)
{
	if (slot == RT_IMAGE_TARGET)
		g_target[p] = value;
	else
		HeapStoreTexel(g_heap.Load<GpuSlot>(RT_HEAP_IMAGES + slot * 16u), p, value);
}

#else

// Metal's argument buffer takes sized arrays: unsized ones would all get the same id.
#ifdef RT_METAL
#define RT_IMAGE_ARRAY		RT_MAX_IMAGES
#define RT_TEXTURE_ARRAY	RT_MAX_TEXTURES
#else
#define RT_IMAGE_ARRAY
#define RT_TEXTURE_ARRAY
#endif

[[vk::binding(RT_BINDING_SAMPLERS, 0)]] SamplerState g_samplers[RT_SAMPLER_COUNT];

// One array for every storage format: the device reads and writes without a declared format.
[[vk::binding(RT_BINDING_IMAGES, 0)]] [[vk::image_format("unknown")]] RWTexture2D<float4> g_images[RT_IMAGE_ARRAY];

[[vk::binding(RT_BINDING_TEXTURES, 0)]] Texture2D<float4> g_textures[RT_TEXTURE_ARRAY];

// Every pipeline's argument buffer has the same layout on Metal: the TLAS is declared in all.
#ifdef RT_METAL
[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
#endif

// A texel of a sampled image, and of a storage image, by slot.
float4 TextureLoad(uint slot, int2 p)
{
	return g_textures[NonUniformResourceIndex(slot)].Load(int3(p, 0));
}

uint2 TextureSize(uint slot)
{
	uint2 size;
	g_textures[NonUniformResourceIndex(slot)].GetDimensions(size.x, size.y);
	return size;
}

float4 ImageLoad(uint slot, int2 p)
{
	return g_images[slot][p];
}

void ImageStore(uint slot, int2 p, float4 value)
{
	g_images[slot][p] = value;
}

#endif

#endif
