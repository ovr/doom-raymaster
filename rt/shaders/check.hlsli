// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Shader checks, on with -rtchecks (which -rtdebug implies). RT_CHECK(cond, code, a, b) is false
// when cond fails, after keeping the failure in the check buffer for the CPU (rt_diag.cpp), so the
// caller skips the bad access. Off, a specialization constant folds every check away.
//
//   RT_CHECK(cond, code, a, b)     cond or a failure with code (RT_ERR_*) and two values
//   RT_INDEX(i, count, code)       i < count
//   RT_LOAD(T, address)            vk::RawBufferLoad<T>, or 0 when the bytes lie in no live buffer
//   RT_STORE(T, address, value)    vk::RawBufferStore<T>, skipped likewise
//   RT_LOOP(visits)                counts a ray query candidate, false past RT_LOOP_MAX
//
// A file with checks defines RT_FILE (shared.h) after its includes and undefines it at its end,
// so failures name their file and line. main calls CheckThread before any check.

#ifndef RT_CHECK_HLSLI
#define RT_CHECK_HLSLI

#include "shared.h"
// Metal: every shader declares all of set 0, so every argument buffer has one layout.
#ifdef RT_METAL
#include "common.hlsli"
#endif

#ifdef RT_WGPU

// WebGPU: an address is a byte offset into the heap. The checks are not there yet: an atomic makes
// a whole binding atomic in WGSL, so their buffer can't be the heap (RT_BINDING_CHECKS waits for it).
[[vk::binding(RT_BINDING_HEAP, 0)]] RWByteAddressBuffer g_heap;

static uint2 g_checkThread;
static GpuLimits g_limits;	// never filled: the macros below don't read it

void CheckThread(uint2 thread)
{
	g_checkThread = thread;
}

bool CheckLoop(inout uint visits)
{
	visits++;
	return true;
}

bool CheckAt(bool ok, uint fileId, uint lineNo, uint code, uint a, uint b)
{
	return true;
}

template<typename T> T CheckedLoad(rt_addr address, uint fileId, uint lineNo)
{
	return g_heap.Load<T>(address);
}

#define RT_READ(T, address) g_heap.Load<T>(address)
#define RT_WRITE(T, address, value) g_heap.Store<T>((address), (value))
#define RT_CHECK(cond, code, a, b) true
#define RT_INDEX(i, count, code) true
#define RT_LOAD(T, address) RT_READ(T, (address))
#define RT_STORE(T, address, value) RT_WRITE(T, (address), (value))
#define RT_LOAD3(address) RT_READ(float3, (address))
#define RT_LOAD2(address) RT_READ(float2, (address))
#define RT_STORE3(address, value) RT_WRITE(float3, (address), (value))
#define RT_LOOP(visits) CheckLoop(visits)
#define RT_TEXTURE_SLOT(slot) true
#define RT_IMAGE_SLOT(slot) true

#else

// A load and a store without a check: what RT_LOAD and RT_STORE end in.
#define RT_READ(T, address) vk::RawBufferLoad<T>(address)
#define RT_WRITE(T, address, value) vk::RawBufferStore<T>((address), (value))

[[vk::constant_id(RT_SPEC_CHECKS)]] const bool kChecks = false;
[[vk::constant_id(RT_SPEC_CHECK_LO)]] const uint kCheckLo = 0;
[[vk::constant_id(RT_SPEC_CHECK_HI)]] const uint kCheckHi = 0;
[[vk::constant_id(RT_SPEC_SHADER)]] const uint kShader = 0;

static uint2 g_checkThread;
static GpuLimits g_limits;
static GpuRange g_lastRange;	// the range the last address was in: most loads hit it again

uint64_t CheckBuffer()
{
	return (uint64_t)kCheckHi << 32 | (uint64_t)kCheckLo;
}

// The pixel or thread failures are reported at, and this frame's limits.
void CheckThread(uint2 thread)
{
	g_checkThread = thread;
	if (kChecks)
	{
		g_limits = vk::RawBufferLoad<GpuLimits>(vk::RawBufferLoad<uint64_t>(CheckBuffer() + 8u));
		g_lastRange.base = 0;
		g_lastRange.size = 0;
	}
}

bool CheckFailed(uint fileId, uint lineNo, uint code, uint a, uint b)
{
	const uint64_t buffer = CheckBuffer();
	uint slot;
	InterlockedAdd(vk::BufferPointer<uint>(buffer).Get(), 1u, slot);
	if (slot < RT_CHECK_MAX)
	{
		GpuCheck c;
		c.shader = kShader;
		c.fileId = fileId;
		c.lineNo = lineNo;
		c.code = code;
		c.a = a;
		c.b = b;
		c.x = g_checkThread.x;
		c.y = g_checkThread.y;
		vk::RawBufferStore<GpuCheck>(buffer + RT_CHECK_HEADER_BYTES + slot * 32u, c);
	}
	return false;
}

bool CheckAt(bool ok, uint fileId, uint lineNo, uint code, uint a, uint b)
{
	if (!kChecks || ok)
		return true;
	return CheckFailed(fileId, lineNo, code, a, b);
}

#define RT_CHECK(cond, code, a, b) CheckAt((cond), RT_FILE, __LINE__, (code), (uint)(a), (uint)(b))
#define RT_INDEX(i, count, code) RT_CHECK((uint)(i) < (uint)(count), (code), (i), (count))

// Whether [address, address + bytes) lies in one live buffer of the registry. Inlined at every
// load: one failure path, or the shaders grow several times over.
bool CheckRange(uint64_t address, uint bytes, uint fileId, uint lineNo)
{
	if (!kChecks)
		return true;
	if (address - g_lastRange.base + bytes <= g_lastRange.size && address >= g_lastRange.base)
		return true;
	// The last range starting at or below the address.
	uint lo = 0, hi = g_limits.numranges;
	while (lo < hi)
	{
		const uint mid = (lo + hi) / 2u;
		if (vk::RawBufferLoad<uint64_t>(g_limits.ranges + mid * 16u) <= address)
			lo = mid + 1u;
		else
			hi = mid;
	}
	uint code = RT_ERR_ADDRESS, a = (uint)address, b = (uint)(address >> 32);
	if (lo > 0)
	{
		const GpuRange r = vk::RawBufferLoad<GpuRange>(g_limits.ranges + (lo - 1u) * 16u);
		const uint64_t offset = address - r.base;
		if (offset + bytes <= r.size)
		{
			g_lastRange = r;
			return true;
		}
		if (offset < 0x100000000ull)
		{
			code = RT_ERR_PAST_END;
			a = (uint)offset;
			b = (uint)min(r.size, 0xffffffffull);
		}
	}
	return CheckFailed(fileId, lineNo, code, a, b);
}

template<typename T> T CheckedLoad(uint64_t address, uint fileId, uint lineNo)
{
	if (kChecks && !CheckRange(address, sizeof(T), fileId, lineNo))
		return (T)0;
	return vk::RawBufferLoad<T>(address);
}

template<typename T> void CheckedStore(uint64_t address, T value, uint fileId, uint lineNo)
{
	if (kChecks && !CheckRange(address, sizeof(T), fileId, lineNo))
		return;
	vk::RawBufferStore<T>(address, value);
}

#define RT_LOAD(T, address) CheckedLoad<T>((address), RT_FILE, __LINE__)
#define RT_STORE(T, address, value) CheckedStore<T>((address), (value), RT_FILE, __LINE__)

// A float3 at 4-byte alignment, a float2 at 4: in MSL a device float3 is 16 bytes and a float2
// wants 8-byte alignment, so on Metal they go float by float.
#ifdef RT_METAL
float3 CheckedLoad3(uint64_t address, uint fileId, uint lineNo)
{
	if (kChecks && !CheckRange(address, 12u, fileId, lineNo))
		return 0;
	return float3(vk::RawBufferLoad<float>(address), vk::RawBufferLoad<float>(address + 4u),
		vk::RawBufferLoad<float>(address + 8u));
}

float2 CheckedLoad2(uint64_t address, uint fileId, uint lineNo)
{
	if (kChecks && !CheckRange(address, 8u, fileId, lineNo))
		return 0;
	return float2(vk::RawBufferLoad<float>(address), vk::RawBufferLoad<float>(address + 4u));
}

void CheckedStore3(uint64_t address, float3 value, uint fileId, uint lineNo)
{
	if (kChecks && !CheckRange(address, 12u, fileId, lineNo))
		return;
	vk::RawBufferStore<float>(address, value.x);
	vk::RawBufferStore<float>(address + 4u, value.y);
	vk::RawBufferStore<float>(address + 8u, value.z);
}

#define RT_LOAD3(address) CheckedLoad3((address), RT_FILE, __LINE__)
#define RT_LOAD2(address) CheckedLoad2((address), RT_FILE, __LINE__)
#define RT_STORE3(address, value) CheckedStore3((address), (value), RT_FILE, __LINE__)
#else
#define RT_LOAD3(address) RT_LOAD(float3, (address))
#define RT_LOAD2(address) RT_LOAD(float2, (address))
#define RT_STORE3(address, value) RT_STORE(float3, (address), (value))
#endif

bool CheckLoop(inout uint visits, uint fileId, uint lineNo)
{
	visits++;
	if (!kChecks || visits <= RT_LOOP_MAX)
		return true;
	return CheckFailed(fileId, lineNo, RT_ERR_LOOP, visits, RT_LOOP_MAX);
}

#define RT_LOOP(visits) CheckLoop(visits, RT_FILE, __LINE__)

// A sampled or storage image slot of set 0 that was written.
#define RT_TEXTURE_SLOT(slot) RT_INDEX((slot), g_limits.textureSlots, RT_ERR_SLOT)
#define RT_IMAGE_SLOT(slot) RT_INDEX((slot), g_limits.imageSlots, RT_ERR_IMAGE)

#endif

#endif
