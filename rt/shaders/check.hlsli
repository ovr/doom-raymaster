// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Shader checks, on with -rtchecks (which -rtdebug implies). RT_CHECK(cond, code, a, b) is false
// when cond fails, after keeping the failure in the check buffer for the CPU (rt_diag.cpp), so the
// caller skips the bad access. Off, a specialization constant folds every check away; on WebGPU
// the checks are a WGSL of their own (rt_diag_wgpu.cpp), where RT_LOOP only counts.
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

// The push constant block of a pass, as pc.
#ifdef RT_WGPU
#define RT_PUSH(T) [[vk::binding(RT_BINDING_PUSH, 0)]] ConstantBuffer<T> pc
#else
#define RT_PUSH(T) [[vk::push_constant]] T pc
#endif

#ifdef RT_WGPU

// WebGPU: an address is a byte offset into the heap. The checks live in a second WGSL of the
// shader (dxc with RT_WGPU_CHECKS, rt_shader), made only with -rtchecks: an override would leave
// them in the text every page compiles. An atomic makes a whole binding atomic: g_checks is its own.
[[vk::binding(RT_BINDING_HEAP, 0)]] RWByteAddressBuffer g_heap;
[[vk::binding(RT_BINDING_CHECKS, 0)]] RWByteAddressBuffer g_checks;

#define RT_READ(T, address) g_heap.Load<T>(address)
#define RT_WRITE(T, address, value) g_heap.Store<T>((address), (value))

#ifdef RT_WGPU_CHECKS
static const bool kChecks = true;
#else
static const bool kChecks = false;
#endif
[[vk::constant_id(RT_SPEC_SHADER)]] const uint kShader = 0;

static uint2 g_checkThread;
static GpuLimits g_limits;

// Tint's SPIR-V reader rejects a value a loop carries across its continue ("continue: %N is not
// in scope"), as path.hlsli's candidate loops would: so one exit a function, no cache of the last
// range, and RT_LOOP only counts (the software walk's own bounds are checked, trace.hlsli).
void CheckThread(uint2 thread)
{
	g_checkThread = thread;
	if (kChecks)
		g_limits = g_heap.Load<GpuLimits>(g_checks.Load(8));
}

void CheckFailed(uint fileId, uint lineNo, uint code, uint a, uint b)
{
	uint slot;
	g_checks.InterlockedAdd(0, 1u, slot);
	if (slot < RT_CHECK_MAX)
	{
		const uint at = RT_CHECK_HEADER_BYTES + slot * 32u;
		g_checks.Store(at, kShader);
		g_checks.Store(at + 4u, fileId);
		g_checks.Store(at + 8u, lineNo);
		g_checks.Store(at + 12u, code);
		g_checks.Store(at + 16u, a);
		g_checks.Store(at + 20u, b);
		g_checks.Store(at + 24u, g_checkThread.x);
		g_checks.Store(at + 28u, g_checkThread.y);
	}
}

bool CheckAt(bool ok, uint fileId, uint lineNo, uint code, uint a, uint b)
{
	if (kChecks && !ok)
		CheckFailed(fileId, lineNo, code, a, b);
	return !kChecks || ok;
}

#define RT_CHECK(cond, code, a, b) CheckAt((cond), RT_FILE, __LINE__, (code), (uint)(a), (uint)(b))
#define RT_INDEX(i, count, code) RT_CHECK((uint)(i) < (uint)(count), (code), (i), (count))

// Whether [address, address + bytes) lies in one live range: a failure keeps the address and the
// base of the range below it (RT_ERR_PAST_END), which names the buffer. The heap's slot table and
// address 0 lie in none; an access wholly inside another live buffer passes.
bool CheckRange(uint address, uint bytes, uint fileId, uint lineNo)
{
	bool ok = !kChecks;
	if (kChecks)
	{
		uint lo = 0, hi = g_limits.numranges;
		while (lo < hi)
		{
			const uint mid = (lo + hi) / 2u;
			if (g_heap.Load<uint>(g_limits.ranges + mid * 8u) <= address)
				lo = mid + 1u;
			else
				hi = mid;
		}
		uint code = RT_ERR_ADDRESS, base = 0;
		if (lo > 0)
		{
			const GpuRange r = g_heap.Load<GpuRange>(g_limits.ranges + (lo - 1u) * 8u);
			const uint offset = address - r.base;
			ok = offset <= r.size && bytes <= r.size - offset;
			code = RT_ERR_PAST_END;
			base = r.base;
		}
		if (!ok)
			CheckFailed(fileId, lineNo, code, address, base);
	}
	return ok;
}

template<typename T> T CheckedLoad(rt_addr address, uint fileId, uint lineNo)
{
	T v = (T)0;
	if (CheckRange(address, sizeof(T), fileId, lineNo))
		v = g_heap.Load<T>(address);
	return v;
}

template<typename T> void CheckedStore(rt_addr address, T value, uint fileId, uint lineNo)
{
	if (CheckRange(address, sizeof(T), fileId, lineNo))
		g_heap.Store<T>(address, value);
}

#define RT_LOAD(T, address) CheckedLoad<T>((address), RT_FILE, __LINE__)
#define RT_STORE(T, address, value) CheckedStore<T>((address), (value), RT_FILE, __LINE__)
#define RT_LOAD3(address) RT_LOAD(float3, (address))
#define RT_LOAD2(address) RT_LOAD(float2, (address))
#define RT_STORE3(address, value) RT_STORE(float3, (address), (value))

bool CheckLoop(inout uint visits)
{
	visits++;
	return true;
}

#define RT_LOOP(visits) CheckLoop(visits)
#define RT_TEXTURE_SLOT(slot) RT_INDEX((slot), g_limits.textureSlots, RT_ERR_SLOT)
#define RT_IMAGE_SLOT(slot) RT_INDEX((slot), g_limits.imageSlots, RT_ERR_IMAGE)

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
