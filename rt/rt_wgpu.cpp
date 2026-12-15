// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The GPU layer on WebGPU (rt_wgpu.h): the device, the heap and its allocator, buffers, images,
// pipelines and commands. Acceleration structures are rt_soft.cpp's; timestamps are stubs.

#include "rt_wgpu.h"
#include "rt_diag.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <malloc.h>
#endif

namespace rt {

Wgpu wg;

namespace {

// Twice WebGPU's default storage binding limit: three 4K targets and DOOM II's images fit.
// Without -rtheap: the targets and the reserve in whole 16 MB, between these two.
constexpr VkDeviceSize kHeapLeastBytes = 128ull << 20, kHeapDefaultBytes = 512ull << 20;
// What a level, its textures, the BVHs, the frames' rings (112 MB) and its voxel models take beside the targets.
constexpr VkDeviceSize kHeapReserve = 176ull << 20;
constexpr VkDeviceSize kHeapAlign = 16;
constexpr VkDeviceSize kChecksBytes = 4096;

struct FormatInfo
{
	VkFormat vk;
	uint32_t bytes;
	uint32_t slot;		// RT_SLOT_*
	bool storable;		// whole 4-byte texels: threads storing bytes of one word would race
};

constexpr FormatInfo kFormats[] = {
	{ VK_FORMAT_R8_UNORM, 1, RT_SLOT_R8, false },
	{ VK_FORMAT_R8G8_UNORM, 2, RT_SLOT_RG8, false },
	{ VK_FORMAT_R8G8B8A8_UNORM, 4, RT_SLOT_RGBA8, true },
	{ VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, RT_SLOT_RGB10A2, true },
	{ VK_FORMAT_R32_SFLOAT, 4, RT_SLOT_R32F, true },
	{ VK_FORMAT_R16G16_SFLOAT, 4, RT_SLOT_RG16F, true },
	{ VK_FORMAT_R16G16B16A16_SFLOAT, 8, RT_SLOT_RGBA16F, true },
	{ VK_FORMAT_R32G32B32A32_SFLOAT, 16, RT_SLOT_RGBA32F, true },
};

const FormatInfo *Find(VkFormat format)
{
	for (const FormatInfo &f : kFormats)
		if (f.vk == format)
			return &f;
	return nullptr;
}

// The heap's free ranges by offset: first fit, neighbours merged when one is freed.
struct Range
{
	VkDeviceSize offset, size;
};

std::vector<Range> freeRanges;
VkDeviceSize heapUsed, heapPeak;
VkDeviceSize heapTargets;	// HeapWantTargets

VkDeviceSize Align(VkDeviceSize n, VkDeviceSize to)
{
	return (n + to - 1) & ~(to - 1);
}

VkDeviceAddress HeapAlloc(VkDeviceSize size, const char *name)
{
	size = Align(std::max<VkDeviceSize>(size, 1), kHeapAlign);
	for (size_t i = 0; i < freeRanges.size(); i++)
	{
		Range &r = freeRanges[i];
		if (r.size < size)
			continue;
		const VkDeviceAddress at = r.offset;
		r.offset += size;
		r.size -= size;
		if (!r.size)
			freeRanges.erase(freeRanges.begin() + i);
		heapUsed += size;
		heapPeak = std::max(heapPeak, heapUsed);
		return at;
	}
	printf("RT: the heap is full: %llu bytes for '%s' with %.1f of %.1f MB used (-rtheap <MB>)\n",
		(unsigned long long)size, name ? name : "?", heapUsed / 1048576.0, wg.heapBytes / 1048576.0);
	return 0;
}

void HeapFree(VkDeviceAddress offset, VkDeviceSize size)
{
	size = Align(std::max<VkDeviceSize>(size, 1), kHeapAlign);
	heapUsed -= size;
	size_t i = 0;
	while (i < freeRanges.size() && freeRanges[i].offset < offset)
		i++;
	freeRanges.insert(freeRanges.begin() + i, { offset, size });
	if (i + 1 < freeRanges.size() && freeRanges[i].offset + freeRanges[i].size == freeRanges[i + 1].offset)
	{
		freeRanges[i].size += freeRanges[i + 1].size;
		freeRanges.erase(freeRanges.begin() + i + 1);
	}
	if (i > 0 && freeRanges[i - 1].offset + freeRanges[i - 1].size == freeRanges[i].offset)
	{
		freeRanges[i - 1].size += freeRanges[i].size;
		freeRanges.erase(freeRanges.begin() + i);
	}
}

// -rtheap <MB> on the game's command line.
VkDeviceSize HeapWanted()
{
	// An address is 32 bits (rt_addr): under 4 GB whatever is asked.
	for (int i = 1; i + 1 < g_argc; i++)
		if (!strcmp(g_argv[i], "-rtheap") && atoi(g_argv[i + 1]) > 0)
			return std::min<VkDeviceSize>(atoi(g_argv[i + 1]), 4080) << 20;
	if (!heapTargets)
		return kHeapDefaultBytes;
	return std::clamp(Align(heapTargets + kHeapReserve, 16ull << 20), kHeapLeastBytes, kHeapDefaultBytes);
}

WGPUBuffer MakeBuffer(VkDeviceSize size, WGPUBufferUsage usage, const char *name, bool mapped = false)
{
	WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
	d.label = Str(name);
	d.usage = usage;
	d.size = Align(std::max<VkDeviceSize>(size, 4), 4);
	d.mappedAtCreation = mapped;
	return wgpuDeviceCreateBuffer(wg.device, &d);
}

struct Requested
{
	bool done = false, ok = false;
	std::string message;
};

void OnAdapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void *userdata, void *)
{
	Requested &r = *(Requested *)userdata;
	r.done = true;
	r.ok = status == WGPURequestAdapterStatus_Success;
	r.message = Text(message);
	wg.adapter = adapter;
}

void OnDevice(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message, void *userdata, void *)
{
	Requested &r = *(Requested *)userdata;
	r.done = true;
	r.ok = status == WGPURequestDeviceStatus_Success;
	r.message = Text(message);
	wg.device = device;
}

// WgpuShutdown destroys the device; destroyed by anyone else (a page's script) it is lost.
bool closing;

void OnLost(WGPUDevice const *, WGPUDeviceLostReason reason, WGPUStringView message, void *, void *)
{
	if (reason != WGPUDeviceLostReason_CallbackCancelled && !(reason == WGPUDeviceLostReason_Destroyed && closing))
		DiagGpuError("device lost", Text(message), true);
}

void OnError(WGPUDevice const *, WGPUErrorType type, WGPUStringView message, void *, void *)
{
	const char *kind = type == WGPUErrorType_Validation ? "validation error"
		: type == WGPUErrorType_OutOfMemory ? "out of memory" : type == WGPUErrorType_Internal ? "internal error"
		: "error";
	DiagGpuError(kind, Text(message), false);
}

void OnScope(WGPUPopErrorScopeStatus, WGPUErrorType type, WGPUStringView message, void *userdata, void *)
{
	if (type != WGPUErrorType_NoError)
		*(std::string *)userdata = Text(message).empty() ? "an error without a message" : Text(message);
}

void OnMapped(WGPUMapAsyncStatus status, WGPUStringView, void *userdata, void *)
{
	*(bool *)userdata = status == WGPUMapAsyncStatus_Success;
}

void OnDone(WGPUQueueWorkDoneStatus, WGPUStringView, void *, void *)
{
}

// Start-up waits: no frames yet, so no hang report; a request that never answers fails after 30 s.
bool WaitRequest(WGPUFuture future, const Requested &r, const char *what)
{
	for (int i = 0; i < 600 && !r.done; i++)
	{
		WGPUFutureWaitInfo info = { future, false };
		if (wgpuInstanceWaitAny(wg.instance, 1, &info, 50 * 1000000ull) == WGPUWaitStatus_Error)
			break;
	}
	if (!r.done || !r.ok)
		printf("RT: WebGPU gave no %s: %s\n", what, !r.done ? "no answer" : r.message.empty() ? "no reason given"
			: r.message.c_str());
	return r.done && r.ok;
}

const char *BackendName(WGPUBackendType type)
{
	switch (type)
	{
	case WGPUBackendType_WebGPU: return "the browser's";
	case WGPUBackendType_D3D11: return "Dawn on Direct3D 11";
	case WGPUBackendType_D3D12: return "Dawn on Direct3D 12";
	case WGPUBackendType_Metal: return "Dawn on Metal";
	case WGPUBackendType_Vulkan: return "Dawn on Vulkan";
	case WGPUBackendType_OpenGL:
	case WGPUBackendType_OpenGLES: return "Dawn on OpenGL";
	default: return "WebGPU";
	}
}

bool CreateLayouts()
{
	WGPUBindGroupLayoutEntry compute[4] = { WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
		WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT };
	compute[0].binding = RT_BINDING_HEAP;
	compute[0].visibility = WGPUShaderStage_Compute;
	compute[0].buffer.type = WGPUBufferBindingType_Storage;
	compute[1].binding = RT_BINDING_PUSH;
	compute[1].visibility = WGPUShaderStage_Compute;
	compute[1].buffer.type = WGPUBufferBindingType_Uniform;
	compute[1].buffer.hasDynamicOffset = true;
	compute[1].buffer.minBindingSize = kPushConstantBytes;
	compute[2].binding = RT_BINDING_CHECKS;
	compute[2].visibility = WGPUShaderStage_Compute;
	compute[2].buffer.type = WGPUBufferBindingType_Storage;
	compute[3].binding = RT_BINDING_TARGET;
	compute[3].visibility = WGPUShaderStage_Compute;
	compute[3].storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
	compute[3].storageTexture.format = WGPUTextureFormat_RGBA8Unorm;
	compute[3].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
	WGPUBindGroupLayoutDescriptor cd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
	cd.label = Str("compute");
	cd.entryCount = 4;
	cd.entries = compute;
	wg.computeLayout = wgpuDeviceCreateBindGroupLayout(wg.device, &cd);

	WGPUBindGroupLayoutEntry present[3] = { WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
		WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT };
	present[0].binding = RT_BINDING_PUSH;
	present[0].visibility = WGPUShaderStage_Fragment;
	present[0].buffer.type = WGPUBufferBindingType_Uniform;
	present[0].buffer.hasDynamicOffset = true;
	present[0].buffer.minBindingSize = kPushConstantBytes;
	present[1].binding = RT_BINDING_SHOWN;
	present[1].visibility = WGPUShaderStage_Fragment;
	present[1].texture.sampleType = WGPUTextureSampleType_Float;
	present[1].texture.viewDimension = WGPUTextureViewDimension_2D;
	present[2].binding = RT_BINDING_SHOWN_SAMPLER;
	present[2].visibility = WGPUShaderStage_Fragment;
	present[2].sampler.type = WGPUSamplerBindingType_Filtering;
	WGPUBindGroupLayoutDescriptor pd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
	pd.label = Str("present");
	pd.entryCount = 3;
	pd.entries = present;
	wg.presentLayout = wgpuDeviceCreateBindGroupLayout(wg.device, &pd);
	if (!wg.computeLayout || !wg.presentLayout)
		return false;

	WGPUPipelineLayoutDescriptor ld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
	ld.bindGroupLayoutCount = 1;
	ld.bindGroupLayouts = &wg.computeLayout;
	wg.computePipelineLayout = wgpuDeviceCreatePipelineLayout(wg.device, &ld);
	ld.bindGroupLayouts = &wg.presentLayout;
	wg.presentPipelineLayout = wgpuDeviceCreatePipelineLayout(wg.device, &ld);
	return wg.computePipelineLayout && wg.presentPipelineLayout;
}

// A compute pipeline's group: the heap, the push blocks, the check buffer and the target.
WGPUBindGroup ComputeGroup(WGPUTextureView target, const char *name)
{
	WGPUBindGroupEntry e[4] = { WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT,
		WGPU_BIND_GROUP_ENTRY_INIT };
	e[0].binding = RT_BINDING_HEAP;
	e[0].buffer = wg.heap;
	e[0].size = wg.heapBytes;
	e[1].binding = RT_BINDING_PUSH;
	e[1].buffer = wg.pushBuffer;
	e[1].size = kPushConstantBytes;
	e[2].binding = RT_BINDING_CHECKS;
	e[2].buffer = wg.checks;
	e[2].size = kChecksBytes;
	e[3].binding = RT_BINDING_TARGET;
	e[3].textureView = target;
	WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
	d.label = Str(name);
	d.layout = wg.computeLayout;
	d.entryCount = 4;
	d.entries = e;
	return wgpuDeviceCreateBindGroup(wg.device, &d);
}

bool CreateShownTexture(WGPUTexture &texture, WGPUTextureView &view, VkExtent2D extent, const char *name)
{
	WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
	d.label = Str(name);
	d.usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc
		| WGPUTextureUsage_CopyDst | WGPUTextureUsage_RenderAttachment;
	d.size = { extent.width, extent.height, 1 };
	d.format = WGPUTextureFormat_RGBA8Unorm;
	texture = wgpuDeviceCreateTexture(wg.device, &d);
	view = texture ? wgpuTextureCreateView(texture, nullptr) : nullptr;
	return view != nullptr;
}

}

// What every pipeline binds: after the device, before the first pipeline. RT_Init's, not the
// backend's load: the heap's size follows the render size, which the window gives.
bool WgpuCreateGlobals()
{
	WGPULimits limits = WGPU_LIMITS_INIT;
	wgpuDeviceGetLimits(wg.device, &limits);
	const VkDeviceSize wanted = HeapWanted();
	wg.heapBytes = std::min({ wanted, (VkDeviceSize)limits.maxStorageBufferBindingSize,
		(VkDeviceSize)limits.maxBufferSize }) & ~(kHeapAlign - 1);
	if (wg.heapBytes < wanted)
		printf("RT: the heap is %.0f MB, not %.0f: the GPU's largest storage buffer binding\n",
			wg.heapBytes / 1048576.0, wanted / 1048576.0);
	if (wg.heapBytes <= RT_HEAP_HEAD)
		return false;
	wg.heap = MakeBuffer(wg.heapBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
		"heap");
	wg.pushBuffer = MakeBuffer((VkDeviceSize)kPushSlots * kPushSlotBytes,
		WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "push blocks");
	wg.checks = MakeBuffer(kChecksBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
		"diag.checks");
	if (!wg.heap || !wg.pushBuffer || !wg.checks)
		return false;
	freeRanges.assign(1, { Align(RT_HEAP_HEAD, kHeapAlign), wg.heapBytes - Align(RT_HEAP_HEAD, kHeapAlign) });
	heapUsed = heapPeak = 0;

	WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
	sd.label = Str("linear clamp");
	sd.magFilter = sd.minFilter = WGPUFilterMode_Linear;
	wg.linearClamp = wgpuDeviceCreateSampler(wg.device, &sd);
	if (!wg.linearClamp || !CreateLayouts() || !CreateShownTexture(wg.noTarget, wg.noTargetView, { 1, 1 }, "no target"))
		return false;
	wg.noTargetGroup = ComputeGroup(wg.noTargetView, "compute");
	return wg.noTargetGroup != nullptr;
}

namespace {

void WriteSlot(uint32_t table, uint32_t slot, const WgpuImage &img, VkExtent2D extent)
{
	const GpuSlot s = { (uint32_t)img.offset, extent.width, extent.height, img.slotFormat };
	wgpuQueueWriteBuffer(wg.queue, wg.heap, table + (uint64_t)slot * sizeof(GpuSlot), &s, sizeof(s));
}

WGPUComputePassEncoder ComputePass(Cmd cmd)
{
	if (!cmd->pass)
	{
		cmd->pass = wgpuCommandEncoderBeginComputePass(cmd->encoder, nullptr);
		cmd->passPipeline = nullptr;
	}
	return cmd->pass;
}

void NoAccel(const char *what)
{
	printf("RT: %s: not in the software acceleration structures, WebGPU's only ones\n", what);
}

// Whether the buffer is a range of the heap: not a Readback or a Staging one.
bool InHeap(const Buffer &b)
{
	return WgpuOf(b) && (WgpuOf(b)->memory == Memory::Gpu || WgpuOf(b)->memory == Memory::Upload);
}

bool Whole(VkDeviceSize a, VkDeviceSize b, VkDeviceSize c, const char *what)
{
	if (!((a | b | c) & 3))
		return true;
	printf("RT: %s on WebGPU takes offsets and sizes in whole 4 bytes\n", what);
	return false;
}

// A copy within the heap: WebGPU copies between two buffers only.
void CopyInHeap(Cmd cmd, VkDeviceAddress src, VkDeviceAddress dst, VkDeviceSize size)
{
	if (size > wg.scratchBytes)
	{
		if (wg.scratch)
			wgpuBufferRelease(wg.scratch);
		wg.scratchBytes = Align(size, 1 << 20);
		wg.scratch = MakeBuffer(wg.scratchBytes, WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, "heap copy");
	}
	wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, wg.heap, src, wg.scratch, 0, size);
	wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, wg.scratch, 0, wg.heap, dst, size);
}

bool MapRead(WGPUBuffer buffer, VkDeviceSize size, const char *what)
{
	bool ok = false;
	WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
	info.mode = WGPUCallbackMode_WaitAnyOnly;
	info.callback = OnMapped;
	info.userdata1 = &ok;
	const WGPUFuture future = wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, (size_t)Align(size, 4), info);
	return WaitFuture(future, UINT32_MAX, what) && ok;
}

}

bool LoadBackend()
{
#ifdef __EMSCRIPTEN__
	if (!EM_ASM_INT({ return typeof navigator !== 'undefined' && navigator.gpu ? 1 : 0; }))
	{
		printf("RT: no WebGPU here (no navigator.gpu)\n");
		return false;
	}
#endif
	if (WgpuInit())
		return true;
	WgpuShutdown();
	return false;
}

void UnloadBackend()
{
	WgpuShutdown();
}

bool WgpuInit()
{
	if (wg.device)
		return true;
	// Waits with a timeout are a feature: on a page they suspend the wasm (JSPI).
	const WGPUInstanceFeatureName features[] = { WGPUInstanceFeatureName_TimedWaitAny };
	WGPUInstanceLimits instanceLimits = WGPU_INSTANCE_LIMITS_INIT;
	instanceLimits.timedWaitAnyMaxCount = 1;
	WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
	id.requiredFeatureCount = 1;
	id.requiredFeatures = features;
	id.requiredLimits = &instanceLimits;
	wg.instance = wgpuCreateInstance(&id);
	if (!wg.instance)
	{
		printf("RT: no WebGPU instance with timed waits\n");
		return false;
	}

	Requested adapter;
	WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
	ao.powerPreference = WGPUPowerPreference_HighPerformance;
#ifndef __EMSCRIPTEN__
	// -rtbackend vulkan|d3d12: the API Dawn runs on. Direct3D 12 without it, as Chrome does, where
	// its HLSL compiler takes 44 s over view_cs; on Vulkan the pipeline is made in a second.
	for (int i = 1; i + 1 < g_argc; i++)
		if (!strcmp(g_argv[i], "-rtbackend"))
			ao.backendType = !strcmp(g_argv[i + 1], "vulkan") ? WGPUBackendType_Vulkan
				: !strcmp(g_argv[i + 1], "d3d12") ? WGPUBackendType_D3D12 : WGPUBackendType_Undefined;
#endif
	WGPURequestAdapterCallbackInfo ai = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
	ai.mode = WGPUCallbackMode_WaitAnyOnly;
	ai.callback = OnAdapter;
	ai.userdata1 = &adapter;
	if (!WaitRequest(wgpuInstanceRequestAdapter(wg.instance, &ao, ai), adapter, "adapter") || !wg.adapter)
		return false;

	WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
	if (wgpuAdapterGetInfo(wg.adapter, &info) == WGPUStatus_Success)
	{
		wg.adapterName = Text(info.description).empty() ? Text(info.device) : Text(info.description);
		if (wg.adapterName.empty())
			wg.adapterName = Text(info.vendor).empty() ? "a GPU" : Text(info.vendor) + " " + Text(info.architecture);
		wg.backendName = BackendName(info.backendType);
		wgpuAdapterInfoFreeMembers(info);
	}

	// The heap is one binding: its size is the limit to ask for, up to what the adapter has.
	WGPULimits has = WGPU_LIMITS_INIT;
	wgpuAdapterGetLimits(wg.adapter, &has);
	wg.adapterBinding = has.maxStorageBufferBindingSize;
	wg.adapterBuffer = has.maxBufferSize;
	const VkDeviceSize heap = std::min({ HeapWanted(), (VkDeviceSize)has.maxStorageBufferBindingSize,
		(VkDeviceSize)has.maxBufferSize });
	WGPULimits limits = WGPU_LIMITS_INIT;
	limits.maxStorageBufferBindingSize = std::max<uint64_t>(heap, 128ull << 20);
	limits.maxBufferSize = std::max<uint64_t>(heap, 256ull << 20);

	Requested device;
	WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
	dd.label = Str("rt");
	dd.requiredLimits = &limits;
	dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
	dd.deviceLostCallbackInfo.callback = OnLost;
	dd.uncapturedErrorCallbackInfo.callback = OnError;
	WGPURequestDeviceCallbackInfo di = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
	di.mode = WGPUCallbackMode_WaitAnyOnly;
	di.callback = OnDevice;
	di.userdata1 = &device;
	if (!WaitRequest(wgpuAdapterRequestDevice(wg.adapter, &dd, di), device, "device") || !wg.device)
		return false;
	wg.queue = wgpuDeviceGetQueue(wg.device);
	if (!wg.queue)
		return false;
	for (uint32_t i = 0; i < kFramesInFlight; i++)
		wg.frames[i].slot = i;
	wg.oneShot.slot = kOneShotSlot;
	return true;
}

void WgpuShutdown()
{
	DiagShutdown();
	for (WGPUBindGroup g : { wg.noTargetGroup })
		if (g)
			wgpuBindGroupRelease(g);
	if (wg.noTargetView)
		wgpuTextureViewRelease(wg.noTargetView);
	if (wg.noTarget)
		wgpuTextureRelease(wg.noTarget);
	if (wg.linearClamp)
		wgpuSamplerRelease(wg.linearClamp);
	for (WGPUPipelineLayout l : { wg.computePipelineLayout, wg.presentPipelineLayout })
		if (l)
			wgpuPipelineLayoutRelease(l);
	for (WGPUBindGroupLayout l : { wg.computeLayout, wg.presentLayout })
		if (l)
			wgpuBindGroupLayoutRelease(l);
	for (WGPUBuffer b : { wg.heap, wg.pushBuffer, wg.checks, wg.scratch })
		if (b)
			wgpuBufferRelease(b);
	if (wg.queue)
		wgpuQueueRelease(wg.queue);
	if (wg.device)
	{
		closing = true;
		wgpuDeviceDestroy(wg.device);
		wgpuDeviceRelease(wg.device);
		closing = false;
	}
	if (wg.adapter)
		wgpuAdapterRelease(wg.adapter);
	if (wg.instance)
		wgpuInstanceRelease(wg.instance);
	const DebugOptions options = wg.options;
	const bool lost = wg.lost;
	wg = Wgpu();
	wg.options = options;
	wg.lost = lost;
	freeRanges.clear();
}

bool DeviceReady()
{
	return wg.device != nullptr;
}

bool DeviceLost()
{
	return wg.lost;
}

int DeviceMessages()
{
	return DiagGpuErrors();
}

const DebugOptions &DeviceOptions()
{
	return wg.options;
}

uint32_t TextureSlotsUsed()
{
	return wg.nextTextureSlot;
}

uint32_t ImageSlotsUsed()
{
	return wg.nextImageSlot;
}

double TimestampPeriodMs()
{
	return 1e-6;
}

bool FormatStorable(VkFormat format)
{
	const FormatInfo *f = Find(format);
	return f && f->storable;
}

bool CreateBuffer(Buffer &b, VkDeviceSize size, VkBufferUsageFlags, Memory memory, const char *name)
{
	WgpuBuffer *w = new WgpuBuffer;
	w->memory = memory;
	w->name = name ? name : "?";
	const VkDeviceSize bytes = Align(std::max<VkDeviceSize>(size, 1), kHeapAlign);
	bool ok = true;
	if (memory == Memory::Readback)
	{
		w->readback = MakeBuffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, w->name.c_str());
		ok = w->readback != nullptr;
	}
	else if (memory != Memory::Staging)
	{
		b.address = HeapAlloc(bytes, name);
		ok = b.address != 0;
	}
	if (ok && memory != Memory::Gpu)
	{
		b.mapped = (uint8_t *)calloc(1, (size_t)bytes);
		ok = b.mapped != nullptr;
	}
	b.handle = w;
	b.size = size;
	if (!ok)
	{
		printf("RT: a WebGPU buffer of %llu bytes (%s) failed\n", (unsigned long long)size, w->name.c_str());
		DestroyBuffer(b);
		return false;
	}
	RegisterBuffer(b, name);
	return true;
}

void DestroyBuffer(Buffer &b)
{
	if (WgpuBuffer *w = WgpuOf(b))
	{
		UnregisterBuffer(b);
		if (b.address)
			HeapFree(b.address, b.size);
		for (WGPUBuffer own : { w->readback, w->staging })
			if (own)
				wgpuBufferRelease(own);
		free(b.mapped);
		delete w;
	}
	b = Buffer();
}

void FlushBuffer(const Buffer &b)
{
	if (WgpuOf(b) && WgpuOf(b)->memory == Memory::Upload)
		wgpuQueueWriteBuffer(wg.queue, wg.heap, b.address, b.mapped, (size_t)Align(b.size, 4));
}

void InvalidateBuffer(const Buffer &b)
{
	WgpuBuffer *w = WgpuOf(b);
	if (!w || w->memory != Memory::Readback)
		return;
	if (w->staging)
	{
		const VkDeviceSize bytes = (VkDeviceSize)w->stagingPitch * w->stagingRows;
		if (MapRead(w->staging, bytes, "an image readback"))
		{
			const uint8_t *src = (const uint8_t *)wgpuBufferGetConstMappedRange(w->staging, 0, (size_t)bytes);
			for (uint32_t y = 0; src && y < w->stagingRows; y++)
				memcpy(b.mapped + (size_t)y * w->stagingRow, src + (size_t)y * w->stagingPitch, w->stagingRow);
			wgpuBufferUnmap(w->staging);
		}
		wgpuBufferRelease(w->staging);
		w->staging = nullptr;
		return;
	}
	if (MapRead(w->readback, b.size, "a readback"))
	{
		if (const void *src = wgpuBufferGetConstMappedRange(w->readback, 0, (size_t)Align(b.size, 4)))
			memcpy(b.mapped, src, (size_t)b.size);
		wgpuBufferUnmap(w->readback);
	}
}

bool CreateImage(Image &img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, const char *name)
{
	const FormatInfo *f = Find(format);
	if (!f || ((usage & kImageShown) && format != VK_FORMAT_R8G8B8A8_UNORM))
	{
		printf("RT: no WebGPU image of format %d (%s)\n", (int)format, name ? name : "?");
		return false;
	}
	WgpuImage *w = new WgpuImage;
	w->name = name ? name : "?";
	w->texelBytes = f->bytes;
	w->slotFormat = f->slot;
	w->bytes = (VkDeviceSize)extent.width * extent.height * f->bytes;
	bool ok;
	if (usage & kImageShown)
	{
		ok = CreateShownTexture(w->texture, w->view, extent, w->name.c_str());
		w->targetGroup = ok ? ComputeGroup(w->view, w->name.c_str()) : nullptr;
		ok = w->targetGroup != nullptr;
	}
	else
	{
		w->offset = HeapAlloc(w->bytes, name);
		ok = w->offset != 0;
	}
	img.handle = w;
	if (!ok)
	{
		printf("RT: a WebGPU image %ux%u (%s) failed\n", extent.width, extent.height, w->name.c_str());
		DestroyImage(img);
		return false;
	}
	img.format = format;
	img.extent = extent;
	return true;
}

void DestroyImage(Image &img)
{
	if (WgpuImage *w = WgpuOf(img))
	{
		for (WGPUBindGroup g : { w->targetGroup, w->shownGroup })
			if (g)
				wgpuBindGroupRelease(g);
		if (w->view)
			wgpuTextureViewRelease(w->view);
		if (w->texture)
			wgpuTextureRelease(w->texture);
		if (w->offset)
			HeapFree(w->offset, w->bytes);
		delete w;
	}
	img = Image();
}

bool BindImage(Image &img)
{
	if (WgpuOf(img)->texture)
	{
		img.imageSlot = RT_IMAGE_TARGET;
		return true;
	}
	if (wg.nextImageSlot == kMaxImages)
	{
		printf("RT: all %u storage image slots are taken\n", kMaxImages);
		return false;
	}
	img.imageSlot = wg.nextImageSlot++;
	WriteSlot(RT_HEAP_IMAGES, img.imageSlot, *WgpuOf(img), img.extent);
	return true;
}

// The shown image has no slot to sample by: only present does, through its own group.
bool BindTexture(Image &img, VkImageLayout)
{
	if (WgpuOf(img)->texture)
	{
		img.textureSlot = 0;
		return true;
	}
	if (wg.nextTextureSlot == kMaxTextures)
	{
		printf("RT: all %u texture slots are taken\n", kMaxTextures);
		return false;
	}
	img.textureSlot = wg.nextTextureSlot++;
	WriteSlot(RT_HEAP_TEXTURES, img.textureSlot, *WgpuOf(img), img.extent);
	return true;
}

WGPUBindGroup ShownGroup(const Image &image)
{
	WgpuImage *w = WgpuOf(image);
	if (!w || !w->view)
		return nullptr;
	if (!w->shownGroup)
	{
		WGPUBindGroupEntry e[3] = { WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT };
		e[0].binding = RT_BINDING_PUSH;
		e[0].buffer = wg.pushBuffer;
		e[0].size = kPushConstantBytes;
		e[1].binding = RT_BINDING_SHOWN;
		e[1].textureView = w->view;
		e[2].binding = RT_BINDING_SHOWN_SAMPLER;
		e[2].sampler = wg.linearClamp;
		WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		d.label = Str(w->name.c_str());
		d.layout = wg.presentLayout;
		d.entryCount = 3;
		d.entries = e;
		w->shownGroup = wgpuDeviceCreateBindGroup(wg.device, &d);
	}
	return w->shownGroup;
}

void WgpuErrorScope()
{
	wgpuDevicePushErrorScope(wg.device, WGPUErrorFilter_Validation);
}

std::string WgpuErrorScopeEnd()
{
	std::string error;
	WGPUPopErrorScopeCallbackInfo info = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
	info.mode = WGPUCallbackMode_WaitAnyOnly;
	info.callback = OnScope;
	info.userdata1 = &error;
	if (!WaitFuture(wgpuDevicePopErrorScope(wg.device, info), kWaitCompile, "an error scope") && error.empty())
		error = "the device failed";
	return error;
}

WGPUShaderModule WgpuShader(const unsigned char *wgsl, const char *name)
{
	WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
	source.code = Str((const char *)wgsl);
	WGPUShaderModuleDescriptor d = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
	d.nextInChain = &source.chain;
	d.label = Str(name);
	return wgpuDeviceCreateShaderModule(wg.device, &d);
}

static std::chrono::steady_clock::time_point g_pipelinesBegun;
static uint32_t g_pipelinesBegunCount = 0;
static bool g_pipelinesTold = false;
static std::chrono::steady_clock::time_point g_pipelinesDone;
static std::vector<WgpuPipeline *> g_pipelinesPending;

static void OnPipeline(WGPUCreatePipelineAsyncStatus status, WGPUComputePipeline pipeline, WGPUStringView message, void *userdata, void *)
{
	WgpuPipeline *p = (WgpuPipeline *)userdata;
	p->pending = false;
	if (status == WGPUCreatePipelineAsyncStatus_Success)
		p->pipeline = pipeline;
	else
		p->error = message.data && message.length ? std::string(message.data, message.length) : "no reason given";
}

// All are begun at once and compile side by side, while the game loads on.
Pipeline CreateComputePipeline(const unsigned char *code, size_t size, const char *name)
{
	// rt_shader() gives a shader that is not WGSL yet an empty array.
	if (size < 16)
	{
		printf("RT: %s is not built for WebGPU yet\n", name);
		return nullptr;
	}
	// With -rtchecks the WGSL after the first one's NUL, which has the shader checks (rt_shader);
	// its override RT_SPEC_SHADER numbers the pipeline for the reports.
	const size_t first = strnlen((const char *)code, size);
	const bool checked = wg.options.checks && first + 1 < size;
	if (checked)
		code += first + 1;
	char key[16], decoration[32];
	snprintf(key, sizeof(key), "%d", RT_SPEC_SHADER);
	snprintf(decoration, sizeof(decoration), "@id(%d)", RT_SPEC_SHADER);
	WGPUConstantEntry shaderId = WGPU_CONSTANT_ENTRY_INIT;
	shaderId.key = Str(key);
	shaderId.value = DiagShaderId(name);
	WGPUShaderModule module = WgpuShader(code, name);
	if (!module)
	{
		printf("RT: the WebGPU pipeline %s failed: no shader module\n", name);
		return nullptr;
	}
	if (!g_pipelinesBegunCount++)
		g_pipelinesBegun = std::chrono::steady_clock::now();
	WgpuPipeline *p = new WgpuPipeline;
	p->name = name;
	p->pending = true;
	WGPUComputePipelineDescriptor d = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
	d.label = Str(name);
	d.layout = wg.computePipelineLayout;
	d.compute.module = module;
	d.compute.entryPoint = Str("main");
	if (checked && strstr((const char *)code, decoration))
	{
		d.compute.constantCount = 1;
		d.compute.constants = &shaderId;
	}
	WGPUCreateComputePipelineAsyncCallbackInfo info = WGPU_CREATE_COMPUTE_PIPELINE_ASYNC_CALLBACK_INFO_INIT;
	info.mode = WGPUCallbackMode_WaitAnyOnly;
	info.callback = OnPipeline;
	info.userdata1 = p;
	p->future = wgpuDeviceCreateComputePipelineAsync(wg.device, &d, info);
	g_pipelinesPending.push_back(p);
	wgpuShaderModuleRelease(module);
	return p;
}

// False when it could not be made: the renderer stops, as on any WebGPU error.
static bool PipelineReady(WgpuPipeline *p)
{
	if (p->pending)
	{
		WaitFuture(p->future, kWaitCompile, p->name.c_str());
		if (p->pending)
			p->error = "the device failed";
		p->pending = false;
		if (!p->pipeline)
			DiagGpuError("pipeline", p->name + " was not made: " + p->error, true);
	}
	return p->pipeline != nullptr;
}

void WgpuPipelinesTold()
{
	if (g_pipelinesTold || !g_pipelinesBegunCount)
		return;
	// A wait of no time only asks: a frame that used few of them is not the end.
	for (size_t i = g_pipelinesPending.size(); i-- > 0;)
	{
		WgpuPipeline *p = g_pipelinesPending[i];
		WGPUFutureWaitInfo info = { p->future, false };
		if (p->pending)
			wgpuInstanceWaitAny(wg.instance, 1, &info, 0);
		if (!p->pending)
			g_pipelinesPending.erase(g_pipelinesPending.begin() + i);
	}
	if (!g_pipelinesPending.empty())
		return;
	g_pipelinesTold = true;
	g_pipelinesDone = std::chrono::steady_clock::now();
	const double seconds = std::chrono::duration<double>(g_pipelinesDone - g_pipelinesBegun).count();
	printf("RT: the shaders are ready, %.1f s after the renderer began them\n", seconds);
	fflush(stdout);
}

bool WgpuPipelinesMade(std::chrono::steady_clock::time_point *done)
{
	WgpuPipelinesTold();
	*done = g_pipelinesDone;
	return g_pipelinesTold;
}

void DestroyPipeline(Pipeline &pipeline)
{
	if (pipeline)
	{
		// The callback writes into it.
		if (pipeline->pending)
			WaitFuture(pipeline->future, kWaitCompile, pipeline->name.c_str());
		std::erase(g_pipelinesPending, pipeline);
		if (pipeline->pipeline)
			wgpuComputePipelineRelease(pipeline->pipeline);
		delete pipeline;
	}
	pipeline = nullptr;
}

void EndPass(Cmd cmd)
{
	if (cmd->pass)
	{
		wgpuComputePassEncoderEnd(cmd->pass);
		wgpuComputePassEncoderRelease(cmd->pass);
		cmd->pass = nullptr;
	}
}

uint32_t PushSlot(Cmd cmd, const void *data, uint32_t size)
{
	const size_t at = cmd->pushes.size();
	if (at / kPushSlotBytes == kPushSlots)
	{
		printf("RT: a command buffer holds more than %u dispatches\n", kPushSlots);
		return UINT32_MAX;
	}
	cmd->pushes.resize(at + kPushSlotBytes);
	memcpy(cmd->pushes.data() + at, data, std::min<uint32_t>(size, kPushSlotBytes));
	return (uint32_t)at;
}

void BeginCmd(WgpuCmd &c)
{
	WGPUCommandEncoderDescriptor d = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
	d.label = Str(c.slot == kOneShotSlot ? "one-shot" : "frame");
	c.encoder = wgpuDeviceCreateCommandEncoder(wg.device, &d);
	c.pass = nullptr;
	c.pipeline = c.passPipeline = nullptr;
	c.target = nullptr;
	c.pushes.clear();
	c.pushDirty = true;
	c.recording = true;
}

bool SubmitCmd(WgpuCmd &c)
{
	EndPass(&c);
	WGPUCommandBuffer commands = wgpuCommandEncoderFinish(c.encoder, nullptr);
	wgpuCommandEncoderRelease(c.encoder);
	c.encoder = nullptr;
	c.recording = false;
	if (!commands || wg.lost)
	{
		if (commands)
			wgpuCommandBufferRelease(commands);
		return false;
	}
	if (!c.pushes.empty())
		wgpuQueueWriteBuffer(wg.queue, wg.pushBuffer, 0, c.pushes.data(), c.pushes.size());
	wgpuQueueSubmit(wg.queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
	WGPUQueueWorkDoneCallbackInfo info = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
	info.mode = WGPUCallbackMode_WaitAnyOnly;
	info.callback = OnDone;
	c.done = wgpuQueueOnSubmittedWorkDone(wg.queue, info);
	c.pending = true;
	DiagSubmittedWork(c.slot);
	return true;
}

void BindGlobals(Cmd)
{
}

void PushBytes(Cmd cmd, const void *data, uint32_t size)
{
	memcpy(cmd->push, data, std::min(size, kPushConstantBytes));
	cmd->pushDirty = true;
}

void BindPipeline(Cmd cmd, Pipeline pipeline)
{
	cmd->pipeline = pipeline;
}

void BindTarget(Cmd cmd, const Image &image)
{
	WgpuImage *w = WgpuOf(image);
	cmd->target = w && w->texture ? w : nullptr;
}

void Dispatch(Cmd cmd, uint32_t x, uint32_t y, uint32_t z)
{
	if (!cmd->pipeline || !PipelineReady(cmd->pipeline))
		return;
	WGPUComputePassEncoder pass = ComputePass(cmd);
	if (cmd->passPipeline != cmd->pipeline)
	{
		wgpuComputePassEncoderSetPipeline(pass, cmd->pipeline->pipeline);
		cmd->passPipeline = cmd->pipeline;
	}
	if (cmd->pushDirty)
	{
		const uint32_t at = PushSlot(cmd, cmd->push, kPushConstantBytes);
		if (at == UINT32_MAX)
			return;
		cmd->pushOffset = at;
		cmd->pushDirty = false;
	}
	wgpuComputePassEncoderSetBindGroup(pass, 0, cmd->target ? cmd->target->targetGroup : wg.noTargetGroup, 1,
		&cmd->pushOffset);
	wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
}

// A pass's dispatches run in order and encoder commands lie between passes: nothing to wait for.
void ImageBarrier(Cmd, const Image &, VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout, VkPipelineStageFlags2,
	VkAccessFlags2, VkImageLayout)
{
}

void GlobalBarrier(Cmd, VkPipelineStageFlags2, VkAccessFlags2, VkPipelineStageFlags2, VkAccessFlags2)
{
}

void CopyBuffer(Cmd cmd, const Buffer &src, VkDeviceSize srcOffset, const Buffer &dst, VkDeviceSize dstOffset,
	VkDeviceSize size)
{
	// Out of the host's memory: a write of the queue, which lands after every earlier submit and
	// before this command buffer's, as its copy would for all that reads the range after it.
	if (src.mapped && InHeap(dst) && WgpuOf(src)->memory != Memory::Readback)
	{
		if (Whole(srcOffset, dst.address + dstOffset, 0, "CopyBuffer"))
			wgpuQueueWriteBuffer(wg.queue, wg.heap, dst.address + dstOffset, src.mapped + srcOffset,
				(size_t)std::min(Align(size, 4), Align(src.size, kHeapAlign) - srcOffset));
		return;
	}
	if (!InHeap(src))
	{
		printf("RT: no copy out of '%s' on WebGPU: not in the heap\n", WgpuOf(src) ? WgpuOf(src)->name.c_str() : "?");
		return;
	}
	size = Align(size, 4);
	if (!Whole(src.address + srcOffset, dstOffset, 0, "CopyBuffer"))
		return;
	EndPass(cmd);
	if (InHeap(dst))
		CopyInHeap(cmd, src.address + srcOffset, dst.address + dstOffset, size);
	else
		wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, wg.heap, src.address + srcOffset, WgpuOf(dst)->readback,
			dstOffset, size);
}

void FillBuffer(Cmd cmd, const Buffer &b, uint32_t value)
{
	if (!InHeap(b))
		return;
	EndPass(cmd);
	const VkDeviceSize bytes = Align(b.size, 4);
	if (!value)
	{
		wgpuCommandEncoderClearBuffer(cmd->encoder, wg.heap, b.address, bytes);
		return;
	}
	// The encoder keeps the source alive until its commands are done.
	WGPUBuffer fill = MakeBuffer(bytes, WGPUBufferUsage_CopySrc, "fill", true);
	uint32_t *words = fill ? (uint32_t *)wgpuBufferGetMappedRange(fill, 0, (size_t)bytes) : nullptr;
	if (!words)
		return;
	std::fill(words, words + bytes / 4, value);
	wgpuBufferUnmap(fill);
	wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, fill, 0, wg.heap, b.address, bytes);
	wgpuBufferRelease(fill);
}

// Written by the queue, not the commands: it lands before this command buffer's submit, after
// every earlier one, which is when the passes expect a new image's texels.
void UploadImages(Cmd, const Buffer &staging, Image *const *images, const VkDeviceSize *offsets, size_t count)
{
	std::vector<uint8_t> tail;
	for (size_t i = 0; i < count; i++)
	{
		const Image &img = *images[i];
		const WgpuImage *w = WgpuOf(img);
		const uint8_t *src = staging.mapped + offsets[i];
		if (w->texture)
		{
			WGPUTexelCopyTextureInfo to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			to.texture = w->texture;
			WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
			layout.bytesPerRow = img.extent.width * w->texelBytes;
			layout.rowsPerImage = img.extent.height;
			const WGPUExtent3D size = { img.extent.width, img.extent.height, 1 };
			wgpuQueueWriteTexture(wg.queue, &to, src, (size_t)w->bytes, &layout, &size);
			continue;
		}
		// Whole 4 bytes a write: an R8 image's last bytes may end the staging buffer.
		const VkDeviceSize whole = Align(w->bytes, 4);
		if (offsets[i] + whole > Align(staging.size, kHeapAlign))
		{
			tail.assign((size_t)whole, 0);
			memcpy(tail.data(), src, (size_t)w->bytes);
			src = tail.data();
		}
		wgpuQueueWriteBuffer(wg.queue, wg.heap, w->offset, src, (size_t)whole);
	}
}

void CopyImageToBuffer(Cmd cmd, const Image &image, VkOffset2D offset, VkExtent2D size, const Buffer &dst)
{
	const WgpuImage *w = WgpuOf(image);
	WgpuBuffer *out = WgpuOf(dst);
	if (!w || !out || out->memory != Memory::Readback)
	{
		printf("RT: CopyImageToBuffer on WebGPU fills a Readback buffer\n");
		return;
	}
	EndPass(cmd);
	const uint32_t row = size.width * w->texelBytes;
	if (w->texture)
	{
		// A texture's rows come 256 bytes apart: into a staging buffer, unpacked when it is read.
		if (out->staging)
			wgpuBufferRelease(out->staging);
		out->stagingRow = row;
		out->stagingPitch = (uint32_t)Align(row, 256);
		out->stagingRows = size.height;
		out->staging = MakeBuffer((VkDeviceSize)out->stagingPitch * size.height,
			WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, out->name.c_str());
		WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		from.texture = w->texture;
		from.origin = { (uint32_t)offset.x, (uint32_t)offset.y, 0 };
		WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		to.buffer = out->staging;
		to.layout.bytesPerRow = out->stagingPitch;
		to.layout.rowsPerImage = size.height;
		const WGPUExtent3D extent = { size.width, size.height, 1 };
		wgpuCommandEncoderCopyTextureToBuffer(cmd->encoder, &from, &to, &extent);
		return;
	}
	if (w->texelBytes & 3)
	{
		printf("RT: no readback of '%s' on WebGPU: its texels are not whole 4 bytes\n", w->name.c_str());
		return;
	}
	const VkDeviceSize pitch = (VkDeviceSize)image.extent.width * w->texelBytes;
	for (uint32_t y = 0; y < size.height; y++)
		wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, wg.heap,
			w->offset + (offset.y + y) * pitch + (VkDeviceSize)offset.x * w->texelBytes, out->readback,
			(VkDeviceSize)y * row, row);
}

void CopyImage(Cmd cmd, const Image &src, const Image &dst, VkExtent2D size)
{
	const WgpuImage *a = WgpuOf(src), *b = WgpuOf(dst);
	EndPass(cmd);
	if (a->texture && b->texture)
	{
		WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT, to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		from.texture = a->texture;
		to.texture = b->texture;
		const WGPUExtent3D extent = { size.width, size.height, 1 };
		wgpuCommandEncoderCopyTextureToTexture(cmd->encoder, &from, &to, &extent);
		return;
	}
	if (b->texture || (a->texelBytes & 3) || a->texelBytes != b->texelBytes)
	{
		printf("RT: no copy from '%s' to '%s' on WebGPU: into a texture, or bytes\n", a->name.c_str(), b->name.c_str());
		return;
	}
	const VkDeviceSize row = (VkDeviceSize)size.width * a->texelBytes;
	if (a->texture)
	{
		// The shown image into the heap: rows 256 bytes apart in one copy, else row by row.
		const VkDeviceSize pitch = (VkDeviceSize)dst.extent.width * b->texelBytes;
		const bool whole = !(pitch & 255);
		WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		from.texture = a->texture;
		WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		to.buffer = wg.heap;
		to.layout.bytesPerRow = whole ? (uint32_t)pitch : WGPU_COPY_STRIDE_UNDEFINED;
		for (uint32_t y = 0; y < (whole ? 1 : size.height); y++)
		{
			from.origin = { 0, y, 0 };
			to.layout.offset = b->offset + y * pitch;
			const WGPUExtent3D extent = { size.width, whole ? size.height : 1, 1 };
			wgpuCommandEncoderCopyTextureToBuffer(cmd->encoder, &from, &to, &extent);
		}
		return;
	}
	if (src.extent.width == dst.extent.width && size.width == src.extent.width)
		return CopyInHeap(cmd, a->offset, b->offset, row * size.height);
	for (uint32_t y = 0; y < size.height; y++)
		CopyInHeap(cmd, a->offset + (VkDeviceSize)y * src.extent.width * a->texelBytes,
			b->offset + (VkDeviceSize)y * dst.extent.width * b->texelBytes, row);
}

void ClearImage(Cmd cmd, const Image &image)
{
	const WgpuImage *w = WgpuOf(image);
	EndPass(cmd);
	if (w->texture)
	{
		WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
		color.view = w->view;
		color.loadOp = WGPULoadOp_Clear;
		color.storeOp = WGPUStoreOp_Store;
		color.clearValue = { 0.0, 0.0, 0.0, 1.0 };
		WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
		rp.colorAttachmentCount = 1;
		rp.colorAttachments = &color;
		WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(cmd->encoder, &rp);
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
		return;
	}
	const VkDeviceSize bytes = Align(w->bytes, 4);
	if (image.format != VK_FORMAT_R8G8B8A8_UNORM)
	{
		wgpuCommandEncoderClearBuffer(cmd->encoder, wg.heap, w->offset, bytes);
		return;
	}
	WGPUBuffer black = MakeBuffer(bytes, WGPUBufferUsage_CopySrc, "clear", true);
	uint32_t *words = black ? (uint32_t *)wgpuBufferGetMappedRange(black, 0, (size_t)bytes) : nullptr;
	if (!words)
		return;
	std::fill(words, words + bytes / 4, 0xff000000u);
	wgpuBufferUnmap(black);
	wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, black, 0, wg.heap, w->offset, bytes);
	wgpuBufferRelease(black);
}

// Timestamps: none yet, so -rtstats reports the CPU's times only. WebGPU writes them at a
// pass's ends alone (timestamp-query), not between passes.
bool CreateTimestamps(TimestampPool &pool, uint32_t count)
{
	pool = new WgpuTimestamps;
	pool->count = count;
	printf("RT: no GPU timestamps on WebGPU yet: -rtstats gives the CPU's times\n");
	return true;
}

void DestroyTimestamps(TimestampPool &pool)
{
	delete pool;
	pool = nullptr;
}

void ResetTimestamps(Cmd, TimestampPool, uint32_t, uint32_t)
{
}

void WriteTimestamp(Cmd, TimestampPool, uint32_t)
{
}

bool ReadTimestamps(TimestampPool, uint32_t, uint32_t, uint64_t *)
{
	return false;
}

// Acceleration structures: the software flavour alone (rt_soft.cpp), which has no compaction.
AccelSizes AccelBuildSizes(const AccelGeometry *g, uint32_t count, uint32_t)
{
	return SoftBuildSizes(g, count);
}

VkDeviceSize AccelScratchAlignment()
{
	return kHeapAlign;
}

bool CreateAccel(Accel &as, AccelKind kind, VkDeviceSize size, const char *name)
{
	return SoftCreateAccel(as, kind, size, name);
}

void DestroyAccel(Accel &as)
{
	SoftDestroyAccel(as);
}

void BuildAccel(Cmd cmd, Accel &as, const AccelGeometry *g, uint32_t count, uint32_t, bool update, const Buffer &,
	VkDeviceSize)
{
	SoftBuildAccel(cmd, as, g, count, update);
}

bool CreateAccelSizeQueries(AccelSizeQueries &queries, uint32_t)
{
	queries = nullptr;
	NoAccel("CreateAccelSizeQueries");
	return false;
}

void DestroyAccelSizeQueries(AccelSizeQueries &queries)
{
	queries = nullptr;
}

void WriteCompactedSizes(Cmd, const Accel *const *, uint32_t, AccelSizeQueries)
{
	NoAccel("WriteCompactedSizes");
}

bool ReadCompactedSizes(AccelSizeQueries, uint32_t, uint64_t *)
{
	return false;
}

void CopyAccelCompact(Cmd, const Accel &, const Accel &)
{
	NoAccel("CopyAccelCompact");
}

VkDeviceSize InstanceBytes()
{
	return TRACE_INSTANCE_BYTES;
}

void WriteInstances(Cmd, const Buffer &instances, const AccelInstance *list, uint32_t count)
{
	SoftWriteInstances(instances, list, count);
}

// A pass hands the software TLAS's address to its shader.
void BindTlas(const Accel &)
{
}

void HeapReport(const char *when)
{
	printf("RT heap: %s: %.1f of %.0f MB in use, %.1f at most", when, heapUsed / 1048576.0, wg.heapBytes / 1048576.0,
		heapPeak / 1048576.0);
#ifdef __EMSCRIPTEN__
	const struct mallinfo m = mallinfo();
	printf("; the wasm's memory: %.1f MB allocated, %.1f taken from the system", m.uordblks / 1048576.0,
		m.arena / 1048576.0);
#endif
	printf("\n");
	fflush(stdout);
}

void HeapWantTargets(VkDeviceSize bytes)
{
	heapTargets = bytes;
}

VkExtent2D HeapFitTargets(VkExtent2D max, uint32_t bytesPerPixel)
{
	// Rows whole 256 bytes apart: the shown texture then copies into a heap image in one go.
	max.width = (max.width + 63) & ~63u;
	// The rest holds the level, its images and the frames' state: kHeapReserve, or half a small heap.
	const double room = (double)std::max(wg.heapBytes / 2, wg.heapBytes - std::min(wg.heapBytes, kHeapReserve));
	const double pixels = room / bytesPerPixel, wanted = (double)max.width * max.height;
	if (wanted <= pixels)
		return max;
	const double k = sqrt(pixels / wanted);
	const VkExtent2D fit = { std::max(64u, (uint32_t)(max.width * k) & ~63u), std::max(64u, (uint32_t)(max.height * k) & ~7u) };
	printf("RT: the heap of %.0f MB holds targets of %ux%u, not %ux%u (-rtheap <MB>)\n", wg.heapBytes / 1048576.0,
		fit.width, fit.height, max.width, max.height);
	return fit;
}

Cmd BeginOneShot()
{
	if (wg.oneShot.recording)
	{
		printf("RT: a one-shot command buffer began inside another\n");
		return nullptr;
	}
	BeginCmd(wg.oneShot);
	DiagCommandsBegin(&wg.oneShot, kOneShotSlot, nullptr);
	return &wg.oneShot;
}

bool EndOneShot(Cmd cmd)
{
	DiagCommandsEnd(cmd, nullptr, nullptr);
	return SubmitCmd(*cmd) && WaitFuture(cmd->done, kOneShotSlot, "a one-shot command buffer");
}

bool WaitIdle(const char *what)
{
	if (!wg.device || wg.lost)
		return !wg.lost;
	// Work is done in the order of its submits: the last one's future covers the rest.
	WGPUQueueWorkDoneCallbackInfo info = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
	info.mode = WGPUCallbackMode_WaitAnyOnly;
	info.callback = OnDone;
	return WaitFuture(wgpuQueueOnSubmittedWorkDone(wg.queue, info), UINT32_MAX, what);
}

bool UploadRing::Create(VkDeviceSize bytesPerFrame)
{
	sliceSize = bytesPerFrame;
	return CreateBuffer(buffer, bytesPerFrame * kFramesInFlight, 0, Memory::Upload, "upload ring");
}

void UploadRing::Destroy()
{
	DestroyBuffer(buffer);
}

void UploadRing::BeginFrame(uint32_t frame)
{
	begin = offset = frame * sliceSize;
}

VkDeviceAddress UploadRing::Push(const void *data, VkDeviceSize size, VkDeviceSize align)
{
	const VkDeviceSize at = (offset + align - 1) & ~(align - 1);
	if (at + size > begin + sliceSize)
	{
		printf("RT: the upload ring is full (%llu bytes a frame)\n", (unsigned long long)sliceSize);
		return 0;
	}
	memcpy(buffer.mapped + at, data, size);
	offset = at + size;
	return buffer.address + at;
}

// What the frame pushed, into the heap before its submit.
void UploadRing::Flush()
{
	if (offset > begin)
		wgpuQueueWriteBuffer(wg.queue, wg.heap, buffer.address + begin, buffer.mapped + begin,
			(size_t)Align(offset - begin, 4));
}

}
