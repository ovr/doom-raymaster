// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The WebGPU backend of the GPU layer (rt_local.h), on webgpu.h: Dawn natively, the browser's
// under Emscripten. rt_wgpu.cpp (the device, the heap, resources, commands), rt_frame_wgpu.cpp
// (the surface, frames, present), rt_diag_wgpu.cpp (errors, hangs, the shader checks and the crash
// report).
//
// WebGPU has no buffer addresses, no bindless arrays and no push constants:
//
//   heap      one storage buffer. Every Gpu and Upload buffer of the layer is a range of it and
//             Buffer::address its byte offset, which shaders read with g_heap.Load (RT_LOAD).
//             Upload memory is the host's, written into its range by FlushBuffer; a Readback
//             buffer is a mappable buffer of its own, read by InvalidateBuffer.
//   images    texels in the heap behind a GpuSlot of the heap's head (TextureLoad, ImageLoad,
//             ImageStore), but the kImageShown one: a real texture, written as a storage texture
//             by the dispatches after BindTarget and sampled by present.
//   push      a 128-byte block in a 256-byte slot of one uniform buffer per dispatch, bound with
//             a dynamic offset; the slots a command buffer used are written before its submit.
//
// Queue writes and submits run in the order they are made, so a write never reaches commands
// submitted before it. Waits (WaitFuture) go through wgpuInstanceWaitAny: JSPI on a page.

#pragma once

#include "rt_local.h"

#include <webgpu/webgpu.h>

#include <chrono>
#include <string>

namespace rt {

constexpr uint32_t kPushSlotBytes = 256;	// minUniformBufferOffsetAlignment's default
constexpr uint32_t kPushSlots = 1024;		// dispatches and presents one command buffer may hold

struct WgpuPipeline
{
	WGPUComputePipeline pipeline = nullptr;
	std::string name;
	// Made in the background (the browser's compiler takes seconds); the first dispatch waits.
	WGPUFuture future = {};
	bool pending = false;
	std::string error;
};

struct WgpuTimestamps
{
	uint32_t count = 0;
};

// Buffer::handle. A Readback buffer's image copy lands in a staging buffer with WebGPU's padded
// rows, which InvalidateBuffer unpacks.
struct WgpuBuffer
{
	Memory memory = Memory::Gpu;
	WGPUBuffer readback = nullptr;
	WGPUBuffer staging = nullptr;
	uint32_t stagingRow = 0, stagingPitch = 0, stagingRows = 0;
	std::string name;
};

// Image::handle.
struct WgpuImage
{
	WGPUTexture texture = nullptr;		// the shown image; else it lies in the heap
	WGPUTextureView view = nullptr;
	WGPUBindGroup targetGroup = nullptr;	// a compute pipeline's group with it as the target
	WGPUBindGroup shownGroup = nullptr;	// present's group with it sampled
	VkDeviceAddress offset = 0;		// in the heap
	VkDeviceSize bytes = 0;
	uint32_t texelBytes = 0;
	uint32_t slotFormat = 0;		// RT_SLOT_*
	std::string name;
};

struct WgpuCmd
{
	WGPUCommandEncoder encoder = nullptr;
	WGPUComputePassEncoder pass = nullptr;
	WgpuPipeline *pipeline = nullptr;
	WgpuPipeline *passPipeline = nullptr;	// the one set in the open pass
	WgpuImage *target = nullptr;		// BindTarget's
	uint8_t push[kPushConstantBytes] = {};
	bool pushDirty = true;
	uint32_t pushOffset = 0;		// the slot the dispatches read: the uniform's dynamic offset
	std::vector<uint8_t> pushes;		// the slots used, written to the uniform buffer at submit
	uint32_t slot = 0;			// kFramesInFlight: one-shots
	bool recording = false;
	WGPUFuture done = {};			// its last submit's work
	bool pending = false;
};

struct Wgpu
{
	WGPUInstance instance = nullptr;
	WGPUAdapter adapter = nullptr;
	WGPUDevice device = nullptr;
	WGPUQueue queue = nullptr;
	std::string adapterName, backendName;

	WGPUBuffer heap = nullptr;
	VkDeviceSize heapBytes = 0;
	uint64_t adapterBinding = 0, adapterBuffer = 0;	// the adapter's maxStorageBufferBindingSize, maxBufferSize
	WGPUBuffer pushBuffer = nullptr;
	WGPUBuffer checks = nullptr;		// RT_BINDING_CHECKS: the shader checks' GpuCheckHeader and failures
	WGPUBuffer scratch = nullptr;		// a copy within the heap goes through it
	VkDeviceSize scratchBytes = 0;
	WGPUBindGroupLayout computeLayout = nullptr, presentLayout = nullptr;
	WGPUPipelineLayout computePipelineLayout = nullptr, presentPipelineLayout = nullptr;
	WGPUBindGroup noTargetGroup = nullptr;	// a compute group with a stand-in target
	WGPUTexture noTarget = nullptr;
	WGPUTextureView noTargetView = nullptr;
	WGPUSampler linearClamp = nullptr;
	uint32_t nextImageSlot = 0, nextTextureSlot = 0;

	WgpuCmd frames[kFramesInFlight];
	WgpuCmd oneShot;
	bool lost = false;
	uint32_t waits = 0;	// WaitFuture's calls: on a page each may yield to the browser
	DebugOptions options;
};

extern Wgpu wg;

inline WGPUStringView Str(const char *text)
{
	return { text, WGPU_STRLEN };
}

inline std::string Text(WGPUStringView s)
{
	if (!s.data)
		return std::string();
	return s.length == WGPU_STRLEN ? std::string(s.data) : std::string(s.data, s.length);
}

inline WgpuBuffer *WgpuOf(const Buffer &b) { return (WgpuBuffer *)b.handle; }
inline WgpuImage *WgpuOf(const Image &img) { return (WgpuImage *)img.handle; }

// rt_wgpu.cpp
// The instance, adapter and device, made by LoadBackend: before the window, so that a browser
// without WebGPU still gets SDL's renderer on its canvas.
bool WgpuInit();
void WgpuShutdown();
bool WgpuCreateGlobals();
WGPUShaderModule WgpuShader(const unsigned char *wgsl, const char *name);
// Validation errors of what is made between the two, as text; empty when there were none.
void WgpuErrorScope();
std::string WgpuErrorScopeEnd();
// Ends the open compute pass: encoder commands (copies, a render pass) come between passes.
void EndPass(Cmd cmd);
// A slot of the command buffer's push blocks; the uniform's dynamic offset, UINT32_MAX when full.
uint32_t PushSlot(Cmd cmd, const void *data, uint32_t size);
void BeginCmd(WgpuCmd &c);
// Finishes, writes its push blocks and submits; its work's future is in c.done.
bool SubmitCmd(WgpuCmd &c);
WGPUBindGroup ShownGroup(const Image &image);

// rt_diag_wgpu.cpp
// Waits for a future, watching for a hang, a lost device and uncaptured errors; false when the
// GPU failed. slot: whose submit it is, for the report (UINT32_MAX: none; kWaitCompile: a
// pipeline's making, which is no hang however long it takes).
constexpr uint32_t kWaitCompile = UINT32_MAX - 1;
bool WaitFuture(WGPUFuture future, uint32_t slot, const char *what);
void WgpuPipelinesTold();	// a submit says how long the shaders took, once all are made
// Once every pipeline the renderer began is made; done: when.
bool WgpuPipelinesMade(std::chrono::steady_clock::time_point *done);
void DiagSubmittedWork(uint32_t slot);
bool DiagFaultFrame(uint32_t slot);	// the frame slot's commands hold -rtfault check's pass
// The pipeline's number in the reports' list: the shader checks' RT_SPEC_SHADER.
uint32_t DiagShaderId(const char *name);
// From WebGPU's callbacks, on any thread: an uncaptured error or the device's loss.
void DiagGpuError(const char *kind, const std::string &text, bool lost);
int DiagGpuErrors();

}
