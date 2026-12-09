// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Metal 4 backend of the GPU layer (rt_local.h), on metal-cpp: rt_metal.cpp (the device,
// resources, commands, acceleration structures), rt_frame_mtl.cpp (the window's layer, frames,
// present), rt_diag_mtl.cpp (the shader checks and the crash report).
//
// Synchronisation follows the Vulkan passes' barriers: a command buffer records into one compute
// encoder (dispatches, copies, builds) until present opens a render encoder; every encoder begins
// with a barrier on all earlier work in the queue, and every barrier of the layer is a barrier
// within the encoder. Every allocation sits in one residency set: shaders reach buffers by address.

#pragma once

#include "rt_local.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <Metal/MTL4AccelerationStructure.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <string>

namespace rt {

struct MetalPipeline
{
	MTL::ComputePipelineState *state = nullptr;
	MTL::Size threads = MTL::Size(1, 1, 1);
};

struct MetalTimestamps
{
	MTL4::CounterHeap *heap = nullptr;
	uint32_t count = 0;
};

struct MetalCmd
{
	MTL4::CommandAllocator *allocator = nullptr;
	MTL4::CommandBuffer *cb = nullptr;
	MTL4::ArgumentTable *table = nullptr;	// 0: set 0's argument buffer, 1: the push constants
	MTL4::ComputeCommandEncoder *compute = nullptr;
	MetalPipeline *pipeline = nullptr;
	std::vector<Buffer> pushes;		// host-visible chunks: push constants and small writes it reads
	uint32_t pushChunk = 0;
	VkDeviceSize pushOffset = 0;
	uint32_t slot = 0;			// kFramesInFlight: one-shots
	bool recording = false;
};

struct Metal
{
	MTL::Device *device = nullptr;
	MTL4::CommandQueue *queue = nullptr;
	MTL::ResidencySet *residency = nullptr;
	bool residencyDirty = false;
	MTL::SharedEvent *event = nullptr;	// signalled with each submit's number
	uint64_t submitted = 0;
	Buffer arguments;			// set 0: an MTLResourceID per id (shared.h, RT_METAL)
	MTL::SamplerState *samplers[RT_SAMPLER_COUNT] = {};
	uint32_t nextImageSlot = 0, nextTextureSlot = 0;
	MetalCmd frames[kFramesInFlight];
	uint64_t frameValues[kFramesInFlight] = {};
	MetalCmd oneShot;
	std::vector<Buffer> transient;		// freed once the GPU is past the commands that use them
	bool rayTracing = false;
	bool lost = false;
	DebugOptions options;
};

extern Metal mtl;

// Owns what metal-cpp hands back autoreleased until the scope ends.
struct AutoreleasePool
{
	NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
	~AutoreleasePool() { pool->release(); }
};

inline NS::String *Str(const char *text)
{
	return NS::String::string(text ? text : "", NS::UTF8StringEncoding);
}

inline MTL::Buffer *MetalBuffer(const Buffer &b) { return (MTL::Buffer *)b.handle; }
inline MTL::Texture *MetalTexture(const Image &img) { return (MTL::Texture *)img.handle; }

// rt_metal.cpp
bool MetalInit();
void MetalShutdown();
MTL::PixelFormat PixelFormatOf(VkFormat format);
uint32_t BytesPerPixel(VkFormat format);
MTL::Library *CompileLibrary(const unsigned char *msl, size_t size, const char *name);
MTL::FunctionConstantValues *FunctionConstants(const char *name);
// The open compute encoder, made with the queue barrier, the argument table and the pipeline.
MTL4::ComputeCommandEncoder *ComputeEncoder(Cmd cmd);
void EndEncoder(Cmd cmd);
// Into the command buffer's host-visible memory, which grows by chunks; address 0 when that fails.
struct Pushed
{
	const Buffer *buffer = nullptr;
	VkDeviceSize offset = 0;
	VkDeviceAddress address = 0;
};
Pushed PushData(Cmd cmd, const void *data, size_t size, size_t align = 64);
void BeginCmd(MetalCmd &c);
// Ends and commits; drawable: waited for before, signalled after. value: the event's.
bool CommitCmd(MetalCmd &c, MTL::Drawable *drawable, uint64_t &value);
void FreeTransient();

// rt_diag_mtl.cpp
// Waits for the event to reach a submit's value, watching for a hang and the command buffers'
// errors; false when the GPU failed.
bool WaitValue(uint64_t value, uint32_t slot, const char *what);
void DiagCommitted(uint32_t slot, uint64_t value);
// From Metal's feedback thread: a command buffer that failed.
void DiagCommandError(uint32_t slot, const std::string &text);

}
