// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Inside the renderer: the GPU layer every pass records through. Three backends implement it,
// chosen at build time: Vulkan (rt_vk.h), Metal 4 (rt_mtl.h, RT_METAL) and WebGPU (rt_wgpu.h,
// RT_WGPU). The layer speaks Vulkan's vocabulary (VkFormat, VkExtent2D, usage, stage and access
// flags, image layouts): plain types from vulkan_core.h, which the other backends translate.
//
// Every pipeline shares one layout: set 0 is the bindless set (shaders/common.hlsli) and a
// 128-byte push constant block visible to all stages carries buffer addresses and slots.

#pragma once

// RT_HANDLES: a backend whose buffers, images and commands are its own objects, not Vulkan's.
#if defined(RT_METAL) || defined(RT_WGPU)
#define RT_HANDLES
#endif

#ifdef RT_HANDLES
#include <vulkan/vulkan_core.h>
#else
// VMA takes its function pointers from volk (vmaImportVulkanFunctionsFromVolk).
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#include <volk.h>
#include <vk_mem_alloc.h>
#endif

#include <cstdint>
#include <cstdio>
#include <vector>

#include "shaders/shared.h"
#include "shaders/trace.h"

// The arguments for a shader made by rt_shader() in CMake: g_<name> from rt_shaders/<name>.h
// (SPIR-V, or on Metal the MSL source), with its name for the pipeline and the shader checks.
#define RT_SPIRV(name) g_##name, sizeof(g_##name), #name

namespace rt {

constexpr uint32_t kFramesInFlight = 3;
constexpr uint32_t kMaxImages = RT_MAX_IMAGES;		// RT_BINDING_IMAGES slots
constexpr uint32_t kMaxTextures = RT_MAX_TEXTURES;	// RT_BINDING_TEXTURES slots
constexpr uint32_t kPushConstantBytes = 128;

#ifdef RT_METAL
struct MetalCmd;
struct MetalPipeline;
struct MetalTimestamps;
using Cmd = MetalCmd *;
using Pipeline = MetalPipeline *;
using TimestampPool = MetalTimestamps *;
#elif defined(RT_WGPU)
struct WgpuCmd;
struct WgpuPipeline;
struct WgpuTimestamps;
using Cmd = WgpuCmd *;
using Pipeline = WgpuPipeline *;
using TimestampPool = WgpuTimestamps *;
#else
using Cmd = VkCommandBuffer;
using Pipeline = VkPipeline;
using TimestampPool = VkQueryPool;
#endif

struct Buffer
{
#ifdef RT_HANDLES
	void *handle = nullptr;		// MTL::Buffer, retained; WebGPU: its WgpuBuffer
#else
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
#endif
	uint8_t *mapped = nullptr;
	VkDeviceAddress address = 0;
	VkDeviceSize size = 0;
	explicit operator bool() const { return size != 0; }
};

struct Image
{
#ifdef RT_HANDLES
	void *handle = nullptr;		// MTL::Texture, retained; WebGPU: its WgpuImage
#else
	VkImage image = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
#endif
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkExtent2D extent = {};
	uint32_t imageSlot = UINT32_MAX;
	uint32_t textureSlot = UINT32_MAX;
	explicit operator bool() const { return extent.width != 0; }
};

// An acceleration structure: a BLAS of triangles or boxes, or the TLAS of the instances. With
// SoftTrace it is the software flavour (rt_soft.cpp): soft holds it and the handle stays null.
struct SoftAccel;
struct Accel
{
	SoftAccel *soft = nullptr;
#ifdef RT_HANDLES
	void *handle = nullptr;		// MTL::AccelerationStructure, retained
#else
	Buffer storage;
	VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
#endif
	VkDeviceAddress address = 0;	// what an instance names it by
	explicit operator bool() const { return address != 0; }
};

// Staging: Upload memory that only copies and builds read, never a shader through its address.
// WebGPU keeps it on the host alone and a copy out of it is a write of the queue.
enum class Memory { Gpu, Upload, Readback, Staging };

// CreateImage usage: the image present draws. On WebGPU it alone is a real texture, which a
// dispatch writes as BindTarget's; every other image is texels in the heap. Nothing elsewhere.
#ifdef RT_WGPU
constexpr VkImageUsageFlags kImageShown = 0x40000000;
#else
constexpr VkImageUsageFlags kImageShown = 0;
#endif

// The debugging options of RT_Init (rt_api.h).
struct DebugOptions
{
	bool validation = false;	// -rtdebug
	bool gpuav = false;		// -rtdebug gpuav: GPU-assisted validation
	bool printf = false;		// -rtdebug printf: shader debug printf
	bool robust = false;		// -rtrobust: robustBufferAccess2, robustImageAccess2
	bool checks = false;		// -rtchecks: RT_CHECK in the shaders
	bool breadcrumbs = true;	// off with -nobreadcrumbs
	bool shaderStats = false;	// -rtstats: the driver's registers and wave size per pipeline
};

// The game's command line, for the crash report.
extern int g_argc;
extern char **g_argv;

// The device: made by RT_Init with the game's window (SDL_WINDOW_VULKAN or SDL_WINDOW_METAL).
bool LoadBackend();
void UnloadBackend();
bool DeviceInit(void *window, int flags);
void DeviceShutdown();
bool DeviceReady();
bool DeviceLost();
// Acceleration structures and ray queries, or the software flavour of both (WebGPU has no
// other): without them only the 2D presenter runs.
bool RayTracing();
// The GPU, its driver and API, and the present mode, for RT_Init's line.
void DevicePrintInfo(const char *view);
// The validation layer's messages so far, or -1 without it.
int DeviceMessages();
const DebugOptions &DeviceOptions();
uint32_t TextureSlotsUsed();
uint32_t ImageSlotsUsed();
// The GPU's timestamp unit in ms.
double TimestampPeriodMs();
// Whether shaders may read and write the format through RT_BINDING_IMAGES.
bool FormatStorable(VkFormat format);

// name: what the validation layer, the GPU tools and the crash report call it.
bool CreateBuffer(Buffer &b, VkDeviceSize size, VkBufferUsageFlags usage, Memory memory, const char *name);
void DestroyBuffer(Buffer &b);
// Upload and Readback memory: what the host wrote, made visible to the GPU, and back.
void FlushBuffer(const Buffer &b);
void InvalidateBuffer(const Buffer &b);
bool CreateImage(Image &img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, const char *name);
void DestroyImage(Image &img);

// Give the image a slot in set 0 (imageSlot, textureSlot). Slots are never handed back yet.
bool BindImage(Image &img);
bool BindTexture(Image &img, VkImageLayout layout);

Pipeline CreateComputePipeline(const unsigned char *code, size_t size, const char *name);
void DestroyPipeline(Pipeline &pipeline);

void BindGlobals(Cmd cmd);
void PushBytes(Cmd cmd, const void *data, uint32_t size);
template<typename T> void Push(Cmd cmd, const T &constants)
{
	static_assert(sizeof(T) <= kPushConstantBytes);
	PushBytes(cmd, &constants, sizeof(T));
}
// The push constants stay set across a pipeline change: shade_cs reads trace_cs's.
void BindPipeline(Cmd cmd, Pipeline pipeline);
// The kImageShown image the dispatches that follow write, as slot RT_IMAGE_TARGET (WebGPU).
#ifdef RT_WGPU
void BindTarget(Cmd cmd, const Image &image);
#else
inline void BindTarget(Cmd, const Image &) {}
#endif
void Dispatch(Cmd cmd, uint32_t x, uint32_t y, uint32_t z);

void ImageBarrier(Cmd cmd, const Image &image,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout);
void GlobalBarrier(Cmd cmd,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

void CopyBuffer(Cmd cmd, const Buffer &src, VkDeviceSize srcOffset, const Buffer &dst, VkDeviceSize dstOffset,
	VkDeviceSize size);
// Every 4 bytes of the buffer set to value.
void FillBuffer(Cmd cmd, const Buffer &b, uint32_t value);
// Images from a staging buffer at their offsets, tightly packed rows; they end sampled-only
// (SHADER_READ_ONLY_OPTIMAL) and the copies are done before later commands read them.
void UploadImages(Cmd cmd, const Buffer &staging, Image *const *images, const VkDeviceSize *offsets, size_t count);
// A corner of an image in GENERAL into a buffer, tightly packed.
void CopyImageToBuffer(Cmd cmd, const Image &image, VkOffset2D offset, VkExtent2D size, const Buffer &dst);
// The top left corner of one GENERAL image into another's.
void CopyImage(Cmd cmd, const Image &src, const Image &dst, VkExtent2D size);
// An image to opaque black, left in GENERAL.
void ClearImage(Cmd cmd, const Image &image);

// Timestamps between passes; the pool holds count of them.
bool CreateTimestamps(TimestampPool &pool, uint32_t count);
void DestroyTimestamps(TimestampPool &pool);
void ResetTimestamps(Cmd cmd, TimestampPool pool, uint32_t first, uint32_t count);
void WriteTimestamp(Cmd cmd, TimestampPool pool, uint32_t index);
// In ticks of TimestampPeriodMs; false while they are not written yet.
bool ReadTimestamps(TimestampPool pool, uint32_t first, uint32_t count, uint64_t *ticks);

// Acceleration structures. A geometry: triangles (float3 vertices with a stride, or half4 ones of
// 8 bytes; uint32 indices), boxes (VkAabbPositionsKHR, 24 bytes each) or instances (InstanceBytes()
// each). A BLAS may hold several geometries of one kind: a shader sees their index.
enum class AccelKind { Triangles, Boxes, Instances, Voxels };
struct AccelGeometry
{
	AccelKind kind = AccelKind::Triangles;
	VkDeviceAddress data = 0;	// vertices, boxes or instances
	const Buffer *buffer = nullptr;	// the buffer data lies in
	uint32_t vertexStride = 12, maxVertex = 0;
	bool halfVertices = false;	// half4 vertices, w unused
	VkDeviceAddress indices = 0;
	const Buffer *indexBuffer = nullptr;
	bool opaque = true;		// triangles; boxes are never opaque
	uint32_t count = 0;		// triangles, boxes or instances
	// What data and indices hold, on the host: the software flavour builds from these.
	const void *host = nullptr;
	const uint32_t *hostIndices = nullptr;
	// Voxels, the software flavour's alone: a grid of cells, host a byte each (x fastest), not 0
	// where solid. A ray meets the solid's faces as triangles, the geometry RT_VOXEL_FACE_*.
	uint32_t cells[3] = {};
};
enum AccelFlags : uint32_t
{
	kAccelFastTrace = 1,
	kAccelFastBuild = 2,
	kAccelAllowUpdate = 4,
	kAccelAllowCompaction = 8,
};
struct AccelSizes { VkDeviceSize size = 0, buildScratch = 0, updateScratch = 0; };
AccelSizes AccelBuildSizes(const AccelGeometry *geometries, uint32_t count, uint32_t flags);
inline AccelSizes AccelBuildSizes(const AccelGeometry &geometry, uint32_t flags)
{
	return AccelBuildSizes(&geometry, 1, flags);
}
VkDeviceSize AccelScratchAlignment();
bool CreateAccel(Accel &as, AccelKind kind, VkDeviceSize size, const char *name);
void DestroyAccel(Accel &as);
// update: refit the BLAS in place (built before with kAccelAllowUpdate).
void BuildAccel(Cmd cmd, Accel &as, const AccelGeometry *geometries, uint32_t count, uint32_t flags, bool update,
	const Buffer &scratch, VkDeviceSize scratchOffset);
inline void BuildAccel(Cmd cmd, Accel &as, const AccelGeometry &geometry, uint32_t flags, bool update,
	const Buffer &scratch, VkDeviceSize scratchOffset)
{
	BuildAccel(cmd, as, &geometry, 1, flags, update, scratch, scratchOffset);
}
// Compaction of BLASes built with kAccelAllowCompaction: their compacted sizes are written into
// the queries, read once the one-shot is done, and each is copied into one of that size.
#ifdef RT_HANDLES
using AccelSizeQueries = Buffer *;
#else
using AccelSizeQueries = VkQueryPool;
#endif
bool CreateAccelSizeQueries(AccelSizeQueries &queries, uint32_t count);
void DestroyAccelSizeQueries(AccelSizeQueries &queries);
void WriteCompactedSizes(Cmd cmd, const Accel *const *as, uint32_t count, AccelSizeQueries queries);
bool ReadCompactedSizes(AccelSizeQueries queries, uint32_t count, uint64_t *sizes);
void CopyAccelCompact(Cmd cmd, const Accel &src, const Accel &dst);
// A TLAS instance: triangle culling off; a null BLAS is inactive. The transform is the rows of a
// 3x4 matrix from the BLAS's space to the world's; customIndex is the shader's InstanceID(). The
// software flavour places only voxel grids, by a turn about z, one scale and a move.
struct AccelInstance
{
	const Accel *blas = nullptr;
	uint32_t mask = 0;
	uint32_t customIndex = 0;
	bool noOpaque = false;		// its geometries are tested in the candidate loops
	float transform[3][4] = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } };
};
VkDeviceSize InstanceBytes();
// Into host-visible instances (one buffer per frame in flight), in the order given: a shader's
// InstanceIndex() is the place in the list.
void WriteInstances(Cmd cmd, const Buffer &instances, const AccelInstance *list, uint32_t count);
// The TLAS shaders trace (RT_BINDING_TLAS), set once.
void BindTlas(const Accel &tlas);

// The software flavour (-rtsoft, rt_soft.cpp), set before the device: the calls above build BVHs
// on the CPU from the geometries' host copies (one geometry a BLAS, no compaction) into buffers
// shaders walk (trace.hlsli), voxel grids as bitmaps; a pass hands the TLAS's address to its
// shader. Vulkan's option and all WebGPU has.
void SetSoftTrace(bool on);
bool SoftTrace();
// After the slot's wait: its staging memory may be written again.
void SoftBeginFrame(uint32_t slot);
void SoftShutdown();
// Each structure's size, depth and build times, at quit.
void SoftReport();
// What a backend's calls hand over to under SoftTrace.
AccelSizes SoftBuildSizes(const AccelGeometry *geometries, uint32_t count);
bool SoftCreateAccel(Accel &as, AccelKind kind, VkDeviceSize size, const char *name);
void SoftDestroyAccel(Accel &as);
void SoftBuildAccel(Cmd cmd, Accel &as, const AccelGeometry *geometries, uint32_t count, bool update);
void SoftWriteInstances(const Buffer &instances, const AccelInstance *list, uint32_t count);

// Recording for setup and readbacks: EndOneShot submits and waits for the GPU.
Cmd BeginOneShot();
bool EndOneShot(Cmd cmd);

// Host-visible memory split in one slice per frame in flight; a slice is rewritten only
// after its frame's fence, so the CPU never overwrites what the GPU still reads.
struct UploadRing
{
	Buffer buffer;
	VkDeviceSize sliceSize = 0;
	VkDeviceSize begin = 0, offset = 0;

	bool Create(VkDeviceSize bytesPerFrame);
	void Destroy();
	void BeginFrame(uint32_t frame);
	VkDeviceAddress Push(const void *data, VkDeviceSize size, VkDeviceSize align = 16);
	void Flush();
	// The host's pointer to what Push gave address for, to fill in before the submit.
	uint8_t *Mapped(VkDeviceAddress address) { return buffer.mapped + (address - buffer.address); }
};

// What present draws: a corner of an image, at 4:3 (the 320x200 screen, as on a CRT) or at
// its own shape (the modern frame).
struct Shown
{
	const Image *image = nullptr;
	VkExtent2D size = {};
	bool crt = true;
};

// Where present puts the shown corner in a target: centred at its shape, I_Blit's integer
// rectangle at 4:3, so the bars match the sw blit pixel for pixel. Empty when nothing shows.
VkRect2D PresentRect(const Shown &shown, VkExtent2D target);
// present_ps's constants for drawing shown into rect.
PresentPush MakePresentPush(const Shown &shown, VkRect2D rect);

// The window's frames, one slot per frame in flight.
enum class TargetStatus { Ok, Resize, Empty, Failed };
void SetWindowSize(uint32_t width, uint32_t height);
// The target's size: the swapchain's or the drawable's.
VkExtent2D TargetExtent();
// After a resize or Resize: the target remade at the window's size.
TargetStatus RecreateTarget();
// Waits for the slot's last submit; false when the device is gone or hung.
bool WaitSlot(uint32_t slot, const char *what);
// The next target image to present into, signalled to the slot's submit.
TargetStatus AcquireTarget(uint32_t slot);
Cmd BeginCommands(uint32_t slot);
// Draws shown into the acquired target.
void RecordPresent(Cmd cmd, const Shown &shown);
bool EndCommands(Cmd cmd);
// present: the submit waits for the acquired target and present then shows it.
bool Submit(uint32_t slot, Cmd cmd, bool present);
TargetStatus Present();
// What present drew last, run again into an offscreen image of the target's format and
// read back as RGBA8.
bool ReadPresented(const Shown &shown, VkExtent2D extent, uint8_t *rgba);

// Waits for every submit, watching for a hang; false when the device is gone.
bool WaitIdle(const char *what);

// An address as a shader's struct holds it: WebGPU's are offsets into the heap, 32 bits.
inline rt_addr Addr(VkDeviceAddress address) { return (rt_addr)address; }

// A backend that traces in software alone draws the modern view only: the classic view is 64-bit
// fixed point, which WGSL lacks.
#ifdef RT_WGPU
constexpr bool kSoftOnly = true;
#else
constexpr bool kSoftOnly = false;
#endif

// WebGPU's heap. Its queue runs writes and submits in order, so memory freed and taken again
// never changes under a frame in flight: no wait before a free, which on a page would yield to
// the browser and lose the frame's canvas texture.
#ifdef RT_WGPU
inline bool WaitBeforeFree(const char *) { return !DeviceLost(); }
// The heap's use, printed: at a level load and at quit.
void HeapReport(const char *when);
// max, or less with its shape kept: what the heap holds bytesPerPixel of.
VkExtent2D HeapFitTargets(VkExtent2D max, uint32_t bytesPerPixel);
// Before the device: what the targets will take, which sizes the heap without -rtheap.
void HeapWantTargets(VkDeviceSize bytes);
#else
inline bool WaitBeforeFree(const char *what) { return WaitIdle(what); }
inline void HeapReport(const char *) {}
inline VkExtent2D HeapFitTargets(VkExtent2D max, uint32_t) { return max; }
inline void HeapWantTargets(VkDeviceSize) {}
#endif

}
