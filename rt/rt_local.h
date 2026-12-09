// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Inside the Vulkan renderer: the device, the swapchain and the helpers every pass uses.
//
// Every pipeline shares one layout: set 0 is the bindless set (shaders/common.hlsli) and a
// 128-byte push constant block visible to all stages carries buffer addresses and slots.

#pragma once

// VMA takes its function pointers from volk (vmaImportVulkanFunctionsFromVolk).
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "shaders/shared.h"

// The arguments for a shader made by rt_shader() in CMake: g_<name> from rt_shaders/<name>.h,
// with its name for the pipeline's debug name and the shader checks' reports.
#define RT_SPIRV(name) g_##name, sizeof(g_##name), #name

namespace rt {

constexpr uint32_t kFramesInFlight = 3;
constexpr uint32_t kMaxImages = 64;		// RT_BINDING_IMAGES slots
constexpr uint32_t kMaxTextures = 4096;		// RT_BINDING_TEXTURES slots
constexpr uint32_t kPushConstantBytes = 128;

struct Buffer
{
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	uint8_t *mapped = nullptr;
	VkDeviceAddress address = 0;
	VkDeviceSize size = 0;
};

struct Image
{
	VkImage image = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkExtent2D extent = {};
	uint32_t imageSlot = UINT32_MAX;
	uint32_t textureSlot = UINT32_MAX;
};

enum class Memory { Gpu, Upload, Readback };

// The debugging options of RT_Init (rt_api.h), set before the instance is made.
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

struct Context
{
	DebugOptions options;
	bool debug = false;
	uint32_t messages = 0;

	// What the device offers for finding crashes (rt_diag.h).
	bool debugUtils = false;	// object names, labels and the messenger
	bool bufferMarker = false;	// VK_AMD_buffer_marker
	bool coherentMemory = false;	// VK_AMD_device_coherent_memory
	bool deviceFault = false;	// VK_EXT_device_fault
	bool faultBinary = false;	// its vendor binary
	bool bindingReport = false;	// VK_EXT_device_address_binding_report
	bool robust = false;		// robustness2 is on
	// Acceleration structures and ray queries: without them only the 2D presenter runs.
	bool rayTracing = false;
	bool lost = false;		// VK_ERROR_DEVICE_LOST was seen
	bool pipelineStats = false;	// VK_KHR_pipeline_executable_properties, with -rtstats

	VkInstance instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkPhysicalDeviceProperties properties = {};
	VkPhysicalDeviceDriverProperties driver = {};
	VkDevice device = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	VkQueue queue = VK_NULL_HANDLE;
	VmaAllocator allocator = nullptr;
	VkCommandPool oneShotPool = VK_NULL_HANDLE;

	VkSampler samplers[RT_SAMPLER_COUNT] = {};
	VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
	VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
	VkDescriptorSet set = VK_NULL_HANDLE;
	VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
	uint32_t nextImageSlot = 0;
	uint32_t nextTextureSlot = 0;
};

extern Context ctx;

// Prints "RT: <what> failed: <result>" unless r is VK_SUCCESS.
bool Check(VkResult r, const char *what);
const char *ResultName(VkResult r);

bool CreateInstance(bool debug);
// The game's command line, for the crash report.
extern int g_argc;
extern char **g_argv;
bool CreateDevice(VkSurfaceKHR surface);
bool CreateBindless();
void DestroyDevice();
void DestroyInstance();

// name: what the validation layer, Radeon GPU Detective and the crash report call it.
bool CreateBuffer(Buffer &b, VkDeviceSize size, VkBufferUsageFlags usage, Memory memory, const char *name);
void DestroyBuffer(Buffer &b);
bool CreateImage(Image &img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, const char *name);
void DestroyImage(Image &img);

// Give the image a slot in set 0 (imageSlot, textureSlot). Slots are never handed back yet.
bool BindImage(Image &img);
bool BindTexture(Image &img, VkImageLayout layout);

VkPipeline CreateComputePipeline(const unsigned char *spirv, size_t size, const char *name);
VkPipeline CreateGraphicsPipeline(const unsigned char *vs, size_t vsSize, const char *vsName,
	const unsigned char *ps, size_t psSize, const char *psName, VkFormat colorFormat);

void BindGlobals(VkCommandBuffer cmd);
template<typename T> void Push(VkCommandBuffer cmd, const T &constants)
{
	static_assert(sizeof(T) <= kPushConstantBytes);
	vkCmdPushConstants(cmd, ctx.pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(T), &constants);
}

void ImageBarrier(VkCommandBuffer cmd, VkImage image,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout);
void GlobalBarrier(VkCommandBuffer cmd,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

// Recording for setup and readbacks: EndOneShot submits and waits for the GPU.
VkCommandBuffer BeginOneShot();
bool EndOneShot(VkCommandBuffer cmd);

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

struct Swapchain
{
	VkSurfaceKHR surface = VK_NULL_HANDLE;
	VkSwapchainKHR swapchain = VK_NULL_HANDLE;
	VkSurfaceFormatKHR format = {};
	VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
	VkExtent2D extent = {};
	std::vector<VkImage> images;
	std::vector<VkImageView> views;
	// Per image, not per frame: the frame's fence does not say when the present stops waiting.
	std::vector<VkSemaphore> presentReady;
	// The window's size in pixels, for a surface that leaves the swapchain's to the program.
	VkExtent2D windowSize = {};
};

extern Swapchain swap;

enum class SwapStatus { Ok, Empty, Failed };

bool LoadVulkan();
void UnloadVulkan();
// window: the game's SDL_Window, made with SDL_WINDOW_VULKAN.
bool CreateSurface(void *window);
bool ChooseSurfaceFormat(bool novsync);
SwapStatus RecreateSwapchain();
void DestroySwapchain();
void DestroySurface();
const char *PresentModeName(VkPresentModeKHR mode);

}
