// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Vulkan backend's own state: the device, the bindless set and the swapchain. Only the
// Vulkan files include it (rt_device, rt_swapchain, rt_diag, rt_nrd); passes use rt_local.h.

#pragma once

#include "rt_local.h"

namespace rt {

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
bool CreateDevice(VkSurfaceKHR surface);
bool CreateBindless();
void DestroyDevice();
void DestroyInstance();

VkPipeline CreateGraphicsPipeline(const unsigned char *vs, size_t vsSize, const char *vsName,
	const unsigned char *ps, size_t psSize, const char *psName, VkFormat colorFormat);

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

// window: the game's SDL_Window, made with SDL_WINDOW_VULKAN.
bool CreateSurface(void *window);
bool ChooseSurfaceFormat(bool novsync);
SwapStatus RecreateSwapchain();
void DestroySwapchain();
void DestroySurface();
const char *PresentModeName(VkPresentModeKHR mode);

}
