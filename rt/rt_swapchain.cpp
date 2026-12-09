// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The window's surface and swapchain, rebuilt whenever the window changes size.

#include "rt_local.h"
#include "rt_diag.h"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <sys/stat.h>

namespace rt {

Swapchain swap;

const char *PresentModeName(VkPresentModeKHR mode)
{
	switch (mode)
	{
	case VK_PRESENT_MODE_IMMEDIATE_KHR:	return "IMMEDIATE";
	case VK_PRESENT_MODE_MAILBOX_KHR:	return "MAILBOX";
	case VK_PRESENT_MODE_FIFO_KHR:		return "FIFO";
	case VK_PRESENT_MODE_FIFO_RELAXED_KHR:	return "FIFO_RELAXED";
	default:				return "other";
	}
}

static bool loaded;

// SDL loads the Vulkan loader, for its windows and for volk: vulkan-1.dll on Windows. On a Mac dlopen
// searches no rpath for a bare libvulkan.1.dylib, so the SDK's loader found at build time comes next.
#ifdef RT_VULKAN_SHARE
// Unless the environment names drivers: the SDK's KosmicKrisp (0 validation messages where MoltenVK
// reports its bindless layout unsupported), else MoltenVK, and the SDK's layers for -rtdebug.
static void AddSdkDrivers()
{
	struct stat st;
	if (!getenv("VK_DRIVER_FILES") && !getenv("VK_ICD_FILENAMES") && !getenv("VK_ADD_DRIVER_FILES"))
		for (const char *icd : { "libkosmickrisp_icd.json", "MoltenVK_icd.json" })
		{
			const std::string path = std::string(RT_VULKAN_SHARE "/icd.d/") + icd;
			if (stat(path.c_str(), &st) == 0)
			{
				setenv("VK_ADD_DRIVER_FILES", path.c_str(), 0);
				break;
			}
		}
	if (!getenv("VK_LAYER_PATH") && !getenv("VK_ADD_LAYER_PATH"))
		setenv("VK_ADD_LAYER_PATH", RT_VULKAN_SHARE "/explicit_layer.d", 0);
}
#endif

bool LoadVulkan()
{
	if (loaded)
		return true;
#ifdef RT_VULKAN_SHARE
	AddSdkDrivers();
#endif
	loaded = SDL_Vulkan_LoadLibrary(nullptr);
#ifdef RT_VULKAN_LOADER
	if (!loaded)
		loaded = SDL_Vulkan_LoadLibrary(RT_VULKAN_LOADER);
#endif
	if (!loaded)
	{
		printf("RT_Init: no Vulkan loader (%s)\n", SDL_GetError());
		return false;
	}
	const PFN_vkGetInstanceProcAddr getProc = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
	if (getProc)
		volkInitializeCustom(getProc);
	if (!getProc)
	{
		printf("RT_Init: the Vulkan loader has no vkGetInstanceProcAddr\n");
		UnloadVulkan();
		return false;
	}
	return true;
}

void UnloadVulkan()
{
	if (loaded)
		SDL_Vulkan_UnloadLibrary();
	loaded = false;
}

bool CreateSurface(void *window)
{
	int w = 0, h = 0;
	if (!SDL_Vulkan_CreateSurface((SDL_Window *)window, ctx.instance, nullptr, &swap.surface))
	{
		printf("RT_Init: SDL_Vulkan_CreateSurface failed: %s\n", SDL_GetError());
		return false;
	}
	SDL_GetWindowSizeInPixels((SDL_Window *)window, &w, &h);
	swap.windowSize = { (uint32_t)std::max(w, 0), (uint32_t)std::max(h, 0) };
	return true;
}

bool ChooseSurfaceFormat(bool novsync)
{
	uint32_t n = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical, swap.surface, &n, nullptr);
	std::vector<VkSurfaceFormatKHR> formats(n);
	vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical, swap.surface, &n, formats.data());

	// UNORM, not SRGB: the palette is already display-referred, as GDI shows it.
	swap.format = {};
	for (VkFormat want : { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM })
		for (const VkSurfaceFormatKHR &f : formats)
			if (!swap.format.format && f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
				swap.format = f;
	if (!swap.format.format)
	{
		printf("RT_Init: the window takes no 8-bit UNORM format\n");
		return false;
	}

	vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical, swap.surface, &n, nullptr);
	std::vector<VkPresentModeKHR> modes(n);
	vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical, swap.surface, &n, modes.data());

	swap.presentMode = VK_PRESENT_MODE_FIFO_KHR;
	if (novsync)
		for (VkPresentModeKHR want : { VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR })
			if (swap.presentMode == VK_PRESENT_MODE_FIFO_KHR
				&& std::find(modes.begin(), modes.end(), want) != modes.end())
				swap.presentMode = want;
	return true;
}

static void DestroyImages()
{
	for (VkImageView view : swap.views)
		vkDestroyImageView(ctx.device, view, nullptr);
	for (VkSemaphore semaphore : swap.presentReady)
		vkDestroySemaphore(ctx.device, semaphore, nullptr);
	swap.images.clear();
	swap.views.clear();
	swap.presentReady.clear();
}

SwapStatus RecreateSwapchain()
{
	VkSurfaceCapabilitiesKHR caps;
	if (!Check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physical, swap.surface, &caps),
		"vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))
		return SwapStatus::Failed;

	// The client size in pixels, or 0xFFFFFFFF where the program chooses (the window's); a
	// minimised window has none.
	VkExtent2D extent = caps.currentExtent;
	if (extent.width == UINT32_MAX)
		extent = { std::clamp(swap.windowSize.width, caps.minImageExtent.width, caps.maxImageExtent.width),
			std::clamp(swap.windowSize.height, caps.minImageExtent.height, caps.maxImageExtent.height) };
	if (extent.width == 0 || extent.height == 0)
		return SwapStatus::Empty;

	if (!WaitIdle("RecreateSwapchain"))
		return SwapStatus::Failed;

	// Without vsync an image more, so that acquire seldom waits for the compositor to free one.
	uint32_t count = caps.minImageCount + (swap.presentMode == VK_PRESENT_MODE_FIFO_KHR ? 1 : 2);
	if (caps.maxImageCount && count > caps.maxImageCount)
		count = caps.maxImageCount;

	VkSwapchainCreateInfoKHR ci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
	ci.surface = swap.surface;
	ci.minImageCount = count;
	ci.imageFormat = swap.format.format;
	ci.imageColorSpace = swap.format.colorSpace;
	ci.imageExtent = extent;
	ci.imageArrayLayers = 1;
	ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ci.preTransform = caps.currentTransform;
	ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
		? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
		: (VkCompositeAlphaFlagBitsKHR)(caps.supportedCompositeAlpha & (0u - caps.supportedCompositeAlpha));
	ci.presentMode = swap.presentMode;
	ci.clipped = VK_TRUE;
	ci.oldSwapchain = swap.swapchain;

	VkSwapchainKHR created = VK_NULL_HANDLE;
	const VkResult r = vkCreateSwapchainKHR(ctx.device, &ci, nullptr, &created);
	DestroyImages();
	if (swap.swapchain)
		vkDestroySwapchainKHR(ctx.device, swap.swapchain, nullptr);
	swap.swapchain = created;
	if (!Check(r, "vkCreateSwapchainKHR"))
		return SwapStatus::Failed;
	swap.extent = extent;

	uint32_t n = 0;
	vkGetSwapchainImagesKHR(ctx.device, swap.swapchain, &n, nullptr);
	swap.images.resize(n);
	vkGetSwapchainImagesKHR(ctx.device, swap.swapchain, &n, swap.images.data());
	for (VkImage image : swap.images)
	{
		VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		vi.image = image;
		vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vi.format = swap.format.format;
		vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkImageView view = VK_NULL_HANDLE;
		const VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		VkSemaphore semaphore = VK_NULL_HANDLE;
		if (!Check(vkCreateImageView(ctx.device, &vi, nullptr, &view), "vkCreateImageView")
			|| !Check(vkCreateSemaphore(ctx.device, &si, nullptr, &semaphore), "vkCreateSemaphore"))
		{
			if (view)
				vkDestroyImageView(ctx.device, view, nullptr);
			return SwapStatus::Failed;
		}
		swap.views.push_back(view);
		swap.presentReady.push_back(semaphore);
	}
	return SwapStatus::Ok;
}

void DestroySwapchain()
{
	if (!ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	DestroyImages();
	if (swap.swapchain)
		vkDestroySwapchainKHR(ctx.device, swap.swapchain, nullptr);
	swap.swapchain = VK_NULL_HANDLE;
}

void DestroySurface()
{
	if (swap.surface)
		vkDestroySurfaceKHR(ctx.instance, swap.surface, nullptr);
	const VkExtent2D size = swap.windowSize;
	swap = Swapchain();
	swap.windowSize = size;
}

}
