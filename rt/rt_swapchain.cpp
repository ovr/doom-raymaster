// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The window's surface and swapchain, rebuilt whenever the window changes size.

#include "rt_local.h"
#include "rt_diag.h"

#include <algorithm>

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

bool CreateSurface(HWND hwnd)
{
	VkWin32SurfaceCreateInfoKHR ci = { VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
	ci.hinstance = GetModuleHandle(nullptr);
	ci.hwnd = hwnd;
	return Check(vkCreateWin32SurfaceKHR(ctx.instance, &ci, nullptr, &swap.surface), "vkCreateWin32SurfaceKHR");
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

	// Windows reports the client size here; a minimised window has none.
	const VkExtent2D extent = caps.currentExtent;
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
	swap = Swapchain();
}

}
