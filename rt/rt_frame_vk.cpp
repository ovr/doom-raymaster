// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Vulkan backend's device and frames (rt_local.h): RT_Init's instance, surface and device;
// per frame in flight a command pool, its command buffer, a fence and the acquire semaphore;
// present draws the shown image into the swapchain image with present_vs/present_ps.

#include "rt_vk.h"
#include "rt_diag.h"
#include "../linuxdoom-1.10/rt_api.h"

#include "present_vs.h"
#include "present_ps.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace rt {

namespace {

struct Frame
{
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkSemaphore acquired = VK_NULL_HANDLE;
};

Frame frames[kFramesInFlight];
VkPipeline presentPipeline = VK_NULL_HANDLE;
uint32_t acquiredIndex = 0;	// the swapchain image AcquireTarget took

bool CreateFrames()
{
	for (Frame &f : frames)
	{
		VkCommandPoolCreateInfo pi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		pi.queueFamilyIndex = ctx.queueFamily;
		if (!Check(vkCreateCommandPool(ctx.device, &pi, nullptr, &f.pool), "vkCreateCommandPool"))
			return false;
		VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ai.commandPool = f.pool;
		ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		ai.commandBufferCount = 1;
		VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
		const VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		if (!Check(vkAllocateCommandBuffers(ctx.device, &ai, &f.cmd), "vkAllocateCommandBuffers")
			|| !Check(vkCreateFence(ctx.device, &fi, nullptr, &f.fence), "vkCreateFence")
			|| !Check(vkCreateSemaphore(ctx.device, &si, nullptr, &f.acquired), "vkCreateSemaphore"))
			return false;
		SetName(VK_OBJECT_TYPE_COMMAND_BUFFER, f.cmd, "frame");
	}
	presentPipeline = CreateGraphicsPipeline(RT_SPIRV(present_vs), RT_SPIRV(present_ps), swap.format.format);
	return presentPipeline != VK_NULL_HANDLE;
}

void DestroyFrames()
{
	if (!ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	if (presentPipeline)
		vkDestroyPipeline(ctx.device, presentPipeline, nullptr);
	presentPipeline = VK_NULL_HANDLE;
	for (Frame &f : frames)
	{
		if (f.acquired)
			vkDestroySemaphore(ctx.device, f.acquired, nullptr);
		if (f.fence)
			vkDestroyFence(ctx.device, f.fence, nullptr);
		if (f.pool)
			vkDestroyCommandPool(ctx.device, f.pool, nullptr);
		f = Frame();
	}
}

// The target is cleared black and the frame drawn in its middle (PresentRect).
void RecordPresentPass(VkCommandBuffer cmd, VkImageView target, VkExtent2D extent, const Shown &source)
{
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = target;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	color.clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
	VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, extent };
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &rendering);

	const VkRect2D rect = PresentRect(source, extent);
	if (rect.extent.width)
	{
		const VkViewport viewport = { (float)rect.offset.x, (float)rect.offset.y, (float)rect.extent.width,
			(float)rect.extent.height, 0.0f, 1.0f };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &rect);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, presentPipeline);
		const PresentPush push = MakePresentPush(source, rect);
		Push(cmd, push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	vkCmdEndRendering(cmd);
}

}

bool DeviceInit(void *window, int flags)
{
	DebugOptions &o = ctx.options;
	o.validation = (flags & RT_INIT_DEBUG) != 0;
	o.gpuav = o.validation && (flags & RT_INIT_GPUAV);
	o.printf = o.validation && (flags & RT_INIT_PRINTF);
	o.robust = (flags & RT_INIT_ROBUST) != 0;
	o.checks = o.checks || (flags & (RT_INIT_CHECKS | RT_INIT_DEBUG));
	o.breadcrumbs = !(flags & RT_INIT_NOBREADCRUMBS);
	o.shaderStats = (flags & RT_INIT_STATS) != 0;
	if (CreateInstance(flags & RT_INIT_DEBUG) && CreateSurface(window) && CreateDevice(swap.surface)
		&& ChooseSurfaceFormat(flags & RT_INIT_NOVSYNC) && CreateBindless() && CreateFrames())
		return true;
	DeviceShutdown();
	return false;
}

void DeviceShutdown()
{
	DestroyFrames();
	DestroySwapchain();
	DestroyDevice();
	DestroySurface();
	DestroyInstance();
	UnloadBackend();
}

void DevicePrintInfo(const char *view)
{
	const uint32_t api = ctx.properties.apiVersion;
	const DebugOptions &o = ctx.options;
	printf("RT_Init: %s, %s %s, Vulkan %u.%u.%u, %s, %s view\n", ctx.properties.deviceName,
		ctx.driver.driverName, ctx.driver.driverInfo,
		VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api),
		PresentModeName(swap.presentMode), view);
	printf("RT_Init: crash diagnostics: breadcrumbs %s, device fault %s, binding reports %s, shader checks %s%s\n",
		!o.breadcrumbs ? "off" : !ctx.bufferMarker ? "unavailable" : ctx.coherentMemory ? "on (device-coherent)" : "on",
		ctx.deviceFault ? "on" : "unavailable", ctx.bindingReport ? "on" : "unavailable", DiagChecks() ? "on" : "off",
		ctx.robust ? ", robustness2 on" : "");
}

void SetWindowSize(uint32_t width, uint32_t height)
{
	swap.windowSize = { width, height };
}

VkExtent2D TargetExtent()
{
	return swap.extent;
}

TargetStatus RecreateTarget()
{
	switch (RecreateSwapchain())
	{
	case SwapStatus::Ok:	return TargetStatus::Ok;
	case SwapStatus::Empty:	return TargetStatus::Empty;
	default:		return TargetStatus::Failed;
	}
}

bool WaitSlot(uint32_t slot, const char *what)
{
	return WaitFence(frames[slot].fence, slot, what);
}

TargetStatus AcquireTarget(uint32_t slot)
{
	const VkResult r = vkAcquireNextImageKHR(ctx.device, swap.swapchain, UINT64_MAX, frames[slot].acquired,
		VK_NULL_HANDLE, &acquiredIndex);
	if (r == VK_ERROR_OUT_OF_DATE_KHR)
		return TargetStatus::Empty;
	if (r == VK_SUBOPTIMAL_KHR)
		return TargetStatus::Resize;	// the semaphore is signalled: present this image, rebuild after
	return Check(r, "vkAcquireNextImageKHR") ? TargetStatus::Ok : TargetStatus::Failed;
}

Cmd BeginCommands(uint32_t slot)
{
	Frame &f = frames[slot];
	vkResetFences(ctx.device, 1, &f.fence);
	vkResetCommandPool(ctx.device, f.pool, 0);
	VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(f.cmd, &begin);
	return f.cmd;
}

void RecordPresent(Cmd cmd, const Shown &shown)
{
	const VkImage target = swap.images[acquiredIndex];
	Image image;
	image.image = target;
	ImageBarrier(cmd, image,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	RecordPresentPass(cmd, swap.views[acquiredIndex], swap.extent, shown);
	ImageBarrier(cmd, image,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}

bool EndCommands(Cmd cmd)
{
	return Check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
}

bool Submit(uint32_t slot, Cmd cmd, bool present)
{
	Frame &f = frames[slot];
	VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	wait.semaphore = f.acquired;
	wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	VkSemaphoreSubmitInfo signal = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	signal.semaphore = present ? swap.presentReady[acquiredIndex] : VK_NULL_HANDLE;
	signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkCommandBufferSubmitInfo buffer = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	buffer.commandBuffer = cmd;
	VkSubmitInfo2 submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submit.waitSemaphoreInfoCount = present ? 1 : 0;
	submit.pWaitSemaphoreInfos = &wait;
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &buffer;
	submit.signalSemaphoreInfoCount = present ? 1 : 0;
	submit.pSignalSemaphoreInfos = &signal;
	if (!Check(vkQueueSubmit2(ctx.queue, 1, &submit, f.fence), "vkQueueSubmit2"))
		return false;
	DiagSubmitted(slot, f.fence);
	return true;
}

TargetStatus Present()
{
	VkPresentInfoKHR present = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	present.waitSemaphoreCount = 1;
	present.pWaitSemaphores = &swap.presentReady[acquiredIndex];
	present.swapchainCount = 1;
	present.pSwapchains = &swap.swapchain;
	present.pImageIndices = &acquiredIndex;
	const VkResult r = vkQueuePresentKHR(ctx.queue, &present);
	if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
		return TargetStatus::Resize;
	return Check(r, "vkQueuePresentKHR") ? TargetStatus::Ok : TargetStatus::Failed;
}

// A presented image belongs to the display, so present runs again into an image of the same
// size and format: its inputs are as the last frame left them, so are the pixels.
bool ReadPresented(const Shown &shown, VkExtent2D extent, uint8_t *rgba)
{
	const VkDeviceSize bytes = (VkDeviceSize)extent.width * extent.height * 4;
	Image target;
	Buffer readback;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	if (CreateImage(target, swap.format.format, extent,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "readback.frame")
		&& CreateBuffer(readback, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, "readback.frame"))
		cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "readback.frame");
		BindGlobals(cmd);
		ImageBarrier(cmd, *shown.image,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		ImageBarrier(cmd, target,
			VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		RecordPresentPass(cmd, target.view, extent, shown);
		ImageBarrier(cmd, target,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy region = {};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { extent.width, extent.height, 1 };
		vkCmdCopyImageToBuffer(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		InvalidateBuffer(readback);
		memcpy(rgba, readback.mapped, bytes);
		if (swap.format.format == VK_FORMAT_B8G8R8A8_UNORM)
			for (VkDeviceSize i = 0; i < bytes; i += 4)
				std::swap(rgba[i], rgba[i + 2]);
	}
	DestroyBuffer(readback);
	DestroyImage(target);
	return ok;
}

}
