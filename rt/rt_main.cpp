// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The C API (rt_api.h) and the frame. A frame is one command buffer:
//
//   upload ring: screen (64000 bytes), palette (1 KB), the world's frame state
//   world:       with a view, the traced view's palette indices (rt_world.cpp)
//   palette_cs:  screen through the palette -> s.screen, 320x200 RGBA8 (GENERAL), with the
//                traced indices in the view window
//   present:     s.screen at 4:3 with black bars -> swapchain image, then vkQueuePresentKHR
//
// -rtnrdtest gives present another image: its NRD frame (rt_nrd_test.cpp).

#include "rt_world.h"
#include "rt_things.h"
#include "rt_nrd.h"

#include "palette_cs.h"
#include "present_vs.h"
#include "present_ps.h"

#include <stb_image_write.h>

#include <algorithm>
#include <cstring>
#include <utility>

using namespace rt;

namespace {

constexpr uint64_t kCheckFrame = 100;
constexpr VkDeviceSize kUploadBytesPerFrame = 4 << 20;
constexpr uint32_t kScreenPixels = RT_SCREEN_WIDTH * RT_SCREEN_HEIGHT;

struct Frame
{
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkSemaphore acquired = VK_NULL_HANDLE;
};

struct State
{
	bool ready = false;
	bool failed = false;
	bool check = false;
	bool compare = false;
	bool resize = false;
	bool minimized = false;

	Frame frames[kFramesInFlight];
	uint32_t frame = 0;
	uint64_t presented = 0;
	VkExtent2D lastExtent = {};

	UploadRing upload;
	Image screen;
	const Image *shown = nullptr;	// what present drew last: s.screen or a test's image
	VkPipeline palettePipeline = VK_NULL_HANDLE;
	VkPipeline presentPipeline = VK_NULL_HANDLE;

	bool nrdTest = false;
	bool testFailed = false;
};

State s;

bool CreateResources()
{
	for (Frame &f : s.frames)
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
	}

	if (!s.upload.Create(kUploadBytesPerFrame)
		|| !CreateImage(s.screen, VK_FORMAT_R8G8B8A8_UNORM, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT },
			VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
		|| !BindImage(s.screen)
		|| !BindTexture(s.screen, VK_IMAGE_LAYOUT_GENERAL))
		return false;

	// The screen image lives in GENERAL: the palette pass writes it, present samples it.
	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return false;
	ImageBarrier(cmd, s.screen.image,
		VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_IMAGE_LAYOUT_GENERAL);
	if (!EndOneShot(cmd))
		return false;

	s.palettePipeline = CreateComputePipeline(RT_SPIRV(palette_cs));
	s.presentPipeline = CreateGraphicsPipeline(RT_SPIRV(present_vs), RT_SPIRV(present_ps), swap.format.format);
	return s.palettePipeline && s.presentPipeline && WorldCreate(s.compare);
}

void DestroyResources()
{
	if (!ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	WorldDestroy();
	if (s.palettePipeline)
		vkDestroyPipeline(ctx.device, s.palettePipeline, nullptr);
	if (s.presentPipeline)
		vkDestroyPipeline(ctx.device, s.presentPipeline, nullptr);
	DestroyImage(s.screen);
	s.upload.Destroy();
	for (Frame &f : s.frames)
	{
		if (f.acquired)
			vkDestroySemaphore(ctx.device, f.acquired, nullptr);
		if (f.fence)
			vkDestroyFence(ctx.device, f.fence, nullptr);
		if (f.pool)
			vkDestroyCommandPool(ctx.device, f.pool, nullptr);
	}
}

void Destroy()
{
	NrdTestShutdown();
	NrdShutdown();
	DestroyResources();
	DestroySwapchain();
	DestroyDevice();
	DestroySurface();
	DestroyInstance();
	s = State();
}

void Fail()
{
	s.failed = true;
	printf("RT: the renderer stopped; the window keeps its last frame\n");
	fflush(stdout);
}

void RecordPalettePass(VkCommandBuffer cmd, VkDeviceAddress screen, VkDeviceAddress palette, const WorldOutput &view)
{
	// The previous frame's present, or a readback, may still read the image.
	ImageBarrier(cmd, s.screen.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.palettePipeline);
	Push(cmd, PalettePush{ screen, palette, view.indices, view.mask, s.screen.imageSlot,
		view.x, view.y, view.width, view.height });
	vkCmdDispatch(cmd, RT_SCREEN_WIDTH / 8, RT_SCREEN_HEIGHT / 8, 1);
	ImageBarrier(cmd, s.screen.image,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

// The target is cleared black and the picture drawn at 4:3 in its middle, with I_Blit's
// integer rectangle, so the bars match the GDI path pixel for pixel.
void RecordPresentPass(VkCommandBuffer cmd, VkImageView target, VkExtent2D extent, const Image &source)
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

	const int cw = (int)extent.width, ch = (int)extent.height;
	int w = cw, h = cw * 3 / 4;
	if (cw * 3 > ch * 4)
	{
		h = ch;
		w = ch * 4 / 3;
	}
	if (w > 0 && h > 0)
	{
		const int x = (cw - w) / 2, y = (ch - h) / 2;
		const VkViewport viewport = { (float)x, (float)y, (float)w, (float)h, 0.0f, 1.0f };
		const VkRect2D scissor = { { x, y }, { (uint32_t)w, (uint32_t)h } };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.presentPipeline);
		const int sw = (int)source.extent.width, sh = (int)source.extent.height;
		PresentPush push = {};
		push.srcSize = { (float)sw, (float)sh };
		push.prescale = { (float)std::max(1, w / sw), (float)std::max(1, h / sh) };
		push.srcTexture = source.textureSlot;
		Push(cmd, push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	vkCmdEndRendering(cmd);
}

// The 320x200 RGBA8 image the last frame's palette pass made.
bool ReadScreenImage(uint8_t *rgba)
{
	Buffer readback;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	bool ok = false;
	if (CreateBuffer(readback, kScreenPixels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback))
		cmd = BeginOneShot();
	if (cmd)
	{
		ImageBarrier(cmd, s.screen.image,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		VkBufferImageCopy region = {};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT, 1 };
		vkCmdCopyImageToBuffer(cmd, s.screen.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		vmaInvalidateAllocation(ctx.allocator, readback.allocation, 0, VK_WHOLE_SIZE);
		memcpy(rgba, readback.mapped, kScreenPixels * 4);
	}
	DestroyBuffer(readback);
	return ok;
}

// -rtcheck: the GPU's palette pass against the same lookup on the CPU (with the traced view as
// palette_cs composes it), then the presented frame through RT_ReadLastFrame into rtcheck.png.
void RunCheck(const uint8_t *screen, const uint32_t *palette)
{
	std::vector<uint8_t> image(kScreenPixels * 4), indices(kScreenPixels);
	if (ReadScreenImage(image.data()) && WorldComposite(screen, indices.data()))
	{
		uint32_t match = 0;
		for (uint32_t i = 0; i < kScreenPixels; i++)
		{
			const uint32_t rgb = palette[indices[i]];
			const uint8_t *p = &image[i * 4];
			match += p[0] == ((rgb >> 16) & 0xff) && p[1] == ((rgb >> 8) & 0xff)
				&& p[2] == (rgb & 0xff) && p[3] == 0xff;
		}
		printf("RT check: %u/%u pixels match\n", match, kScreenPixels);
	}

	int w = 0, h = 0;
	RT_ReadLastFrame(nullptr, 0, &w, &h);
	std::vector<uint8_t> rgba((size_t)w * h * 4);
	if (w > 0 && h > 0 && RT_ReadLastFrame(rgba.data(), (int)rgba.size(), &w, &h)
		&& stbi_write_png("rtcheck.png", w, h, 4, rgba.data(), w * 4))
		printf("RT check: wrote rtcheck.png, %dx%d\n", w, h);
	fflush(stdout);
}

}

int RT_Init(void *hwnd, int flags)
{
	if (s.ready)
		return 1;

	s.compare = (flags & RT_INIT_COMPARE) != 0;
	if (!CreateInstance(flags & RT_INIT_DEBUG)
		|| !CreateSurface((HWND)hwnd)
		|| !CreateDevice(swap.surface)
		|| !ChooseSurfaceFormat(flags & RT_INIT_NOVSYNC)
		|| !CreateBindless()
		|| !CreateResources()
		|| RecreateSwapchain() == SwapStatus::Failed)
	{
		Destroy();
		return 0;
	}
	s.resize = !swap.swapchain;
	s.check = (flags & RT_INIT_CHECK) != 0;
	s.ready = true;
	NrdAllow(!(flags & RT_INIT_NONRD));
	if (flags & RT_INIT_NRDTEST)
	{
		s.nrdTest = NrdTestInit();
		s.testFailed = !s.nrdTest;
	}

	const uint32_t api = ctx.properties.apiVersion;
	printf("RT_Init: %s, %s %s, Vulkan %u.%u.%u, %s\n", ctx.properties.deviceName,
		ctx.driver.driverName, ctx.driver.driverInfo,
		VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api),
		PresentModeName(swap.presentMode));
	fflush(stdout);
	return 1;
}

void RT_Resize(int width, int height)
{
	s.minimized = width <= 0 || height <= 0;
	s.resize = true;
}

void RT_PresentScreen(const uint8_t *screen, const uint32_t *palette)
{
	if (!s.ready || s.failed || s.minimized)
		return;
	if (s.resize)
	{
		const SwapStatus status = RecreateSwapchain();
		if (status == SwapStatus::Failed)
			return Fail();
		if (status == SwapStatus::Empty)
			return;
		s.resize = false;
	}

	Frame &f = s.frames[s.frame];
	if (!Check(vkWaitForFences(ctx.device, 1, &f.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences"))
		return Fail();

	uint32_t index = 0;
	VkResult r = vkAcquireNextImageKHR(ctx.device, swap.swapchain, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &index);
	if (r == VK_ERROR_OUT_OF_DATE_KHR)
	{
		s.resize = true;
		return;
	}
	if (r == VK_SUBOPTIMAL_KHR)
		s.resize = true;	// the semaphore is signalled: present this image, rebuild after
	else if (!Check(r, "vkAcquireNextImageKHR"))
		return Fail();
	vkResetFences(ctx.device, 1, &f.fence);
	WorldBeginFrame(s.frame);

	s.upload.BeginFrame(s.frame);
	const VkDeviceAddress screenAddress = s.upload.Push(screen, kScreenPixels);
	const VkDeviceAddress paletteAddress = s.upload.Push(palette, 256 * sizeof(uint32_t));

	vkResetCommandPool(ctx.device, f.pool, 0);
	VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(f.cmd, &begin);
	BindGlobals(f.cmd);
	const WorldOutput view = WorldRecord(f.cmd, s.upload, s.frame);
	RecordPalettePass(f.cmd, screenAddress, paletteAddress, view);
	s.shown = &s.screen;
	if (s.nrdTest)
		NrdTestRecord(f.cmd, s.frame, s.shown);

	const VkImage target = swap.images[index];
	ImageBarrier(f.cmd, target,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	RecordPresentPass(f.cmd, swap.views[index], swap.extent, *s.shown);
	ImageBarrier(f.cmd, target,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	if (!Check(vkEndCommandBuffer(f.cmd), "vkEndCommandBuffer"))
		return Fail();
	s.upload.Flush();

	VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	wait.semaphore = f.acquired;
	wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	VkSemaphoreSubmitInfo signal = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	signal.semaphore = swap.presentReady[index];
	signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkCommandBufferSubmitInfo buffer = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	buffer.commandBuffer = f.cmd;
	VkSubmitInfo2 submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submit.waitSemaphoreInfoCount = 1;
	submit.pWaitSemaphoreInfos = &wait;
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &buffer;
	submit.signalSemaphoreInfoCount = 1;
	submit.pSignalSemaphoreInfos = &signal;
	if (!Check(vkQueueSubmit2(ctx.queue, 1, &submit, f.fence), "vkQueueSubmit2"))
		return Fail();
	WorldAfterSubmit(f.fence, palette);

	VkPresentInfoKHR present = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	present.waitSemaphoreCount = 1;
	present.pWaitSemaphores = &swap.presentReady[index];
	present.swapchainCount = 1;
	present.pSwapchains = &swap.swapchain;
	present.pImageIndices = &index;
	r = vkQueuePresentKHR(ctx.queue, &present);
	if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
		s.resize = true;
	else if (!Check(r, "vkQueuePresentKHR"))
		return Fail();

	s.lastExtent = swap.extent;
	s.frame = (s.frame + 1) % kFramesInFlight;
	if (++s.presented == kCheckFrame && s.check)
		RunCheck(screen, palette);
	if (s.nrdTest)
		NrdTestAfterFrame();
}

int RT_TestResult(void)
{
	return s.testFailed ? -1 : s.nrdTest ? NrdTestResult() : 0;
}

int RT_ReadLastFrame(void *rgba, int maxbytes, int *width, int *height)
{
	if (!s.ready || s.failed || !s.lastExtent.width)
		return 0;
	const VkExtent2D extent = s.lastExtent;
	if (width)
		*width = (int)extent.width;
	if (height)
		*height = (int)extent.height;
	const VkDeviceSize bytes = (VkDeviceSize)extent.width * extent.height * 4;
	if (!rgba || maxbytes < 0 || (VkDeviceSize)maxbytes < bytes)
		return 0;

	// A presented image belongs to the display, so present runs again into an image of the
	// same size and format: its inputs are as the last frame left them, so are the pixels.
	Image target;
	Buffer readback;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	if (CreateImage(target, swap.format.format, extent,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
		&& CreateBuffer(readback, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback))
		cmd = BeginOneShot();
	bool ok = false;
	const Image &source = s.shown ? *s.shown : s.screen;
	if (cmd)
	{
		BindGlobals(cmd);
		ImageBarrier(cmd, source.image,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		ImageBarrier(cmd, target.image,
			VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		RecordPresentPass(cmd, target.view, extent, source);
		ImageBarrier(cmd, target.image,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy region = {};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { extent.width, extent.height, 1 };
		vkCmdCopyImageToBuffer(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		vmaInvalidateAllocation(ctx.allocator, readback.allocation, 0, VK_WHOLE_SIZE);
		uint8_t *out = (uint8_t *)rgba;
		memcpy(out, readback.mapped, bytes);
		if (swap.format.format == VK_FORMAT_B8G8R8A8_UNORM)
			for (VkDeviceSize i = 0; i < bytes; i += 4)
				std::swap(out[i], out[i + 2]);
	}
	DestroyBuffer(readback);
	DestroyImage(target);
	return ok ? (int)bytes : 0;
}

int RT_Active(void)
{
	return s.ready && !s.failed;
}

void RT_LoadResources(const rt_resources_t *resources)
{
	if (s.ready && !s.failed)
		WorldLoadResources(*resources);
}

void RT_LoadSprites(const rt_sprites_t *sprites)
{
	if (s.ready && !s.failed)
		ThingsLoadSprites(*sprites);
}

void RT_LoadLevel(const rt_level_t *level)
{
	if (s.ready && !s.failed)
		WorldLoadLevel(*level);
}

void RT_SetFrame(const rt_frame_t *frame)
{
	if (s.ready && !s.failed)
		WorldSetFrame(frame);
}

void RT_SetScreenMask(const uint8_t *mask)
{
	if (s.ready && !s.failed)
		WorldSetScreenMask(mask);
}

int RT_ReadScreen(uint8_t *rgba)
{
	return s.ready && !s.failed && s.presented && ReadScreenImage(rgba);
}

void RT_Shutdown(void)
{
	if (!ctx.instance)
		return;
	const bool debug = ctx.debug;
	if (s.ready)
		WorldReport();
	Destroy();
	if (debug)
		printf("RT_Shutdown: %u validation messages\n", ctx.messages);
	fflush(stdout);
}
