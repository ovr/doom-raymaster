// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The C API (rt_api.h) and the frame. A frame is one command buffer:
//
//   upload ring: screen (64000 bytes), palette (1 KB), the mask, the world's frame state
//   world:       the acceleration structures; in the classic view its traced palette indices
//   classic:     palette_cs -> s.screen, 320x200 RGBA8, the traced indices in the view window;
//                present draws it at 4:3 with black bars
//   modern:      view_cs -> the 3D view at the render size (rt_view.cpp); palette_cs -> s.canvas,
//                the screen and the border flat beside it, transparent where the view shows;
//                composite_cs -> the frame at the render size, which present fits to the window
//   melt:        palette_cs (the menu only) and composite_cs over the melt of two kept frames
//   2D only:     without ray tracing palette_cs -> s.screen, the whole screen as the game drew it
//
// -rtnrdtest gives present another image: its NRD frame (rt_nrd_test.cpp).

#include "rt_world.h"
#include "rt_things.h"
#include "rt_view.h"
#include "rt_path.h"
#include "rt_light.h"
#include "rt_stats.h"
#include "rt_nrd.h"
#include "rt_diag.h"
#include "rt_voxel.h"

#include "palette_cs.h"
#include "present_vs.h"
#include "present_ps.h"

#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace rt;

namespace {

constexpr uint64_t kCheckFrame = 100;
// The path tracer's lights take up to 5.5 MB of it.
constexpr VkDeviceSize kUploadBytesPerFrame = 16 << 20;
constexpr uint32_t kScreenPixels = RT_SCREEN_WIDTH * RT_SCREEN_HEIGHT;
// The modern canvas: 320-space x from -352 to 672, as wide as a 4.27:1 window needs.
constexpr uint32_t kCanvasWidth = 1024;
constexpr uint32_t kCanvasX0 = 352;

struct Frame
{
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkSemaphore acquired = VK_NULL_HANDLE;
};

// What present draws: a corner of an image, at 4:3 (the 320x200 screen, as on a CRT) or at
// its own shape (the modern frame).
struct Shown
{
	const Image *image = nullptr;
	VkExtent2D size = {};
	bool crt = true;
};

struct State
{
	bool ready = false;
	bool failed = false;
	bool check = false;
	bool compare = false;
	bool modern = false;
	bool resize = false;
	bool minimized = false;

	Frame frames[kFramesInFlight];
	uint32_t frame = 0;
	uint64_t presented = 0;
	uint64_t recorded = 0;	// frames recorded with a 3D view: the path tracer's history needs them in a row
	VkExtent2D lastExtent = {};
	VkExtent2D fixedSize = {}, maxSize = {}, renderSize = {};

	UploadRing upload;
	Image screen;	// classic: the frame; modern: unused
	Image canvas;	// modern: the 2D layer, kCanvasWidth x 200
	Shown shown;	// what present drew last
	const uint8_t *lastScreen = nullptr;	// the game's, for -rtcalib's frames
	const uint32_t *lastPalette = nullptr;
	VkPipeline palettePipeline = VK_NULL_HANDLE;
	VkPipeline presentPipeline = VK_NULL_HANDLE;

	std::vector<uint8_t> mask;
	bool masked = false;
	int32_t melt[160] = {};
	bool melting = false;
	// How the last palette pass covered the view, for -rtcheck.
	bool lastMasked = false, lastTraced = false;

	bool nrdTest = false;
	bool testFailed = false;
};

State s;

double Ms(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

bool CreateTarget(Image &img, VkExtent2D extent, const char *name)
{
	return CreateImage(img, VK_FORMAT_R8G8B8A8_UNORM, extent,
			VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, name)
		&& BindImage(img) && BindTexture(img, VK_IMAGE_LAYOUT_GENERAL);
}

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
		SetName(VK_OBJECT_TYPE_COMMAND_BUFFER, f.cmd, "frame");
	}

	if (!s.upload.Create(kUploadBytesPerFrame)
		|| !CreateTarget(s.screen, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT }, "screen")
		|| (s.modern && !CreateTarget(s.canvas, { kCanvasWidth, RT_SCREEN_HEIGHT }, "canvas")))
		return false;

	// The screen and the canvas live in GENERAL: the palette pass writes them, present or the
	// composite samples them.
	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return false;
	for (Image *img : { &s.screen, &s.canvas })
		if (img->image)
			ImageBarrier(cmd, img->image,
				VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
				VK_IMAGE_LAYOUT_GENERAL);
	if (!EndOneShot(cmd))
		return false;

	VkExtent2D max = s.maxSize.width ? s.maxSize : VkExtent2D{ 3840, 2160 };
	max.width = std::max(max.width, s.fixedSize.width);
	max.height = std::max(max.height, s.fixedSize.height);
	s.palettePipeline = CreateComputePipeline(RT_SPIRV(palette_cs));
	s.presentPipeline = CreateGraphicsPipeline(RT_SPIRV(present_vs), RT_SPIRV(present_ps), swap.format.format);
	return s.palettePipeline && s.presentPipeline
		&& (!ctx.rayTracing || (WorldCreate(s.compare, s.modern) && ViewCreate(s.modern, max) && FaultCreate()));
}

void DestroyResources()
{
	if (!ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	VoxelGpuDestroy();
	StatsDestroy();
	PathDestroy();
	ViewDestroy();
	WorldDestroy();
	if (s.palettePipeline)
		vkDestroyPipeline(ctx.device, s.palettePipeline, nullptr);
	if (s.presentPipeline)
		vkDestroyPipeline(ctx.device, s.presentPipeline, nullptr);
	DestroyImage(s.screen);
	DestroyImage(s.canvas);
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
	UnloadVulkan();
	s = State();
}

void Fail()
{
	s.failed = true;
	if (DiagReportPath())
		printf("RT: the renderer stopped; report %s\n", DiagReportPath());
	else
		printf("RT: the renderer stopped; the window keeps its last frame\n");
	fflush(stdout);
}

// What the frame draws, for the crash report's breadcrumbs.
void DescribeFrame(uint32_t slot, bool keep)
{
	const rt_view_t *v = WorldView();
	char text[256];
	int n = snprintf(text, sizeof(text), "frame %llu%s, tic %d, map %s, %s view %ux%u", (unsigned long long)s.presented,
		keep ? " (a melt's end, not presented)" : "", WorldTic(), WorldMapName(),
		!ctx.rayTracing ? "no" : !s.modern ? "classic" : PathOn() ? "path-traced modern" : "modern",
		s.renderSize.width, s.renderSize.height);
	if (v && n > 0 && n < (int)sizeof(text))
		snprintf(text + n, sizeof(text) - n, ", camera (%.1f, %.1f, %.1f) angle %.1f pitch %d", v->x / 65536.0,
			v->y / 65536.0, v->z / 65536.0, v->angle * (360.0 / 4294967296.0), ViewScreen().pitch);
	else if (n > 0 && n < (int)sizeof(text))
		snprintf(text + n, sizeof(text) - n, ", no 3D view");
	DiagFrameInfo(slot, text);
}

// The modern frame follows the window unless -rtsize fixed it; the targets cap it.
VkExtent2D RenderSize()
{
	if (!s.modern)
		return { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT };
	VkExtent2D size = s.fixedSize.width ? s.fixedSize : swap.extent;
	if (!size.width || !size.height)
		size = s.renderSize.width ? s.renderSize : VkExtent2D{ RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT };
	const VkExtent2D max = ViewMaxSize();
	if (size.width > max.width || size.height > max.height)
	{
		// Shrunk to fit, its shape kept.
		const double k = std::min((double)max.width / size.width, (double)max.height / size.height);
		size = { std::max(1u, (uint32_t)(size.width * k)), std::max(1u, (uint32_t)(size.height * k)) };
	}
	return size;
}

void RecordPalettePass(VkCommandBuffer cmd, const Image &target, const PalettePush &push)
{
	PassScope pass(cmd, "palette");
	// The previous frame's present, composite or a readback may still read the image.
	ImageBarrier(cmd, target.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.palettePipeline);
	Push(cmd, push);
	vkCmdDispatch(cmd, (push.canvasWidth + 7) / 8, RT_SCREEN_HEIGHT / 8, 1);
	ImageBarrier(cmd, target.image,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

// Everything before present: the image present draws and the corner of it that holds the frame.
Shown RecordFrame(VkCommandBuffer cmd, const uint8_t *screen, const uint32_t *palette)
{
	const VkDeviceAddress screenAddress = s.upload.Push(screen, kScreenPixels);
	const VkDeviceAddress paletteAddress = s.upload.Push(palette, 256 * sizeof(uint32_t));
	const VkDeviceAddress maskAddress = s.masked ? s.upload.Push(s.mask.data(), kScreenPixels) : 0;
	const Layout layout = MakeLayout(RenderSize());
	s.renderSize = layout.size;

	PalettePush pp = {};
	pp.screen = screenAddress;
	pp.palette = paletteAddress;
	pp.mask = maskAddress;

	if (!ctx.rayTracing)
	{
		// The game drew all of it, melt included.
		pp.mask = 0;
		pp.dstImage = s.screen.imageSlot;
		pp.canvasWidth = RT_SCREEN_WIDTH;
		RecordPalettePass(cmd, s.screen, pp);
		StatsMark(cmd, s.frame, "palette");
		s.lastMasked = s.lastTraced = false;
		return { &s.screen, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT }, true };
	}

	if (s.melting)
	{
		// The menu over the melt: the mask marks only what M_Drawer drew.
		Image &canvas = s.modern ? s.canvas : s.screen;
		pp.dstImage = canvas.imageSlot;
		pp.canvasX0 = s.modern ? kCanvasX0 : 0;
		pp.canvasWidth = canvas.extent.width;
		RecordPalettePass(cmd, canvas, pp);
		StatsMark(cmd, s.frame, "palette");
		CompositeInput in;
		in.layout = layout;
		in.canvas = &canvas;
		in.canvasX0 = (float)pp.canvasX0;
		in.melt = s.upload.Push(s.melt, sizeof(s.melt));
		CompositeRecord(cmd, in);
		StatsMark(cmd, s.frame, "composite");
		s.lastMasked = maskAddress != 0;
		s.lastTraced = false;
		return { &ViewComposed(), layout.size, !s.modern };
	}

	if (!s.modern)
	{
		const WorldOutput view = WorldRecord(cmd, s.upload, s.frame, true);
		if (view.indices)
			FaultRecord(cmd, WorldTic());
		StatsMark(cmd, s.frame, "world");
		pp.view = view.indices;
		pp.mask = view.mask;
		pp.dstImage = s.screen.imageSlot;
		pp.viewX = view.x;
		pp.viewY = view.y;
		pp.viewW = view.width;
		pp.viewH = view.height;
		pp.canvasWidth = RT_SCREEN_WIDTH;
		RecordPalettePass(cmd, s.screen, pp);
		StatsMark(cmd, s.frame, "palette");
		s.lastMasked = view.mask != 0;
		s.lastTraced = view.indices != 0;
		return { &s.screen, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT }, true };
	}

	auto start = std::chrono::steady_clock::now();
	ViewPrepare(layout);
	const WorldOutput world = WorldRecord(cmd, s.upload, s.frame, false);
	if (world.frame)
		FaultRecord(cmd, WorldTic());
	StatsMark(cmd, s.frame, "world");
	StatsCpu("cpu world", Ms(start));
	start = std::chrono::steady_clock::now();
	const bool view = ViewRecord(cmd, s.upload, world, paletteAddress, layout, s.frame, ++s.recorded);
	StatsMark(cmd, s.frame, "view");
	StatsCpu("cpu view", Ms(start));

	// Beside the 4:3 area: id's border where it frames the view, else beside the status bar.
	const rt_screen_t &scr = ViewScreen();
	const uint32_t flat = WorldFlatTexture(scr.borderflat);
	pp.sides = flat == UINT32_MAX ? RT_SIDES_NONE
		: scr.bordered ? RT_SIDES_FLAT : scr.statusbar ? RT_SIDES_STATUSBAR : RT_SIDES_NONE;
	pp.flatTexture = flat == UINT32_MAX ? 0 : flat;
	pp.dstImage = s.canvas.imageSlot;
	pp.canvasX0 = kCanvasX0;
	pp.canvasWidth = kCanvasWidth;
	RecordPalettePass(cmd, s.canvas, pp);
	StatsMark(cmd, s.frame, "palette");
	CompositeInput in;
	in.layout = layout;
	in.canvas = &s.canvas;
	in.canvasX0 = (float)kCanvasX0;
	in.view = view;
	CompositeRecord(cmd, in);
	StatsMark(cmd, s.frame, "composite");
	s.lastMasked = maskAddress != 0;
	s.lastTraced = false;
	return { &ViewComposed(), layout.size, false };
}

// The target is cleared black and the frame drawn in its middle at its shape; at 4:3 with
// I_Blit's integer rectangle, so the bars match the GDI path pixel for pixel.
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

	const int sw = (int)source.size.width, sh = (int)source.size.height;
	const int64_t aw = source.crt ? 4 : sw, ah = source.crt ? 3 : sh;
	const int cw = (int)extent.width, ch = (int)extent.height;
	int w = cw, h = (int)(cw * ah / aw);
	if (cw * ah > ch * aw)
	{
		h = ch;
		w = (int)(ch * aw / ah);
	}
	if (w > 0 && h > 0 && sw > 0 && sh > 0)
	{
		const int x = (cw - w) / 2, y = (ch - h) / 2;
		const VkViewport viewport = { (float)x, (float)y, (float)w, (float)h, 0.0f, 1.0f };
		const VkRect2D scissor = { { x, y }, { (uint32_t)w, (uint32_t)h } };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.presentPipeline);
		PresentPush push = {};
		push.srcSize = { (float)sw, (float)sh };
		push.prescale = { (float)std::max(1, w / sw), (float)std::max(1, h / sh) };
		push.srcTexture = source.image->textureSlot;
		push.srcScale = { (float)sw / source.image->extent.width, (float)sh / source.image->extent.height };
		Push(cmd, push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	vkCmdEndRendering(cmd);
}

// A corner of an RGBA8 image, read back to the host.
bool ReadImage(const Image &img, VkOffset2D offset, VkExtent2D size, uint8_t *rgba)
{
	Buffer readback;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	bool ok = false;
	if (CreateBuffer(readback, (VkDeviceSize)size.width * size.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			Memory::Readback, "readback.image"))
		cmd = BeginOneShot();
	if (cmd)
	{
		PassScope pass(cmd, "readback.image");
		ImageBarrier(cmd, img.image,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		VkBufferImageCopy region = {};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageOffset = { offset.x, offset.y, 0 };
		region.imageExtent = { size.width, size.height, 1 };
		vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		vmaInvalidateAllocation(ctx.allocator, readback.allocation, 0, VK_WHOLE_SIZE);
		memcpy(rgba, readback.mapped, (size_t)size.width * size.height * 4);
	}
	DestroyBuffer(readback);
	return ok;
}

// -rtcheck: the GPU's palette pass against the same lookup on the CPU (the classic view's traced
// indices as palette_cs composes them, transparent where the modern view or the melt shows),
// then the presented frame through RT_ReadLastFrame into rtcheck.png.
void RunCheck(const uint8_t *screen, const uint32_t *palette)
{
	std::vector<uint8_t> image(kScreenPixels * 4), indices(kScreenPixels);
	const bool canvas = s.modern;
	const Image &img = canvas ? s.canvas : s.screen;
	const VkOffset2D at = { canvas ? (int32_t)kCanvasX0 : 0, 0 };
	bool ok = ReadImage(img, at, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT }, image.data());
	if (ok && s.lastTraced)
		ok = WorldComposite(screen, indices.data());
	else
		memcpy(indices.data(), screen, kScreenPixels);
	if (ok)
	{
		uint32_t match = 0;
		for (uint32_t i = 0; i < kScreenPixels; i++)
		{
			const bool clear = s.lastMasked && !s.lastTraced && !s.mask[i];
			const uint32_t rgb = clear ? 0 : palette[indices[i]];
			const uint8_t *p = &image[i * 4];
			match += p[0] == ((rgb >> 16) & 0xff) && p[1] == ((rgb >> 8) & 0xff)
				&& p[2] == (rgb & 0xff) && p[3] == (clear ? 0 : 0xff);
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

// One frame through the slot's command buffer: presented, or (keep) only kept as the melt's
// end frame.
void RunFrame(const uint8_t *screen, const uint32_t *palette, bool keep)
{
	static std::chrono::steady_clock::time_point last;
	const auto start = std::chrono::steady_clock::now();
	if (!s.ready || s.failed || (!keep && s.minimized))
		return;
	if (!keep && s.presented)
		StatsCpu("cpu outside", std::chrono::duration<double, std::milli>(start - last).count());
	if (!keep && s.resize)
	{
		const SwapStatus status = RecreateSwapchain();
		if (status == SwapStatus::Failed)
			return Fail();
		if (status == SwapStatus::Empty)
			return;
		s.resize = false;
	}

	Frame &f = s.frames[s.frame];
	const auto wait = std::chrono::steady_clock::now();
	if (!WaitFence(f.fence, s.frame, "a frame"))
		return Fail();
	StatsCpu("cpu fence wait", Ms(wait));
	DiagCollectChecks(s.frame);
	if (DiagReportPath())
		return Fail();

	uint32_t index = 0;
	if (!keep)
	{
		const auto acquire = std::chrono::steady_clock::now();
		VkResult r = vkAcquireNextImageKHR(ctx.device, swap.swapchain, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &index);
		StatsCpu("cpu acquire", Ms(acquire));
		if (r == VK_ERROR_OUT_OF_DATE_KHR)
		{
			s.resize = true;
			return;
		}
		if (r == VK_SUBOPTIMAL_KHR)
			s.resize = true;	// the semaphore is signalled: present this image, rebuild after
		else if (!Check(r, "vkAcquireNextImageKHR"))
			return Fail();
	}
	vkResetFences(ctx.device, 1, &f.fence);
	const auto recording = std::chrono::steady_clock::now();
	WorldBeginFrame(s.frame);
	s.upload.BeginFrame(s.frame);

	vkResetCommandPool(ctx.device, f.pool, 0);
	VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(f.cmd, &begin);
	DiagCommandsBegin(f.cmd, s.frame, &s.upload);
	BindGlobals(f.cmd);
	StatsBeginFrame(f.cmd, s.frame);
	s.shown = RecordFrame(f.cmd, screen, palette);
	if (s.nrdTest && NrdTestRecord(f.cmd, s.frame, s.shown.image))
		s.shown = { s.shown.image, s.shown.image->extent, true };

	if (keep)
		ViewKeepWipeFrame(f.cmd, *s.shown.image, s.shown.size, true);
	else
	{
		PassScope pass(f.cmd, "present");
		const VkImage target = swap.images[index];
		ImageBarrier(f.cmd, target,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		RecordPresentPass(f.cmd, swap.views[index], swap.extent, s.shown);
		ImageBarrier(f.cmd, target,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	}
	StatsMark(f.cmd, s.frame, keep ? "keep" : "present");
	GpuLimits limits = {};
	WorldLimits(limits);
	ThingsLimits(limits);
	limits.textureSlots = ctx.nextTextureSlot;
	limits.imageSlots = ctx.nextImageSlot;
	DiagCommandsEnd(f.cmd, &s.upload, &limits);
	DescribeFrame(s.frame, keep);
	if (!Check(vkEndCommandBuffer(f.cmd), "vkEndCommandBuffer"))
		return Fail();
	s.upload.Flush();
	StatsCpu("cpu record", Ms(recording));

	VkSemaphoreSubmitInfo wait2 = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	wait2.semaphore = f.acquired;
	wait2.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	VkSemaphoreSubmitInfo signal = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	signal.semaphore = keep ? VK_NULL_HANDLE : swap.presentReady[index];
	signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkCommandBufferSubmitInfo buffer = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	buffer.commandBuffer = f.cmd;
	VkSubmitInfo2 submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submit.waitSemaphoreInfoCount = keep ? 0 : 1;
	submit.pWaitSemaphoreInfos = &wait2;
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &buffer;
	submit.signalSemaphoreInfoCount = keep ? 0 : 1;
	submit.pSignalSemaphoreInfos = &signal;
	const auto queued = std::chrono::steady_clock::now();
	if (!Check(vkQueueSubmit2(ctx.queue, 1, &submit, f.fence), "vkQueueSubmit2"))
		return Fail();
	DiagSubmitted(s.frame, f.fence);
	StatsCpu("cpu submit", Ms(queued));
	WorldAfterSubmit(f.fence, palette);
	s.frame = (s.frame + 1) % kFramesInFlight;
	if (keep)
		return;

	VkPresentInfoKHR present = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	present.waitSemaphoreCount = 1;
	present.pWaitSemaphores = &swap.presentReady[index];
	present.swapchainCount = 1;
	present.pSwapchains = &swap.swapchain;
	present.pImageIndices = &index;
	const auto presenting = std::chrono::steady_clock::now();
	const VkResult r = vkQueuePresentKHR(ctx.queue, &present);
	StatsCpu("cpu present", Ms(presenting));
	if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
		s.resize = true;
	else if (!Check(r, "vkQueuePresentKHR"))
		return Fail();

	s.lastExtent = swap.extent;
	StatsCpu("cpu frame", Ms(start));
	last = std::chrono::steady_clock::now();
	if (++s.presented == kCheckFrame && s.check)
		RunCheck(screen, palette);
	if (s.nrdTest)
		NrdTestAfterFrame();
}

}

void RT_SetRenderSize(int width, int height, int maxwidth, int maxheight)
{
	if (s.ready)
		return;
	s.fixedSize = { (uint32_t)std::max(width, 0), (uint32_t)std::max(height, 0) };
	if (!s.fixedSize.width || !s.fixedSize.height)
		s.fixedSize = {};
	s.maxSize = { (uint32_t)std::max(maxwidth, 0), (uint32_t)std::max(maxheight, 0) };
	if (!s.maxSize.width || !s.maxSize.height)
		s.maxSize = {};
}

void RT_SetArgs(int argc, char **argv)
{
	g_argc = argc;
	g_argv = argv;
}

int RT_LoadVulkan(void)
{
	return LoadVulkan() ? 1 : 0;
}

int RT_Init(void *window, int flags)
{
	if (s.ready)
		return 1;

	s.compare = (flags & RT_INIT_COMPARE) != 0;
	s.modern = !(flags & (RT_INIT_CLASSIC | RT_INIT_COMPARE | RT_INIT_NRDTEST));
	DebugOptions &o = ctx.options;
	o.validation = (flags & RT_INIT_DEBUG) != 0;
	o.gpuav = o.validation && (flags & RT_INIT_GPUAV);
	o.printf = o.validation && (flags & RT_INIT_PRINTF);
	o.robust = (flags & RT_INIT_ROBUST) != 0;
	o.checks = o.checks || (flags & (RT_INIT_CHECKS | RT_INIT_DEBUG));
	o.breadcrumbs = !(flags & RT_INIT_NOBREADCRUMBS);
	o.shaderStats = (flags & RT_INIT_STATS) != 0;
	bool ok = CreateInstance(flags & RT_INIT_DEBUG) && CreateSurface(window) && CreateDevice(swap.surface);
	// Without ray tracing the views are the software renderer's: the frame is the screen alone.
	s.modern = s.modern && ctx.rayTracing;
	s.compare = s.compare && ctx.rayTracing;
	if (!ok
		|| !ChooseSurfaceFormat(flags & RT_INIT_NOVSYNC)
		|| !CreateBindless()
		|| !StatsCreate((flags & RT_INIT_STATS) != 0)
		|| !CreateResources()
		|| RecreateSwapchain() == SwapStatus::Failed)
	{
		Destroy();
		return 0;
	}
	s.resize = !swap.swapchain;
	s.check = (flags & RT_INIT_CHECK) != 0;
	s.ready = true;
	NrdAllow(ctx.rayTracing && !(flags & RT_INIT_NONRD));
	if (s.modern)
		PathCreate(ViewMaxSize());
	if (flags & RT_INIT_NRDTEST)
	{
		s.nrdTest = NrdTestInit();
		s.testFailed = !s.nrdTest;
	}

	const uint32_t api = ctx.properties.apiVersion;
	printf("RT_Init: %s, %s %s, Vulkan %u.%u.%u, %s, %s view\n", ctx.properties.deviceName,
		ctx.driver.driverName, ctx.driver.driverInfo,
		VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api),
		PresentModeName(swap.presentMode), !ctx.rayTracing ? "no 3D" : !s.modern ? "classic" : PathOn()
		? "modern, path-traced" : "modern");
	printf("RT_Init: crash diagnostics: breadcrumbs %s, device fault %s, binding reports %s, shader checks %s%s\n",
		!o.breadcrumbs ? "off" : !ctx.bufferMarker ? "unavailable" : ctx.coherentMemory ? "on (device-coherent)" : "on",
		ctx.deviceFault ? "on" : "unavailable", ctx.bindingReport ? "on" : "unavailable", DiagChecks() ? "on" : "off",
		ctx.robust ? ", robustness2 on" : "");
	fflush(stdout);
	return 1;
}

int RT_CanTrace(void)
{
	return s.ready && ctx.rayTracing;
}

void RT_Resize(int width, int height)
{
	s.minimized = width <= 0 || height <= 0;
	s.resize = true;
	swap.windowSize = { (uint32_t)std::max(width, 0), (uint32_t)std::max(height, 0) };
}

void RT_PresentScreen(const uint8_t *screen, const uint32_t *palette)
{
	s.lastScreen = screen;
	s.lastPalette = palette;
	RunFrame(screen, palette, false);
}

void RT_WipeStart(void)
{
	if (!s.ready || s.failed || !s.shown.image || !ctx.rayTracing)
		return;
	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return Fail();
	DiagFrameInfo(kOneShotSlot, "the melt's start frame (RT_WipeStart)");
	ViewKeepWipeFrame(cmd, *s.shown.image, s.shown.size, false);
	if (!EndOneShot(cmd))
		Fail();
}

void RT_WipeEnd(const uint8_t *screen, const uint32_t *palette)
{
	// Not a frame -rtcompare counts: the classic melt never traced either.
	WorldSkipCompare();
	RunFrame(screen, palette, true);
}

void RT_SetMelt(const int32_t *columns)
{
	s.melting = columns != nullptr;
	if (columns)
		memcpy(s.melt, columns, sizeof(s.melt));
}

int RT_TestResult(void)
{
	return s.testFailed ? -1 : s.nrdTest ? NrdTestResult() : 0;
}

int RT_ReadLastFrame(void *rgba, int maxbytes, int *width, int *height)
{
	if (!s.ready || s.failed || !s.lastExtent.width || !s.shown.image)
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
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "readback.frame")
		&& CreateBuffer(readback, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, "readback.frame"))
		cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "readback.frame");
		BindGlobals(cmd);
		ImageBarrier(cmd, s.shown.image->image,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		ImageBarrier(cmd, target.image,
			VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		RecordPresentPass(cmd, target.view, extent, s.shown);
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
		pass.End();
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

int RT_ReadFrame(void *rgba, int maxbytes, int *width, int *height)
{
	if (!s.ready || s.failed || !s.presented || !s.shown.image)
		return 0;
	const VkExtent2D size = s.shown.size;
	if (width)
		*width = (int)size.width;
	if (height)
		*height = (int)size.height;
	const VkDeviceSize bytes = (VkDeviceSize)size.width * size.height * 4;
	if (!rgba || maxbytes < 0 || (VkDeviceSize)maxbytes < bytes)
		return 0;
	return ReadImage(*s.shown.image, { 0, 0 }, size, (uint8_t *)rgba) ? (int)bytes : 0;
}

namespace
{

// Mean linear luminance of the last frame recorded; the frame's palette is display-referred.
double FrameLuminance(std::vector<uint8_t> &rgba)
{
	vkQueueWaitIdle(ctx.queue);
	const VkExtent2D size = s.shown.size;
	rgba.resize((size_t)size.width * size.height * 4);
	if (!s.shown.image || !ReadImage(*s.shown.image, { 0, 0 }, size, rgba.data()))
		return -1.0;
	static float linear[256];
	if (linear[255] == 0.0f)
		for (int i = 0; i < 256; i++)
			linear[i] = powf(i / 255.0f, 2.2f);
	double sum = 0.0;
	for (size_t i = 0; i < rgba.size(); i += 4)
		sum += 0.2126 * linear[rgba[i]] + 0.7152 * linear[rgba[i + 1]] + 0.0722 * linear[rgba[i + 2]];
	return sum / ((double)size.width * size.height);
}

}

void RT_Calibrate(const rt_frame_t *frame, const rt_probe_t *probes, int count)
{
	if (!s.ready || s.failed || !s.modern || !PathOn() || !frame || !s.lastScreen)
	{
		printf("RT calib: needs the modern view with -rtlight path\n");
		return;
	}
	// The weapon is the same in both lightings: left out, it would only pull the ratio to 1.
	rt_frame_t f = *frame;
	rt_things_t things = {};
	if (frame->things)
	{
		things = *frame->things;
		things.psprites[0].lump = things.psprites[1].lump = -1;
		f.things = &things;
	}
	struct Result { double ratio; int sector, light; };
	std::vector<Result> results;
	std::vector<uint8_t> rgba;
	int dark = 0;
	const auto start = std::chrono::steady_clock::now();
	for (int i = 0; i < count; i++)
	{
		double sum[2] = {};
		for (int k = 0; k < 8; k++)
		{
			f.view.x = probes[i].x;
			f.view.y = probes[i].y;
			f.view.z = probes[i].z;
			f.view.angle = (uint32_t)k << 29;
			for (int m = 0; m < 2; m++)
			{
				WorldSetFrame(&f);
				PathCalibrating(m ? PathCalibration::Path : PathCalibration::Classic);
				RunFrame(s.lastScreen, s.lastPalette, true);
				sum[m] += std::max(FrameLuminance(rgba), 0.0);
			}
		}
		const int light = frame->sectors[probes[i].sector].lightlevel;
		if (sum[0] < 8 * 1e-4)
			dark++;
		else
			results.push_back({ sum[1] / sum[0], probes[i].sector, light });
	}
	PathCalibrating(PathCalibration::Off);
	WorldSetFrame(frame);
	if (results.empty())
	{
		printf("RT calib: no probe to compare (%d of %d are black in classic)\n", dark, count);
		return;
	}
	std::vector<Result> sorted = results;
	std::sort(sorted.begin(), sorted.end(), [](const Result &a, const Result &b) { return a.ratio < b.ratio; });
	auto at = [&](double q) { return sorted[std::min(sorted.size() - 1, (size_t)(q * (sorted.size() - 1) + 0.5))].ratio; };
	printf("RT calib: %zu sectors, path / classic brightness: median %.2f, p10 %.2f, p90 %.2f "
		"(%d black in classic; %.1f s)\n", sorted.size(), at(0.5), at(0.1), at(0.9), dark, Ms(start) / 1000.0);
	// The outliers: a factor of 2 from the median, the darkest and brightest few.
	const double median = at(0.5);
	int shown = 0;
	for (const Result &r : sorted)
		if (r.ratio < median / 2 && shown++ < 8)
			printf("RT calib:   dark   sector %d (light %d): %.2f\n", r.sector, r.light, r.ratio);
	shown = 0;
	for (auto it = sorted.rbegin(); it != sorted.rend(); ++it)
		if (it->ratio > median * 2 && shown++ < 8)
			printf("RT calib:   bright sector %d (light %d): %.2f\n", it->sector, it->light, it->ratio);
	// Per light level, the sectors' median: where the fill curve leans.
	for (int light = 0; light < 256; light += 16)
	{
		std::vector<double> band;
		for (const Result &r : results)
			if (r.light >= light && r.light < light + 16)
				band.push_back(r.ratio);
		if (band.empty())
			continue;
		std::sort(band.begin(), band.end());
		printf("RT calib:   light %3d-%3d: %2zu sectors, median %.2f\n", light, light + 15, band.size(), band[band.size() / 2]);
	}
}

int RT_Active(void)
{
	return s.ready && !s.failed;
}

void RT_LoadResources(const rt_resources_t *resources)
{
	if (s.ready && !s.failed && ctx.rayTracing)
	{
		WorldLoadResources(*resources);
		PathLoadResources(*resources);
		VoxelLoadResources(*resources);
	}
}

void RT_LoadSprites(const rt_sprites_t *sprites)
{
	if (s.ready && !s.failed && ctx.rayTracing)
	{
		ThingsLoadSprites(*sprites);
		PathLoadSprites(*sprites);
		if (s.modern)
			VoxelLoadSprites(*sprites);
	}
}

void RT_SetLevelFrames(const int32_t *frames, int32_t count)
{
	if (s.ready && !s.failed && s.modern)
		VoxelSetLevelFrames(frames, count, WorldMapName());
}

void RT_LoadLevel(const rt_level_t *level)
{
	if (s.ready && !s.failed && ctx.rayTracing)
	{
		WorldLoadLevel(*level);
		PathLevelLoaded();
	}
}

void RT_SetFrame(const rt_frame_t *frame)
{
	if (s.ready && !s.failed && ctx.rayTracing)
		WorldSetFrame(frame);
}

void RT_SetScreenMask(const uint8_t *mask)
{
	if (!s.ready || s.failed)
		return;
	s.masked = mask != nullptr;
	if (mask)
		s.mask.assign(mask, mask + kScreenPixels);
	WorldSetScreenMask(mask);
}

void RT_SetScreen(const rt_screen_t *screen)
{
	if (s.ready && !s.failed && screen)
		ViewSetScreen(*screen);
}

void RT_Shutdown(void)
{
	if (!ctx.instance)
		return;
	const bool debug = ctx.debug;
	if (debug)
		printf("RT_Shutdown: %u validation messages\n", ctx.messages);
	// After a crash the process ends: waiting for a GPU that may never finish would hang it.
	if (ctx.lost)
	{
		fflush(stdout);
		return;
	}
	if (s.ready)
	{
		WorldReport();
		PathReport();
		StatsReport();
		DiagReport();
	}
	Destroy();
	VoxelShutdown();
	fflush(stdout);
}

int RT_SetFault(const char *mode, int tic)
{
	return !s.ready && mode && FaultSet(mode, tic) ? 1 : 0;
}

const char *RT_CrashReport(void)
{
	return DiagReportPath();
}

void RT_GetView(int *modern, int *width, int *height)
{
	if (modern)
		*modern = s.modern;
	if (width)
		*width = (int)s.renderSize.width;
	if (height)
		*height = (int)s.renderSize.height;
}
