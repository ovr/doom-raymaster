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
// The path tracer's lights take up to 5.5 MB of it, their grid about as much.
// WebGPU's ring lies in the heap three times, and once more on the host.
#ifdef RT_WGPU
constexpr VkDeviceSize kUploadBytesPerFrame = 12 << 20;
#else
constexpr VkDeviceSize kUploadBytesPerFrame = 16 << 20;
#endif
constexpr uint32_t kScreenPixels = RT_SCREEN_WIDTH * RT_SCREEN_HEIGHT;
// The modern canvas: 320-space x from -352 to 672, as wide as a 4.27:1 window needs.
constexpr uint32_t kCanvasWidth = 1024;
constexpr uint32_t kCanvasX0 = 352;

struct State
{
	bool ready = false;
	bool failed = false;
	bool check = false;
	bool compare = false;
	bool modern = false;
	bool resize = false;
	bool minimized = false;

	uint32_t frame = 0;
	uint64_t presented = 0;
	uint64_t recorded = 0;	// frames recorded with a 3D view: the path tracer's history needs them in a row
	VkExtent2D lastExtent = {};
	VkExtent2D fixedSize = {}, maxSize = {}, renderSize = {};
	float scale = 1.0f;		// -rtscale: the window's share a following render size takes
	uint32_t maxPixels = 0;		// and the most pixels it has; 0: no limit

	UploadRing upload;
	Image screen;	// classic: the frame; modern: unused
	Image canvas;	// modern: the 2D layer, kCanvasWidth x 200
	Shown shown;	// what present drew last
	const uint8_t *lastScreen = nullptr;	// the game's, for -rtcalib's frames
	const uint32_t *lastPalette = nullptr;
	Pipeline palettePipeline = nullptr;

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

bool CreateTarget(Image &img, VkExtent2D extent, VkImageUsageFlags shown, const char *name)
{
	return CreateImage(img, VK_FORMAT_R8G8B8A8_UNORM, extent,
			VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | shown, name)
		&& BindImage(img) && BindTexture(img, VK_IMAGE_LAYOUT_GENERAL);
}

// A render size that follows the window, less by -rtscale and within the pixel budget.
VkExtent2D Scaled(VkExtent2D size)
{
	double k = s.scale;
	if (s.maxPixels)
		k = std::min(k, std::sqrt((double)s.maxPixels / ((double)size.width * size.height)));
	if (k >= 1.0)
		return size;
	return { std::max(64u, (uint32_t)std::lround(size.width * k)), std::max(64u, (uint32_t)std::lround(size.height * k)) };
}

// The largest render size, which the targets are made at: the monitor's scaled, or -rtsize's.
VkExtent2D LargestSize()
{
	VkExtent2D max = Scaled(s.maxSize.width ? s.maxSize : VkExtent2D{ 3840, 2160 });
	max.width = std::max(max.width, s.fixedSize.width);
	max.height = std::max(max.height, s.fixedSize.height);
	return max;
}

// The view and the melt's two frames, then the path tracer's.
uint32_t TargetBytesPerPixel()
{
	return 12 + (s.modern ? PathBytesPerPixel() : 0);
}

bool CreateResources()
{
	if (!s.upload.Create(kUploadBytesPerFrame)
		|| !CreateTarget(s.screen, { RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT }, kImageShown, "screen")
		|| (s.modern && !CreateTarget(s.canvas, { kCanvasWidth, RT_SCREEN_HEIGHT }, 0, "canvas")))
		return false;

	// The screen and the canvas live in GENERAL: the palette pass writes them, present or the
	// composite samples them.
	Cmd cmd = BeginOneShot();
	if (!cmd)
		return false;
	for (Image *img : { &s.screen, &s.canvas })
		if (*img)
			ImageBarrier(cmd, *img,
				VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
				VK_IMAGE_LAYOUT_GENERAL);
	if (!EndOneShot(cmd))
		return false;

	const VkExtent2D max = HeapFitTargets(LargestSize(), TargetBytesPerPixel());
	s.palettePipeline = CreateComputePipeline(RT_SPIRV(palette_cs));
	return s.palettePipeline
		&& (!RayTracing() || (WorldCreate(s.compare, s.modern) && ViewCreate(s.modern, max) && FaultCreate()));
}

void DestroyResources()
{
	if (!DeviceReady())
		return;
	WaitIdle("RT_Shutdown");
	VoxelGpuDestroy();
	StatsDestroy();
	PathDestroy();
	ViewDestroy();
	WorldDestroy();
	SoftReport();
	SoftShutdown();
	DestroyPipeline(s.palettePipeline);
	DestroyImage(s.screen);
	DestroyImage(s.canvas);
	s.upload.Destroy();
}

void Destroy()
{
	NrdTestShutdown();
	NrdShutdown();
	DestroyResources();
	DeviceShutdown();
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
		!RayTracing() ? "no" : !s.modern ? "classic" : PathOn() ? "path-traced modern" : "modern",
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
	VkExtent2D size = s.fixedSize.width ? s.fixedSize : TargetExtent();
	if (!size.width || !size.height)
		size = s.renderSize.width ? s.renderSize : VkExtent2D{ RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT };
	else if (!s.fixedSize.width)
		size = Scaled(size);
	const VkExtent2D max = ViewMaxSize();
	if (size.width > max.width || size.height > max.height)
	{
		// Shrunk to fit, its shape kept.
		const double k = std::min((double)max.width / size.width, (double)max.height / size.height);
		size = { std::max(1u, (uint32_t)(size.width * k)), std::max(1u, (uint32_t)(size.height * k)) };
	}
	return size;
}

void RecordPalettePass(Cmd cmd, const Image &target, const PalettePush &push)
{
	PassScope pass(cmd, "palette");
	// The previous frame's present, composite or a readback may still read the image.
	ImageBarrier(cmd, target,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	BindPipeline(cmd, s.palettePipeline);
	BindTarget(cmd, target);
	Push(cmd, push);
	Dispatch(cmd, (push.canvasWidth + 7) / 8, RT_SCREEN_HEIGHT / 8, 1);
	ImageBarrier(cmd, target,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

// Everything before present: the image present draws and the corner of it that holds the frame.
Shown RecordFrame(Cmd cmd, const uint8_t *screen, const uint32_t *palette)
{
	const VkDeviceAddress screenAddress = s.upload.Push(screen, kScreenPixels);
	const VkDeviceAddress paletteAddress = s.upload.Push(palette, 256 * sizeof(uint32_t));
	const VkDeviceAddress maskAddress = s.masked ? s.upload.Push(s.mask.data(), kScreenPixels) : 0;
	const Layout layout = MakeLayout(RenderSize());
	s.renderSize = layout.size;

	PalettePush pp = {};
	pp.screen = (rt_addr)screenAddress;
	pp.palette = (rt_addr)paletteAddress;
	pp.mask = (rt_addr)maskAddress;

	if (!RayTracing())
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
		pp.view = (rt_addr)view.indices;
		pp.mask = (rt_addr)view.mask;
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

// A corner of an RGBA8 image, read back to the host.
bool ReadImage(const Image &img, VkOffset2D offset, VkExtent2D size, uint8_t *rgba)
{
	Buffer readback;
	Cmd cmd = nullptr;
	bool ok = false;
	if (CreateBuffer(readback, (VkDeviceSize)size.width * size.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			Memory::Readback, "readback.image"))
		cmd = BeginOneShot();
	if (cmd)
	{
		PassScope pass(cmd, "readback.image");
		ImageBarrier(cmd, img,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
		CopyImageToBuffer(cmd, img, offset, size, readback);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		InvalidateBuffer(readback);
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
		const TargetStatus status = RecreateTarget();
		if (status == TargetStatus::Failed)
			return Fail();
		if (status == TargetStatus::Empty)
			return;
		s.resize = false;
	}

	const auto wait = std::chrono::steady_clock::now();
	if (!WaitSlot(s.frame, "a frame"))
		return Fail();
	StatsCpu("cpu fence wait", Ms(wait));
	DiagCollectChecks(s.frame);
	if (DiagReportPath())
		return Fail();

	if (!keep)
	{
		const auto acquire = std::chrono::steady_clock::now();
		const TargetStatus status = AcquireTarget(s.frame);
		StatsCpu("cpu acquire", Ms(acquire));
		if (status == TargetStatus::Empty)
		{
			s.resize = true;
			return;
		}
		if (status == TargetStatus::Resize)
			s.resize = true;	// present this image, rebuild after
		else if (status == TargetStatus::Failed)
			return Fail();
	}
	const auto recording = std::chrono::steady_clock::now();
	WorldBeginFrame(s.frame);
	s.upload.BeginFrame(s.frame);
	SoftBeginFrame(s.frame);

	const Cmd cmd = BeginCommands(s.frame);
	DiagCommandsBegin(cmd, s.frame, &s.upload);
	BindGlobals(cmd);
	StatsBeginFrame(cmd, s.frame);
	s.shown = RecordFrame(cmd, screen, palette);
	if (s.nrdTest && NrdTestRecord(cmd, s.frame, s.shown.image))
		s.shown = { s.shown.image, s.shown.image->extent, true };

	if (keep)
		ViewKeepWipeFrame(cmd, *s.shown.image, s.shown.size, true);
	else
	{
		PassScope pass(cmd, "present");
		RecordPresent(cmd, s.shown);
	}
	StatsMark(cmd, s.frame, keep ? "keep" : "present");
	GpuLimits limits = {};
	WorldLimits(limits);
	ThingsLimits(limits);
	limits.textureSlots = TextureSlotsUsed();
	limits.imageSlots = ImageSlotsUsed();
	DiagCommandsEnd(cmd, &s.upload, &limits);
	DescribeFrame(s.frame, keep);
	if (!EndCommands(cmd))
		return Fail();
	s.upload.Flush();
	StatsCpu("cpu record", Ms(recording));

	const auto queued = std::chrono::steady_clock::now();
	if (!Submit(s.frame, cmd, !keep))
		return Fail();
	StatsCpu("cpu submit", Ms(queued));
	WorldAfterSubmit(s.frame, palette);
	s.frame = (s.frame + 1) % kFramesInFlight;
	if (keep)
		return;

	const auto presenting = std::chrono::steady_clock::now();
	const TargetStatus presented = Present();
	StatsCpu("cpu present", Ms(presenting));
	if (presented == TargetStatus::Resize)
		s.resize = true;
	else if (presented == TargetStatus::Failed)
		return Fail();

	s.lastExtent = TargetExtent();
	StatsCpu("cpu frame", Ms(start));
	last = std::chrono::steady_clock::now();
	if (++s.presented == kCheckFrame && s.check)
		RunCheck(screen, palette);
	if (s.nrdTest)
		NrdTestAfterFrame();
}

}

namespace rt {

int g_argc;
char **g_argv;

VkRect2D PresentRect(const Shown &shown, VkExtent2D target)
{
	const int sw = (int)shown.size.width, sh = (int)shown.size.height;
	const int64_t aw = shown.crt ? 4 : sw, ah = shown.crt ? 3 : sh;
	const int cw = (int)target.width, ch = (int)target.height;
	int w = cw, h = (int)(cw * ah / aw);
	if (cw * ah > ch * aw)
	{
		h = ch;
		w = (int)(ch * aw / ah);
	}
	if (w <= 0 || h <= 0 || sw <= 0 || sh <= 0)
		return {};
	return { { (cw - w) / 2, (ch - h) / 2 }, { (uint32_t)w, (uint32_t)h } };
}

PresentPush MakePresentPush(const Shown &shown, VkRect2D rect)
{
	const int sw = (int)shown.size.width, sh = (int)shown.size.height;
	const int w = (int)rect.extent.width, h = (int)rect.extent.height;
	PresentPush push = {};
	push.srcSize = { (float)sw, (float)sh };
	push.prescale = { (float)std::max(1, w / sw), (float)std::max(1, h / sh) };
	push.srcTexture = shown.image->textureSlot;
	push.srcScale = { (float)sw / shown.image->extent.width, (float)sh / shown.image->extent.height };
	return push;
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

void RT_SetRenderScale(float scale, int maxpixels)
{
	if (s.ready)
		return;
	s.scale = std::clamp(scale, 0.25f, 1.0f);
	s.maxPixels = (uint32_t)std::max(maxpixels, 0);
}

void RT_SetArgs(int argc, char **argv)
{
	g_argc = argc;
	g_argv = argv;
}

int RT_LoadBackend(void)
{
#ifdef RT_METAL
	return LoadBackend() ? 2 : 0;
#elif defined(RT_WGPU)
	return LoadBackend() ? 3 : 0;
#else
	return LoadBackend() ? 1 : 0;
#endif
}

int RT_Init(void *window, int flags)
{
	if (s.ready)
		return 1;

	// -rtsoft is the modern view's: the classic passes keep their ray queries.
	bool soft = (flags & RT_INIT_SOFT) != 0;
	if (soft && (flags & (RT_INIT_COMPARE | RT_INIT_NRDTEST)))
	{
		printf("RT_Init: -rtsoft does nothing with -rtcompare or -rtnrdtest\n");
		soft = false;
	}
#ifdef RT_METAL
	if (soft)
		printf("RT_Init: -rtsoft is not on Metal yet\n");
	soft = false;
#endif
#ifdef RT_WGPU
	if (flags & (RT_INIT_CLASSIC | RT_INIT_COMPARE | RT_INIT_NRDTEST))
		printf("RT_Init: WebGPU draws the modern view only: no -rtview classic, -rtcompare or -rtnrdtest\n");
	flags &= ~(RT_INIT_COMPARE | RT_INIT_NRDTEST);
	soft = true;
#endif
	if (soft)
		flags &= ~RT_INIT_CLASSIC;
	SetSoftTrace(soft);
	s.compare = (flags & RT_INIT_COMPARE) != 0;
	s.modern = !(flags & (RT_INIT_CLASSIC | RT_INIT_COMPARE | RT_INIT_NRDTEST));
	const VkExtent2D largest = LargestSize();
	HeapWantTargets((VkDeviceSize)((largest.width + 63) & ~63u) * largest.height * TargetBytesPerPixel());
	const bool ok = DeviceInit(window, flags);
	// Without ray tracing the views are the software renderer's: the frame is the screen alone.
	s.modern = s.modern && RayTracing();
	s.compare = s.compare && RayTracing();
	if (!ok)
	{
		s = State();
		return 0;
	}
	TargetStatus target = TargetStatus::Failed;
	if (!StatsCreate((flags & RT_INIT_STATS) != 0)
		|| !CreateResources()
		|| (target = RecreateTarget()) == TargetStatus::Failed)
	{
		Destroy();
		return 0;
	}
	s.resize = target != TargetStatus::Ok;
	s.check = (flags & RT_INIT_CHECK) != 0;
	s.ready = true;
	NrdAllow(RayTracing() && !(flags & RT_INIT_NONRD));
	if (s.modern)
		PathCreate(ViewMaxSize());
	if (flags & RT_INIT_NRDTEST)
	{
		s.nrdTest = NrdTestInit();
		s.testFailed = !s.nrdTest;
	}

	DevicePrintInfo(!RayTracing() ? "no 3D" : !s.modern ? "classic" : PathOn() ? "modern, path-traced" : "modern");
	if (SoftTrace() && s.modern)
		printf("RT_Init: %s: the view traces in software, BVHs and voxel grids built on the CPU\n",
			kSoftOnly ? "WebGPU" : "-rtsoft");
	fflush(stdout);
	return 1;
}

int RT_CanTrace(void)
{
	return s.ready && RayTracing();
}

int RT_ModernView(void)
{
	return s.ready && s.modern;
}

int RT_Compares(void)
{
	return s.ready && s.compare;
}

void RT_Resize(int width, int height)
{
	s.minimized = width <= 0 || height <= 0;
	s.resize = true;
	SetWindowSize((uint32_t)std::max(width, 0), (uint32_t)std::max(height, 0));
}

void RT_PresentScreen(const uint8_t *screen, const uint32_t *palette)
{
	s.lastScreen = screen;
	s.lastPalette = palette;
	RunFrame(screen, palette, false);
}

void RT_WipeStart(void)
{
	if (!s.ready || s.failed || !s.shown.image || !RayTracing())
		return;
	Cmd cmd = BeginOneShot();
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

	return ReadPresented(s.shown, extent, (uint8_t *)rgba) ? (int)bytes : 0;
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
	WaitIdle("RT_Calibrate");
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
	if (kSoftOnly)
	{
		printf("RT calib: -rtcalib is not on WebGPU\n");
		return;
	}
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
	if (s.ready && !s.failed && RayTracing())
	{
		WorldLoadResources(*resources);
		PathLoadResources(*resources);
		VoxelLoadResources(*resources);
	}
}

void RT_LoadSprites(const rt_sprites_t *sprites)
{
	if (s.ready && !s.failed && RayTracing())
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
	if (s.ready && !s.failed && RayTracing())
	{
		WorldLoadLevel(*level);
		PathLevelLoaded();
	}
}

void RT_SetFrame(const rt_frame_t *frame)
{
	if (s.ready && !s.failed && RayTracing())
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
	if (!DeviceReady())
		return;
	if (DeviceMessages() >= 0)
		printf("RT_Shutdown: %d validation messages\n", DeviceMessages());
	HeapReport("at quit");
	// After a crash the process ends: waiting for a GPU that may never finish would hang it.
	if (DeviceLost())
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
