// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The WebGPU backend's surface and frames (rt_local.h): the window's surface (its HWND, or the
// page's canvas), a command encoder per frame in flight, and present drawing the shown image into
// the surface's texture with present_vs/present_ps. A page shows the canvas when the wasm yields.

#include "rt_wgpu.h"
#include "rt_diag.h"
#include "../linuxdoom-1.10/rt_api.h"

#include "present_vs.h"
#include "present_ps.h"

#include <SDL3/SDL_video.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace rt {

namespace {

struct Frames
{
	WGPUSurface surface = nullptr;
	WGPUTextureFormat format = WGPUTextureFormat_Undefined;
	WGPUPresentMode mode = WGPUPresentMode_Fifo;
	WGPURenderPipeline present = nullptr;
	VkExtent2D windowSize = {}, extent = {};
	WGPUTexture target = nullptr;	// acquired, until presented
	uint32_t targetWaits = 0;	// wg.waits when it was
	bool vsync = true;
};

Frames fr;

WGPUSurface CreateSurface(void *window)
{
	WGPUSurfaceDescriptor d = WGPU_SURFACE_DESCRIPTOR_INIT;
	d.label = Str("window");
#ifdef __EMSCRIPTEN__
	// SDL's one window is the page's canvas, by this selector unless a hint named another.
	(void)window;
	WGPUEmscriptenSurfaceSourceCanvasHTMLSelector source = WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
	source.selector = Str("#canvas");
#elif defined(_WIN32)
	const SDL_PropertiesID props = SDL_GetWindowProperties((SDL_Window *)window);
	WGPUSurfaceSourceWindowsHWND source = WGPU_SURFACE_SOURCE_WINDOWS_HWND_INIT;
	source.hinstance = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER, nullptr);
	source.hwnd = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
	if (!source.hwnd)
		return nullptr;
#else
#error "rt on WebGPU makes its surface from a Windows window or a page's canvas"
#endif
	d.nextInChain = &source.chain;
	return wgpuInstanceCreateSurface(wg.instance, &d);
}

// The palette is display-referred: an 8-bit format that is not sRGB, as the Vulkan swapchain's.
bool ChooseFormat()
{
	WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
	if (wgpuSurfaceGetCapabilities(fr.surface, wg.adapter, &caps) != WGPUStatus_Success)
		return false;
	for (size_t i = 0; i < caps.formatCount && fr.format == WGPUTextureFormat_Undefined; i++)
		if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm || caps.formats[i] == WGPUTextureFormat_RGBA8Unorm)
			fr.format = caps.formats[i];
	fr.mode = WGPUPresentMode_Fifo;
#ifndef __EMSCRIPTEN__
	if (!fr.vsync)
		for (const WGPUPresentMode want : { WGPUPresentMode_Mailbox, WGPUPresentMode_Immediate })
			for (size_t i = 0; i < caps.presentModeCount; i++)
				if (caps.presentModes[i] == want)
					fr.mode = want;
#endif
	wgpuSurfaceCapabilitiesFreeMembers(caps);
	return fr.format != WGPUTextureFormat_Undefined;
}

bool CreatePresentPipeline()
{
	WgpuErrorScope();
	WGPUShaderModule vs = WgpuShader(g_present_vs, "present_vs");
	WGPUShaderModule ps = WgpuShader(g_present_ps, "present_ps");
	if (vs && ps)
	{
		WGPUColorTargetState color = WGPU_COLOR_TARGET_STATE_INIT;
		color.format = fr.format;
		WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
		fragment.module = ps;
		fragment.entryPoint = Str("main");
		fragment.targetCount = 1;
		fragment.targets = &color;
		WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		d.label = Str("present");
		d.layout = wg.presentPipelineLayout;
		d.vertex.module = vs;
		d.vertex.entryPoint = Str("main");
		d.fragment = &fragment;
		fr.present = wgpuDeviceCreateRenderPipeline(wg.device, &d);
	}
	if (vs)
		wgpuShaderModuleRelease(vs);
	if (ps)
		wgpuShaderModuleRelease(ps);
	const std::string error = WgpuErrorScopeEnd();
	if (!fr.present || !error.empty())
		printf("RT_Init: the present pipeline failed: %s\n", error.empty() ? "no reason given" : error.c_str());
	return fr.present && error.empty();
}

// The target is cleared black and the frame drawn in its middle (PresentRect).
void RecordPresentPass(Cmd cmd, WGPUTexture target, VkExtent2D extent, const Shown &source)
{
	EndPass(cmd);
	WGPUTextureView view = wgpuTextureCreateView(target, nullptr);
	WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
	color.view = view;
	color.loadOp = WGPULoadOp_Clear;
	color.storeOp = WGPUStoreOp_Store;
	color.clearValue = { 0.0, 0.0, 0.0, 1.0 };
	WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
	rp.label = Str("present");
	rp.colorAttachmentCount = 1;
	rp.colorAttachments = &color;
	WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(cmd->encoder, &rp);
	const VkRect2D rect = PresentRect(source, extent);
	const WGPUBindGroup group = source.image ? ShownGroup(*source.image) : nullptr;
	if (rect.extent.width && !group)
		printf("RT: present on WebGPU draws a kImageShown image only\n");
	else if (rect.extent.width)
	{
		const PresentPush push = MakePresentPush(source, rect);
		const uint32_t offset = PushSlot(cmd, &push, sizeof(push));
		if (offset != UINT32_MAX)
		{
			wgpuRenderPassEncoderSetViewport(pass, (float)rect.offset.x, (float)rect.offset.y, (float)rect.extent.width,
				(float)rect.extent.height, 0.0f, 1.0f);
			wgpuRenderPassEncoderSetScissorRect(pass, (uint32_t)rect.offset.x, (uint32_t)rect.offset.y,
				rect.extent.width, rect.extent.height);
			wgpuRenderPassEncoderSetPipeline(pass, fr.present);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 1, &offset);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
		}
	}
	wgpuRenderPassEncoderEnd(pass);
	wgpuRenderPassEncoderRelease(pass);
	wgpuTextureViewRelease(view);
}

void ReleaseTarget()
{
	if (fr.target)
		wgpuTextureRelease(fr.target);
	fr.target = nullptr;
}

}

bool DeviceInit(void *window, int flags)
{
	DebugOptions &o = wg.options;
	o.checks = o.checks || (flags & (RT_INIT_CHECKS | RT_INIT_DEBUG));
	o.breadcrumbs = false;
	if (flags & (RT_INIT_ROBUST | RT_INIT_GPUAV | RT_INIT_PRINTF))
		printf("RT_Init: -rtrobust and -rtdebug's modes are not on WebGPU: it validates every call and bounds "
			"every access itself (-rtdebug turns the shader checks on)\n");
	fr.vsync = !(flags & RT_INIT_NOVSYNC);
	if (!wg.device && !WgpuInit())
	{
		DeviceShutdown();
		return false;
	}
	if (!wg.heap && !WgpuCreateGlobals())
	{
		printf("RT_Init: the WebGPU heap, layouts or samplers failed\n");
		DeviceShutdown();
		return false;
	}
	// The backend's load made the device before the options were known: the checks' buffers now.
	if (!DiagInit())
	{
		printf("RT_Init: the shader checks' buffers failed\n");
		DeviceShutdown();
		return false;
	}
	fr.surface = CreateSurface(window);
	if (!fr.surface || !ChooseFormat())
	{
		printf("RT_Init: no WebGPU surface for the window, or none in BGRA8 or RGBA8\n");
		DeviceShutdown();
		return false;
	}
	int w = 0, h = 0;
	SDL_GetWindowSizeInPixels((SDL_Window *)window, &w, &h);
	fr.windowSize = { (uint32_t)std::max(w, 0), (uint32_t)std::max(h, 0) };
	if (!CreatePresentPipeline())
	{
		DeviceShutdown();
		return false;
	}
	return true;
}

void DeviceShutdown()
{
	if (wg.device && !wg.lost)
		WaitIdle("RT_Shutdown");
	ReleaseTarget();
	if (fr.present)
		wgpuRenderPipelineRelease(fr.present);
	if (fr.surface)
	{
		if (fr.extent.width)
			wgpuSurfaceUnconfigure(fr.surface);
		wgpuSurfaceRelease(fr.surface);
	}
	fr = Frames();
	WgpuShutdown();
}

void DevicePrintInfo(const char *view)
{
	printf("RT_Init: %s, WebGPU (%s), %s, %s view, traced in software, a heap of %.0f MB (the adapter's largest "
		"storage binding %.0f MB, buffer %.0f MB)\n", wg.adapterName.c_str(), wg.backendName.c_str(),
		fr.mode == WGPUPresentMode_Fifo ? "vsync" : "no vsync", view, wg.heapBytes / 1048576.0,
		wg.adapterBinding / 1048576.0, wg.adapterBuffer / 1048576.0);
	printf("RT_Init: crash diagnostics: WebGPU's errors, a lost device and hangs; shader checks %s\n",
		wg.options.checks ? "on" : "off (-rtchecks)");
}

void SetWindowSize(uint32_t width, uint32_t height)
{
	fr.windowSize = { width, height };
}

VkExtent2D TargetExtent()
{
	return fr.extent;
}

TargetStatus RecreateTarget()
{
	ReleaseTarget();
	if (!fr.windowSize.width || !fr.windowSize.height)
	{
		fr.extent = {};
		return TargetStatus::Empty;
	}
	fr.extent = fr.windowSize;
	WGPUSurfaceConfiguration c = WGPU_SURFACE_CONFIGURATION_INIT;
	c.device = wg.device;
	c.format = fr.format;
	c.usage = WGPUTextureUsage_RenderAttachment;
	c.width = fr.extent.width;
	c.height = fr.extent.height;
	c.alphaMode = WGPUCompositeAlphaMode_Opaque;
	c.presentMode = fr.mode;
	wgpuSurfaceConfigure(fr.surface, &c);
	return TargetStatus::Ok;
}

bool WaitSlot(uint32_t slot, const char *what)
{
	WgpuCmd &c = wg.frames[slot];
	if (!c.pending)
		return !wg.lost;
	c.pending = false;
	return WaitFuture(c.done, slot, what);
}

TargetStatus AcquireTarget(uint32_t)
{
	if (!fr.extent.width)
		return TargetStatus::Empty;
	ReleaseTarget();
	fr.targetWaits = wg.waits;
	WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
	wgpuSurfaceGetCurrentTexture(fr.surface, &st);
	switch (st.status)
	{
	case WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal:
		fr.target = st.texture;
		return TargetStatus::Ok;
	case WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal:
		fr.target = st.texture;
		return TargetStatus::Resize;	// present this one, configure again after
	case WGPUSurfaceGetCurrentTextureStatus_Timeout:
	case WGPUSurfaceGetCurrentTextureStatus_Outdated:
	case WGPUSurfaceGetCurrentTextureStatus_Lost:
		if (st.texture)
			wgpuTextureRelease(st.texture);
		return TargetStatus::Empty;	// the frame is skipped and the surface configured again
	default:
		printf("RT: the WebGPU surface gave no texture (status %d)\n", (int)st.status);
		return TargetStatus::Failed;
	}
}

Cmd BeginCommands(uint32_t slot)
{
	WgpuCmd &c = wg.frames[slot];
	BeginCmd(c);
	return &c;
}

void RecordPresent(Cmd cmd, const Shown &shown)
{
#ifdef __EMSCRIPTEN__
	// A wait since the acquire (a shader still compiling, a model built on demand) gave the
	// thread to the browser, which expires the canvas' texture: take the current one.
	if (fr.target && fr.targetWaits != wg.waits)
		AcquireTarget(0);
#endif
	if (fr.target)
		RecordPresentPass(cmd, fr.target, { wgpuTextureGetWidth(fr.target), wgpuTextureGetHeight(fr.target) }, shown);
}

bool EndCommands(Cmd)
{
	return true;
}

bool Submit(uint32_t slot, Cmd cmd, bool)
{
	WgpuPipelinesTold();
	if (!SubmitCmd(*cmd))
		return false;
	// -rtfault check's frame stops the game before it presents again: a -captureexit due in this
	// very frame would quit first, with no replay. The queue is in order, so the frames before it are
	// waited and read first, their failures in the report; a stop then fails RunFrame, as its wait does.
	if (!DiagFaultFrame(slot))
		return true;
	for (uint32_t i = 1; i <= kFramesInFlight; i++)
	{
		const uint32_t s = (slot + i) % kFramesInFlight;
		if (!WaitSlot(s, "the frames up to -rtfault check's"))
			return false;
		DiagCollectChecks(s);
		if (DeviceLost() || DiagReportPath())
			return false;
	}
	return true;
}

TargetStatus Present()
{
	if (!fr.target)
		return TargetStatus::Empty;
	// A page has no present: the browser shows the canvas when the frame's task ends.
#ifndef __EMSCRIPTEN__
	wgpuSurfacePresent(fr.surface);
#endif
	ReleaseTarget();
	return TargetStatus::Ok;
}

// The surface's texture belongs to the display, so present runs again into a texture of its
// format: its inputs are as the last frame left them, so are the pixels.
bool ReadPresented(const Shown &shown, VkExtent2D extent, uint8_t *rgba)
{
	const VkDeviceSize bytes = (VkDeviceSize)extent.width * extent.height * 4;
	WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
	d.label = Str("readback.frame");
	d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
	d.size = { extent.width, extent.height, 1 };
	d.format = fr.format;
	// Enough of an Image for CopyImageToBuffer.
	WgpuImage texture;
	texture.texture = wgpuDeviceCreateTexture(wg.device, &d);
	texture.texelBytes = 4;
	Image target;
	target.handle = &texture;
	target.extent = extent;
	Buffer readback;
	Cmd cmd = nullptr;
	if (texture.texture && CreateBuffer(readback, bytes, 0, Memory::Readback, "readback.frame"))
		cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "readback.frame");
		RecordPresentPass(cmd, texture.texture, extent, shown);
		CopyImageToBuffer(cmd, target, { 0, 0 }, extent, readback);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		InvalidateBuffer(readback);
		memcpy(rgba, readback.mapped, bytes);
		if (fr.format == WGPUTextureFormat_BGRA8Unorm)
			for (VkDeviceSize i = 0; i < bytes; i += 4)
				std::swap(rgba[i], rgba[i + 2]);
	}
	DestroyBuffer(readback);
	if (texture.texture)
		wgpuTextureRelease(texture.texture);
	return ok;
}

}
