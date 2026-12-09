// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Metal backend's device and frames (rt_local.h): the window's CAMetalLayer (SDL_Metal),
// a command buffer per frame in flight on the shared event, and present drawing the shown image
// into the drawable with present_vs/present_ps.

#include "rt_mtl.h"
#include "rt_diag.h"
#include "../linuxdoom-1.10/rt_api.h"

#include "present_vs.h"
#include "present_ps.h"

#include <SDL3/SDL_metal.h>
#include <SDL3/SDL_video.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace rt {

namespace {

constexpr MTL::PixelFormat kTargetFormat = MTL::PixelFormatBGRA8Unorm;

struct Frames
{
	SDL_MetalView view = nullptr;
	CA::MetalLayer *layer = nullptr;
	MTL::RenderPipelineState *present = nullptr;
	VkExtent2D windowSize = {}, extent = {};
	CA::MetalDrawable *drawable = nullptr;	// acquired, retained until presented
	bool vsync = true;
};

Frames fr;

MTL::Function *Entry(const unsigned char *msl, size_t size, const char *name)
{
	MTL::Library *library = CompileLibrary(msl, size, name);
	if (!library)
		return nullptr;
	MTL::Function *f = library->newFunction(Str("main0"));
	library->release();
	return f;
}

bool CreatePresentPipeline()
{
	AutoreleasePool pool;
	MTL::Function *vs = Entry(RT_SPIRV(present_vs));
	MTL::Function *ps = Entry(RT_SPIRV(present_ps));
	if (vs && ps)
	{
		MTL::RenderPipelineDescriptor *d = MTL::RenderPipelineDescriptor::alloc()->init();
		d->setLabel(Str("present"));
		d->setVertexFunction(vs);
		d->setFragmentFunction(ps);
		d->colorAttachments()->object(0)->setPixelFormat(kTargetFormat);
		NS::Error *error = nullptr;
		fr.present = mtl.device->newRenderPipelineState(d, &error);
		d->release();
		if (!fr.present)
			printf("RT_Init: the present pipeline failed: %s\n",
				error ? error->localizedDescription()->utf8String() : "no reason given");
	}
	if (vs)
		vs->release();
	if (ps)
		ps->release();
	return fr.present != nullptr;
}

// The target is cleared black and the frame drawn in its middle (PresentRect).
void RecordPresentPass(Cmd cmd, MTL::Texture *target, VkExtent2D extent, const Shown &source)
{
	AutoreleasePool pool;	// the encoder comes autoreleased
	EndEncoder(cmd);
	MTL4::RenderPassDescriptor *rp = MTL4::RenderPassDescriptor::alloc()->init();
	MTL::RenderPassColorAttachmentDescriptor *color = rp->colorAttachments()->object(0);
	color->setTexture(target);
	color->setLoadAction(MTL::LoadActionClear);
	color->setStoreAction(MTL::StoreActionStore);
	color->setClearColor(MTL::ClearColor(0.0, 0.0, 0.0, 1.0));
	MTL4::RenderCommandEncoder *enc = cmd->cb->renderCommandEncoder(rp);
	rp->release();
	enc->barrierAfterQueueStages(MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure,
		MTL::StageFragment, MTL4::VisibilityOptionDevice);
	const VkRect2D rect = PresentRect(source, extent);
	if (rect.extent.width)
	{
		enc->setViewport(MTL::Viewport{ (double)rect.offset.x, (double)rect.offset.y, (double)rect.extent.width,
			(double)rect.extent.height, 0.0, 1.0 });
		enc->setScissorRect(MTL::ScissorRect{ (NS::UInteger)rect.offset.x, (NS::UInteger)rect.offset.y,
			rect.extent.width, rect.extent.height });
		enc->setRenderPipelineState(fr.present);
		const PresentPush push = MakePresentPush(source, rect);
		PushBytes(cmd, &push, sizeof(push));
		enc->setArgumentTable(cmd->table, MTL::RenderStageVertex | MTL::RenderStageFragment);
		enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
	}
	enc->endEncoding();
}

void ReleaseDrawable()
{
	if (fr.drawable)
		fr.drawable->release();
	fr.drawable = nullptr;
}

}

bool DeviceInit(void *window, int flags)
{
	DebugOptions &o = mtl.options;
	o.checks = o.checks || (flags & (RT_INIT_CHECKS | RT_INIT_DEBUG));
	o.breadcrumbs = false;
	if (flags & (RT_INIT_DEBUG | RT_INIT_ROBUST))
		printf("RT_Init: -rtdebug and -rtrobust are Vulkan's; on Metal use MTL_DEBUG_LAYER=1 and "
			"MTL_SHADER_VALIDATION=1\n");
	fr.vsync = !(flags & RT_INIT_NOVSYNC);
	if (!MetalInit())
	{
		DeviceShutdown();
		return false;
	}
	fr.view = SDL_Metal_CreateView((SDL_Window *)window);
	fr.layer = fr.view ? (CA::MetalLayer *)SDL_Metal_GetLayer(fr.view) : nullptr;
	if (!fr.layer)
	{
		printf("RT_Init: SDL_Metal_CreateView failed: %s\n", SDL_GetError());
		DeviceShutdown();
		return false;
	}
	fr.layer->setDevice(mtl.device);
	fr.layer->setPixelFormat(kTargetFormat);
	fr.layer->setFramebufferOnly(true);
	fr.layer->setDisplaySyncEnabled(fr.vsync);
	fr.layer->setMaximumDrawableCount(3);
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
	if (mtl.device)
		WaitIdle("RT_Shutdown");
	ReleaseDrawable();
	if (fr.present)
		fr.present->release();
	if (fr.view)
		SDL_Metal_DestroyView(fr.view);
	fr = Frames();
	MetalShutdown();
}

void DevicePrintInfo(const char *view)
{
	printf("RT_Init: %s, Metal 4, %s, %s view\n", mtl.device->name()->utf8String(), fr.vsync ? "vsync" : "no vsync",
		view);
	printf("RT_Init: crash diagnostics: command buffer errors and hangs; shader checks %s\n",
		DiagChecks() ? "on" : "off");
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
	if (!fr.windowSize.width || !fr.windowSize.height)
	{
		fr.extent = {};
		return TargetStatus::Empty;
	}
	fr.extent = fr.windowSize;
	fr.layer->setDrawableSize(CGSize{ (CGFloat)fr.extent.width, (CGFloat)fr.extent.height });
	return TargetStatus::Ok;
}

bool WaitSlot(uint32_t slot, const char *what)
{
	if (!WaitValue(mtl.frameValues[slot], slot, what))
		return false;
	return true;
}

TargetStatus AcquireTarget(uint32_t)
{
	if (!fr.extent.width)
		return TargetStatus::Empty;
	AutoreleasePool pool;
	ReleaseDrawable();
	CA::MetalDrawable *d = fr.layer->nextDrawable();
	if (!d)
		return TargetStatus::Empty;
	fr.drawable = d->retain();
	MTL::Texture *t = d->texture();
	if (t->width() != fr.extent.width || t->height() != fr.extent.height)
		return TargetStatus::Resize;	// present this one, rebuild after
	return TargetStatus::Ok;
}

Cmd BeginCommands(uint32_t slot)
{
	MetalCmd &c = mtl.frames[slot];
	BeginCmd(c);
	return &c;
}

void RecordPresent(Cmd cmd, const Shown &shown)
{
	if (!fr.drawable)
		return;
	AutoreleasePool pool;
	MTL::Texture *t = fr.drawable->texture();
	RecordPresentPass(cmd, t, { (uint32_t)t->width(), (uint32_t)t->height() }, shown);
}

bool EndCommands(Cmd)
{
	return true;
}

bool Submit(uint32_t slot, Cmd cmd, bool present)
{
	uint64_t value = 0;
	if (!CommitCmd(*cmd, present ? fr.drawable : nullptr, value))
		return false;
	mtl.frameValues[slot] = value;
	return true;
}

TargetStatus Present()
{
	if (!fr.drawable)
		return TargetStatus::Empty;
	fr.drawable->present();
	ReleaseDrawable();
	return TargetStatus::Ok;
}

// The drawable belongs to the display, so present runs again into a texture of its format:
// its inputs are as the last frame left them, so are the pixels.
bool ReadPresented(const Shown &shown, VkExtent2D extent, uint8_t *rgba)
{
	const VkDeviceSize bytes = (VkDeviceSize)extent.width * extent.height * 4;
	Image target;
	Buffer readback;
	Cmd cmd = nullptr;
	if (CreateImage(target, VK_FORMAT_B8G8R8A8_UNORM, extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, "readback.frame")
		&& CreateBuffer(readback, bytes, 0, Memory::Readback, "readback.frame"))
		cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "readback.frame");
		RecordPresentPass(cmd, MetalTexture(target), extent, shown);
		CopyImageToBuffer(cmd, target, { 0, 0 }, extent, readback);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		memcpy(rgba, readback.mapped, bytes);
		for (VkDeviceSize i = 0; i < bytes; i += 4)
			std::swap(rgba[i], rgba[i + 2]);
	}
	DestroyBuffer(readback);
	DestroyImage(target);
	return ok;
}

}
