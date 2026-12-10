// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view. A frame at the render size W x H:
//
//   +--------+--------------------+--------+   the 4:3 area: W43 = 4H/3, centred; screens[0] fills
//   |        |                    |        |   it through the canvas (sharp bilinear), the 3D view
//   |  3D    |   screens[0] over  |  3D    |   shows where the screenmask is 0. screenblocks 11:
//   |        |   the 3D view      |        |   the 3D view takes the whole frame; 10: the whole
//   +--------+--------------------+--------+   width above the status bar; 3..9: id's window,
//   |  flat  |    status bar      |  flat  |   scaled into the 4:3 area. Left and right of the
//   +--------+--------------------+--------+   status bar (or the border) the border flat tiles.
//
// The camera keeps id's focal length over the 4:3 area: fx = (scaledviewwidth / 2) * W43 / 320,
// fy = 1.2 fx with aspect_correct (id's pixels on a 4:3 CRT), so wider windows see more (Hor+).

#include "rt_view.h"
#include "rt_diag.h"
#include "rt_things.h"
#include "rt_path.h"
#include "rt_voxel.h"

#include "view_cs.h"
#include "composite_cs.h"

#include <algorithm>
#include <cmath>

namespace rt {

namespace {

constexpr VkImageUsageFlags kTargetUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
	| VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

struct View
{
	bool modern = false;
	VkExtent2D maxSize = {};
	VkPipeline view = VK_NULL_HANDLE;
	VkPipeline composite = VK_NULL_HANDLE;
	Image image, composed, wipeStart, wipeEnd;
	rt_screen_t screen = { 0, 1, 0, 0, -1 };
	ViewCamera camera = {}, last = {};
	bool prepared = false, hasLast = false;
	int4 rect = {};
	uint32_t seed = 0;
};

View vw;

float3 Float3(double x, double y, double z)
{
	return { (float)x, (float)y, (float)z };
}

// The camera and the 3D view's rectangle for this frame's view window.
void MakeCamera(const rt_view_t &v, const Layout &l, ViewCamera &c, int4 &rect)
{
	const double kAngle = 6.283185307179586 / 4294967296.0;
	const double yaw = v.angle * kAngle;
	const double pitch = vw.screen.pitch * kAngle;
	const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
	c.origin = Float3(v.x / 65536.0, v.y / 65536.0, v.z / 65536.0);
	c.forward = Float3(cy * cp, sy * cp, sp);
	c.right = Float3(sy, -cy, 0);
	c.up = Float3(-cy * sp, -sy * sp, cp);
	c.yaw = { (float)cy, (float)sy };
	c.jitter = { 0, 0 };

	const double sx = l.areaW / 320.0, sz = l.areaH / 200.0;
	const double fx = v.scaledwidth / 2.0 * sx;
	c.focal = { (float)fx, (float)(vw.screen.aspectcorrect ? 1.2 * fx : fx) };
	c.center = { (float)(l.areaX + (v.windowx + v.scaledwidth / 2.0) * sx),
		(float)(l.areaY + (v.windowy + v.height / 2.0) * sz) };

	const int w = (int)l.size.width, h = (int)l.size.height;
	if (v.scaledwidth >= RT_SCREEN_WIDTH)
		rect = { 0, 0, w, v.height >= RT_SCREEN_HEIGHT ? h : (int)std::ceil(l.areaY + (v.windowy + v.height) * sz) };
	else
		rect = { (int)std::floor(l.areaX + v.windowx * sx), (int)std::floor(l.areaY + v.windowy * sz),
			(int)std::ceil(l.areaX + (v.windowx + v.scaledwidth) * sx),
			(int)std::ceil(l.areaY + (v.windowy + v.height) * sz) };
	rect.z = std::clamp(rect.z, 0, w);
	rect.w = std::clamp(rect.w, 0, h);
}

// The planes of the view's edges through the eye, normals inward.
ThingsFrustum MakeFrustum(const ViewCamera &c, const int4 &rect)
{
	auto dir = [&](double px, double py, double out[3]) {
		const double dx = (px - c.center.x) / c.focal.x, dy = (py - c.center.y) / c.focal.y;
		out[0] = c.forward.x + dx * c.right.x - dy * c.up.x;
		out[1] = c.forward.y + dx * c.right.y - dy * c.up.y;
		out[2] = c.forward.z + dx * c.right.z - dy * c.up.z;
	};
	double corner[4][3];
	dir(rect.x, rect.y, corner[0]);
	dir(rect.z, rect.y, corner[1]);
	dir(rect.z, rect.w, corner[2]);
	dir(rect.x, rect.w, corner[3]);
	const double f[3] = { c.forward.x, c.forward.y, c.forward.z };
	ThingsFrustum fr = { { c.origin.x, c.origin.y, c.origin.z }, {} };
	for (int i = 0; i < 4; i++)
	{
		const double *a = corner[i], *b = corner[(i + 1) & 3];
		double n[3] = { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
		double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
		if (n[0] * f[0] + n[1] * f[1] + n[2] * f[2] < 0)
			len = -len;
		for (int k = 0; k < 3; k++)
			fr.planes[i][k] = len != 0 ? (float)(n[k] / len) : 0.0f;
	}
	return fr;
}

bool CreateTarget(Image &img, VkExtent2D size, const char *name)
{
	return CreateImage(img, VK_FORMAT_R8G8B8A8_UNORM, size, kTargetUsage, name) && BindImage(img)
		&& BindTexture(img, VK_IMAGE_LAYOUT_GENERAL);
}

}

Layout MakeLayout(VkExtent2D size)
{
	Layout l;
	l.size = size;
	const int w = (int)size.width, h = (int)size.height;
	// I_Blit's rectangle: whole pixels, so the canvas maps the same way every frame.
	if (w * 3 > h * 4)
	{
		l.areaH = h;
		l.areaW = h * 4 / 3;
	}
	else
	{
		l.areaW = w;
		l.areaH = w * 3 / 4;
	}
	l.areaX = (w - l.areaW) / 2;
	l.areaY = (h - l.areaH) / 2;
	return l;
}

bool ViewCreate(bool modern, VkExtent2D maxSize)
{
	vw.modern = modern;
	vw.maxSize = modern ? maxSize : VkExtent2D{ RT_SCREEN_WIDTH, RT_SCREEN_HEIGHT };
	vw.composite = CreateComputePipeline(RT_SPIRV(composite_cs));
	if (!vw.composite || !CreateTarget(vw.composed, vw.maxSize, "view.composed")
		|| !CreateTarget(vw.wipeStart, vw.maxSize, "view.wipeStart") || !CreateTarget(vw.wipeEnd, vw.maxSize, "view.wipeEnd"))
		return false;
	if (modern)
	{
		vw.view = CreateComputePipeline(RT_SPIRV(view_cs));
		if (!vw.view || !CreateTarget(vw.image, vw.maxSize, "view.image"))
			return false;
	}

	// GENERAL for good, black until written: a melt may start before anything was presented.
	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return false;
	PassScope pass(cmd, "view.clear");
	const VkClearColorValue black = { { 0.0f, 0.0f, 0.0f, 1.0f } };
	const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	for (Image *img : { &vw.image, &vw.composed, &vw.wipeStart, &vw.wipeEnd })
	{
		if (!img->image)
			continue;
		ImageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
			VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
		vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &range);
	}
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
	pass.End();
	if (!EndOneShot(cmd))
		return false;
	if (modern)
		printf("RT_Init: modern view, targets %ux%u\n", vw.maxSize.width, vw.maxSize.height);
	return true;
}

void ViewDestroy()
{
	if (!ctx.device)
		return;
	for (VkPipeline p : { vw.view, vw.composite })
		if (p)
			vkDestroyPipeline(ctx.device, p, nullptr);
	for (Image *img : { &vw.image, &vw.composed, &vw.wipeStart, &vw.wipeEnd })
		DestroyImage(*img);
	vw = View();
}

VkExtent2D ViewMaxSize()
{
	return vw.maxSize;
}

void ViewSetScreen(const rt_screen_t &screen)
{
	vw.screen = screen;
}

const rt_screen_t &ViewScreen()
{
	return vw.screen;
}

void ViewPrepare(const Layout &layout)
{
	const rt_view_t *view = vw.modern ? WorldView() : nullptr;
	vw.prepared = view != nullptr;
	if (!view)
		return;
	MakeCamera(*view, layout, vw.camera, vw.rect);
	const ThingsFrustum frustum = MakeFrustum(vw.camera, vw.rect);
	ThingsSetFrustum(&frustum);
	ThingsKeepAll(PathOn());
	// The path tracer does not take voxels yet: they would vanish from its view.
	ThingsUseVoxels(VoxelShown() && !PathOn());
}

bool ViewRecord(VkCommandBuffer cmd, UploadRing &upload, const WorldOutput &world, VkDeviceAddress palette,
	const Layout &layout, uint32_t frame, uint64_t serial)
{
	if (!vw.modern || !vw.prepared || !world.frame || !world.view)
		return false;

	ViewData d = {};
	d.camera = vw.camera;
	d.previous = vw.hasLast ? vw.last : d.camera;
	vw.last = d.camera;
	vw.hasLast = true;
	d.rect = vw.rect;
	d.frame = world.frame;
	d.sectors = world.sectors;
	d.sides = world.sides;
	d.translation = world.translation;
	d.segs = world.segs;
	d.surfaces = world.surfaces;
	d.triSurface = world.triSurface;
	d.textures = world.textures;
	d.colormaps = world.colormaps;
	d.palette = palette;
	// The path tracer lights palette 0 and tints for the flashes itself.
	const bool path = PathOn();
	if (path && vw.screen.basepalette)
		d.palette = upload.Push(vw.screen.basepalette, 256 * sizeof(uint32_t));
	d.numtextures = world.numtextures;
	d.numflats = world.numflats;
	d.dstImage = vw.image.imageSlot;
	d.projection = (float)(world.view->centerx << world.view->detailshift);
	ThingsInputs things;
	const bool thingsShown = ThingsUpload(upload, things);
	if (thingsShown)
	{
		d.things = things.things;
		d.spriteFrames = things.frames;
		d.spriteLumps = things.lumps;
		d.translations = things.translations;
		d.psprites = things.psprites;
		d.numthings = things.numthings;
		d.numvoxels = things.numvoxels;
		d.voxelModels = things.numvoxels ? VoxelModelTable() : 0;
	}
	d.maskedTriSurface = world.maskedTriSurface;
	d.area = { layout.areaX, layout.areaY, layout.areaW, layout.areaH };
	d.seed = vw.seed++;
	const VkDeviceAddress data = upload.Push(&d, sizeof(d));
	if (!data || !d.palette || vw.rect.z <= vw.rect.x || vw.rect.w <= vw.rect.y)
		return false;

	// The split view: id's lighting over the whole view first, with the flash's palette; the
	// path tracer then draws right of the divider.
	const bool split = path && PathSplit();
	if (path && !split)
	{
		PathFrame f;
		f.viewData = data;
		f.view = &d;
		f.things = &things;
		f.world = &world;
		f.screen = &vw.screen;
		f.size = layout.size;
		f.dst = &vw.image;
		f.frame = frame;
		f.serial = serial;
		return PathRecord(cmd, upload, f);
	}

	VkDeviceAddress classicData = data;
	if (split)
	{
		ViewData c = d;
		c.palette = palette;
		classicData = upload.Push(&c, sizeof(c));
		if (!classicData)
			return false;
	}

	// The frame before's composite may still read the image.
	PassScope pass(cmd, "view");
	ImageBarrier(cmd, vw.image.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vw.view);
	Push(cmd, ViewPush{ classicData });
	vkCmdDispatch(cmd, (uint32_t)(vw.rect.z - vw.rect.x + 7) / 8, (uint32_t)(vw.rect.w - vw.rect.y + 7) / 8, 1);
	ImageBarrier(cmd, vw.image.image,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
	pass.End();
	if (split)
	{
		PathFrame f;
		f.viewData = data;
		f.view = &d;
		f.things = &things;
		f.world = &world;
		f.screen = &vw.screen;
		f.size = layout.size;
		f.dst = &vw.image;
		f.frame = frame;
		f.serial = serial;
		return PathRecord(cmd, upload, f);
	}
	return true;
}

void CompositeRecord(VkCommandBuffer cmd, const CompositeInput &in)
{
	const Layout &l = in.layout;
	CompositePush pc = {};
	pc.melt = in.melt;
	pc.width = (int)l.size.width;
	pc.height = (int)l.size.height;
	pc.areaX = l.areaX;
	pc.areaY = l.areaY;
	pc.areaW = l.areaW;
	pc.areaH = l.areaH;
	pc.viewRect = vw.rect;
	pc.canvasSize = { (float)in.canvas->extent.width, (float)in.canvas->extent.height };
	pc.prescale = { (float)std::max(1, l.areaW / RT_SCREEN_WIDTH), (float)std::max(1, l.areaH / RT_SCREEN_HEIGHT) };
	pc.canvasX0 = in.canvasX0;
	pc.canvas = in.canvas->textureSlot;
	pc.view = in.view ? vw.image.imageSlot : ~0u;
	pc.start = vw.wipeStart.imageSlot;
	pc.end = vw.wipeEnd.imageSlot;
	pc.dstImage = vw.composed.imageSlot;

	// Present, a readback or a wipe copy of the frame before may still read it.
	PassScope pass(cmd, in.melt ? "melt" : "composite");
	ImageBarrier(cmd, vw.composed.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vw.composite);
	Push(cmd, pc);
	vkCmdDispatch(cmd, (l.size.width + 7) / 8, (l.size.height + 7) / 8, 1);
	ImageBarrier(cmd, vw.composed.image,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

const Image &ViewComposed()
{
	return vw.composed;
}

void ViewKeepWipeFrame(VkCommandBuffer cmd, const Image &shown, VkExtent2D size, bool end)
{
	const Image &dst = end ? vw.wipeEnd : vw.wipeStart;
	size.width = std::min(size.width, dst.extent.width);
	size.height = std::min(size.height, dst.extent.height);
	PassScope pass(cmd, end ? "wipe.end" : "wipe.start");
	ImageBarrier(cmd, shown.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
	ImageBarrier(cmd, dst.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	VkImageCopy region = {};
	region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.dstSubresource = region.srcSubresource;
	region.extent = { size.width, size.height, 1 };
	vkCmdCopyImage(cmd, shown.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
	ImageBarrier(cmd, dst.image,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

}
