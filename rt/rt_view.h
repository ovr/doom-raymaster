// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view and the frame around it (rt_view.cpp): the 3D view at the render size, the
// composite of the 2D canvas over it, and the screen melt, which the classic view uses too.

#pragma once

#include "rt_world.h"
#include "shaders/view.h"

namespace rt {

// Where the 320x200 screen lands in a frame of a render size: the 4:3 area, centred.
struct Layout
{
	VkExtent2D size = {};
	int areaX = 0, areaY = 0, areaW = 0, areaH = 0;
};

Layout MakeLayout(VkExtent2D size);

// The targets are made once at maxSize; the classic view needs only 320x200 for its melt.
bool ViewCreate(bool modern, VkExtent2D maxSize);
void ViewDestroy();
VkExtent2D ViewMaxSize();

void ViewSetScreen(const rt_screen_t &screen);
const rt_screen_t &ViewScreen();

// Before the world records: this frame's camera and the things' frustum from it.
void ViewPrepare(const Layout &layout);
// view_cs, or the path tracer (rt_path.h), into the view image when the world recorded this
// frame: false when it did not. frame: the slot in flight; serial counts the frames recorded.
bool ViewRecord(VkCommandBuffer cmd, UploadRing &upload, const WorldOutput &world, VkDeviceAddress palette,
	const Layout &layout, uint32_t frame, uint64_t serial);

struct CompositeInput
{
	Layout layout;
	const Image *canvas = nullptr;	// premultiplied RGBA, sampled
	float canvasX0 = 0;		// its column of the screen's x 0
	bool view = false;		// the 3D view ViewRecord made shows under the canvas
	VkDeviceAddress melt = 0;	// 160 column offsets: the melt shows under the canvas
};

// Into the composed image, which present then draws.
void CompositeRecord(VkCommandBuffer cmd, const CompositeInput &in);
const Image &ViewComposed();

// The melt's frames: a corner of an image (what present drew) kept as its start or its end.
void ViewKeepWipeFrame(VkCommandBuffer cmd, const Image &shown, VkExtent2D size, bool end);

}
