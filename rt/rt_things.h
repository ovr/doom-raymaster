// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Things (rt_things.cpp): the sprite patches as images, the frame's mobjs as AABBs in a BLAS of
// their own (the TLAS's second instance), and in the classic view things_cs, which draws them,
// the masked middles and the weapon over the shaded world as R_DrawMasked would.

#pragma once

#include "rt_local.h"
#include "../linuxdoom-1.10/rt_api.h"

namespace rt {

bool ThingsCreate();
void ThingsDestroy();
void ThingsLoadSprites(const rt_sprites_t &sprites);
// The frame's things; NULL for none (-rtcompare world).
void ThingsSetFrame(const rt_things_t *things);
// This frame runs things_cs.
bool ThingsShown();

// The modern view's frustum: four planes through the eye, normals inward. Things outside stay
// out of the BLAS; with none (the classic view) id's test against its projection decides.
struct ThingsFrustum
{
	float origin[3];
	float planes[4][3];
};
void ThingsSetFrustum(const ThingsFrustum *frustum);
// The path tracer: every thing goes into the BLAS, so things out of sight still cast shadows.
void ThingsKeepAll(bool all);
// With a frustum: a thing whose frame has a voxel model and that is no fuzz becomes an instance
// of the model (mask RT_MASK_VOXEL) instead of a card, up to RT_MAX_VOXEL_THINGS of them.
void ThingsUseVoxels(bool voxels);

// After the frame's fence: fills the slot's AABBs with the things in front of the view.
// The things BLAS address for the TLAS, 0 when there are none.
VkDeviceAddress ThingsPrepare(uint32_t frame, const rt_view_t &view);
// The BLAS build ThingsPrepare set up; the TLAS build waits for it.
void ThingsRecordBuild(VkCommandBuffer cmd);
uint32_t ThingsInBlas();
// The voxel things' TLAS instances, after ThingsPrepare; the custom index numbers the thing in
// ThingsInputs::things.
const std::vector<VkAccelerationStructureInstanceKHR> &ThingsVoxelInstances();
// The counts the shader checks hold thing, sprite lump and frame numbers against.
void ThingsLimits(GpuLimits &limits);
// The frame's things in the BLAS's order, the weapon and the sprite tables, as a pass reads them.
struct ThingsInputs
{
	VkDeviceAddress things = 0, frames = 0, lumps = 0, translations = 0, psprites = 0;
	VkDeviceAddress motion = 0;	// float4 per thing: its move since the frame recorded before, and
					// its turn in radians (counter-clockwise) about its z axis
	uint32_t numthings = 0;		// cards, in the BLAS's order
	uint32_t numvoxels = 0;		// voxel things, after the cards
	const rt_thing_t *list = nullptr;	// the things on the CPU: the cards, then the voxel things
};
bool ThingsUpload(UploadRing &upload, ThingsInputs &out);
// things_cs: trace is this frame's TracePush in the upload ring; out gets the finished view.
bool ThingsRecordPass(VkCommandBuffer cmd, UploadRing &upload, VkDeviceAddress trace,
	VkDeviceAddress maskedTriSurface, VkDeviceAddress out, uint32_t columns);

}
