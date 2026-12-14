// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world passes (rt_world.cpp) as the frame in rt_main.cpp drives them.

#pragma once

#include "rt_local.h"
#include "../linuxdoom-1.10/rt_api.h"

namespace rt {

// The frame's state as the view's passes read it; frame is 0 when the world recorded nothing.
struct WorldOutput
{
	VkDeviceAddress frame = 0, sectors = 0, sides = 0, translation = 0;
	VkDeviceAddress segs = 0, surfaces = 0, triSurface = 0, textures = 0, colormaps = 0;
	VkDeviceAddress maskedTriSurface = 0;	// surface per triangle of the masked middles' BLAS
	VkDeviceAddress tlas = 0;	// the TLAS's address: with SoftTrace what shaders walk
	uint32_t numtextures = 0, numflats = 0;
	const rt_view_t *view = nullptr;
	// The sectors as the frame recorded before had them, for moving planes' motion; the frame's
	// state on the CPU, for the lights.
	VkDeviceAddress prevSectors = 0;
	const rt_sector_state_t *sectorState = nullptr;
	const rt_side_state_t *sideState = nullptr;
	const int32_t *translationState = nullptr;
};

bool WorldCreate();
void WorldDestroy();
void WorldLoadResources(const rt_resources_t &resources);
void WorldLoadLevel(const rt_level_t &level);
void WorldSetFrame(const rt_frame_t *frame);
// A mask: the frame shows a 3D view.
void WorldSetScreenMask(const uint8_t *mask);
// A flat's RT_BINDING_TEXTURES slot (R8 indices), UINT32_MAX before the textures load.
uint32_t WorldFlatTexture(int32_t flat);
// A wall texture's slots and size; zeros before the textures load.
GpuTexture WorldTexture(int32_t texture);

// The view of the frame set last when it shows a 3D view, else NULL.
const rt_view_t *WorldView();

// After the frame's fence: reads the timestamps that frame slot wrote last time.
void WorldBeginFrame(uint32_t frame);
// The counts the shader checks hold the level's indices against; the map and tic for reports.
void WorldLimits(GpuLimits &limits);
const char *WorldMapName();
int32_t WorldTic();
// With a view and a mask: the acceleration structures, built or refitted.
WorldOutput WorldRecord(Cmd cmd, UploadRing &upload, uint32_t frame);
// Timings, before the device goes.
void WorldReport();

}
