// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world passes (rt_world.cpp) as the frame in rt_main.cpp drives them.

#pragma once

#include "rt_local.h"
#include "../linuxdoom-1.10/rt_api.h"

namespace rt {

// Where palette_cs finds the traced view; indices 0 when the frame has none.
struct WorldOutput
{
	VkDeviceAddress indices = 0;	// 320x200 uints
	VkDeviceAddress mask = 0;	// the game's screenmask
	uint32_t x = 0, y = 0, width = 0, height = 0;
};

bool WorldCreate(bool compare);
void WorldDestroy();
void WorldLoadResources(const rt_resources_t &resources);
void WorldLoadLevel(const rt_level_t &level);
void WorldSetFrame(const rt_frame_t *frame);
void WorldSetScreenMask(const uint8_t *mask);

// After the frame's fence: reads the timestamps that frame slot wrote last time.
void WorldBeginFrame(uint32_t frame);
WorldOutput WorldRecord(VkCommandBuffer cmd, UploadRing &upload, uint32_t frame);
// -rtcompare: waits for the frame, then compares its indices with the software's.
void WorldAfterSubmit(VkFence fence, const uint32_t *palette);
// The screen's indices as palette_cs composes them, for -rtcheck.
bool WorldComposite(const uint8_t *screen, uint8_t *indices);
// Timings and the -rtcompare summary, before the device goes.
void WorldReport();

}
