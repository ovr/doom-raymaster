// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The game's side of the Vulkan renderer (rt_api.h): it hands over the map, the textures
// and, every frame, the state that moves. Reading the state each frame means switches,
// scrollers, light thinkers and loaded games need no hooks of their own.

#ifndef __RT_GAME__
#define __RT_GAME__

#include "doomtype.h"

// After R_RenderPlayerView in D_Display. viewdrawn is false without a 3D view this frame,
// and while a wipe melts the screen. Runs -rtcoverage on its first call.
void RTG_Frame (boolean viewdrawn);

// -rtcompare world: the software view leaves out sprites, the weapon and masked middles,
// which the traced view does not have yet.
boolean RTG_WorldOnly (void);

#endif
