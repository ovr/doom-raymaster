// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The game's side of the Vulkan renderer (rt_api.h): it hands over the map, the textures
// and, every frame, the state that moves. Reading the state each frame means switches,
// scrollers, light thinkers and loaded games need no hooks of their own.

#ifndef __RT_GAME__
#define __RT_GAME__

#include "doomtype.h"

// The config's aspect_correct (m_misc.c): the modern rt view's pixels are 1.2 times taller
// than wide, as id's were on a 4:3 CRT. 0 makes them square.
extern int aspect_correct;

// The config's rtlight (m_misc.c): 1 path traces the modern view's light, 0 keeps id's COLORMAP.
// -rtlight classic|path overrides it for a run.
extern int rt_lighting;

// After P_SetupLevel: the textures once and the level, so that neither stalls the first frame
// (nor a timedemo's clock). RTG_Frame catches what this missed, before the renderer started.
void RTG_LevelLoaded (void);

// After R_RenderPlayerView in D_Display, every frame but the melt's. viewdrawn is false
// without a 3D view this frame. Runs -rtcoverage on its first call.
void RTG_Frame (boolean viewdrawn);

// -rtcompare world: both views leave out sprites, the weapon and masked middles, so the
// walls, flats and sky compare alone.
boolean RTG_WorldOnly (void);

// The software renderer draws the 3D view: without rt, or with rt for -rtcompare.
boolean RTG_SoftwareView (void);

// rt's modern view: neither -rtview classic nor -rtcompare. It draws at full resolution in
// low detail too.
boolean RTG_ModernView (void);

#endif
