// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The game's side of the Vulkan renderer (rt_api.h): it hands over the map, the textures
// and, every frame, the state that moves. Reading the state each frame means switches,
// scrollers, light thinkers and loaded games need no hooks of their own.

#ifndef __RT_GAME__
#define __RT_GAME__

#include "doomtype.h"
#include "d_event.h"

// The config's aspect_correct (m_misc.c): the modern rt view's pixels are 1.2 times taller
// than wide, as id's were on a 4:3 CRT. 0 makes them square.
extern int aspect_correct;

// The config's rtlight (m_misc.c): 1 path traces the modern view's light, 0 keeps id's COLORMAP.
// -rtlight classic|path overrides it for a run.
extern int rt_lighting;

// The config's voxels (m_misc.c): a folder, .pk3 or WAD of KVX models and VOXELDEF; -voxels
// overrides it for a run.
extern char *rt_voxelpack;

// The showcase's state at start (config: rtsplit, rtsplitpos in %, rtshow, rtao in %, rtaorange,
// rtvoxels, rtfilter) and its keys. The keys switch the run's state only; the config keeps what it had.
extern int rt_split, rt_splitpos, rt_show, rt_ao, rt_aorange, rt_voxels, rt_filter;
extern int key_rtlight, key_rtsplit, key_rtshow, key_rtao, key_rtsplitleft, key_rtsplitright, key_rtvoxels;
extern int key_rtfilter;

// The lighting the modern view starts with: -rtlight classic|path, else the config's rtlight.
int RTG_StartLighting (void);

// Before M_Responder, with no menu up: the showcase's keys. They never reach a ticcmd, so
// demos and netgames stay in sync.
boolean RTG_Responder (event_t* ev);

// -script's "rt light|split|show|ao <value>"; run false only checks the arguments.
boolean RTG_ScriptCommand (int argc, char** argv, boolean run);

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
