// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view's path-traced light (-rtlight path, rt_path.cpp). A frame, in place of view_cs:
//
//   lights      rt_light.cpp lists the emitters and builds their alias table (CPU)
//   pt_gbuffer  the first hit as view_cs finds it, unlit: texel, normal, viewZ, motion, overlay
//   pt_light    a path per pixel: RIS direct light, one bounce; albedo divided out
//   denoise     NRD ReLAX (DOOM_NRD, pt_nrd packs the normals), else pt_accum: reprojected history
//               and pt_filter, an a-trous filter over it (-rtfilter)
//   pt_resolve  albedo x (fill + light) + emission, PBR Neutral, weapon, fuzz, flash tint
//
// -rtref N sums N paths a pixel without a denoiser on the frames the harness captures.

#pragma once

#include "rt_local.h"
#include "rt_things.h"
#include "rt_world.h"
#include "shaders/path.h"
#include "../linuxdoom-1.10/rt_api.h"

namespace rt {

void PathSetOptions(const rt_path_options_t &options);
// What the frame shows: the lighting, the split view, a part of the light, the fill's occlusion.
void PathSetShowcase(const rt_showcase_t &showcase);
// After NrdAllow: the passes and their images at the largest render size, whatever the lighting.
bool PathCreate(VkExtent2D maxSize);
// What its images and G-buffers take per pixel of that size, for a heap that must hold them.
uint32_t PathBytesPerPixel();
void PathDestroy();
// The path tracer is set up.
bool PathReady();
// The modern view lights with paths: in full or right of the split view's divider.
bool PathOn();
// The split view: view_cs draws id's lighting first, pt_resolve the path traced right of the divider.
bool PathSplit();
void PathLoadResources(const rt_resources_t &resources);
void PathLoadSprites(const rt_sprites_t &sprites);
// A new level: the history starts again.
void PathLevelLoaded();

struct PathFrame
{
	VkDeviceAddress viewData = 0;	// ViewData, its palette the base one
	const ViewData *view = nullptr;
	const ThingsInputs *things = nullptr;
	const WorldOutput *world = nullptr;
	const rt_screen_t *screen = nullptr;
	VkExtent2D size = {};		// the render size
	const Image *dst = nullptr;	// RGBA8: the lit view, where view_cs would draw
	uint32_t frame = 0;		// the slot in flight
	uint64_t serial = 0;		// counts the frames recorded: a gap restarts the history
};

// Records the passes; false leaves dst as it was.
bool PathRecord(Cmd cmd, UploadRing &upload, const PathFrame &frame);

// -rtcalib: the next frames in classic lighting (view_cs), path traced with every -rtref
// sample, or as usual.
enum class PathCalibration { Off, Classic, Path };
void PathCalibrating(PathCalibration mode);

void PathReport();

}
