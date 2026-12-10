// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The path tracer's emitters: rt/data/lights.txt gives textures, flats and sprites an entry at
// load; each frame lists the lights as they stand (wall pieces up to 64x128, flats and sky ceilings
// in squares or triangles of a 64 grid, spheres for sprites) into a power alias table and a grid
// of 128-unit cells that picks by power over distance.

#pragma once

#include "rt_local.h"
#include "rt_level.h"
#include "shaders/path.h"
#include "../linuxdoom-1.10/rt_api.h"

namespace rt {

// The emitters' and the sky's scales; 0 keeps the default.
struct LightScales
{
	float emit = 0, sky = 0;
};

// lightsfile NULL: the table built into the exe.
bool LightsCreate(const char *lightsfile, const LightScales &scales);
void LightsDestroy();
void LightsLoadResources(const rt_resources_t &resources);
void LightsLoadSprites(const rt_sprites_t &sprites);
void LightsLoadLevel(const rt_level_t &level, const LevelGeometry &geometry);

// F(level): id's COLORMAP at 256 units from the eye, as linear light: ((32 - c) / 32)^2.2.
float LightsLevelFactor(const rt_view_t &view, int lightnum);
// The emitters' scale in use: a bounce that hits an emitter must see what the light picks see.
float LightsEmitScale();
// Whether a sprite frame is a light: its things are spheres in the light table.
bool LightsFrameEmits(int32_t frame);

struct LightsFrame
{
	const rt_view_t *view = nullptr;
	const rt_sector_state_t *sectors = nullptr;
	const rt_side_state_t *sides = nullptr;
	const int32_t *translation = nullptr;	// textures, then flats
	const rt_thing_t *things = nullptr;	// in the things BLAS's order
	uint32_t numthings = 0;
	bool grid = true;			// the light grid; else only the level's table
};

struct LightsOutput
{
	VkDeviceAddress lights = 0, entries = 0, materialEntry = 0, frameEntry = 0, flatTexels = 0;
	uint32_t count = 0;
	uint32_t skySlot = 0;
	int32_t skyWidthmask = 0;
	bool sky = false;	// some light comes from the sky
	// The light grid (path.h); gridCells 0 without it.
	VkDeviceAddress gridCells = 0, gridEntries = 0, gridLights = 0;
	uint32_t gridEntryCount = 0;
	float gridX0 = 0, gridY0 = 0;
	uint32_t gridWidth = 0, gridHeight = 0;
};

// The frame's lights into the upload ring.
bool LightsUpload(UploadRing &upload, const LightsFrame &frame, LightsOutput &out);

// Counts for the report at shutdown.
void LightsReport();

}
