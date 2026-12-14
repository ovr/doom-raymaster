// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The path tracer's records (rt_path.cpp, rt_light.cpp, pt_*_cs), in the scalar layout of shared.h.

#ifndef RT_PATH_H
#define RT_PATH_H

#include "view.h"

#ifndef __HLSL_VERSION
namespace rt {
#endif

// GpuLight::kind
#define PT_LIGHT_WALL		0	// a parallelogram of a wall tier, facing the tier's front
#define PT_LIGHT_FLOOR		1	// a triangle of a floor, facing up
#define PT_LIGHT_CEILING	2	// a triangle of a ceiling, facing down
#define PT_LIGHT_SKY		3	// a triangle of a sky ceiling, facing down: the sky by direction
#define PT_LIGHT_SPHERE		4	// an emitting sprite
// A whole 64x64 square of a flat, one repeat of its texture: sampled on its emitting texels only
// (u0, vtop: the first of the flat's emitting texels in PathData::flatTexels and their count).
#define PT_LIGHT_FLOOR_SQUARE	5
#define PT_LIGHT_CEILING_SQUARE	6

// Emitters' level: id's zlight column (distance / 16 units) of the sector light; the fill takes
// id's diminishing from the pixel's distance, never brighter than at this one.
#define PT_FILL_ZLIGHT		4

struct GpuLight
{
	float3 p0;		// the corner; a sphere's centre
	float3 e1;		// the edges from p0: a point is p0 + a e1 + b e2; a sphere's radius in x
	float3 e2;
	float3 color;		// area lights: x the radiance per linear texel colour (strength x F x
				// the emitter scale); a sphere: its radiance; sky: the sky scale in x
	uint kind;
	uint slot;		// RT_BINDING_TEXTURES slot of the R8 indices; a sphere: its thing's index
	uint entry;		// GpuLightEntry
	int widthmask;		// walls
	float u0;		// walls: the texture column at p0, counting along e1
	float vtop;		// walls: the map height of the texture's row 0
	float pdf;		// the chance a pick from the alias table lands here
	float prob;		// Vose: keep this light with this chance, else take alias
	uint alias;
};

#define PT_LIGHT_BYTES		84
#define PT_LIGHT_PDF		72
#define PT_LIGHT_PROB		76	// prob, then alias

// A lights.txt entry: the texels whose palette index has its bit set emit, strength x colour.
struct GpuLightEntry
{
	float strength;
	uint mask[8];
};

// The light grid over the map, 128-unit cells. A cell lists the source cells near it (the cells
// holding lights) by their power over distance, sorted by cell so that a light picked from the
// whole level finds its chance by a binary search; a source cell's lights are picked by power.
struct GpuGridEntry
{
	uint cell;		// the source cell
	float pdf;		// the chance this cell's table picks it
	float prob;		// Vose: keep this entry with this chance, else take alias
	uint alias;		// an entry of the same cell, counted from its first
};

// Per light, in the order of the lights: they are sorted by source cell.
struct GpuGridLight
{
	float pdf;		// the chance a pick in its source cell lands here
	float prob;
	uint alias;		// a light of the same source cell
	uint cell;		// its source cell
	float levelPdf;		// GpuLight's pdf again: a pick has both chances in one load
};

#define PT_GRID_LIGHT_BYTES	20

#define PT_GRID_CELL		128.0

// What the view shows (rt_api.h's RT_SHOW_*).
#define PT_SHOW_FINAL		0
#define PT_SHOW_RAW		1
#define PT_SHOW_PATH		2
#define PT_SHOW_FILL		3
#define PT_SHOW_DIRECT		4
#define PT_SHOW_BOUNCE		5
#define PT_SHOW_ALBEDO		6
#define PT_SHOW_NORMALS		7
#define PT_SHOW_SHADOW		8
#define PT_SHOW_PICKS		9
#define PT_SHOW_AO		10

// What pt_light writes for the denoiser.
#define PT_SIGNAL_LIGHT		0	// direct light and the bounce
#define PT_SIGNAL_DIRECT	1
#define PT_SIGNAL_BOUNCE	2
#define PT_SIGNAL_SHADOW	3	// the shadow ray: PT_SHADOW_LIT or _BLOCKED, 0 without a light
#define PT_SIGNAL_PICKS		4	// the share of direct light's candidates within PT_PICK_NEAR, in r

#define PT_PICK_NEAR		512.0

// The G-buffer: a uint4 per pixel.
//   x  palette index (bits 0-7) | PT_G_* flags (8-15) | light entry (16-31)
//   y  sector (0-15) | light number 0-15 (16-19) | thing + 1 (20-31)
//   z  viewZ, float bits
//   w  normal, octahedral snorm 16:16
#define PT_G_HIT		0x100u	// something was hit; else out of the map (black)
#define PT_G_SKY		0x200u	// the sky: x holds its palette index, shown as is
#define PT_G_CARD		0x400u	// a sprite: both faces take light
#define PT_G_FULLBRIGHT		0x800u	// FF_FULLBRIGHT: never darker than its colours
#define PT_G_VOXEL		0x1000u	// a voxel thing: one-sided, lit as a sprite by id's diminishing
#define PT_G_THINGS_MAX		4095u

// The overlay: a uint per pixel, the weapon over the lit view.
#define PT_O_WEAPON		0x100u	// bits 0-7: its palette index, id's colormap applied
#define PT_O_FUZZ		0x200u	// the shadow's fuzz darkens the view; bits 16-23: its shade

struct PathData
{
	rt_addr view;		// ViewData
	rt_addr prevSectors;	// rt_sector_state_t of the frame before: moving planes' motion
	rt_addr thingMotion;	// float4 per thing (cards, then voxel things): its move since the
				// frame before and its turn about its z axis; 0 without things
	rt_addr gbuffer;	// uint4 per pixel, rows of pitch pixels
	rt_addr prevGbuffer;	// the frame before's, for the accumulation without NRD; else 0
	rt_addr overlay;	// uint per pixel
	rt_addr lights;		// GpuLight; 0 without lights
	rt_addr entries;	// GpuLightEntry; entry 0 emits nothing
	rt_addr materialEntry;	// uint per texture, then per flat: its entry
	rt_addr frameEntry;	// uint per sprite frame
	rt_addr linearPalette;	// float3 x 256: palette 0 with the gamma, linear
	float3 tintScale;	// the palette flash fitted: display x scale + offset
	float3 tintOffset;
	uint numlights;
	uint pitch;
	uint width, height;	// the render size, NRD's part of the images
	uint lightImage;	// RGBA16F: demodulated light of the path, hit distance in a
	uint viewZImage;	// R32F
	uint motionImage;	// RG16F: uv before minus uv now
	uint denoisedImage;	// RGBA16F: the light after NRD or the accumulation
	uint historyImage;	// RGBA16F: the accumulation's frame before, a = its frames
	uint refImage;		// RGBA32F: -rtref's sum; ~0u for none
	uint dstImage;		// RGBA8: the lit view
	uint frameIndex;
	uint samples;		// -rtref: the samples the sum holds
	uint candidates;	// RIS candidates at the first vertex
	uint bounceCandidates;	// and where the bounce lands
	uint maxHistory;	// frames the accumulation without NRD averages at most
	float fill;		// k_f
	float emitSeen;		// the emitters as the eye sees them
	float emitLight;	// as they light others: rt_light.cpp scaled the records by it
	float sky;		// the sky's radiance per linear texel colour
	float exposure;
	float denoisingRange;
	uint flags;		// PT_F_*

	uint show;		// PT_SHOW_*
	uint signal;		// PT_SIGNAL_*
	int splitX;		// pt_resolve leaves the pixels left of it to view_cs; INT_MIN for none
	int dividerWidth;	// pixels of the divider right of splitX
	float ao;		// the fill's occlusion strength; 0: pt_ao did not run
	float aoRange;		// its rays' length, map units
	uint aoRays;		// a pixel's rays a frame
	uint aoMaxHistory;
	uint aoImage;		// RGBA16F: occlusion (1 open), frames, viewZ
	uint aoHistory;		// the frame before's; ~0u: none
	rt_addr gridCells;	// uint4 per cell: first entry, entries, first light, lights; 0: no grid
	rt_addr gridEntries;	// GpuGridEntry
	rt_addr gridLights;	// GpuGridLight per light
	rt_addr flatTexels;	// per emitting flat its emitting texels, v * 64 + u; 0: none
	float2 gridOrigin;	// the lowest corner, map units
	uint gridWidth, gridHeight;
	float gridShare;	// the share of candidates from the whole level's table
	uint halfViewZImage;	// PT_F_HALF: NRD's viewZ and motion at half size
	uint halfMotionImage;
	uint gridEntryCount;	// the entries gridEntries holds, for the shader checks
	// PT_F_FILTER: pt_filter_cs's passes go from accumImage to lightImage, on to historyImage
	// (pt_accum has read it by then) and back; denoisedImage is the last one's.
	uint accumImage;	// RGBA16F: pt_accum's light, a = its frames: the next frame's history
	uint momentsImage;	// RG16F: the raw light's mean luminance and variance over those frames
	uint prevMoments;	// the frame before's
	float filterLuma;	// the luminance a tap may be off, in standard deviations of the noise
	float antilag;		// standard deviations the light around may be off the history's; 0: any
};

#define PT_F_HISTORY		1u	// the accumulation's history is valid
#define PT_F_INVERSE		2u	// invulnerability: inverted grey, sky excepted
#define PT_F_REF		4u	// -rtref: the light pass adds into refImage
#define PT_F_RAW		8u	// the resolve reads lightImage: neither NRD nor the accumulation ran
#define PT_F_HALF		16u	// -rtdenoise half: light and its denoiser at half size, from each 2x2's top left
#define PT_F_FILTER		32u	// the accumulation feeds pt_filter_cs

// The shadow signal's colours: lit, blocked.
#define PT_SHADOW_LIT		float3(1.0, 0.9, 0.7)
#define PT_SHADOW_BLOCKED	float3(0.05, 0.12, 0.45)

struct PathPush
{
	rt_addr data;		// PathData
	uint pass;		// pt_light_cs: which sample of -rtref; pt_filter_cs: which pass
	uint image;		// pt_nrd_cs: NRD's normal image
};

#ifndef __HLSL_VERSION
}
#endif

#endif
