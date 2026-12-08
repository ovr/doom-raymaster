// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Included by both the HLSL and the C++: bindless slots, push constant blocks and the records
// shaders read from buffers. Shaders use the scalar layout (-fvk-use-scalar-layout), so the
// C++ structs match as written.

#ifndef RT_SHARED_H
#define RT_SHARED_H

#ifndef __HLSL_VERSION
#include <cstdint>
namespace rt {
using uint = uint32_t;
struct float2 { float x, y; };
#endif

#define RT_SCREEN_WIDTH		320
#define RT_SCREEN_HEIGHT	200

// Set 0, the same in every pipeline.
#define RT_BINDING_SAMPLERS	0	// immutable, RT_SAMPLER_*
#define RT_BINDING_IMAGES	1	// storage images, any format
#define RT_BINDING_TLAS		2	// the world's top-level acceleration structure
#define RT_BINDING_TEXTURES	3	// sampled images; last, as its count is variable

#define RT_SAMPLER_POINT_CLAMP	0
#define RT_SAMPLER_LINEAR_CLAMP	1
#define RT_SAMPLER_POINT_WRAP	2
#define RT_SAMPLER_LINEAR_WRAP	3
#define RT_SAMPLER_COUNT	4

struct PalettePush
{
	uint64_t screen;	// device address of 320x200 palette indices
	uint64_t palette;	// device address of 256 x 0x00RRGGBB
	uint64_t view;		// 320x200 uints from the trace pass, 0 when there is no 3D view
	uint64_t mask;		// 320x200 bytes, screenmask: 0 where the traced view shows
	uint dstImage;		// RT_BINDING_IMAGES slot
	uint viewX, viewY, viewW, viewH;	// the view window the traced indices fill
};

struct PresentPush
{
	float2 srcSize;
	float2 prescale;	// whole part of the scale per axis, at least 1
	uint srcTexture;	// RT_BINDING_TEXTURES slot
};

// What a world triangle belongs to (GpuSurface::kind).
#define RT_SURF_FLOOR		0
#define RT_SURF_CEILING		1
#define RT_SURF_MID		2	// one-sided wall
#define RT_SURF_UPPER		3
#define RT_SURF_LOWER		4

struct GpuSurface
{
	uint kind;
	uint index;		// seg for walls, subsector for flats
	uint sector;		// front sector of a wall
	uint back;		// back sector of a two-sided wall
};

// Per-vertex height rules of the world mesh, evaluated every frame from the sector heights.
// a and b are sectors (front, back), c the wall's sidedef.
#define RT_RULE_FLOOR		0	// a's floor
#define RT_RULE_CEILING		1	// a's ceiling
#define RT_RULE_MID_TOP		2	// a's ceiling with a middle texture, else a's floor
#define RT_RULE_UPPER_BOTTOM	3	// b's ceiling within a's floor..ceiling
#define RT_RULE_UPPER_TOP	4	// a's ceiling with a top texture or sky on both, else UPPER_BOTTOM
#define RT_RULE_LOWER_TOP	5	// b's floor within a's floor..ceiling with a bottom texture, else a's floor

struct GpuRule
{
	uint op, a, b, c;
};

struct GpuSeg
{
	int v1x, v1y, v2x, v2y;	// fixed point
	uint angle;
	int offset;
	uint sidedef;
	uint lineflags;
};

// Per texture number; flats follow as one uint slot each.
struct GpuTexture
{
	uint columnsSlot;	// (widthmask+1) x 128, R8_UNORM: what the column drawer reads
	uint compositeSlot;	// width x height, R8G8_UNORM: index and coverage
	int widthmask;
	int heightfixed;
};

// The scalar head of rt_view_t (rt_api.h); its tables follow at these byte offsets.
struct GpuView
{
	int x, y, z;
	uint angle;
	int extralight, fixedcolormap;
	int skytexture, skyflatnum, skytexturemid;
	int windowx, windowy, scaledwidth, height;
	int width, detailshift, centerx, centery;
};

#define RT_VIEW_XTOVIEWANGLE	68
#define RT_VIEW_YSLOPE		(RT_VIEW_XTOVIEWANGLE + 321 * 4)
#define RT_VIEW_DISTSCALE	(RT_VIEW_YSLOPE + 200 * 4)
#define RT_VIEW_SCALELIGHT	(RT_VIEW_DISTSCALE + 320 * 4)
#define RT_VIEW_ZLIGHT		(RT_VIEW_SCALELIGHT + 16 * 48)

// The game's trig tables in one buffer.
#define RT_TABLE_FINESINE	0
#define RT_TABLE_FINETANGENT	(10240 * 4)
#define RT_TABLE_TANTOANGLE	((10240 + 4096) * 4)
#define RT_TABLE_BYTES		((10240 + 4096 + 2049) * 4)

struct HeightsPush
{
	uint64_t xy;		// float2 per vertex
	uint64_t rules;		// GpuRule per vertex
	uint64_t vertices;	// float3 per vertex, written
	uint64_t sectors;	// rt_sector_state_t
	uint64_t sides;		// rt_side_state_t
	uint count;
	uint skyflatnum;
};

// What the trace pass hit, in bits 8-9 of each pixel of TracePush::dst.
#define RT_HIT_MISS	0
#define RT_HIT_SKY	1
#define RT_HIT_FLAT	2
#define RT_HIT_WALL	3

struct TracePush
{
	uint64_t view;		// rt_view_t
	uint64_t sectors;	// rt_sector_state_t
	uint64_t sides;		// rt_side_state_t
	uint64_t translation;	// texturetranslation, then flattranslation
	uint64_t segs;		// GpuSeg
	uint64_t surfaces;	// GpuSurface
	uint64_t triSurface;	// surface per triangle
	uint64_t textures;	// GpuTexture per texture, then a slot per flat
	uint64_t colormaps;	// 34 x 256 bytes
	uint64_t tables;	// RT_TABLE_*
	uint64_t dst;		// 320x200 uints: a palette index per pixel, RT_HIT_* << 8
	uint64_t hits;		// 320x200 uints by view pixel: surface + 1, 0 for none
	uint64_t segColumns;	// 320 uints per seg: nonzero where the seg shows in that column
	uint numtextures;
	uint numflats;
};

#ifndef __HLSL_VERSION
}
#endif

#endif
