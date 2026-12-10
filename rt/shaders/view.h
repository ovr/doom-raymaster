// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view's records (rt_view.cpp, view_cs, composite_cs), in the scalar layout of shared.h.

#ifndef RT_VIEW_H
#define RT_VIEW_H

#include "shared.h"

#ifndef __HLSL_VERSION
namespace rt {
struct float3 { float x, y, z; };
struct int4 { int x, y, z, w; };
#endif

// A pinhole camera in map units. A pixel p (its centre, plus jitter) looks along
// forward + right * (p.x - center.x) / focal.x - up * (p.y - center.y) / focal.y.
struct ViewCamera
{
	float3 origin;
	float3 forward;		// pitched by freelook
	float3 right;
	float3 up;
	float2 center;		// the projection centre, render pixels
	float2 focal;		// render pixels
	float2 jitter;		// sub-pixel offset of every ray; 0 until something accumulates frames
	float2 yaw;		// cos, sin: id's light distance runs along the unpitched forward
};

struct ViewData
{
	ViewCamera camera;
	ViewCamera previous;	// the frame before's, for motion vectors
	int4 rect;		// the 3D view in render pixels: x0, y0, x1, y1
	uint64_t frame;		// rt_view_t: its light tables and sky
	uint64_t sectors;	// rt_sector_state_t at the frame's heights
	uint64_t sides;		// rt_side_state_t
	uint64_t translation;	// texturetranslation, then flattranslation
	uint64_t segs;		// GpuSeg
	uint64_t surfaces;	// GpuSurface
	uint64_t triSurface;	// surface per triangle
	uint64_t textures;	// GpuTexture per texture, then a slot per flat
	uint64_t colormaps;	// 34 x 256 bytes
	uint64_t palette;	// 256 x 0x00RRGGBB
	uint numtextures;
	uint numflats;
	uint dstImage;		// RGBA8, render size
	float projection;	// id's wall scale numerator: half the view's width in 320-space pixels
	uint64_t things;	// rt_thing_t in the things BLAS's order
	uint64_t spriteFrames;	// RT_SPRITE_FRAME_BYTES per sprite frame
	uint64_t spriteLumps;	// GpuSpriteLump per sprite lump
	uint64_t translations;	// 3 x 256 bytes
	uint64_t psprites;	// 2 x rt_psprite_t; 0 for no things at all
	uint64_t maskedTriSurface;	// surface per triangle of the masked middles' BLAS
	int4 area;		// the 4:3 area the 320x200 screen fills: x, y, width, height
	uint numthings;		// cards first (the things BLAS's order), then voxel things
	uint seed;		// a new one every frame, for the fuzz
	uint64_t voxelModels;	// GpuVoxelModel per sprite frame
	uint numvoxels;		// voxel things, after the cards in things; RT_MASK_VOXEL instances
	uint pad0;
	uint64_t tlas;		// the software TLAS's records (trace.h); the hardware's is bound
};

struct ViewPush
{
	uint64_t data;		// ViewData
};

// The composed frame: the 2D canvas over the 3D view or the melt, at the render size.
struct CompositePush
{
	uint64_t melt;		// 160 ints, f_wipe.c's column offsets in rows of 200; 0 when not melting
	int width, height;	// output size
	int areaX, areaY, areaW, areaH;	// the 4:3 area the 320x200 screen fills
	int4 viewRect;		// where the 3D view image holds pixels: x0, y0, x1, y1
	float2 canvasSize;	// texels
	float2 prescale;	// sharp bilinear: whole part of the scale per axis, at least 1
	float canvasX0;		// the canvas texel of 320-space x 0
	uint canvas;		// RT_BINDING_TEXTURES slot, premultiplied RGBA
	uint view;		// RT_BINDING_IMAGES slot of the 3D view, ~0u for none
	uint start, end;	// RT_BINDING_IMAGES slots of the melt's two frames
	uint dstImage;
};

#ifndef __HLSL_VERSION
}
#endif

#endif
