// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The software acceleration structures (rt_soft.cpp builds them, trace.hlsli walks them), in the
// scalar layout of shared.h.
//
//   BLAS storage   GpuBvhNode x capacity, then its primitives in leaf order:
//                  GpuBvhTriangle (triangles) or GpuBvhBox (boxes)
//   voxel grid     two words a brick of 4x4x4 cells, bricks x fastest: a cell's bit is
//                  x | y << 2 | z << 4 within its brick, set where the cell is solid
//   TLAS storage   records of TRACE_INSTANCE_BYTES: the voxel things' BVH as a GpuBvhInstance,
//                  then one per instance in the order of WriteInstances (a GpuBvhInstance, or
//                  a GpuVoxelInstance for an instance of a voxel grid); then that BVH's
//                  GpuBvhNode x capacity and its GpuBvhBox x capacity
//
// A node holds the boxes of both children, so one read decides both. A child is a node's index or,
// with TRACE_LEAF set, a run of primitives: the count less one in the next 3 bits, the first below.
// A brick whose two words are 0 is empty and a ray crosses it in one step: the grid's coarse level.

#ifndef RT_TRACE_H
#define RT_TRACE_H

#include "view.h"

#ifndef __HLSL_VERSION
namespace rt {
#endif

// The specialization constant after check.hlsli's: the passes trace in software (-rtsoft).
#define RT_SPEC_SOFT		4

#define TRACE_LEAF		0x80000000u
#define TRACE_LEAF_FIRST	0x0fffffffu
#define TRACE_LEAF_MAX		8	// primitives a leaf may hold
#define TRACE_STACK		32	// the deepest tree the builder makes
#define TRACE_MAX_STEPS		2048	// nodes and primitives one ray may visit
#define TRACE_INSTANCES		3	// the world, the things, the masked middles: walked one by one
#define TRACE_WALKED		4	// and the voxel things' BVH, which stands for every later instance
#define TRACE_VOXEL_STEPS	1536	// bricks and cells one ray may cross in a grid

#define TRACE_KIND_TRIANGLES	0
#define TRACE_KIND_BOXES	1
#define TRACE_KIND_VOXELS	2	// boxes of voxel instances: prim is the instance, pad its mask

struct GpuBvhNode
{
	float3 lmin;
	uint left;
	float3 lmax;
	uint pad0;
	float3 rmin;
	uint right;
	float3 rmax;
	uint pad1;
};

struct GpuBvhTriangle
{
	float3 v0;
	float3 e1;	// v1 - v0
	float3 e2;	// v2 - v0
	uint prim;	// the triangle's number in its geometry
};

struct GpuBvhBox
{
	float3 lo;
	uint prim;
	float3 hi;
	uint pad;
};

struct GpuBvhInstance
{
	rt_addr nodes;		// 0: inactive
	rt_addr prims;
	uint mask;
	uint customIndex;
	uint kind;		// TRACE_KIND_*
	uint opaque;		// its hits commit without the shader
};

// An instance of a voxel grid: a cell is at origin + scale x (the cell turned about z).
struct GpuVoxelInstance
{
	rt_addr bricks;
	uint mask;
	uint customIndex;
	uint size;		// cells: x | y << 10 | z << 20
	uint opaque;
	float3 origin;		// the grid's corner in the world
	float3 turn;		// the turn's cosine and sine, then the map units a cell
};

#define TRACE_NODE_BYTES	64
#define TRACE_TRIANGLE_BYTES	40
#define TRACE_BOX_BYTES		32
#define TRACE_BRICK_BYTES	8
#define TRACE_INSTANCE_BYTES	48

#ifndef __HLSL_VERSION
}
#endif

#endif
