// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The software acceleration structures (rt_soft.cpp builds them, trace.hlsli walks them), in the
// scalar layout of shared.h.
//
//   BLAS storage   GpuBvhNode x capacity, then its primitives in leaf order:
//                  GpuBvhTriangle (triangles) or GpuBvhBox (boxes)
//   TLAS storage   GpuBvhInstance per instance, in the order of WriteInstances
//
// A node holds the boxes of both children, so one read decides both. A child is a node's index or,
// with TRACE_LEAF set, a run of primitives: the count less one in the next 3 bits, the first below.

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
#define TRACE_INSTANCES		3	// the world, the things, the masked middles: the ones walked

#define TRACE_KIND_TRIANGLES	0
#define TRACE_KIND_BOXES	1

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

#define TRACE_NODE_BYTES	64
#define TRACE_TRIANGLE_BYTES	40
#define TRACE_BOX_BYTES		32
#ifdef RT_WGPU
#define TRACE_INSTANCE_BYTES	24
#else
#define TRACE_INSTANCE_BYTES	32
#endif

#ifndef __HLSL_VERSION
}
#endif

#endif
