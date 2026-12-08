// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The level as triangles, built on the CPU once per level (rt_level.cpp).
//
// Floors and ceilings: subsectors have no polygons in the WAD, so the map's box is clipped
// down the BSP by the exact node partitions, then by the linedef line of each of the
// subsector's segs. Walls: a strip per seg and tier along the linedef line, and one more for
// a two-sided line's middle texture (non-opaque, in a BLAS of its own). Points are welded
// on a 1/256 grid and every point lying on an edge is inserted into it, so neighbouring
// triangles share their edges exactly (no T-junctions to leak rays through).
//
// Heights are not baked: each vertex carries a rule (GpuRule) that heights_cs evaluates every
// frame from the sector heights, so doors and lifts move without rebuilding this.

#pragma once

#include "../linuxdoom-1.10/rt_api.h"
#include "shaders/shared.h"

#include <cstdint>
#include <vector>

namespace rt {

struct Polygon
{
	std::vector<uint32_t> points;	// LevelGeometry::px/py, counter-clockwise
	int32_t subsector;
	int32_t sector;
};

struct LevelGeometry
{
	std::vector<double> px, py;	// welded points in map units
	std::vector<Polygon> polygons;

	std::vector<float> xy;		// per vertex
	std::vector<GpuRule> rules;	// per vertex
	std::vector<uint32_t> indices;	// 3 per triangle
	std::vector<uint32_t> triSurface;
	std::vector<uint32_t> maskedIndices;	// the masked middles, a BLAS of their own
	std::vector<uint32_t> maskedTriSurface;
	std::vector<GpuSurface> surfaces;
	std::vector<GpuSeg> segs;

	uint32_t emptySubsectors = 0;
	uint32_t insertedPoints = 0;
	double minx = 0, miny = 0, maxx = 0, maxy = 0;	// the vertexes' box
};

void BuildLevelGeometry(const rt_level_t &level, LevelGeometry &geometry);

}
