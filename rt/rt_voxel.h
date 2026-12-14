// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Voxel models of things (rt_voxel.cpp), one per sprite frame: KVX models of a pack the user
// installs (-voxels: a folder, .pk3 or WAD with VOXELDEF), else made from the frame's sprite as
// rt/data/voxels.txt says (lathe, carve, extrude), else none and the thing stays a card.

#pragma once

#include "rt_local.h"
#include "../linuxdoom-1.10/rt_api.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rt {

// Model space: x the mobj's facing, y its left, z up; a voxel is a unit cube from the grid's corner.
struct VoxelModel
{
	enum { kPosX = 1, kNegX = 2, kPosY = 4, kNegY = 8, kPosZ = 16, kNegZ = 32 };
	struct Voxel
	{
		uint16_t x, y, z;
		uint8_t color;	// PLAYPAL index
		uint8_t faces;	// k* bits of the sides that face an empty cell
	};
	int32_t sx = 0, sy = 0, sz = 0;
	float px = 0, py = 0, pz = 0;	// the mobj's origin, in voxels from the grid's corner
	float scale = 1;		// map units per voxel
	float angle = 0;		// degrees added to the mobj's angle
	std::vector<Voxel> voxels;	// the surface only
	std::string source;		// "pack:<entry>", "lathe", "carve", "extrude"
};

// A model as the GPU takes it: greedy quads of the solid's faces by direction (VoxelModel's k*
// order: +x, -x, +y, -y, +z, -z), 4 vertices each as R16G16B16A16_SFLOAT in voxels from the
// grid's corner; the volume gives a cell at the surface its PLAYPAL index (an empty one a
// neighbour's) and its smoothed normal, by bricks as GpuVoxelModel says.
struct VoxelMesh
{
	std::vector<uint16_t> vertices;
	uint32_t quads[6] = {};
	std::vector<uint8_t> volume;
	std::vector<uint8_t> solid;	// a byte a cell, x fastest: the solid the quads are the faces of
};
// grid: no quads but the solid, for a target that steps through the cells instead (SoftTrace).
void VoxelMeshModel(const VoxelModel &model, VoxelMesh &mesh, bool grid);
// Runs work on as many threads as the machine and the jobs call for, and waits for them.
void VoxelRunThreads(const std::function<void()> &work, size_t jobs);

void VoxelSetOptions(const rt_voxel_options_t &options);
void VoxelLoadResources(const rt_resources_t &resources);
// Loads the pack and makes the models; frames are rt_sprites_t's.
void VoxelLoadSprites(const rt_sprites_t &sprites);
// The model of a sprite frame (rt_thing_t::frame), or null: the thing stays a card.
const VoxelModel *VoxelModelOf(int32_t frame);
// The model's number, -1 for none; models are numbered from 0 to VoxelModelCount() - 1.
int32_t VoxelModelIndex(int32_t frame);
int32_t VoxelModelCount();
int32_t VoxelFrameCount();
const VoxelModel &VoxelModelAt(int32_t model);
void VoxelShutdown();

// The GPU side (rt_voxel_gpu.cpp). A level's frames: their models' BLASes are built (logged as
// "RT voxels: <level>: ..."), those of other levels freed. With SoftTrace a BLAS is a voxel grid.
void VoxelSetLevelFrames(const int32_t *frames, int32_t count, const char *level);
// The BLAS of a frame's model, built now if the level did not list the frame; null for none.
const Accel *VoxelBlas(int32_t frame, int32_t &model);
// GpuVoxelModel per sprite frame: its model's, zero where none is built.
VkDeviceAddress VoxelModelTable();
// The showcase's switch: things with a model drawn as voxels (1) or as cards.
void VoxelSetShown(bool shown);
bool VoxelShown();
void VoxelGpuDestroy();

}
