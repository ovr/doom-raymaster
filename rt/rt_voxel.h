// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Voxel models of things (rt_voxel.cpp), one per sprite frame: KVX models of a pack the user
// installs (-voxels: a folder, .pk3 or WAD with VOXELDEF), else made from the frame's sprite as
// rt/data/voxels.txt says (lathe, carve, extrude), else none and the thing stays a card.

#pragma once

#include "../linuxdoom-1.10/rt_api.h"

#include <cstdint>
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

void VoxelSetOptions(const rt_voxel_options_t &options);
void VoxelLoadResources(const rt_resources_t &resources);
// Loads the pack and makes the models; frames are rt_sprites_t's.
void VoxelLoadSprites(const rt_sprites_t &sprites);
// The model of a sprite frame (rt_thing_t::frame), or null: the thing stays a card.
const VoxelModel *VoxelModelOf(int32_t frame);
void VoxelShutdown();

}
