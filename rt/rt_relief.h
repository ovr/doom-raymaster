// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Relief for parallax (rt_relief.cpp): heights from the textures' luminance, scaled per name by
// rt/data/relief.txt.

#pragma once

#include "../linuxdoom-1.10/rt_api.h"

#include <cstdint>
#include <vector>

namespace rt {

struct ReliefImage
{
	std::vector<uint8_t> heights;	// R8, 1.0 at the surface, 0.0 the deepest
	uint32_t width = 0, height = 0;
};

// -rtrelief: a table read instead of the built-in one; NULL for that. Before the resources load.
void ReliefSetFile(const char *file);
// A height image per texture (its columns' size, (widthmask+1) x 128) and per flat (64 x 64), and
// a depth scale per material (textures, then flats; 0: no relief).
void ReliefBuild(const rt_resources_t &r, std::vector<ReliefImage> &images, std::vector<float> &scales);

}
