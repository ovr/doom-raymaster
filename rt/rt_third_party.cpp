// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// VMA's and stb_image's implementations, compiled once (stb_image for the zlib of .pk3 voxel
// packs). stb_image_write's lives in the game (i_png.c).

#define VMA_IMPLEMENTATION
#include "rt_local.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include <stb_image.h>
