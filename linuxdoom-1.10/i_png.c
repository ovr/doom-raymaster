// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// PNG files through stb_image_write (third_party/stb).

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "i_video.h"

int I_WritePNG (const char* path, int width, int height, const byte* rgb)
{
    return stbi_write_png (path, width, height, 3, rgb, width * 3);
}
