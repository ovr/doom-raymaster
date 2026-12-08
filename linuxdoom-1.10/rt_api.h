// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Vulkan renderer (rt/, C++) as the game's C code sees it. Fixed-width types only:
// the C++ side never includes the game's headers, where boolean is an enum in C.

#ifndef RT_API_H
#define RT_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum
{
    RT_INIT_DEBUG	= 1,	// validation layer: messages printed, validation ones counted
    RT_INIT_NOVSYNC	= 2,	// MAILBOX or IMMEDIATE instead of FIFO
    RT_INIT_CHECK	= 4,	// at frame 100 compare the GPU palette pass with the CPU
    RT_INIT_NRDTEST	= 8,	// the NRD smoke test instead of the game (DOOM_NRD builds)
    RT_INIT_NONRD	= 16	// no denoiser, as in a build without NRD
};

// 1 on success. On failure it prints why, frees what it made and returns 0.
int RT_Init (void *hwnd, int flags);

// The window's new client size; 0x0 (minimised) pauses presenting.
void RT_Resize (int width, int height);

// 320x200 palette indices and 256 colours 0x00RRGGBB, gamma applied.
void RT_PresentScreen (const uint8_t *screen, const uint32_t *palette);

// The last presented image with its black bars, RGBA8 top-down. Sets *width and *height and
// returns the bytes written: 0 without a frame or when maxbytes is short (rgba may be NULL).
int RT_ReadLastFrame (void *rgba, int maxbytes, int *width, int *height);

// A test asked for at RT_Init: 1 passed, -1 failed, 0 still running or none.
int RT_TestResult (void);

void RT_Shutdown (void);

#ifdef __cplusplus
}
#endif

#endif
