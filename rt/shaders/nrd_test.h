// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The NRD smoke test's push constants (-rtnrdtest), included by nrd_test_cs.hlsl and the C++.

#ifndef RT_NRD_TEST_H
#define RT_NRD_TEST_H

#include "shared.h"

// NRD is made for this size; the display is as wide and 4:3, the picture letterboxed in it.
#define NRD_TEST_MAX_WIDTH	3840
#define NRD_TEST_MAX_HEIGHT	2160
#define NRD_TEST_DISPLAY_HEIGHT	(NRD_TEST_MAX_WIDTH * 3 / 4)

#define NRD_TEST_FILL		0	// the inputs and the clean pattern over width x height
#define NRD_TEST_SHOW		1	// the output into the display

#ifndef __HLSL_VERSION
namespace rt::nrdtest {
struct float3 { float x, y, z; };
#endif

struct NrdTestPush
{
	float3 origin;		// the camera; world units, z up, the floor at z = 0
	float3 forward;		// unit, through the middle of the picture
	float3 right;		// tan(fovX / 2) long
	float3 up;		// tan(fovY / 2) long
	uint width;		// the picture: NRD's rect
	uint height;
	uint seed;		// the noise's, new each frame
	uint mode;		// NRD_TEST_*
	uint motion;		// RT_BINDING_IMAGES slots
	uint normalRoughness;
	uint viewZ;
	uint diffuse;
	uint clean;
	uint display;
	uint output;		// RT_BINDING_TEXTURES slot
};

#ifndef __HLSL_VERSION
}
#endif

#endif
