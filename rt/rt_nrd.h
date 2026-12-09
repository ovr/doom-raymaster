// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// NVIDIA NRD (DOOM_NRD) for the Vulkan renderer: ReLAX denoises the path tracer's demodulated
// diffuse light. Built without DOOM_NRD, the inline stubs below say no and the caller shows the
// noisy signal. What the caller writes, NRD's contract (NRD.hlsli, NRDDescs.h):
//
//   images     every image in GENERAL and at least NrdInit's maximum; NRD works on the top-left
//              width x height of them, rows from the top
//   matrices   column-major, column vectors (v' = M v), not jittered. viewToClip is D3D-style:
//              clip +y up, z / w in [0, 1]. View space LH (+z ahead, viewZ > 0) or RH (-z ahead,
//              viewZ < 0): NRD reads which from the projection
//   IN_VIEWZ             R32_SFLOAT: the view-space z of the primary hit; sky: |z| > denoisingRange
//   IN_NORMAL_ROUGHNESS  A2B10G10R10_UNORM_PACK32: NRD_FrontEnd_PackNormalAndRoughness(N, 1, 0),
//                        N world-space, linear roughness 1 for a diffuse surface
//   IN_MV                RG16_SFLOAT: uv the point had last frame minus uv now, uv = (pixel + 0.5)
//                        / (width, height), v down; times motionScale (z 0: 2D motion)
//   IN_DIFF_RADIANCE_HITDIST  RGBA16_SFLOAT: RELAX_FrontEnd_PackRadianceAndHitDist(radiance with
//                        the albedo divided out, hit distance of the first bounce in world units)
//   OUT_DIFF_RADIANCE_HITDIST RGBA16_SFLOAT: RELAX_BackEnd_UnpackRadiance(...).rgb, times the albedo

#pragma once

#include "rt_local.h"

namespace rt {

struct NrdInputs
{
	VkImageView motion = VK_NULL_HANDLE;		// IN_MV
	VkImageView normalRoughness = VK_NULL_HANDLE;	// IN_NORMAL_ROUGHNESS
	VkImageView viewZ = VK_NULL_HANDLE;		// IN_VIEWZ
	VkImageView diffuse = VK_NULL_HANDLE;		// IN_DIFF_RADIANCE_HITDIST
	VkImageView output = VK_NULL_HANDLE;		// OUT_DIFF_RADIANCE_HITDIST
};

struct NrdSettings
{
	float worldToView[16] = {};
	float worldToViewPrev[16] = {};
	float viewToClip[16] = {};
	float viewToClipPrev[16] = {};
	float motionScale[3] = { 1.0f, 1.0f, 0.0f };
	float jitter[2] = {};			// pixels, [-0.5, 0.5]
	float jitterPrev[2] = {};
	uint32_t width = 0, height = 0;		// this frame's part of the images
	float frameMs = 1000.0f / 35.0f;	// since the last frame: the history holds half a second
	float denoisingRange = 100000.0f;	// world units
	bool restart = false;			// a camera cut or a new level: the history starts again
	bool fast = false;			// fewer a-trous passes and no prepass blur: cheaper, a little noisier
};

#ifdef DOOM_NRD

// -nonrd: NrdInit says no, as in a build without NRD.
void NrdAllow(bool allow);
// Made once at the largest size the renderer will ask for; a smaller one each frame costs nothing.
bool NrdInit(uint32_t maxWidth, uint32_t maxHeight);
bool NrdReady();
// Records ReLAX into cmd. frame: the slot in flight, its fence passed. Leaves set 0 bound for
// compute (BindGlobals), the output ready for any stage, and every image in GENERAL.
bool NrdDenoise(VkCommandBuffer cmd, uint32_t frame, const NrdInputs &inputs, const NrdSettings &settings);
// GPU time of the dispatches recorded last with this slot, once its fence passed; < 0 unknown.
float NrdGpuMs(uint32_t frame);
VkDeviceSize NrdBytes();
void NrdShutdown();

// -rtnrdtest (rt_nrd_test.cpp): NrdTestRecord draws the test instead of the game and sets shown.
bool NrdTestInit();
bool NrdTestRecord(VkCommandBuffer cmd, uint32_t frame, const Image *&shown);
void NrdTestAfterFrame();
int NrdTestResult();	// 1 passed, -1 failed, 0 running or none
void NrdTestShutdown();

#else

inline void NrdAllow(bool) {}
inline bool NrdInit(uint32_t, uint32_t) { return false; }
inline bool NrdReady() { return false; }
inline bool NrdDenoise(VkCommandBuffer, uint32_t, const NrdInputs &, const NrdSettings &) { return false; }
inline float NrdGpuMs(uint32_t) { return -1.0f; }
inline VkDeviceSize NrdBytes() { return 0; }
inline void NrdShutdown() {}

inline bool NrdTestInit()
{
	printf("RT: -rtnrdtest needs a build with DOOM_NRD\n");
	return false;
}
inline bool NrdTestRecord(VkCommandBuffer, uint32_t, const Image *&) { return false; }
inline void NrdTestAfterFrame() {}
inline int NrdTestResult() { return 0; }
inline void NrdTestShutdown() {}

#endif

}
