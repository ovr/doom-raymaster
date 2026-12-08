// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// GPU crash diagnostics: what to look at when the driver loses the device or the GPU hangs.
//
//   breadcrumbs    PassScope writes a marker before and after every pass (VK_AMD_buffer_marker)
//                  into memory the CPU still reads after a crash: the pass that began, not ended
//   device fault   VK_EXT_device_fault: the faulting addresses, mapped to the buffers made here
//                  and to the driver's binding reports (VK_EXT_device_address_binding_report)
//   shader checks  RT_CHECK (shaders/check.hlsli) with -rtchecks: failures copied back per frame
//   hangs          a frame fence not signalled 1.5 s after its submit, before the 2 s TDR
//
// Everything goes into rtcrash-<date>-<time>.txt in the current directory.

#pragma once

#include "rt_local.h"

namespace rt {

constexpr uint32_t kOneShotSlot = kFramesInFlight;	// the breadcrumb slot of one-shot command buffers

// Every recorded pass sits in one: a marker before and after it, a debug label around it.
// Scopes nest. name is copied; keep it short ("world.trace", "nrd.<dispatch>"). A scope must
// end while its commands record: End() it before EndOneShot.
class PassScope
{
public:
	PassScope(VkCommandBuffer cmd, const char *name);
	~PassScope() { End(); }
	void End();
	PassScope(const PassScope &) = delete;
	PassScope &operator=(const PassScope &) = delete;

private:
	VkCommandBuffer cmd;
	int slot;
	uint32_t index;
	bool label = false;
};

// After the device and the allocator, before any pipeline: the marker and check buffers.
bool DiagInit();
void DiagShutdown();

// The name every buffer, image, pipeline and command buffer gets, for the validation layer,
// Radeon GPU Detective and the crash report.
void SetName(VkObjectType type, uint64_t handle, const char *name);
template<typename T> void SetName(VkObjectType type, T handle, const char *name)
{
	SetName(type, (uint64_t)handle, name);
}
void RegisterBuffer(const Buffer &b, const char *name);
void UnregisterBuffer(const Buffer &b);
void RegisterImage(VkImage image, const char *name);
void UnregisterImage(VkImage image);

// The specialization constants of check.hlsli for the named pipeline.
const VkSpecializationInfo *DiagSpecialization(const char *name);

// A command buffer's recording: slot 0..kFramesInFlight-1 for frames, kOneShotSlot for one-shots.
// With checks, a frame's commands begin by clearing the check buffer and end by copying it out;
// limits is what DiagCommandsEnd writes the checks' GpuLimits into (rt_main.cpp fills it).
void DiagCommandsBegin(VkCommandBuffer cmd, uint32_t slot, UploadRing *upload);
void DiagCommandsEnd(VkCommandBuffer cmd, UploadRing *upload, const GpuLimits *limits);
// What the slot's commands draw, for the report: frame, tic, map, view, camera.
void DiagFrameInfo(uint32_t slot, const char *text);
void DiagSubmitted(uint32_t slot, VkFence fence);

// Waits for the fence of a slot's submit; past 1.5 s it reports a hang, and after the driver's
// reset the device loss. False when the device is gone.
bool WaitFence(VkFence fence, uint32_t slot, const char *what);
// vkDeviceWaitIdle with the same watch over every submitted slot.
bool WaitIdle(const char *what);

// After a slot's fence: prints the shader checks its frame failed (-rtchecks).
void DiagCollectChecks(uint32_t slot);
bool DiagChecks();

// Check() calls this on VK_ERROR_DEVICE_LOST: the report, once.
void DiagDeviceLost(const char *what);
// The validation layer's messages, the last few kept for the report.
void DiagMessage(const char *text);
// The report's path once the GPU crashed, hung or failed -rtfault check; else nullptr.
const char *DiagReportPath();

// -rtfault: set before RT_Init; FaultRecord breaks the GPU once, in the first frame it may.
bool FaultSet(const char *mode, int tic);
bool FaultCreate();
void FaultDestroy();
void FaultRecord(VkCommandBuffer cmd, int32_t gametic);

void DiagReport();	// at shutdown: the check summary

}
