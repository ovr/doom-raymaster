// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// -rtstats: GPU timestamps between the passes of every frame, and the CPU's side of a frame,
// summed up at shutdown as the median, p95, mean and worst per pass. Off, every call returns.

#pragma once

#include "rt_local.h"

namespace rt {

bool StatsCreate(bool enabled);
void StatsDestroy();

// After the slot's fence: takes the slot's last timestamps, then marks the frame's start.
void StatsBeginFrame(VkCommandBuffer cmd, uint32_t frame);
// The time since the mark before is the named pass's; pass is a string literal.
void StatsMark(VkCommandBuffer cmd, uint32_t frame, const char *pass);
void StatsCpu(const char *what, double ms);

void StatsReport();

}
