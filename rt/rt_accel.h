// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Acceleration structures: made in a buffer of their own, built from a scratch address aligned as
// the device asks, and compacted by a query of their compacted size and a copy.

#pragma once

#include "rt_local.h"

namespace rt {

// minAccelerationStructureScratchOffsetAlignment, asked once.
VkDeviceSize AccelScratchAlignment();
// Room for size bytes of scratch at an aligned address.
inline VkDeviceSize AccelScratchBytes(VkDeviceSize size) { return size + AccelScratchAlignment(); }
VkDeviceAddress AccelScratchAddress(const Buffer &scratch, VkDeviceSize offset = 0);

VkAccelerationStructureBuildSizesInfoKHR AccelBuildSizes(const VkAccelerationStructureBuildGeometryInfoKHR &info,
	const uint32_t *primitives);
bool CreateAccel(Buffer &buffer, VkAccelerationStructureKHR &as, VkAccelerationStructureTypeKHR type,
	VkDeviceSize size, const char *name);
void DestroyAccel(Buffer &buffer, VkAccelerationStructureKHR &as);
VkDeviceAddress AccelAddress(VkAccelerationStructureKHR as);

// Compaction: after the builds (ALLOW_COMPACTION), their sizes go to a query pool of
// VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR; once read, a copy into one that size.
void AccelWriteCompactedSizes(VkCommandBuffer cmd, const VkAccelerationStructureKHR *as, uint32_t count,
	VkQueryPool pool, uint32_t first);
void AccelCopyCompact(VkCommandBuffer cmd, VkAccelerationStructureKHR src, VkAccelerationStructureKHR dst);

}
