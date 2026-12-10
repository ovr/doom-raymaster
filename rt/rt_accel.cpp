// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

#include "rt_accel.h"
#include "rt_diag.h"

#include <algorithm>

namespace rt {

VkDeviceSize AccelScratchAlignment()
{
	static VkDeviceSize alignment = 0;
	if (!alignment)
	{
		VkPhysicalDeviceAccelerationStructurePropertiesKHR as = {
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR };
		VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &as };
		vkGetPhysicalDeviceProperties2(ctx.physical, &properties);
		alignment = std::max<VkDeviceSize>(as.minAccelerationStructureScratchOffsetAlignment, 1);
	}
	return alignment;
}

VkDeviceAddress AccelScratchAddress(const Buffer &scratch, VkDeviceSize offset)
{
	const VkDeviceSize a = AccelScratchAlignment();
	return ((scratch.address + a - 1) & ~(a - 1)) + offset;
}

VkAccelerationStructureBuildSizesInfoKHR AccelBuildSizes(const VkAccelerationStructureBuildGeometryInfoKHR &info,
	const uint32_t *primitives)
{
	VkAccelerationStructureBuildSizesInfoKHR sizes = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
		primitives, &sizes);
	return sizes;
}

bool CreateAccel(Buffer &buffer, VkAccelerationStructureKHR &as, VkAccelerationStructureTypeKHR type,
	VkDeviceSize size, const char *name)
{
	if (!CreateBuffer(buffer, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, Memory::Gpu, name))
		return false;
	VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
	ci.buffer = buffer.buffer;
	ci.size = size;
	ci.type = type;
	if (!Check(vkCreateAccelerationStructureKHR(ctx.device, &ci, nullptr, &as), "vkCreateAccelerationStructureKHR"))
		return false;
	SetName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, as, name);
	return true;
}

void DestroyAccel(Buffer &buffer, VkAccelerationStructureKHR &as)
{
	if (as)
		vkDestroyAccelerationStructureKHR(ctx.device, as, nullptr);
	as = VK_NULL_HANDLE;
	DestroyBuffer(buffer);
}

VkDeviceAddress AccelAddress(VkAccelerationStructureKHR as)
{
	VkAccelerationStructureDeviceAddressInfoKHR ai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	ai.accelerationStructure = as;
	return vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &ai);
}

void AccelWriteCompactedSizes(VkCommandBuffer cmd, const VkAccelerationStructureKHR *as, uint32_t count,
	VkQueryPool pool, uint32_t first)
{
	vkCmdResetQueryPool(cmd, pool, first, count);
	vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, count, as,
		VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, pool, first);
}

void AccelCopyCompact(VkCommandBuffer cmd, VkAccelerationStructureKHR src, VkAccelerationStructureKHR dst)
{
	VkCopyAccelerationStructureInfoKHR copy = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR };
	copy.src = src;
	copy.dst = dst;
	copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
	vkCmdCopyAccelerationStructureKHR(cmd, &copy);
}

}
