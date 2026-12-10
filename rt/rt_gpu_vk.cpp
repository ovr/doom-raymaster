// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The GPU layer's commands on Vulkan (rt_local.h): what the passes recorded with raw calls
// before there was a Metal backend, moved here as it was.

#include "rt_vk.h"
#include "rt_diag.h"

#include <algorithm>
#include <cstring>

namespace rt {

bool DeviceReady()
{
	return ctx.device != VK_NULL_HANDLE;
}

bool DeviceLost()
{
	return ctx.lost;
}

bool RayTracing()
{
	return ctx.rayTracing;
}

int DeviceMessages()
{
	return ctx.debug ? (int)ctx.messages : -1;
}

const DebugOptions &DeviceOptions()
{
	return ctx.options;
}

uint32_t TextureSlotsUsed()
{
	return ctx.nextTextureSlot;
}

uint32_t ImageSlotsUsed()
{
	return ctx.nextImageSlot;
}

double TimestampPeriodMs()
{
	return ctx.properties.limits.timestampPeriod / 1e6;
}

bool FormatStorable(VkFormat format)
{
	VkFormatProperties properties = {};
	vkGetPhysicalDeviceFormatProperties(ctx.physical, format, &properties);
	return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

void FlushBuffer(const Buffer &b)
{
	if (b.allocation)
		vmaFlushAllocation(ctx.allocator, b.allocation, 0, VK_WHOLE_SIZE);
}

void InvalidateBuffer(const Buffer &b)
{
	if (b.allocation)
		vmaInvalidateAllocation(ctx.allocator, b.allocation, 0, VK_WHOLE_SIZE);
}

void DestroyPipeline(Pipeline &pipeline)
{
	if (pipeline && ctx.device)
		vkDestroyPipeline(ctx.device, pipeline, nullptr);
	pipeline = VK_NULL_HANDLE;
}

void PushBytes(Cmd cmd, const void *data, uint32_t size)
{
	vkCmdPushConstants(cmd, ctx.pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

void BindPipeline(Cmd cmd, Pipeline pipeline)
{
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
}

void Dispatch(Cmd cmd, uint32_t x, uint32_t y, uint32_t z)
{
	vkCmdDispatch(cmd, x, y, z);
}

void CopyBuffer(Cmd cmd, const Buffer &src, VkDeviceSize srcOffset, const Buffer &dst, VkDeviceSize dstOffset,
	VkDeviceSize size)
{
	const VkBufferCopy copy = { srcOffset, dstOffset, size };
	vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &copy);
}

void FillBuffer(Cmd cmd, const Buffer &b, uint32_t value)
{
	vkCmdFillBuffer(cmd, b.buffer, 0, VK_WHOLE_SIZE, value);
}

void UploadImages(Cmd cmd, const Buffer &staging, Image *const *images, const VkDeviceSize *offsets, size_t count)
{
	if (!count)
		return;
	std::vector<VkImageMemoryBarrier2> barriers(count, { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 });
	for (size_t i = 0; i < count; i++)
	{
		VkImageMemoryBarrier2 &b = barriers[i];
		b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = images[i]->image;
		b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		b.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
		b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	}
	VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependency.imageMemoryBarrierCount = (uint32_t)barriers.size();
	dependency.pImageMemoryBarriers = barriers.data();
	vkCmdPipelineBarrier2(cmd, &dependency);
	for (size_t i = 0; i < count; i++)
	{
		VkBufferImageCopy region = {};
		region.bufferOffset = offsets[i];
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { images[i]->extent.width, images[i]->extent.height, 1 };
		vkCmdCopyBufferToImage(cmd, staging.buffer, images[i]->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	}
	for (VkImageMemoryBarrier2 &b : barriers)
	{
		b.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
		b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}
	vkCmdPipelineBarrier2(cmd, &dependency);
}

void CopyImageToBuffer(Cmd cmd, const Image &image, VkOffset2D offset, VkExtent2D size, const Buffer &dst)
{
	VkBufferImageCopy region = {};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageOffset = { offset.x, offset.y, 0 };
	region.imageExtent = { size.width, size.height, 1 };
	vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer, 1, &region);
}

void CopyImage(Cmd cmd, const Image &src, const Image &dst, VkExtent2D size)
{
	VkImageCopy region = {};
	region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.dstSubresource = region.srcSubresource;
	region.extent = { size.width, size.height, 1 };
	vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

void ClearImage(Cmd cmd, const Image &image)
{
	const VkClearColorValue black = { { 0.0f, 0.0f, 0.0f, 1.0f } };
	const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	ImageBarrier(cmd, image, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	vkCmdClearColorImage(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &range);
}

bool CreateTimestamps(TimestampPool &pool, uint32_t count)
{
	VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
	qi.queryCount = count;
	return Check(vkCreateQueryPool(ctx.device, &qi, nullptr, &pool), "vkCreateQueryPool");
}

void DestroyTimestamps(TimestampPool &pool)
{
	if (pool && ctx.device)
		vkDestroyQueryPool(ctx.device, pool, nullptr);
	pool = VK_NULL_HANDLE;
}

void ResetTimestamps(Cmd cmd, TimestampPool pool, uint32_t first, uint32_t count)
{
	vkCmdResetQueryPool(cmd, pool, first, count);
}

void WriteTimestamp(Cmd cmd, TimestampPool pool, uint32_t index)
{
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, index);
}

bool ReadTimestamps(TimestampPool pool, uint32_t first, uint32_t count, uint64_t *ticks)
{
	return vkGetQueryPoolResults(ctx.device, pool, first, count, count * sizeof(uint64_t), ticks, sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
}

namespace {

VkAccelerationStructureTypeKHR TypeOf(AccelKind kind)
{
	return kind == AccelKind::Instances ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
		: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
}

VkBuildAccelerationStructureFlagsKHR BuildFlagsOf(uint32_t flags)
{
	VkBuildAccelerationStructureFlagsKHR f = 0;
	if (flags & kAccelFastTrace)
		f |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	if (flags & kAccelFastBuild)
		f |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
	if (flags & kAccelAllowUpdate)
		f |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
	if (flags & kAccelAllowCompaction)
		f |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
	return f;
}

// Not opaque: the masked middles and the things are tested in the shaders' candidate loops.
VkAccelerationStructureGeometryKHR GeometryOf(const AccelGeometry &g)
{
	VkAccelerationStructureGeometryKHR v = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	switch (g.kind)
	{
	case AccelKind::Triangles:
	{
		v.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		v.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
		VkAccelerationStructureGeometryTrianglesDataKHR &t = v.geometry.triangles;
		t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		t.vertexFormat = g.halfVertices ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32_SFLOAT;
		t.vertexData.deviceAddress = g.data;
		t.vertexStride = g.vertexStride;
		t.maxVertex = g.maxVertex;
		t.indexType = VK_INDEX_TYPE_UINT32;
		t.indexData.deviceAddress = g.indices;
		break;
	}
	case AccelKind::Boxes:
		v.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
		v.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
		v.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
		v.geometry.aabbs.data.deviceAddress = g.data;
		v.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);
		break;
	case AccelKind::Instances:
		v.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
		v.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
		v.geometry.instances.data.deviceAddress = g.data;
		break;
	}
	return v;
}

VkDeviceSize ScratchAlignment()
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

}

VkDeviceSize AccelScratchAlignment()
{
	return ScratchAlignment();
}

AccelSizes AccelBuildSizes(const AccelGeometry *g, uint32_t count, uint32_t flags)
{
	if (SoftTrace())
		return SoftBuildSizes(g, count);
	std::vector<VkAccelerationStructureGeometryKHR> geometries(count);
	std::vector<uint32_t> primitives(count);
	for (uint32_t i = 0; i < count; i++)
	{
		geometries[i] = GeometryOf(g[i]);
		primitives[i] = g[i].count;
	}
	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	info.type = TypeOf(g[0].kind);
	info.flags = BuildFlagsOf(flags);
	info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	info.geometryCount = count;
	info.pGeometries = geometries.data();
	VkAccelerationStructureBuildSizesInfoKHR sizes = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	vkGetAccelerationStructureBuildSizesKHR(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
		primitives.data(), &sizes);
	return { sizes.accelerationStructureSize, sizes.buildScratchSize, sizes.updateScratchSize };
}

bool CreateAccel(Accel &as, AccelKind kind, VkDeviceSize size, const char *name)
{
	if (SoftTrace())
		return SoftCreateAccel(as, kind, size, name);
	if (!CreateBuffer(as.storage, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, Memory::Gpu, name))
		return false;
	VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
	ci.buffer = as.storage.buffer;
	ci.size = size;
	ci.type = TypeOf(kind);
	if (!Check(vkCreateAccelerationStructureKHR(ctx.device, &ci, nullptr, &as.handle), "vkCreateAccelerationStructureKHR"))
		return false;
	SetName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, as.handle, name);
	VkAccelerationStructureDeviceAddressInfoKHR ai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	ai.accelerationStructure = as.handle;
	as.address = vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &ai);
	return true;
}

void DestroyAccel(Accel &as)
{
	if (as.soft)
		return SoftDestroyAccel(as);
	if (as.handle && ctx.device)
		vkDestroyAccelerationStructureKHR(ctx.device, as.handle, nullptr);
	DestroyBuffer(as.storage);
	as = Accel();
}

void BuildAccel(Cmd cmd, Accel &as, const AccelGeometry *g, uint32_t count, uint32_t flags, bool update,
	const Buffer &scratch, VkDeviceSize scratchOffset)
{
	if (as.soft)
		return SoftBuildAccel(cmd, as, g, count, update);
	VkAccelerationStructureGeometryKHR geometries[8];
	VkAccelerationStructureBuildRangeInfoKHR ranges[8] = {};
	count = std::min<uint32_t>(count, 8);
	for (uint32_t i = 0; i < count; i++)
	{
		geometries[i] = GeometryOf(g[i]);
		ranges[i].primitiveCount = g[i].count;
	}
	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	info.type = TypeOf(g[0].kind);
	info.flags = BuildFlagsOf(flags);
	info.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	info.srcAccelerationStructure = update ? as.handle : VK_NULL_HANDLE;
	info.dstAccelerationStructure = as.handle;
	info.geometryCount = count;
	info.pGeometries = geometries;
	const VkDeviceSize alignment = ScratchAlignment();
	info.scratchData.deviceAddress = ((scratch.address + alignment - 1) & ~(alignment - 1)) + scratchOffset;
	const VkAccelerationStructureBuildRangeInfoKHR *pRanges = ranges;
	vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &pRanges);
}

bool CreateAccelSizeQueries(AccelSizeQueries &queries, uint32_t count)
{
	VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qi.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
	qi.queryCount = count;
	return Check(vkCreateQueryPool(ctx.device, &qi, nullptr, &queries), "vkCreateQueryPool");
}

void DestroyAccelSizeQueries(AccelSizeQueries &queries)
{
	if (queries && ctx.device)
		vkDestroyQueryPool(ctx.device, queries, nullptr);
	queries = VK_NULL_HANDLE;
}

void WriteCompactedSizes(Cmd cmd, const Accel *const *as, uint32_t count, AccelSizeQueries queries)
{
	std::vector<VkAccelerationStructureKHR> handles(count);
	for (uint32_t i = 0; i < count; i++)
		handles[i] = as[i]->handle;
	vkCmdResetQueryPool(cmd, queries, 0, count);
	vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, count, handles.data(),
		VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, queries, 0);
}

bool ReadCompactedSizes(AccelSizeQueries queries, uint32_t count, uint64_t *sizes)
{
	return Check(vkGetQueryPoolResults(ctx.device, queries, 0, count, count * sizeof(uint64_t), sizes, sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
}

void CopyAccelCompact(Cmd cmd, const Accel &src, const Accel &dst)
{
	VkCopyAccelerationStructureInfoKHR copy = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR };
	copy.src = src.handle;
	copy.dst = dst.handle;
	copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
	vkCmdCopyAccelerationStructureKHR(cmd, &copy);
}

VkDeviceSize InstanceBytes()
{
	return sizeof(VkAccelerationStructureInstanceKHR);
}

void WriteInstances(Cmd, const Buffer &instances, const AccelInstance *list, uint32_t count)
{
	if (SoftTrace())
		return SoftWriteInstances(instances, list, count);
	VkAccelerationStructureInstanceKHR *v = (VkAccelerationStructureInstanceKHR *)instances.mapped;
	for (uint32_t i = 0; i < count; i++)
	{
		VkAccelerationStructureInstanceKHR &instance = v[i];
		instance = {};
		memcpy(instance.transform.matrix, list[i].transform, sizeof(instance.transform.matrix));
		instance.instanceCustomIndex = list[i].customIndex;
		instance.mask = list[i].mask;
		instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
			| (list[i].noOpaque ? VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR : 0);
		instance.accelerationStructureReference = list[i].blas ? list[i].blas->address : 0;	// 0: inactive
	}
	FlushBuffer(instances);
}

void BindTlas(const Accel &tlas)
{
	// The software TLAS reaches shaders by its address; set 0's binding stays unwritten.
	if (tlas.soft)
		return;
	VkWriteDescriptorSetAccelerationStructureKHR asWrite = {
		VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
	asWrite.accelerationStructureCount = 1;
	asWrite.pAccelerationStructures = &tlas.handle;
	VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite };
	write.dstSet = ctx.set;
	write.dstBinding = RT_BINDING_TLAS;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

}
