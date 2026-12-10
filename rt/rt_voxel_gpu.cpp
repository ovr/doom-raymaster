// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The voxel models on the GPU (rt_voxel.h): a level's models are meshed on the CPU, built in
// batches as BLASes with a geometry per face direction, compacted, and their colour volumes
// uploaded; models of other levels are freed. A frame the level did not list builds on demand.

#include "rt_voxel.h"
#include "rt_accel.h"
#include "rt_diag.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace rt {

namespace {

constexpr VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
constexpr uint32_t kBatchModels = 256;
constexpr VkDeviceSize kBatchBytes = 256ull << 20;	// a batch's uncompacted BLASes and scratch

struct GpuModel
{
	Buffer blasBuffer, volume;
	VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
	VkDeviceAddress address = 0;
	uint32_t triangles = 0;
	bool failed = false;	// not tried again
};

struct VoxelGpu
{
	VkQueryPool queries = VK_NULL_HANDLE;
	Buffer indices;		// 0 1 2 0 2 3, 4 5 6 4 6 7, ...: every geometry's quads
	uint32_t indexQuads = 0;
	Buffer table;		// GpuVoxelModel per sprite frame, host-visible
	std::vector<GpuModel> models;
	std::vector<uint8_t> needed;
	bool shown = true;
};

VoxelGpu G;

// The table's entries of every frame that shows the model.
void WriteEntries(int32_t id, const GpuVoxelModel &entry)
{
	if (!G.table.mapped)
		return;
	for (int32_t f = 0; f < VoxelFrameCount(); f++)
		if (VoxelModelIndex(f) == id)
			memcpy(G.table.mapped + f * sizeof(GpuVoxelModel), &entry, sizeof(entry));
	vmaFlushAllocation(ctx.allocator, G.table.allocation, 0, VK_WHOLE_SIZE);
}

void FreeModel(int32_t id)
{
	GpuModel &m = G.models[id];
	DestroyAccel(m.blasBuffer, m.blas);
	DestroyBuffer(m.volume);
	m.address = 0;
	m.triangles = 0;
	WriteEntries(id, GpuVoxelModel{});
}

bool Prepare()
{
	const int32_t count = VoxelModelCount();
	if ((int32_t)G.models.size() == count && G.queries)
		return true;
	if (!G.queries)
	{
		VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
		qi.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
		qi.queryCount = kBatchModels;
		if (!Check(vkCreateQueryPool(ctx.device, &qi, nullptr, &G.queries), "vkCreateQueryPool"))
			return false;
	}
	G.models.resize(count);
	DestroyBuffer(G.table);
	if (!CreateBuffer(G.table, std::max<VkDeviceSize>(VoxelFrameCount(), 1) * sizeof(GpuVoxelModel),
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Upload, "voxel.models"))
		return false;
	memset(G.table.mapped, 0, G.table.size);
	return true;
}

bool EnsureIndices(uint32_t quads)
{
	if (quads <= G.indexQuads)
		return true;
	const uint32_t n = std::max(quads, G.indexQuads * 2);
	DestroyBuffer(G.indices);
	if (!CreateBuffer(G.indices, (VkDeviceSize)n * 6 * 4, kBuildInput, Memory::Upload, "voxel.indices"))
		return false;
	uint32_t *p = (uint32_t *)G.indices.mapped;
	for (uint32_t q = 0; q < n; q++, p += 6)
	{
		const uint32_t v = q * 4;
		p[0] = v;
		p[1] = v + 1;
		p[2] = v + 2;
		p[3] = v;
		p[4] = v + 2;
		p[5] = v + 3;
	}
	vmaFlushAllocation(ctx.allocator, G.indices.allocation, 0, VK_WHOLE_SIZE);
	G.indexQuads = n;
	return true;
}

struct Pending
{
	int32_t id = -1;
	VoxelMesh mesh;
	VkAccelerationStructureGeometryKHR geometries[6] = {};
	VkAccelerationStructureBuildRangeInfoKHR ranges[6] = {};
	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	VkAccelerationStructureBuildSizesInfoKHR sizes = {};
	VkDeviceSize vertexOffset = 0, volumeOffset = 0, scratchOffset = 0;
	Buffer tempBuffer;
	VkAccelerationStructureKHR temp = VK_NULL_HANDLE;
};

// The geometries over the vertices at base: one per direction, quads after quads.
void Describe(Pending &p, VkDeviceAddress base)
{
	VkDeviceSize offset = 0;
	for (int d = 0; d < 6; d++)
	{
		VkAccelerationStructureGeometryKHR &g = p.geometries[d];
		g = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
		g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
		VkAccelerationStructureGeometryTrianglesDataKHR &t = g.geometry.triangles;
		t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		t.vertexFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
		t.vertexData.deviceAddress = base + offset;
		t.vertexStride = 8;
		t.maxVertex = p.mesh.quads[d] ? p.mesh.quads[d] * 4 - 1 : 0;
		t.indexType = VK_INDEX_TYPE_UINT32;
		t.indexData.deviceAddress = G.indices.address;
		p.ranges[d] = {};
		p.ranges[d].primitiveCount = p.mesh.quads[d] * 2;
		offset += (VkDeviceSize)p.mesh.quads[d] * 4 * 8;
	}
	p.info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	p.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
		| VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
	p.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	p.info.geometryCount = 6;
	p.info.pGeometries = p.geometries;
}

VkDeviceSize Align(VkDeviceSize v, VkDeviceSize a)
{
	return (v + a - 1) & ~(a - 1);
}

// One batch: build every BLAS uncompacted, read their compacted sizes, copy them compact.
bool BuildBatch(Pending *batch, uint32_t count)
{
	VkDeviceSize vertexBytes = 0, volumeBytes = 0, scratchBytes = 0;
	uint32_t quads = 0;
	for (uint32_t i = 0; i < count; i++)
	{
		Pending &p = batch[i];
		p.vertexOffset = vertexBytes;
		vertexBytes = Align(vertexBytes + p.mesh.vertices.size() * 2, 16);
		p.volumeOffset = volumeBytes;
		volumeBytes = Align(volumeBytes + p.mesh.volume.size(), 16);
		p.scratchOffset = scratchBytes;
		scratchBytes = Align(scratchBytes + p.sizes.buildScratchSize, AccelScratchAlignment());
		for (uint32_t q : p.mesh.quads)
			quads = std::max(quads, q);
	}
	Buffer vertices, staging, scratch;
	bool ok = EnsureIndices(quads)
		&& CreateBuffer(vertices, std::max<VkDeviceSize>(vertexBytes, 16), kBuildInput, Memory::Upload, "voxel.vertices")
		&& CreateBuffer(staging, std::max<VkDeviceSize>(volumeBytes, 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Upload,
			"staging")
		&& CreateBuffer(scratch, AccelScratchBytes(scratchBytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Gpu,
			"voxel.scratch");
	for (uint32_t i = 0; ok && i < count; i++)
	{
		Pending &p = batch[i];
		GpuModel &m = G.models[p.id];
		memcpy(vertices.mapped + p.vertexOffset, p.mesh.vertices.data(), p.mesh.vertices.size() * 2);
		memcpy(staging.mapped + p.volumeOffset, p.mesh.volume.data(), p.mesh.volume.size());
		Describe(p, vertices.address + p.vertexOffset);
		ok = CreateBuffer(m.volume, Align(p.mesh.volume.size(), 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
				| VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, "voxel.volume")
			&& CreateAccel(p.tempBuffer, p.temp, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
				p.sizes.accelerationStructureSize, "voxel.blas.uncompacted");
	}
	if (ok)
	{
		vmaFlushAllocation(ctx.allocator, vertices.allocation, 0, VK_WHOLE_SIZE);
		vmaFlushAllocation(ctx.allocator, staging.allocation, 0, VK_WHOLE_SIZE);
	}

	std::vector<VkAccelerationStructureKHR> temps(count);
	VkCommandBuffer cmd = ok ? BeginOneShot() : VK_NULL_HANDLE;
	ok = cmd != VK_NULL_HANDLE;
	if (ok)
	{
		PassScope pass(cmd, "voxel.build");
		for (uint32_t i = 0; i < count; i++)
		{
			Pending &p = batch[i];
			const VkBufferCopy copy = { p.volumeOffset, 0, p.mesh.volume.size() };
			vkCmdCopyBuffer(cmd, staging.buffer, G.models[p.id].volume.buffer, 1, &copy);
			p.info.dstAccelerationStructure = p.temp;
			p.info.scratchData.deviceAddress = AccelScratchAddress(scratch, p.scratchOffset);
			const VkAccelerationStructureBuildRangeInfoKHR *ranges = p.ranges;
			vkCmdBuildAccelerationStructuresKHR(cmd, 1, &p.info, &ranges);
			temps[i] = p.temp;
		}
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		AccelWriteCompactedSizes(cmd, temps.data(), count, G.queries, 0);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}

	std::vector<uint64_t> compacted(count, 0);
	ok = ok && Check(vkGetQueryPoolResults(ctx.device, G.queries, 0, count, count * sizeof(uint64_t), compacted.data(),
		sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
	for (uint32_t i = 0; ok && i < count; i++)
	{
		GpuModel &m = G.models[batch[i].id];
		ok = compacted[i] > 0 && CreateAccel(m.blasBuffer, m.blas, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
			compacted[i], "voxel.blas");
	}
	cmd = ok ? BeginOneShot() : VK_NULL_HANDLE;
	ok = cmd != VK_NULL_HANDLE;
	if (ok)
	{
		PassScope pass(cmd, "voxel.compact");
		for (uint32_t i = 0; i < count; i++)
			AccelCopyCompact(cmd, batch[i].temp, G.models[batch[i].id].blas);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_MEMORY_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}

	for (uint32_t i = 0; i < count; i++)
	{
		Pending &p = batch[i];
		DestroyAccel(p.tempBuffer, p.temp);
		GpuModel &m = G.models[p.id];
		if (!ok)
		{
			FreeModel(p.id);
			m.failed = true;
			continue;
		}
		const VoxelModel &model = VoxelModelAt(p.id);
		m.address = AccelAddress(m.blas);
		m.triangles = 0;
		for (uint32_t q : p.mesh.quads)
			m.triangles += q * 2;
		GpuVoxelModel entry = {};
		entry.volume = m.volume.address;
		entry.sx = (uint)model.sx;
		entry.sy = (uint)model.sy;
		entry.sz = (uint)model.sz;
		WriteEntries(p.id, entry);
	}
	DestroyBuffer(scratch);
	DestroyBuffer(staging);
	DestroyBuffer(vertices);
	return ok;
}

// Meshes the models on every core, then builds them in batches that fit kBatchBytes.
bool Build(const std::vector<int32_t> &ids)
{
	std::vector<Pending> pending(ids.size());
	std::atomic<size_t> next{ 0 };
	auto work = [&]() {
		for (size_t i; (i = next++) < ids.size();)
		{
			pending[i].id = ids[i];
			VoxelMeshModel(VoxelModelAt(ids[i]), pending[i].mesh);
		}
	};
	std::vector<std::thread> threads;
	const unsigned n = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
	for (unsigned i = 0; i < std::min<size_t>(n, ids.size()); i++)
		threads.emplace_back(work);
	for (std::thread &t : threads)
		t.join();

	for (Pending &p : pending)
	{
		Describe(p, 0);
		uint32_t primitives[6];
		for (int d = 0; d < 6; d++)
			primitives[d] = p.ranges[d].primitiveCount;
		p.sizes = AccelBuildSizes(p.info, primitives);
	}
	bool ok = true;
	for (size_t first = 0; first < pending.size();)
	{
		size_t last = first;
		VkDeviceSize bytes = 0;
		while (last < pending.size() && last - first < kBatchModels
			&& (last == first || bytes + pending[last].sizes.accelerationStructureSize
				+ pending[last].sizes.buildScratchSize <= kBatchBytes))
		{
			bytes += pending[last].sizes.accelerationStructureSize + pending[last].sizes.buildScratchSize;
			last++;
		}
		ok &= BuildBatch(&pending[first], (uint32_t)(last - first));
		first = last;
	}
	return ok;
}

}

void VoxelSetLevelFrames(const int32_t *frames, int32_t count, const char *level)
{
	if (!VoxelModelCount() || !Prepare())
		return;
	const auto start = std::chrono::steady_clock::now();
	G.needed.assign(G.models.size(), 0);
	for (int32_t i = 0; i < count; i++)
	{
		const int32_t model = VoxelModelIndex(frames[i]);
		if (model >= 0)
			G.needed[model] = 1;
	}
	bool freeing = false;
	for (size_t id = 0; id < G.models.size(); id++)
		freeing |= G.models[id].blas && !G.needed[id];
	if (freeing && WaitIdle("freeing voxel models"))
		for (size_t id = 0; id < G.models.size(); id++)
			if (G.models[id].blas && !G.needed[id])
				FreeModel((int32_t)id);
	std::vector<int32_t> build;
	for (size_t id = 0; id < G.models.size(); id++)
		if (G.needed[id] && !G.models[id].blas && !G.models[id].failed)
			build.push_back((int32_t)id);
	const bool ok = build.empty() || Build(build);

	uint32_t models = 0;
	uint64_t triangles = 0;
	VkDeviceSize blas = 0, volumes = 0;
	for (const GpuModel &m : G.models)
		if (m.blas)
		{
			models++;
			triangles += m.triangles;
			blas += m.blasBuffer.size;
			volumes += m.volume.size;
		}
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	printf("RT voxels: %s: %u models for %d frames (%zu built), %llu triangles, BLAS %.1f MB, volumes %.1f MB, %.0f ms%s\n",
		level, models, count, build.size(), (unsigned long long)triangles, blas / 1048576.0, volumes / 1048576.0, ms,
		ok ? "" : "; a build failed");
	fflush(stdout);
}

VkDeviceAddress VoxelBlas(int32_t frame, int32_t &model)
{
	model = VoxelModelIndex(frame);
	if (model < 0 || !Prepare())
		return 0;
	GpuModel &m = G.models[model];
	if (!m.blas && !m.failed)
	{
		printf("RT voxels: frame %d was not in the level's list, built now\n", frame);
		Build({ model });
	}
	return m.address;
}

VkDeviceAddress VoxelModelTable()
{
	return G.table.address;
}

void VoxelSetShown(bool shown)
{
	G.shown = shown;
}

bool VoxelShown()
{
	return G.shown;
}

void VoxelGpuDestroy()
{
	for (size_t id = 0; id < G.models.size(); id++)
		FreeModel((int32_t)id);
	DestroyBuffer(G.indices);
	DestroyBuffer(G.table);
	if (G.queries)
		vkDestroyQueryPool(ctx.device, G.queries, nullptr);
	G = VoxelGpu();
}

}
