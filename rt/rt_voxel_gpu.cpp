// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The voxel models on the GPU (rt_voxel.h): a level's models are meshed on the CPU, built in
// batches as BLASes with a geometry per face direction, compacted, and their colour volumes
// uploaded; models of other levels are freed. A frame the level did not list builds on demand.
// With SoftTrace a model has no mesh: its BLAS is a voxel grid of its solid cells (rt_soft.cpp).

#include "rt_voxel.h"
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
constexpr VkDeviceSize kGridBatchBytes = 32ull << 20;
// Grids meshed at once, their solids a byte a cell: a page's 512 MB can't hold a level's all, and
// natively shares would leave cores idle (the zoo's 1.0 s took 2.5).
#ifdef __EMSCRIPTEN__
constexpr VkDeviceSize kMeshBatchCells = 16ull << 20;
#else
constexpr VkDeviceSize kMeshBatchCells = ~0ull;
#endif

struct GpuModel
{
	Buffer volume;
	Accel blas;
	VkDeviceSize blasBytes = 0;
	uint32_t triangles = 0;
	bool failed = false;	// not tried again
};

struct VoxelGpu
{
	AccelSizeQueries queries = {};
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
	FlushBuffer(G.table);
}

void FreeModel(int32_t id)
{
	GpuModel &m = G.models[id];
	DestroyAccel(m.blas);
	DestroyBuffer(m.volume);
	m.triangles = 0;
	WriteEntries(id, GpuVoxelModel{});
}

bool Prepare()
{
	const int32_t count = VoxelModelCount();
	if ((int32_t)G.models.size() == count && G.table)
		return true;
	if (!SoftTrace() && !G.queries && !CreateAccelSizeQueries(G.queries, kBatchModels))
		return false;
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
	FlushBuffer(G.indices);
	G.indexQuads = n;
	return true;
}

struct Pending
{
	int32_t id = -1;
	VoxelMesh mesh;
	AccelGeometry geometries[6];
	AccelSizes sizes;
	VkDeviceSize vertexOffset = 0, volumeOffset = 0, scratchOffset = 0;
	Accel temp;
};

constexpr uint32_t kBuildFlags = kAccelFastTrace | kAccelAllowCompaction;

// The geometries over the vertices at base: one per direction, quads after quads.
void Describe(Pending &p, const Buffer *vertices, VkDeviceAddress base)
{
	VkDeviceSize offset = 0;
	for (int d = 0; d < 6; d++)
	{
		AccelGeometry &g = p.geometries[d];
		g = AccelGeometry();
		g.kind = AccelKind::Triangles;
		g.data = base + offset;
		g.buffer = vertices;
		g.vertexStride = 8;
		g.halfVertices = true;
		g.maxVertex = p.mesh.quads[d] ? p.mesh.quads[d] * 4 - 1 : 0;
		g.indices = G.indices.address;
		g.indexBuffer = &G.indices;
		g.opaque = true;
		g.count = p.mesh.quads[d] * 2;
		offset += (VkDeviceSize)p.mesh.quads[d] * 4 * 8;
	}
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
		scratchBytes = Align(scratchBytes + p.sizes.buildScratch, AccelScratchAlignment());
		for (uint32_t q : p.mesh.quads)
			quads = std::max(quads, q);
	}
	Buffer vertices, staging, scratch;
	bool ok = EnsureIndices(quads)
		&& CreateBuffer(vertices, std::max<VkDeviceSize>(vertexBytes, 16), kBuildInput, Memory::Upload, "voxel.vertices")
		&& CreateBuffer(staging, std::max<VkDeviceSize>(volumeBytes, 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Upload,
			"staging")
		&& CreateBuffer(scratch, scratchBytes + AccelScratchAlignment(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Gpu,
			"voxel.scratch");
	for (uint32_t i = 0; ok && i < count; i++)
	{
		Pending &p = batch[i];
		GpuModel &m = G.models[p.id];
		memcpy(vertices.mapped + p.vertexOffset, p.mesh.vertices.data(), p.mesh.vertices.size() * 2);
		memcpy(staging.mapped + p.volumeOffset, p.mesh.volume.data(), p.mesh.volume.size());
		Describe(p, &vertices, vertices.address + p.vertexOffset);
		ok = CreateBuffer(m.volume, Align(p.mesh.volume.size(), 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
				| VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, "voxel.volume")
			&& CreateAccel(p.temp, AccelKind::Triangles, p.sizes.size, "voxel.blas.uncompacted");
	}
	if (ok)
	{
		FlushBuffer(vertices);
		FlushBuffer(staging);
	}

	std::vector<const Accel *> temps(count);
	Cmd cmd = ok ? BeginOneShot() : nullptr;
	ok = cmd != nullptr;
	if (ok)
	{
		PassScope pass(cmd, "voxel.build");
		for (uint32_t i = 0; i < count; i++)
		{
			Pending &p = batch[i];
			CopyBuffer(cmd, staging, p.volumeOffset, G.models[p.id].volume, 0, Align(p.mesh.volume.size(), 4));
			BuildAccel(cmd, p.temp, p.geometries, 6, kBuildFlags, false, scratch, p.scratchOffset);
			temps[i] = &p.temp;
		}
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		WriteCompactedSizes(cmd, temps.data(), count, G.queries);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}

	std::vector<uint64_t> compacted(count, 0);
	ok = ok && ReadCompactedSizes(G.queries, count, compacted.data());
	for (uint32_t i = 0; ok && i < count; i++)
	{
		GpuModel &m = G.models[batch[i].id];
		ok = compacted[i] > 0 && CreateAccel(m.blas, AccelKind::Triangles, compacted[i], "voxel.blas");
		m.blasBytes = compacted[i];
	}
	cmd = ok ? BeginOneShot() : nullptr;
	ok = cmd != nullptr;
	if (ok)
	{
		PassScope pass(cmd, "voxel.compact");
		for (uint32_t i = 0; i < count; i++)
			CopyAccelCompact(cmd, batch[i].temp, G.models[batch[i].id].blas);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_MEMORY_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}

	for (uint32_t i = 0; i < count; i++)
	{
		Pending &p = batch[i];
		DestroyAccel(p.temp);
		GpuModel &m = G.models[p.id];
		if (!ok)
		{
			FreeModel(p.id);
			m.failed = true;
			continue;
		}
		const VoxelModel &model = VoxelModelAt(p.id);
		m.triangles = 0;
		for (uint32_t q : p.mesh.quads)
			m.triangles += q * 2;
		GpuVoxelModel entry = {};
		entry.volume = Addr(m.volume.address);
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

// SoftTrace: each model's volume and the grid of its solid, in batches of kGridBatchBytes of volumes.
bool BuildGrids(std::vector<Pending> &pending)
{
	bool all = true;
	for (size_t first = 0, last; first < pending.size(); first = last)
	{
		VkDeviceSize bytes = 0;
		for (last = first; last < pending.size()
			&& (last == first || bytes + pending[last].mesh.volume.size() <= kGridBatchBytes); last++)
		{
			pending[last].volumeOffset = bytes;
			bytes = Align(bytes + pending[last].mesh.volume.size(), 16);
		}
		Buffer staging;
		bool ok = CreateBuffer(staging, std::max<VkDeviceSize>(bytes, 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging,
			"staging");
		for (size_t i = first; ok && i < last; i++)
		{
			Pending &p = pending[i];
			GpuModel &m = G.models[p.id];
			const VoxelModel &model = VoxelModelAt(p.id);
			memcpy(staging.mapped + p.volumeOffset, p.mesh.volume.data(), p.mesh.volume.size());
			AccelGeometry &g = p.geometries[0];
			g = AccelGeometry();
			g.kind = AccelKind::Voxels;
			g.host = p.mesh.solid.data();
			g.cells[0] = (uint32_t)model.sx;
			g.cells[1] = (uint32_t)model.sy;
			g.cells[2] = (uint32_t)model.sz;
			g.count = 1;
			p.sizes = AccelBuildSizes(g, 0);
			ok = CreateBuffer(m.volume, Align(p.mesh.volume.size(), 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
					| VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, "voxel.volume")
				&& CreateAccel(m.blas, AccelKind::Voxels, p.sizes.size, "voxel.grid");
		}
		if (ok)
			FlushBuffer(staging);
		Cmd cmd = ok ? BeginOneShot() : nullptr;
		ok = cmd != nullptr;
		if (ok)
		{
			PassScope pass(cmd, "voxel.build");
			for (size_t i = first; i < last; i++)
			{
				Pending &p = pending[i];
				GpuModel &m = G.models[p.id];
				CopyBuffer(cmd, staging, p.volumeOffset, m.volume, 0, Align(p.mesh.volume.size(), 4));
				BuildAccel(cmd, m.blas, p.geometries[0], 0, false, staging, 0);
			}
			GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
			pass.End();
			ok = EndOneShot(cmd);
		}
		for (size_t i = first; i < last; i++)
		{
			GpuModel &m = G.models[pending[i].id];
			if (!ok)
			{
				FreeModel(pending[i].id);
				m.failed = true;
				continue;
			}
			const VoxelModel &model = VoxelModelAt(pending[i].id);
			m.blasBytes = pending[i].sizes.size;
			m.triangles = 0;
			GpuVoxelModel entry = {};
			entry.volume = Addr(m.volume.address);
			entry.sx = (uint)model.sx;
			entry.sy = (uint)model.sy;
			entry.sz = (uint)model.sz;
			WriteEntries(pending[i].id, entry);
		}
		DestroyBuffer(staging);
		all &= ok;
	}
	return all;
}

void Mesh(const int32_t *ids, size_t count, std::vector<Pending> &pending)
{
	pending.resize(count);
	std::atomic<size_t> next{ 0 };
	VoxelRunThreads([&]() {
		for (size_t i; (i = next++) < count;)
		{
			pending[i].id = ids[i];
			VoxelMeshModel(VoxelModelAt(ids[i]), pending[i].mesh, SoftTrace());
		}
	}, count);
}

// Meshes the models on every core, then builds them in batches that fit kBatchBytes; grids
// kMeshBatchCells of cells at a time.
bool Build(const std::vector<int32_t> &ids)
{
	std::vector<Pending> pending;
	if (SoftTrace())
	{
		bool ok = true;
		for (size_t first = 0, last; first < ids.size(); first = last)
		{
			VkDeviceSize cells = 0;
			for (last = first; last < ids.size(); last++)
			{
				const VoxelModel &model = VoxelModelAt(ids[last]);
				const VkDeviceSize c = (VkDeviceSize)model.sx * model.sy * model.sz;
				if (last > first && cells + c > kMeshBatchCells)
					break;
				cells += c;
			}
			Mesh(ids.data() + first, last - first, pending);
			ok &= BuildGrids(pending);
			pending.clear();
		}
		return ok;
	}
	Mesh(ids.data(), ids.size(), pending);

	// The index buffer first: Metal sizes a build without one as unindexed, with less scratch.
	uint32_t quads = 0;
	for (const Pending &p : pending)
		for (uint32_t q : p.mesh.quads)
			quads = std::max(quads, q);
	if (!EnsureIndices(quads))
		return false;
	for (Pending &p : pending)
	{
		Describe(p, nullptr, 0);
		p.sizes = AccelBuildSizes(p.geometries, 6, kBuildFlags);
	}
	bool ok = true;
	for (size_t first = 0; first < pending.size();)
	{
		size_t last = first;
		VkDeviceSize bytes = 0;
		while (last < pending.size() && last - first < kBatchModels
			&& (last == first || bytes + pending[last].sizes.size + pending[last].sizes.buildScratch <= kBatchBytes))
		{
			bytes += pending[last].sizes.size + pending[last].sizes.buildScratch;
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
	if (freeing && WaitBeforeFree("freeing voxel models"))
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
			blas += m.blasBytes;
			volumes += m.volume.size;
		}
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	if (SoftTrace())
		printf("RT voxels: %s: %u models for %d frames (%zu built), grids %.2f MB, volumes %.1f MB, %.0f ms%s\n", level,
			models, count, build.size(), blas / 1048576.0, volumes / 1048576.0, ms, ok ? "" : "; a build failed");
	else
		printf("RT voxels: %s: %u models for %d frames (%zu built), %llu triangles, BLAS %.1f MB, volumes %.1f MB, %.0f ms%s\n",
			level, models, count, build.size(), (unsigned long long)triangles, blas / 1048576.0, volumes / 1048576.0, ms,
			ok ? "" : "; a build failed");
	fflush(stdout);
	HeapReport("voxels");
}

const Accel *VoxelBlas(int32_t frame, int32_t &model)
{
	model = VoxelModelIndex(frame);
	if (model < 0 || !Prepare())
		return nullptr;
	GpuModel &m = G.models[model];
	if (!m.blas && !m.failed)
	{
		printf("RT voxels: frame %d was not in the level's list, built now\n", frame);
		Build({ model });
	}
	return m.blas ? &m.blas : nullptr;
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
	DestroyAccelSizeQueries(G.queries);
	G = VoxelGpu();
}

}
