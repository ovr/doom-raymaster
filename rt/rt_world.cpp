// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world's acceleration structures. A frame with a view records, after the global barrier:
//
//   heights_cs, BLASes   walls and flats, masked middles: when a height or a wall's presence changed
//   things BLAS, TLAS    every frame: the things' AABBs (rt_things.cpp), three instances, the voxel things
//
// The view's passes (rt_view.cpp, rt_path.cpp) then trace them.

#include "rt_world.h"
#include "rt_light.h"
#include "rt_diag.h"
#include "rt_level.h"
#include "rt_things.h"

#include "heights_cs.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>

using namespace rt;

static_assert(offsetof(rt_view_t, scalelight) == RT_VIEW_SCALELIGHT);
static_assert(offsetof(rt_view_t, zlight) == RT_VIEW_ZLIGHT);
static_assert(sizeof(GpuView) == RT_VIEW_SCALELIGHT);
static_assert(sizeof(rt_sector_state_t) == 16 && sizeof(rt_side_state_t) == 16);
static_assert(sizeof(GpuSeg) == 32 && sizeof(GpuSurface) == 16 && sizeof(GpuTexture) == 16);

namespace {

constexpr uint32_t kInstances = 3;		// the world, the things, the masked middles; then voxel things
constexpr uint32_t kMaxInstances = kInstances + RT_MAX_VOXEL_THINGS;
static_assert(kInstances == RT_VOXEL_INSTANCE_BASE);
// Begin and end of: the world's BLASes, the things BLAS and TLAS.
constexpr uint32_t kQueriesPerFrame = 4;
constexpr uint32_t kRefitsPerBuild = 64;
constexpr VkBufferUsageFlags kShaderBuffer = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

struct Stats
{
	double sum = 0, max = 0;
	uint32_t count = 0;
	void Add(double ms)
	{
		sum += ms;
		max = std::max(max, ms);
		count++;
	}
	double Mean() const { return count ? sum / count : 0; }
};

struct World
{
	Pipeline heights = nullptr;
	VkDeviceSize scratchAlignment = 256;
	TimestampPool queries = nullptr;
	bool blasTimed[kFramesInFlight] = {};
	bool tlasTimed[kFramesInFlight] = {};

	Buffer scratch;
	Buffer instances[kFramesInFlight];	// host-visible, written before the frame records
	Accel tlas;
	VkDeviceSize tlasScratch = 0;

	bool resources = false;
	uint32_t numtextures = 0, numflats = 0;
	std::vector<Image> images;
	std::vector<GpuTexture> textureTable;
	Buffer textures, colormaps;

	bool level = false;
	std::string name;
	int32_t numsectors = 0, numsides = 0;
	uint32_t numsegs = 0, numsurfaces = 0;
	uint32_t vertexCount = 0, triangleCount = 0;
	Buffer xy, rules, vertices, indices, triSurface, surfaces, segs;
	Accel blas;
	uint32_t maskedTriangles = 0;
	Buffer maskedIndices, maskedTriSurface;
	Accel maskedBlas;
	VkDeviceSize maskedScratchOffset = 0;	// its own part of w.scratch: both BLASes build at once
	bool built = false;
	uint64_t builtKey = 0;
	uint32_t refits = 0;		// since the last full build
	// SoftTrace: the mesh on the host, its heights worked out here in place of heights_cs.
	std::vector<float> hostXy, hostVertices;
	std::vector<GpuRule> hostRules;
	std::vector<uint32_t> hostIndices, hostMaskedIndices;

	bool view = false;	// RT_SetFrame gave a view for this level
	int32_t tic = 0;
	uint64_t key = 0;
	rt_view_t frame = {};
	std::vector<rt_sector_state_t> sectors;
	std::vector<rt_sector_state_t> recordedSectors;	// as the frame recorded last had them
	std::vector<rt_side_state_t> sides;
	std::vector<int32_t> translation;
	bool masked = false;		// RT_SetScreenMask gave a mask: this frame shows a 3D view

	std::vector<AccelInstance> instanceList;
	Stats buildTime, tlasTime;
	uint64_t thingsInBlas = 0, voxelThings = 0;
};

World w;

// A GPU buffer filled through a staging buffer; one-shot, so only at load time.
bool UploadBuffer(Buffer &dst, const void *data, VkDeviceSize size, VkBufferUsageFlags usage, const char *name)
{
	const VkDeviceSize bytes = std::max<VkDeviceSize>(size, 16);
	Buffer staging;
	if (!CreateBuffer(dst, bytes, usage | kShaderBuffer | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, name)
		|| !CreateBuffer(staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging, "staging"))
		return false;
	memset(staging.mapped, 0, bytes);
	if (size)
		memcpy(staging.mapped, data, size);
	FlushBuffer(staging);
	Cmd cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "upload.buffer");
		CopyBuffer(cmd, staging, 0, dst, 0, bytes);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}
	DestroyBuffer(staging);
	return ok;
}

VkDeviceAddress Aligned(VkDeviceAddress address, VkDeviceSize alignment)
{
	return (address + alignment - 1) & ~(alignment - 1);
}

void DestroyLevel()
{
	DestroyAccel(w.blas);
	DestroyAccel(w.maskedBlas);
	w.maskedTriangles = 0;
	for (Buffer *b : { &w.xy, &w.rules, &w.vertices, &w.indices, &w.triSurface, &w.surfaces, &w.segs,
			&w.maskedIndices, &w.maskedTriSurface })
		DestroyBuffer(*b);
	w.level = w.built = w.view = false;
}

// Changes that move vertices: sector heights, sky ceilings and which wall textures are set.
uint64_t GeometryKey()
{
	uint64_t h = 14695981039346656037ull;
	auto mix = [&](uint32_t v) { h = (h ^ v) * 1099511628211ull; };
	for (const rt_sector_state_t &s : w.sectors)
	{
		mix((uint32_t)s.floorheight);
		mix((uint32_t)s.ceilingheight);
		mix(s.ceilingpic == w.frame.skyflatnum);
	}
	for (const rt_side_state_t &s : w.sides)
		mix((s.toptexture != 0) | (s.bottomtexture != 0) << 1 | (s.midtexture != 0) << 2);
	return h;
}

void CollectTimes(uint32_t frame)
{
	const double period = TimestampPeriodMs();
	auto read = [&](bool &timed, uint32_t pair, Stats &stats) {
		uint64_t t[2];
		if (timed && ReadTimestamps(w.queries, frame * kQueriesPerFrame + pair * 2, 2, t))
			stats.Add((t[1] - t[0]) * period);
		timed = false;
	};
	read(w.blasTimed[frame], 0, w.buildTime);
	read(w.tlasTimed[frame], 1, w.tlasTime);
}

uint32_t BlasFlags()
{
	return kAccelFastTrace | kAccelAllowUpdate;
}

// Rebuilt each frame with hundreds of voxel things: it builds fast.
uint32_t TlasFlags()
{
	return kAccelFastBuild;
}

// The masked middles are not opaque: the view tests their texels in the candidate loop.
AccelGeometry TriangleGeometry(bool masked = false)
{
	AccelGeometry g;
	g.kind = AccelKind::Triangles;
	g.data = w.vertices.address;
	g.buffer = &w.vertices;
	g.maxVertex = w.vertexCount - 1;
	g.indices = masked ? w.maskedIndices.address : w.indices.address;
	g.indexBuffer = masked ? &w.maskedIndices : &w.indices;
	g.opaque = !masked;
	g.count = masked ? w.maskedTriangles : w.triangleCount;
	g.host = w.hostVertices.data();
	g.hostIndices = masked ? w.hostMaskedIndices.data() : w.hostIndices.data();
	return g;
}

// heights_cs on the CPU: the software BLASes are built from the host's vertices.
void EvaluateHeights()
{
	const auto mid = [](const rt_side_state_t &s) { return s.midtexture != 0; };
	for (uint32_t i = 0; i < w.vertexCount; i++)
	{
		const GpuRule &rule = w.hostRules[i];
		const rt_sector_state_t &a = w.sectors[rule.a];
		int32_t z = a.floorheight;
		if (rule.op == RT_RULE_CEILING)
			z = a.ceilingheight;
		else if (rule.op == RT_RULE_MID_TOP)
			z = mid(w.sides[rule.c]) ? a.ceilingheight : a.floorheight;
		else if (rule.op >= RT_RULE_MASKED_BOTTOM)
		{
			const rt_sector_state_t &b = w.sectors[rule.b];
			const int32_t top = std::min(a.ceilingheight, b.ceilingheight);
			z = std::min(std::max(a.floorheight, b.floorheight), top);
			if (rule.op == RT_RULE_MASKED_TOP && mid(w.sides[rule.c]))
				z = std::max(z, top);
		}
		else if (rule.op >= RT_RULE_UPPER_BOTTOM)
		{
			const rt_sector_state_t &b = w.sectors[rule.b];
			if (rule.op == RT_RULE_UPPER_BOTTOM)
				z = std::min(std::max(b.ceilingheight, a.floorheight), a.ceilingheight);
			else if (rule.op == RT_RULE_UPPER_TOP)
				z = a.ceilingheight;
			else
				z = std::max(std::min(b.floorheight, a.ceilingheight), a.floorheight);
		}
		float *v = &w.hostVertices[(size_t)i * 3];
		v[0] = w.hostXy[(size_t)i * 2];
		v[1] = w.hostXy[(size_t)i * 2 + 1];
		v[2] = z / 65536.0f;
	}
}

AccelGeometry InstanceGeometry(uint32_t frame, uint32_t count)
{
	AccelGeometry g;
	g.kind = AccelKind::Instances;
	g.data = w.instances[frame].address;
	g.buffer = &w.instances[frame];
	g.count = count;
	return g;
}

// The instances of every frame slot and the TLAS, made once, big enough for every level, so
// set 0 is written before any frame.
bool CreateTlas()
{
	for (Buffer &b : w.instances)
		if (!CreateBuffer(b, InstanceBytes() * kMaxInstances, kBuildInput | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging,
				"world.instances"))
			return false;
	if (!CreateTimestamps(w.queries, kQueriesPerFrame * kFramesInFlight))
		return false;
	const AccelSizes sizes = AccelBuildSizes(InstanceGeometry(0, kMaxInstances), TlasFlags());
	w.tlasScratch = sizes.buildScratch;
	if (!CreateAccel(w.tlas, AccelKind::Instances, sizes.size, "world.tlas"))
		return false;
	BindTlas(w.tlas);
	return true;
}

}

namespace rt {

bool WorldCreate()
{
	w.scratchAlignment = AccelScratchAlignment();
	if (!kSoftOnly && !(w.heights = CreateComputePipeline(RT_SPIRV(heights_cs))))
		return false;
	return CreateTlas();
}

void WorldDestroy()
{
	DestroyLevel();
	ThingsDestroy();
	DestroyAccel(w.tlas);
	DestroyTimestamps(w.queries);
	DestroyPipeline(w.heights);
	for (Image &img : w.images)
		DestroyImage(img);
	for (Buffer &b : w.instances)
		DestroyBuffer(b);
	for (Buffer *b : { &w.scratch, &w.textures, &w.colormaps })
		DestroyBuffer(*b);
	w = World();
}

void WorldLoadResources(const rt_resources_t &r)
{
	if (w.resources)
		return;
	struct Source { const uint8_t *data; VkDeviceSize bytes, offset; VkFormat format; VkExtent2D extent; };
	std::vector<Source> sources;
	VkDeviceSize total = 0;
	auto add = [&](const uint8_t *data, uint32_t width, uint32_t height, VkFormat format, uint32_t texel) {
		const VkDeviceSize bytes = (VkDeviceSize)width * height * texel;
		sources.push_back({ data, bytes, total, format, { std::max(width, 1u), std::max(height, 1u) } });
		total += (std::max<VkDeviceSize>(bytes, 4) + 15) & ~15ull;
	};
	for (int32_t i = 0; i < r.numtextures; i++)
	{
		const rt_texture_t &t = r.textures[i];
		add(t.columns, (uint32_t)t.widthmask + 1, 128, VK_FORMAT_R8_UNORM, 1);
		add(t.composite, (uint32_t)t.width, (uint32_t)t.height, VK_FORMAT_R8G8_UNORM, 2);
	}
	for (int32_t i = 0; i < r.numflats; i++)
		add(r.flats + (size_t)i * 4096, 64, 64, VK_FORMAT_R8_UNORM, 1);

	Buffer staging;
	if (!CreateBuffer(staging, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging, "staging.textures"))
		return;
	memset(staging.mapped, 0, total);
	for (const Source &s : sources)
		if (s.bytes)
			memcpy(staging.mapped + s.offset, s.data, s.bytes);
	FlushBuffer(staging);

	w.images.resize(sources.size());
	bool ok = true;
	for (size_t i = 0; i < sources.size() && ok; i++)
		ok = CreateImage(w.images[i], sources[i].format, sources[i].extent,
			VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
			i >= (size_t)r.numtextures * 2 ? "flat" : i % 2 ? "texture.composite" : "texture.columns");
	Cmd cmd = ok ? BeginOneShot() : nullptr;
	if (cmd)
	{
		PassScope pass(cmd, "upload.textures");
		std::vector<Image *> images;
		std::vector<VkDeviceSize> offsets;
		for (size_t i = 0; i < sources.size(); i++)
		{
			images.push_back(&w.images[i]);
			offsets.push_back(sources[i].offset);
		}
		UploadImages(cmd, staging, images.data(), offsets.data(), images.size());
		pass.End();
		ok = EndOneShot(cmd);
	}
	DestroyBuffer(staging);
	for (size_t i = 0; i < w.images.size() && ok; i++)
		ok = BindTexture(w.images[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	if (!ok)
		return;

	// GpuTexture per texture, then a slot per flat.
	std::vector<uint32_t> table((size_t)r.numtextures * 4 + r.numflats);
	for (int32_t i = 0; i < r.numtextures; i++)
	{
		const GpuTexture t = { w.images[i * 2].textureSlot, w.images[i * 2 + 1].textureSlot,
			r.textures[i].widthmask, r.textures[i].heightfixed };
		memcpy(&table[(size_t)i * 4], &t, sizeof(t));
		w.textureTable.push_back(t);
	}
	for (int32_t i = 0; i < r.numflats; i++)
		table[(size_t)r.numtextures * 4 + i] = w.images[(size_t)r.numtextures * 2 + i].textureSlot;

	if (!UploadBuffer(w.textures, table.data(), table.size() * 4, 0, "world.textures")
		|| !UploadBuffer(w.colormaps, r.colormaps, 34 * 256, 0, "world.colormaps"))
		return;
	w.numtextures = (uint32_t)r.numtextures;
	w.numflats = (uint32_t)r.numflats;
	w.resources = true;
	printf("RT_LoadResources: %d textures, %d flats, %zu images, %.1f MB\n",
		r.numtextures, r.numflats, w.images.size(), total / 1048576.0);
	fflush(stdout);
}

void WorldLoadLevel(const rt_level_t &level)
{
	if (!WaitIdle("RT_LoadLevel"))
		return;
	DestroyLevel();

	LevelGeometry g;
	BuildLevelGeometry(level, g);
	LightsLoadLevel(level, g);
	w.vertexCount = (uint32_t)g.rules.size();
	w.triangleCount = (uint32_t)g.triSurface.size();
	if (SoftTrace())
	{
		w.hostXy = g.xy;
		w.hostRules = g.rules;
		w.hostIndices = g.indices;
		w.hostMaskedIndices = g.maskedIndices;
		w.hostVertices.assign((size_t)w.vertexCount * 3, 0.0f);
	}
	if (!UploadBuffer(w.xy, g.xy.data(), g.xy.size() * 4, 0, "level.xy")
		|| !UploadBuffer(w.rules, g.rules.data(), g.rules.size() * sizeof(GpuRule), 0, "level.rules")
		|| !CreateBuffer(w.vertices, (VkDeviceSize)w.vertexCount * 12, kShaderBuffer | kBuildInput, Memory::Gpu,
			"level.vertices")
		|| !UploadBuffer(w.indices, g.indices.data(), g.indices.size() * 4, kBuildInput, "level.indices")
		|| !UploadBuffer(w.triSurface, g.triSurface.data(), g.triSurface.size() * 4, 0, "level.triSurface")
		|| !UploadBuffer(w.surfaces, g.surfaces.data(), g.surfaces.size() * sizeof(GpuSurface), 0, "level.surfaces")
		|| !UploadBuffer(w.segs, g.segs.data(), g.segs.size() * sizeof(GpuSeg), 0, "level.segs"))
		return;
	w.numsegs = (uint32_t)g.segs.size();
	w.numsurfaces = (uint32_t)g.surfaces.size();

	w.maskedTriangles = (uint32_t)g.maskedTriSurface.size();
	const AccelSizes sizes = AccelBuildSizes(TriangleGeometry(), BlasFlags());
	if (!CreateAccel(w.blas, AccelKind::Triangles, sizes.size, "level.blas"))
		return;
	VkDeviceSize scratch = std::max({ sizes.buildScratch, sizes.updateScratch, w.tlasScratch });

	if (w.maskedTriangles)
	{
		if (!UploadBuffer(w.maskedIndices, g.maskedIndices.data(), g.maskedIndices.size() * 4, kBuildInput,
				"level.maskedIndices")
			|| !UploadBuffer(w.maskedTriSurface, g.maskedTriSurface.data(), g.maskedTriSurface.size() * 4, 0,
				"level.maskedTriSurface"))
			return;
		const AccelSizes masked = AccelBuildSizes(TriangleGeometry(true), BlasFlags());
		if (!CreateAccel(w.maskedBlas, AccelKind::Triangles, masked.size, "level.maskedBlas"))
			return;
		w.maskedScratchOffset = Aligned(scratch, w.scratchAlignment);
		scratch = w.maskedScratchOffset + std::max(masked.buildScratch, masked.updateScratch);
	}
	scratch += w.scratchAlignment;
	if (w.scratch.size < scratch)
	{
		DestroyBuffer(w.scratch);
		if (!CreateBuffer(w.scratch, scratch, kShaderBuffer, Memory::Gpu, "world.scratch"))
			return;
	}

	w.name = level.name;
	w.numsectors = level.numsectors;
	w.numsides = level.numsides;
	w.level = true;
	printf("RT_LoadLevel: %s: %zu polygons, %u vertices, %u triangles, %u masked, BLAS %.1f MB\n", level.name,
		g.polygons.size(), w.vertexCount, w.triangleCount, w.maskedTriangles, sizes.size / 1048576.0);
	fflush(stdout);
	HeapReport(level.name);
}

void WorldSetFrame(const rt_frame_t *f)
{
	ThingsSetFrame(f ? f->things : nullptr);
	if (!f || !w.level || !w.resources)
	{
		w.view = false;
		return;
	}
	w.tic = f->tic;
	w.frame = f->view;
	w.sectors.assign(f->sectors, f->sectors + w.numsectors);
	w.sides.assign(f->sides, f->sides + w.numsides);
	w.translation.resize(w.numtextures + w.numflats);
	memcpy(w.translation.data(), f->texturetranslation, w.numtextures * 4);
	memcpy(w.translation.data() + w.numtextures, f->flattranslation, w.numflats * 4);
	w.key = GeometryKey();
	w.view = true;
}

void WorldSetScreenMask(const uint8_t *mask)
{
	w.masked = mask != nullptr;
}

const rt_view_t *WorldView()
{
	return w.view && w.masked ? &w.frame : nullptr;
}

GpuTexture WorldTexture(int32_t texture)
{
	if (texture < 0 || (size_t)texture >= w.textureTable.size())
		return GpuTexture{};
	return w.textureTable[texture];
}

uint32_t WorldFlatTexture(int32_t flat)
{
	if (!w.resources || flat < 0 || (uint32_t)flat >= w.numflats)
		return UINT32_MAX;
	return w.images[(size_t)w.numtextures * 2 + flat].textureSlot;
}

void WorldBeginFrame(uint32_t frame)
{
	CollectTimes(frame);
}

void WorldLimits(GpuLimits &l)
{
	l.numsectors = (uint32_t)w.numsectors;
	l.numsides = (uint32_t)w.numsides;
	l.numsegs = w.numsegs;
	l.numsurfaces = w.numsurfaces;
	l.numtriangles = w.triangleCount;
	l.nummasked = w.maskedTriangles;
	l.numvertices = w.vertexCount;
	l.numtextures = w.numtextures;
	l.numflats = w.numflats;
}

const char *WorldMapName()
{
	return w.level ? w.name.c_str() : "-";
}

int32_t WorldTic()
{
	return w.tic;
}

WorldOutput WorldRecord(Cmd cmd, UploadRing &upload, uint32_t frame)
{
	WorldOutput out;
	if (!w.view || !w.masked)
		return out;

	const VkDeviceAddress view = upload.Push(&w.frame, sizeof(w.frame));
	const VkDeviceAddress sectors = upload.Push(w.sectors.data(), w.sectors.size() * sizeof(rt_sector_state_t));
	const VkDeviceAddress sides = upload.Push(w.sides.data(), w.sides.size() * sizeof(rt_side_state_t));
	const VkDeviceAddress translation = upload.Push(w.translation.data(), w.translation.size() * 4);
	if (w.recordedSectors.size() != w.sectors.size())
		w.recordedSectors = w.sectors;
	const VkDeviceAddress prevSectors =
		upload.Push(w.recordedSectors.data(), w.recordedSectors.size() * sizeof(rt_sector_state_t));
	w.recordedSectors = w.sectors;
	if (!view || !sectors || !sides || !translation || !prevSectors)
		return out;

	// The things' AABBs first: growing their BLAS moves it, and the instances name it.
	const Accel *thingsBlas = ThingsPrepare(frame);
	std::vector<AccelInstance> &instances = w.instanceList;
	instances.assign(kInstances, AccelInstance());
	instances[0].blas = w.blas ? &w.blas : nullptr;
	instances[0].mask = RT_MASK_WORLD;
	instances[1].blas = thingsBlas;
	instances[1].mask = RT_MASK_THINGS;
	instances[2].blas = w.maskedBlas ? &w.maskedBlas : nullptr;
	instances[2].mask = RT_MASK_MASKED;
	const std::vector<AccelInstance> &voxels = ThingsVoxelInstances();
	instances.insert(instances.end(), voxels.begin(),
		voxels.begin() + std::min<size_t>(voxels.size(), RT_MAX_VOXEL_THINGS));
	const uint32_t numInstances = (uint32_t)instances.size();

	PassScope worldPass(cmd, "world");
	const uint32_t query = frame * kQueriesPerFrame;
	ResetTimestamps(cmd, w.queries, query, kQueriesPerFrame);
	// The frame before may still trace the BLASes this one rebuilds.
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
	WriteInstances(cmd, w.instances[frame], instances.data(), numInstances);

	const bool rebuild = !w.built || w.key != w.builtKey;
	if (rebuild && SoftTrace())
		EvaluateHeights();
	else if (rebuild)
	{
		PassScope pass(cmd, "world.heights");
		BindPipeline(cmd, w.heights);
		HeightsPush hp = {};
		hp.xy = w.xy.address;
		hp.rules = w.rules.address;
		hp.vertices = w.vertices.address;
		hp.sectors = sectors;
		hp.sides = sides;
		hp.count = w.vertexCount;
		hp.skyflatnum = (uint32_t)w.frame.skyflatnum;
		Push(cmd, hp);
		Dispatch(cmd, (w.vertexCount + 63) / 64, 1, 1);
	}
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);
	if (rebuild)
	{
		PassScope pass(cmd, "world.blas");
		WriteTimestamp(cmd, w.queries, query);
		// Moving heights keep the triangles: a refit, with a full build now and then, as refits
		// let the boxes grow loose around what moved.
		const bool update = w.built && w.refits < kRefitsPerBuild;
		w.refits = update ? w.refits + 1 : 0;
		BuildAccel(cmd, w.blas, TriangleGeometry(), BlasFlags(), update, w.scratch, 0);
		if (w.maskedTriangles)
			BuildAccel(cmd, w.maskedBlas, TriangleGeometry(true), BlasFlags(), update, w.scratch, w.maskedScratchOffset);
		WriteTimestamp(cmd, w.queries, query + 1);
		w.blasTimed[frame] = true;
		w.built = true;
		w.builtKey = w.key;
	}

	// The TLAS build reads the BLASes and reuses the world BLAS's scratch.
	WriteTimestamp(cmd, w.queries, query + 2);
	ThingsRecordBuild(cmd);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
	{
		PassScope pass(cmd, "world.tlas");
		BuildAccel(cmd, w.tlas, InstanceGeometry(frame, numInstances), TlasFlags(), false, w.scratch, 0);
	}
	WriteTimestamp(cmd, w.queries, query + 3);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
	w.tlasTimed[frame] = true;
	w.thingsInBlas += ThingsInBlas();
	w.voxelThings += numInstances - kInstances;

	out.frame = view;
	out.sectors = sectors;
	out.sides = sides;
	out.translation = translation;
	out.segs = w.segs.address;
	out.surfaces = w.surfaces.address;
	out.triSurface = w.triSurface.address;
	out.textures = w.textures.address;
	out.colormaps = w.colormaps.address;
	out.maskedTriSurface = w.maskedTriSurface.address;
	out.tlas = w.tlas.address;
	out.numtextures = w.numtextures;
	out.numflats = w.numflats;
	out.view = &w.frame;
	out.prevSectors = prevSectors;
	out.sectorState = w.sectors.data();
	out.sideState = w.sides.data();
	out.translationState = w.translation.data();
	return out;
}

void WorldReport()
{
	if (!DeviceReady() || !WaitIdle("RT_Shutdown"))
		return;
	for (uint32_t f = 0; f < kFramesInFlight; f++)
		CollectTimes(f);
	if (w.buildTime.count)
		printf("RT world: BLASes built %u times (%u triangles, %u masked), %.3f ms mean, %.3f ms max\n",
			w.buildTime.count, w.triangleCount, w.maskedTriangles, w.buildTime.Mean(), w.buildTime.max);
	if (w.tlasTime.count)
		printf("RT things: things BLAS and TLAS %.3f ms mean, %.3f ms max over %u frames, %.1f things in the BLAS, "
			"%.1f voxel things\n", w.tlasTime.Mean(), w.tlasTime.max, w.tlasTime.count,
			(double)w.thingsInBlas / w.tlasTime.count, (double)w.voxelThings / w.tlasTime.count);
	fflush(stdout);
}

}
