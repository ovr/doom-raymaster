// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The world in classic mode. A frame with a view records, after the global barrier:
//
//   heights_cs, BLASes   walls and flats, masked middles: when a height or a wall's presence changed
//   things BLAS, TLAS    every frame: the things' AABBs (rt_things.cpp) and three instances
//   trace_cs             a ray per view pixel -> w.hits, w.depth, and the columns each seg shows in
//   shade_cs             classic lighting and texturing of the hits -> w.dst, palette indices
//   things_cs            things, masked middles and the weapon over w.dst -> w.final
//
// palette_cs then puts the last of them into the view window; -rtcompare reads it back.

#include "rt_world.h"
#include "rt_light.h"
#include "rt_diag.h"
#include "rt_level.h"
#include "rt_things.h"

#include "heights_cs.h"
#include "shade_cs.h"
#include "trace_cs.h"

#include <stb_image_write.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>

using namespace rt;

static_assert(offsetof(rt_view_t, xtoviewangle) == RT_VIEW_XTOVIEWANGLE);
static_assert(offsetof(rt_view_t, yslope) == RT_VIEW_YSLOPE);
static_assert(offsetof(rt_view_t, distscale) == RT_VIEW_DISTSCALE);
static_assert(offsetof(rt_view_t, scalelight) == RT_VIEW_SCALELIGHT);
static_assert(offsetof(rt_view_t, zlight) == RT_VIEW_ZLIGHT);
static_assert(sizeof(GpuView) == RT_VIEW_XTOVIEWANGLE);
static_assert(sizeof(rt_sector_state_t) == 16 && sizeof(rt_side_state_t) == 16);
static_assert(sizeof(GpuSeg) == 32 && sizeof(GpuSurface) == 16 && sizeof(GpuTexture) == 16);

namespace {

constexpr uint32_t kInstances = 3;		// the world, the things, the masked middles; then voxel things
constexpr uint32_t kMaxInstances = kInstances + RT_MAX_VOXEL_THINGS;
static_assert(kInstances == RT_VOXEL_INSTANCE_BASE);
// Begin and end of: the world's BLASes, trace and shade, things BLAS and TLAS, things_cs.
constexpr uint32_t kQueriesPerFrame = 8;
constexpr uint32_t kRefitsPerBuild = 64;
constexpr uint32_t kScreenPixels = RT_SCREEN_WIDTH * RT_SCREEN_HEIGHT;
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
	bool compare = false;
	Pipeline heights = nullptr;
	Pipeline trace = nullptr;
	Pipeline shade = nullptr;
	VkDeviceSize scratchAlignment = 256;
	TimestampPool queries = nullptr;
	bool blasTimed[kFramesInFlight] = {};
	bool traceTimed[kFramesInFlight] = {};
	bool tlasTimed[kFramesInFlight] = {};
	bool thingsTimed[kFramesInFlight] = {};

	Buffer dst, hits, depth, final, readback;
	const Buffer *shown = nullptr;	// dst or final: what palette_cs got last
	Buffer scratch;
	Buffer instances[kFramesInFlight];	// host-visible, written before the frame records
	Accel tlas;
	VkDeviceSize tlasScratch = 0;

	bool resources = false;
	uint32_t numtextures = 0, numflats = 0;
	std::vector<Image> images;
	std::vector<GpuTexture> textureTable;
	Buffer textures, colormaps, tables;

	bool level = false;
	std::string name;
	int32_t numsectors = 0, numsides = 0;
	uint32_t numsegs = 0, numsurfaces = 0;
	uint32_t vertexCount = 0, triangleCount = 0;
	Buffer xy, rules, vertices, indices, triSurface, surfaces, segs, segColumns;
	Accel blas;
	uint32_t maskedTriangles = 0;
	Buffer maskedIndices, maskedTriSurface;
	Accel maskedBlas;
	VkDeviceSize maskedScratchOffset = 0;	// its own part of w.scratch: both BLASes build at once
	bool built = false;
	uint64_t builtKey = 0;
	bool refit = false;		// the modern view refits the BLAS when only heights move
	uint32_t refits = 0;		// since the last full build
	// SoftTrace: the mesh on the host, its heights worked out here in place of heights_cs.
	std::vector<float> hostXy, hostVertices;
	std::vector<GpuRule> hostRules;
	std::vector<uint32_t> hostIndices, hostMaskedIndices;

	bool view = false;	// RT_SetFrame gave a view for this level
	bool fresh = false;	// not yet traced
	bool compared = false;	// the frame recorded last copies its indices for -rtcompare
	int32_t tic = 0;
	uint64_t key = 0;
	rt_view_t frame = {};
	std::vector<rt_sector_state_t> sectors;
	std::vector<rt_sector_state_t> recordedSectors;	// as the frame recorded last had them
	std::vector<rt_side_state_t> sides;
	std::vector<int32_t> translation;
	std::vector<uint8_t> software;	// the software's 3D view, for -rtcompare
	bool masked = false;		// RT_SetScreenMask gave a mask: this frame shows a 3D view
	std::vector<uint8_t> mask;

	std::vector<AccelInstance> instanceList;
	Stats traceTime, buildTime, tlasTime, thingsTime;
	uint64_t thingsInBlas = 0, voxelThings = 0;

	uint32_t frames = 0;
	double matchSum = 0, worst = 2;
	uint64_t pixels = 0, mismatches[RT_HIT_KINDS] = {}, kinds[RT_HIT_KINDS] = {};	// by RT_HIT_*
	int32_t worstTic = 0;
	VkRect2D worstRect = {};
	std::vector<uint8_t> worstSoftware, worstGpu;
	std::vector<uint32_t> worstPalette;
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
			&w.segColumns, &w.maskedIndices, &w.maskedTriSurface })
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
	read(w.traceTimed[frame], 1, w.traceTime);
	read(w.tlasTimed[frame], 2, w.tlasTime);
	read(w.thingsTimed[frame], 3, w.thingsTime);
}

// The classic view keeps the BVH -rtcompare was measured with: a refit one may break ties.
uint32_t BlasFlags()
{
	return kAccelFastTrace | (w.refit ? kAccelAllowUpdate : 0);
}

// The modern view's TLAS, rebuilt each frame with hundreds of voxel things, builds fast.
uint32_t TlasFlags()
{
	return w.refit ? kAccelFastBuild : kAccelFastTrace;
}

// The masked middles are not opaque: things_cs tests their texels in the candidate loop.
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

// Software | GPU | difference (red where they differ) for the worst -rtcompare frame.
void WriteCompareImage()
{
	const int width = RT_SCREEN_WIDTH * 3, height = RT_SCREEN_HEIGHT;
	std::vector<uint8_t> rgba((size_t)width * height * 4, 0);
	const VkRect2D &r = w.worstRect;
	auto put = [&](int panel, int x, int y, uint32_t rgb) {
		uint8_t *p = &rgba[((size_t)y * width + panel * RT_SCREEN_WIDTH + x) * 4];
		p[0] = (rgb >> 16) & 0xff;
		p[1] = (rgb >> 8) & 0xff;
		p[2] = rgb & 0xff;
		p[3] = 0xff;
	};
	for (int y = 0; y < height; y++)
		for (int x = 0; x < RT_SCREEN_WIDTH; x++)
		{
			const size_t i = (size_t)y * RT_SCREEN_WIDTH + x;
			const bool inside = x >= r.offset.x && x < r.offset.x + (int)r.extent.width
				&& y >= r.offset.y && y < r.offset.y + (int)r.extent.height;
			const uint32_t sw = w.worstPalette[w.worstSoftware[i]];
			put(0, x, y, sw);
			put(1, x, y, inside ? w.worstPalette[w.worstGpu[i]] : sw);
			uint32_t diff = 0;
			if (inside && w.worstSoftware[i] != w.worstGpu[i])
				diff = 0xff0000;
			else if (inside)
			{
				const uint32_t l = (((sw >> 16) & 0xff) + ((sw >> 8) & 0xff) + (sw & 0xff)) / 9;
				diff = l << 16 | l << 8 | l;
			}
			put(2, x, y, diff);
		}
	if (stbi_write_png("rtcompare.png", width, height, 4, rgba.data(), width * 4))
		printf("RT compare: wrote rtcompare.png (software | GPU | differences in red), tic %d\n", w.worstTic);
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

bool WorldCreate(bool compare, bool refit)
{
	w.compare = compare;
	w.refit = refit;
	w.scratchAlignment = AccelScratchAlignment();

	if (kSoftOnly)
		return CreateTlas();
	w.heights = CreateComputePipeline(RT_SPIRV(heights_cs));
	w.trace = CreateComputePipeline(RT_SPIRV(trace_cs));
	w.shade = CreateComputePipeline(RT_SPIRV(shade_cs));
	if (!w.heights || !w.trace || !w.shade || !ThingsCreate()
		|| !CreateBuffer(w.dst, kScreenPixels * 4, kShaderBuffer | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Gpu, "classic.dst")
		|| !CreateBuffer(w.final, kScreenPixels * 4, kShaderBuffer | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Gpu,
			"classic.final")
		|| !CreateBuffer(w.hits, kScreenPixels * 4, kShaderBuffer, Memory::Gpu, "classic.hits")
		|| !CreateBuffer(w.depth, kScreenPixels * 4, kShaderBuffer, Memory::Gpu, "classic.depth")
		|| (compare && !CreateBuffer(w.readback, kScreenPixels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback,
			"compare.readback")))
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
	DestroyPipeline(w.trace);
	DestroyPipeline(w.shade);
	for (Image &img : w.images)
		DestroyImage(img);
	for (Buffer &b : w.instances)
		DestroyBuffer(b);
	for (Buffer *b : { &w.dst, &w.final, &w.hits, &w.depth, &w.readback, &w.scratch,
			&w.textures, &w.colormaps, &w.tables })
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

	std::vector<int32_t> trig(RT_TABLE_BYTES / 4);
	memcpy(trig.data(), r.finesine, 10240 * 4);
	memcpy(trig.data() + 10240, r.finetangent, 4096 * 4);
	memcpy(trig.data() + 10240 + 4096, r.tantoangle, 2049 * 4);

	if (!UploadBuffer(w.textures, table.data(), table.size() * 4, 0, "world.textures")
		|| !UploadBuffer(w.colormaps, r.colormaps, 34 * 256, 0, "world.colormaps")
		|| !UploadBuffer(w.tables, trig.data(), RT_TABLE_BYTES, 0, "world.tables"))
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
		|| !UploadBuffer(w.segs, g.segs.data(), g.segs.size() * sizeof(GpuSeg), 0, "level.segs")
		|| !CreateBuffer(w.segColumns, (VkDeviceSize)std::max<size_t>(g.segs.size(), 1) * RT_SCREEN_WIDTH * 4,
			kShaderBuffer | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, "level.segColumns"))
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
	if (w.compare)
		w.software.assign(f->screen, f->screen + kScreenPixels);
	w.key = GeometryKey();
	w.view = w.fresh = true;
}

void WorldSetScreenMask(const uint8_t *mask)
{
	w.masked = mask != nullptr;
	if (mask)
		w.mask.assign(mask, mask + kScreenPixels);
}

const rt_view_t *WorldView()
{
	return w.view && w.masked ? &w.frame : nullptr;
}

void WorldSkipCompare()
{
	w.fresh = false;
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

WorldOutput WorldRecord(Cmd cmd, UploadRing &upload, uint32_t frame, bool classic)
{
	WorldOutput out;
	w.compared = false;
	if (!w.view || !w.masked)
		return out;

	const VkDeviceAddress view = upload.Push(&w.frame, sizeof(w.frame));
	const VkDeviceAddress sectors = upload.Push(w.sectors.data(), w.sectors.size() * sizeof(rt_sector_state_t));
	const VkDeviceAddress sides = upload.Push(w.sides.data(), w.sides.size() * sizeof(rt_side_state_t));
	const VkDeviceAddress translation = upload.Push(w.translation.data(), w.translation.size() * 4);
	const VkDeviceAddress mask = classic ? upload.Push(w.mask.data(), kScreenPixels) : 0;
	if (w.recordedSectors.size() != w.sectors.size())
		w.recordedSectors = w.sectors;
	const VkDeviceAddress prevSectors = classic ? 0
		: upload.Push(w.recordedSectors.data(), w.recordedSectors.size() * sizeof(rt_sector_state_t));
	w.recordedSectors = w.sectors;
	if (!view || !sectors || !sides || !translation || (classic && !mask) || (!classic && !prevSectors))
		return out;

	// The things' AABBs first: growing their BLAS moves it, and the instances name it.
	const Accel *thingsBlas = ThingsPrepare(frame, w.frame);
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
	// The frame before may still trace the BLASes this one rebuilds, or read w.dst.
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
		const bool update = w.refit && w.built && w.refits < kRefitsPerBuild;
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
	WriteTimestamp(cmd, w.queries, query + 4);
	ThingsRecordBuild(cmd);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
	{
		PassScope pass(cmd, "world.tlas");
		BuildAccel(cmd, w.tlas, InstanceGeometry(frame, numInstances), TlasFlags(), false, w.scratch, 0);
	}
	WriteTimestamp(cmd, w.queries, query + 5);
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
	if (!classic)
		return out;

	TracePush tp = {};
	tp.view = view;
	tp.sectors = sectors;
	tp.sides = sides;
	tp.translation = translation;
	tp.segs = w.segs.address;
	tp.surfaces = w.surfaces.address;
	tp.triSurface = w.triSurface.address;
	tp.textures = w.textures.address;
	tp.colormaps = w.colormaps.address;
	tp.tables = w.tables.address;
	tp.dst = w.dst.address;
	tp.hits = w.hits.address;
	tp.segColumns = w.segColumns.address;
	tp.depth = w.depth.address;
	tp.numtextures = w.numtextures;
	tp.numflats = w.numflats;
	WriteTimestamp(cmd, w.queries, query + 2);
	{
		PassScope pass(cmd, "classic.trace");
		FillBuffer(cmd, w.segColumns, 0);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
		BindPipeline(cmd, w.trace);
		Push(cmd, tp);
		Dispatch(cmd, 1, (uint32_t)w.frame.height, 1);
	}
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
	{
		PassScope pass(cmd, "classic.shade");
		BindPipeline(cmd, w.shade);
		Dispatch(cmd, 1, (uint32_t)w.frame.height, 1);
	}
	WriteTimestamp(cmd, w.queries, query + 3);
	w.traceTimed[frame] = true;
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
		VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);

	w.shown = &w.dst;
	if (ThingsShown())
	{
		const VkDeviceAddress trace = upload.Push(&tp, sizeof(tp));
		WriteTimestamp(cmd, w.queries, query + 6);
		if (trace && ThingsRecordPass(cmd, upload, trace, w.maskedTriSurface.address, w.final.address,
				(uint32_t)w.frame.width))
		{
			WriteTimestamp(cmd, w.queries, query + 7);
			GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
				VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
			w.thingsTimed[frame] = true;
			w.shown = &w.final;
		}
	}

	if (w.compare && w.fresh)
	{
		PassScope pass(cmd, "compare.copy");
		CopyBuffer(cmd, *w.shown, 0, w.readback, 0, kScreenPixels * 4);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		w.compared = true;
	}
	w.fresh = false;

	out.indices = w.shown->address;
	out.mask = mask;
	out.x = (uint32_t)w.frame.windowx;
	out.y = (uint32_t)w.frame.windowy;
	out.width = (uint32_t)w.frame.scaledwidth;
	out.height = (uint32_t)w.frame.height;
	return out;
}

void WorldAfterSubmit(uint32_t slot, const uint32_t *palette)
{
	if (!w.compared)
		return;
	w.compared = false;
	if (!WaitSlot(slot, "the frame -rtcompare reads"))
		return;
	InvalidateBuffer(w.readback);
	const uint32_t *gpu = (const uint32_t *)w.readback.mapped;
	const rt_view_t &v = w.frame;
	// The shadow's fuzz is only a likeness of id's: its pixels are counted, not compared.
	uint32_t match = 0, total = 0;
	for (int y = v.windowy; y < v.windowy + v.height; y++)
		for (int x = v.windowx; x < v.windowx + v.scaledwidth; x++)
		{
			const size_t i = (size_t)y * RT_SCREEN_WIDTH + x;
			const uint32_t kind = std::min<uint32_t>((gpu[i] >> 8) & 15, RT_HIT_KINDS - 1);
			w.kinds[kind]++;
			if (kind == RT_HIT_FUZZ)
				continue;
			const bool same = w.software[i] == (uint8_t)gpu[i];
			match += same;
			w.mismatches[kind] += !same;
			total++;
		}
	if (!total)
		return;
	const double fraction = (double)match / total;
	w.pixels += total;
	w.frames++;
	w.matchSum += fraction;
	if (fraction < w.worst)
	{
		w.worst = fraction;
		w.worstTic = w.tic;
		w.worstRect = { { v.windowx, v.windowy }, { (uint32_t)v.scaledwidth, (uint32_t)v.height } };
		w.worstSoftware = w.software;
		w.worstGpu.resize(kScreenPixels);
		for (uint32_t i = 0; i < kScreenPixels; i++)
			w.worstGpu[i] = (uint8_t)gpu[i];
		w.worstPalette.assign(palette, palette + 256);
	}
}

bool WorldComposite(const uint8_t *screen, uint8_t *indices)
{
	memcpy(indices, screen, kScreenPixels);
	if (!w.view || !w.masked)
		return true;
	Buffer readback;
	Cmd cmd = nullptr;
	if (CreateBuffer(readback, kScreenPixels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, "readback.world"))
		cmd = BeginOneShot();
	bool ok = false;
	if (cmd)
	{
		PassScope pass(cmd, "readback.world");
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		CopyBuffer(cmd, w.shown ? *w.shown : w.dst, 0, readback, 0, kScreenPixels * 4);
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		InvalidateBuffer(readback);
		const uint32_t *gpu = (const uint32_t *)readback.mapped;
		const rt_view_t &v = w.frame;
		for (int y = v.windowy; y < v.windowy + v.height; y++)
			for (int x = v.windowx; x < v.windowx + v.scaledwidth; x++)
			{
				const size_t i = (size_t)y * RT_SCREEN_WIDTH + x;
				if (!w.mask[i])
					indices[i] = (uint8_t)gpu[i];
			}
	}
	DestroyBuffer(readback);
	return ok;
}

void WorldReport()
{
	if (!DeviceReady() || !WaitIdle("RT_Shutdown"))
		return;
	for (uint32_t f = 0; f < kFramesInFlight; f++)
		CollectTimes(f);
	if (w.traceTime.count)
		printf("RT world: %u frames traced, trace and shade %.3f ms mean, %.3f ms max; "
			"BLASes built %u times (%u triangles, %u masked), %.3f ms mean, %.3f ms max\n",
			w.traceTime.count, w.traceTime.Mean(), w.traceTime.max,
			w.buildTime.count, w.triangleCount, w.maskedTriangles, w.buildTime.Mean(), w.buildTime.max);
	if (w.tlasTime.count)
		printf("RT things: things BLAS and TLAS %.3f ms mean, %.3f ms max, %.1f things in the BLAS, %.1f voxel things; "
			"things_cs %.3f ms mean, %.3f ms max over %u frames\n", w.tlasTime.Mean(), w.tlasTime.max,
			(double)w.thingsInBlas / w.tlasTime.count, (double)w.voxelThings / w.tlasTime.count, w.thingsTime.Mean(),
			w.thingsTime.max, w.thingsTime.count);
	if (w.compare && w.frames)
	{
		printf("RT compare: %u frames, view pixels matching: mean %.3f%%, worst %.3f%% (tic %d)\n",
			w.frames, 100.0 * w.matchSum / w.frames, 100.0 * w.worst, w.worstTic);
		static const char *const names[RT_HIT_KINDS] = { "nothing", "sky", "flats", "walls", "bleed", "things",
			"masked", "weapon", "fuzz" };
		const double all = (w.pixels + w.kinds[RT_HIT_FUZZ]) / 100.0;
		printf("RT compare: by what the pixel shows, differing / shown, %% of the view:");
		for (uint32_t k = 0; k < RT_HIT_KINDS; k++)
			if (k == RT_HIT_FUZZ)
				printf(" %s -/%.3f (not compared)\n", names[k], w.kinds[k] / all);
			else
				printf(" %s %.3f/%.3f,", names[k], w.mismatches[k] / all, w.kinds[k] / all);
		WriteCompareImage();
	}
	fflush(stdout);
}

}
