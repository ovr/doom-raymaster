// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// A thing's AABB holds its sprite card at every rotation, so a ray through any pixel the card
// covers enters the box; things_cs or view_cs builds the card itself. Left out: things outside
// the modern view's frustum, or behind the classic view or beyond id's 4:1 side limit. In the
// modern view a thing with a voxel model is an instance of the model's BLAS instead.

#include "rt_things.h"
#include "rt_diag.h"
#include "rt_voxel.h"
#include "rt_light.h"

#include "things_cs.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <cmath>
#include <cstring>

using namespace rt;

static_assert(sizeof(rt_thing_t) == RT_THING_BYTES && sizeof(rt_psprite_t) == RT_PSPRITE_BYTES);
static_assert(sizeof(GpuSpriteLump) == 32);

namespace {

constexpr VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
constexpr uint32_t kFrameWords = RT_SPRITE_FRAME_BYTES / 4;

// Map units around the thing's origin that any rotation of the frame reaches.
struct FrameBounds
{
	float radius = 0, bottom = 0, top = 0;
};

struct Things
{
	Pipeline pass = nullptr;

	bool sprites = false;
	int32_t numlumps = 0;
	std::vector<Image> images;
	Buffer lumps, frames, translations;
	std::vector<FrameBounds> bounds;

	bool given = false;
	std::vector<rt_thing_t> all, visible;	// visible: the cards in the BLAS, then the voxel things
	std::vector<rt_thing_t> voxelThings;
	std::vector<AccelInstance> instances;	// per voxel thing
	uint32_t numvoxels = 0;
	bool frustumSet = false, keepAll = false, voxels = false, voxelsFull = false;
	ThingsFrustum frustum = {};
	struct Last { float x, y, z; uint32_t angle; };
	std::unordered_map<int32_t, Last> last;	// by mobj, as the frame recorded before had it
	std::vector<std::array<float, 4>> motion;
	rt_psprite_t psprites[2] = {};

	uint32_t capacity = 0;
	Buffer aabbs[kFramesInFlight];
	Buffer scratch;
	Accel blas;
	uint32_t frame = 0, built = 0;
};

Things th;

// Not opaque: things_cs tests them.
AccelGeometry BoxGeometry(uint32_t frame, uint32_t count)
{
	AccelGeometry g;
	g.kind = AccelKind::Boxes;
	g.data = th.aabbs[frame].address;
	g.buffer = &th.aabbs[frame];
	g.opaque = false;
	g.count = count;
	g.host = th.aabbs[frame].mapped;
	return g;
}

void DestroyBlas()
{
	DestroyAccel(th.blas);
	for (Buffer &b : th.aabbs)
		DestroyBuffer(b);
	DestroyBuffer(th.scratch);
	th.capacity = 0;
}

// Room for count things: the BLAS, its scratch and the AABBs of every frame slot grow together.
bool Grow(uint32_t count)
{
	if (count <= th.capacity)
		return true;
	uint32_t capacity = std::max(th.capacity * 2, 1024u);
	while (capacity < count)
		capacity *= 2;
	if (!WaitBeforeFree("growing the things' BLAS"))
		return false;
	DestroyBlas();
	for (Buffer &b : th.aabbs)
		if (!CreateBuffer(b, (VkDeviceSize)capacity * sizeof(VkAabbPositionsKHR), kBuildInput, Memory::Staging,
				"things.boxes"))
			return false;

	const AccelSizes sizes = AccelBuildSizes(BoxGeometry(0, capacity), kAccelFastBuild);
	if (!CreateBuffer(th.scratch, sizes.buildScratch + AccelScratchAlignment(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			Memory::Gpu, "things.scratch")
		|| !CreateAccel(th.blas, AccelKind::Boxes, sizes.size, "things.blas"))
		return false;
	th.capacity = capacity;
	return true;
}

// The patches as R8G8 images (index, coverage) and the tables things_cs reads, in one upload.
// pixels[i] fills th.images[i], which exist and have their slots already.
bool UploadSprites(const rt_sprites_t &s, const std::vector<GpuSpriteLump> &lumps,
	const std::vector<uint32_t> &frames, const std::vector<const uint8_t *> &pixels)
{
	struct Part { const void *data; VkDeviceSize bytes, offset; };
	std::vector<Part> parts;
	VkDeviceSize total = 0;
	auto add = [&](const void *data, VkDeviceSize bytes) {
		parts.push_back({ data, bytes, total });
		total += (std::max<VkDeviceSize>(bytes, 4) + 15) & ~15ull;
	};
	add(lumps.data(), lumps.size() * sizeof(GpuSpriteLump));
	add(frames.data(), frames.size() * 4);
	add(s.translations, 3 * 256);
	for (size_t i = 0; i < th.images.size(); i++)
		add(pixels[i], (VkDeviceSize)th.images[i].extent.width * th.images[i].extent.height * 2);

	Buffer staging;
	if (!CreateBuffer(staging, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging, "staging.sprites"))
		return false;
	for (const Part &p : parts)
		memcpy(staging.mapped + p.offset, p.data, p.bytes);
	FlushBuffer(staging);

	const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	const bool ok = CreateBuffer(th.lumps, parts[0].bytes, usage, Memory::Gpu, "sprites.lumps")
		&& CreateBuffer(th.frames, parts[1].bytes, usage, Memory::Gpu, "sprites.frames")
		&& CreateBuffer(th.translations, parts[2].bytes, usage, Memory::Gpu, "sprites.translations");
	Cmd cmd = ok ? BeginOneShot() : nullptr;
	if (cmd)
	{
		PassScope pass(cmd, "upload.sprites");
		const Buffer *tables[3] = { &th.lumps, &th.frames, &th.translations };
		for (int i = 0; i < 3; i++)
			CopyBuffer(cmd, staging, parts[i].offset, *tables[i], 0, parts[i].bytes);
		std::vector<Image *> images;
		std::vector<VkDeviceSize> offsets;
		for (size_t i = 0; i < th.images.size(); i++)
		{
			images.push_back(&th.images[i]);
			offsets.push_back(parts[i + 3].offset);
		}
		UploadImages(cmd, staging, images.data(), offsets.data(), images.size());
		GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
	}
	const bool done = cmd && EndOneShot(cmd);
	DestroyBuffer(staging);
	return done;
}

}

namespace rt {

bool ThingsCreate()
{
	th.pass = kSoftOnly ? nullptr : CreateComputePipeline(RT_SPIRV(things_cs));
	return th.pass || kSoftOnly;
}

void ThingsDestroy()
{
	DestroyBlas();
	DestroyPipeline(th.pass);
	for (Image &img : th.images)
		DestroyImage(img);
	for (Buffer *b : { &th.lumps, &th.frames, &th.translations })
		DestroyBuffer(*b);
	th = Things();
}

void ThingsLoadSprites(const rt_sprites_t &s)
{
	if (th.sprites || s.numlumps <= 0 || s.numframes <= 0)
		return;

	// A last empty lump stands in for any bad lump number a frame holds.
	std::vector<GpuSpriteLump> lumps(s.numlumps + 1, GpuSpriteLump{});
	std::vector<const uint8_t *> pixels;
	for (int32_t i = 0; i < s.numlumps; i++)
	{
		const rt_sprite_lump_t &l = s.lumps[i];
		GpuSpriteLump &g = lumps[i];
		if (l.width <= 0 || l.height <= 0 || !l.pixels)
			continue;
		th.images.emplace_back();
		Image &img = th.images.back();
		if (!CreateImage(img, VK_FORMAT_R8G8_UNORM, { (uint32_t)l.width, (uint32_t)l.height },
				VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, "sprite")
			|| !BindTexture(img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
			return;
		pixels.push_back(l.pixels);
		g.slot = img.textureSlot;
		g.width = l.width;
		g.height = l.height;
		g.leftoffset = l.leftoffset;
		g.topoffset = l.topoffset;
		for (int32_t y = 0; y < l.height; y++)
			for (int32_t x = 0; x < l.width; x++)
				if (l.pixels[((size_t)y * l.width + x) * 2 + 1])
				{
					const uint32_t bit = (uint32_t)(y * 8 / l.height) * 8 + (uint32_t)(x * 8 / l.width);
					g.mask[bit >> 5] |= 1u << (bit & 31);
				}
	}

	std::vector<uint32_t> frames((size_t)s.numframes * kFrameWords);
	th.bounds.assign(s.numframes, FrameBounds());
	for (int32_t f = 0; f < s.numframes; f++)
	{
		const rt_sprite_frame_t &sf = s.frames[f];
		uint32_t *out = &frames[(size_t)f * kFrameWords];
		out[0] = sf.rotate ? 1 : 0;
		FrameBounds b = { 0, 1e9f, -1e9f };
		for (int r = 0; r < 8; r++)
		{
			int32_t lump = sf.lump[r];
			if (lump < 0 || lump >= s.numlumps || lumps[lump].width <= 0)
				lump = s.numlumps;
			out[1 + r] = (uint32_t)lump | (sf.flip[r] ? 0x80000000u : 0);
			const GpuSpriteLump &l = lumps[lump];
			if (l.width <= 0)
				continue;
			b.radius = std::max(b.radius, (float)std::max(std::abs(l.leftoffset), std::abs(l.width - l.leftoffset)));
			b.top = std::max(b.top, (float)l.topoffset);
			b.bottom = std::min(b.bottom, (float)(l.topoffset - l.height));
		}
		if (b.top < b.bottom)
			b = FrameBounds();
		th.bounds[f] = b;
	}

	if (!UploadSprites(s, lumps, frames, pixels))
		return;
	th.numlumps = s.numlumps;
	th.sprites = true;
	printf("RT_LoadSprites: %d lumps, %d frames, %zu images\n", s.numlumps, s.numframes, th.images.size());
	fflush(stdout);
}

void ThingsSetFrame(const rt_things_t *things)
{
	th.given = things != nullptr;
	th.all.clear();
	if (!things)
		return;
	th.all.assign(things->things, things->things + things->numthings);
	for (int i = 0; i < 2; i++)
	{
		th.psprites[i] = things->psprites[i];
		if (th.psprites[i].lump >= th.numlumps)
			th.psprites[i].lump = -1;
	}
}

bool ThingsShown()
{
	return th.sprites && th.given;
}

void ThingsKeepAll(bool all)
{
	th.keepAll = all;
}

void ThingsSetFrustum(const ThingsFrustum *frustum)
{
	th.frustumSet = frustum != nullptr;
	if (frustum)
		th.frustum = *frustum;
}

void ThingsUseVoxels(bool voxels)
{
	th.voxels = voxels;
}

static bool SphereInFrustum(const rt_thing_t &t, double up, double radius)
{
	const double c[3] = { t.x / 65536.0 - th.frustum.origin[0], t.y / 65536.0 - th.frustum.origin[1],
		t.z / 65536.0 + up - th.frustum.origin[2] };
	for (const float *n : th.frustum.planes)
		if (n[0] * c[0] + n[1] * c[1] + n[2] * c[2] < -radius)
			return false;
	return true;
}

// The bounding sphere of the thing's frame against the modern view's planes.
static bool InFrustum(const rt_thing_t &t)
{
	const FrameBounds &b = th.bounds[t.frame];
	const double half = (b.top - b.bottom) / 2;
	return SphereInFrustum(t, b.bottom + half, std::sqrt((double)b.radius * b.radius + half * half) + 2);
}

static bool InFrustum(const rt_thing_t &t, const VoxelModel &m)
{
	const double k = m.scale, half = m.sz * k / 2;
	const double rx = std::max(std::abs(m.px), std::abs(m.sx - m.px)), ry = std::max(std::abs(m.py), std::abs(m.sy - m.py));
	return SphereInFrustum(t, k * (m.sz / 2.0 - m.pz), std::sqrt((rx * rx + ry * ry) * k * k + half * half) + 2);
}

// The model's grid in the map: (cell - pivot) x scale, turned by the mobj's angle and the
// model's, at the thing.
static AccelInstance VoxelInstance(const rt_thing_t &t, const VoxelModel &m, const Accel *blas)
{
	const double a = t.angle * (6.283185307179586 / 4294967296.0) + m.angle * (3.141592653589793 / 180.0);
	const double k = m.scale, c = std::cos(a) * k, s = std::sin(a) * k;
	const double x = t.x / 65536.0, y = t.y / 65536.0, z = t.z / 65536.0;
	AccelInstance i;
	float (*r)[4] = i.transform;
	r[0][0] = (float)c;
	r[0][1] = (float)-s;
	r[0][3] = (float)(x - c * m.px + s * m.py);
	r[1][0] = (float)s;
	r[1][1] = (float)c;
	r[1][3] = (float)(y - s * m.px - c * m.py);
	r[2][2] = (float)k;
	r[2][3] = (float)(z - k * m.pz);
	const bool emits = LightsFrameEmits(t.frame);
	i.mask = emits ? RT_MASK_VOXEL_EMIT : RT_MASK_VOXEL;
	i.noOpaque = emits;
	i.blas = blas;
	return i;
}

// Whether the thing is drawn as its voxel model; one outside the frustum is then not drawn at all.
static bool VoxelThing(const rt_thing_t &t)
{
	if (!th.voxels || !th.frustumSet || (t.flags & RT_THING_SHADOW) || !VoxelModelOf(t.frame))
		return false;
	if (th.voxelThings.size() >= RT_MAX_VOXEL_THINGS)
	{
		if (!th.voxelsFull)
			printf("RT voxels: more than %d voxel things in a frame, the rest are cards\n", RT_MAX_VOXEL_THINGS);
		th.voxelsFull = true;
		return false;
	}
	int32_t model;
	const Accel *blas = VoxelBlas(t.frame, model);
	if (!blas)
		return false;
	const VoxelModel &m = VoxelModelAt(model);
	if (th.keepAll || InFrustum(t, m))
	{
		th.voxelThings.push_back(t);
		th.instances.push_back(VoxelInstance(t, m, blas));
	}
	return true;
}

const Accel *ThingsPrepare(uint32_t frame, const rt_view_t &view)
{
	th.frame = frame;
	th.built = 0;
	th.numvoxels = 0;
	th.visible.clear();
	th.voxelThings.clear();
	th.instances.clear();
	if (!ThingsShown())
		return nullptr;

	// R_ProjectSprite's rejections in floating point, with some slack: things_cs repeats them exactly.
	const double angle = view.angle * (6.283185307179586 / 4294967296.0);
	const double c = std::cos(angle), s = std::sin(angle);
	const double vx = view.x / 65536.0, vy = view.y / 65536.0;
	for (const rt_thing_t &t : th.all)
	{
		if (t.frame < 0 || (size_t)t.frame >= th.bounds.size())
			continue;
		if (th.frustumSet)
		{
			if (!VoxelThing(t) && (th.keepAll || InFrustum(t)))
				th.visible.push_back(t);
			continue;
		}
		const double dx = t.x / 65536.0 - vx, dy = t.y / 65536.0 - vy;
		const double tz = dx * c + dy * s, tx = dx * s - dy * c;
		if (tz < 3.9 || std::abs(tx) > 4 * tz + 0.1)
			continue;
		th.visible.push_back(t);
	}
	if (!th.visible.empty() && !Grow((uint32_t)th.visible.size()))
		th.visible.clear();
	const uint32_t cards = (uint32_t)th.visible.size();
	for (size_t i = 0; i < th.instances.size(); i++)
		th.instances[i].customIndex = cards + (uint32_t)i;
	th.numvoxels = (uint32_t)th.voxelThings.size();
	if (!cards)
	{
		th.visible = th.voxelThings;
		return nullptr;
	}

	// A ray finds the classic card within a column or two of where id's projection puts it; the
	// modern card lies in the box.
	VkAabbPositionsKHR *boxes = (VkAabbPositionsKHR *)th.aabbs[frame].mapped;
	for (size_t i = 0; i < cards; i++)
	{
		const rt_thing_t &t = th.visible[i];
		const FrameBounds &b = th.bounds[t.frame];
		const double x = t.x / 65536.0, y = t.y / 65536.0, z = t.z / 65536.0;
		const double margin = th.frustumSet ? 1 : 1 + 2 * std::hypot(x - vx, y - vy) / std::max(view.centerx, 1);
		const double r = b.radius + margin;
		boxes[i] = { (float)(x - r), (float)(y - r), (float)(z + b.bottom - margin),
			(float)(x + r), (float)(y + r), (float)(z + b.top + margin) };
	}
	FlushBuffer(th.aabbs[frame]);
	th.built = cards;
	th.visible.insert(th.visible.end(), th.voxelThings.begin(), th.voxelThings.end());
	return &th.blas;
}

void ThingsRecordBuild(Cmd cmd)
{
	if (!th.built)
		return;
	PassScope pass(cmd, "things.blas");
	BuildAccel(cmd, th.blas, BoxGeometry(th.frame, th.built), kAccelFastBuild, false, th.scratch, 0);
}

uint32_t ThingsInBlas()
{
	return th.built;
}

const std::vector<AccelInstance> &ThingsVoxelInstances()
{
	return th.instances;
}

void ThingsLimits(GpuLimits &l)
{
	l.numthings = (uint32_t)th.visible.size();
	l.numlumps = th.sprites ? (uint32_t)th.numlumps + 1 : 0;
	l.numframes = (uint32_t)th.bounds.size();
}

bool ThingsUpload(UploadRing &upload, ThingsInputs &out)
{
	out = ThingsInputs();
	if (!ThingsShown())
		return false;
	const VkDeviceAddress things = th.visible.empty() ? 0 : upload.Push(th.visible.data(), th.visible.size() * sizeof(rt_thing_t));
	const VkDeviceAddress psprites = upload.Push(th.psprites, sizeof(th.psprites));
	if (!psprites || (!th.visible.empty() && !things))
		return false;
	out.things = things;
	out.frames = th.frames.address;
	out.lumps = th.lumps.address;
	out.translations = th.translations.address;
	out.psprites = psprites;
	out.numthings = (uint32_t)th.visible.size() - th.numvoxels;
	out.numvoxels = th.numvoxels;
	out.list = th.visible.data();

	// A teleport or a new level jumps: no motion rather than a streak.
	th.motion.assign(th.visible.size(), { 0, 0, 0, 0 });
	for (size_t i = 0; i < th.visible.size(); i++)
	{
		const rt_thing_t &t = th.visible[i];
		const auto it = th.last.find(t.id);
		const float x = (float)(t.x / 65536.0), y = (float)(t.y / 65536.0), z = (float)(t.z / 65536.0);
		if (it == th.last.end())
			continue;
		const Things::Last &l = it->second;
		if (std::abs(x - l.x) + std::abs(y - l.y) + std::abs(z - l.z) < 64)
			th.motion[i] = { x - l.x, y - l.y, z - l.z,
				(float)((int32_t)(t.angle - l.angle) * (6.283185307179586 / 4294967296.0)) };
	}
	th.last.clear();
	for (const rt_thing_t &t : th.all)
		th.last[t.id] = { (float)(t.x / 65536.0), (float)(t.y / 65536.0), (float)(t.z / 65536.0), t.angle };
	if (!th.motion.empty())
	{
		out.motion = upload.Push(th.motion.data(), th.motion.size() * sizeof(th.motion[0]));
		if (!out.motion)
			return false;
	}
	return true;
}

bool ThingsRecordPass(Cmd cmd, UploadRing &upload, VkDeviceAddress trace,
	VkDeviceAddress maskedTriSurface, VkDeviceAddress out, uint32_t columns)
{
	ThingsInputs in;
	if (!ThingsUpload(upload, in))
		return false;
	ThingsPush p = {};
	p.trace = trace;
	p.things = in.things;
	p.frames = in.frames;
	p.lumps = in.lumps;
	p.translations = in.translations;
	p.psprites = in.psprites;
	p.maskedTriSurface = maskedTriSurface;
	p.dst = out;
	p.numthings = in.numthings;
	PassScope pass(cmd, "classic.things");
	BindPipeline(cmd, th.pass);
	Push(cmd, p);
	Dispatch(cmd, columns, 1, 1);
	return true;
}

}
