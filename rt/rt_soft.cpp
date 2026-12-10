// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The layer's software acceleration structures (-rtsoft; rt_local.h, shaders/trace.h): what a
// backend's CreateAccel, BuildAccel and WriteInstances do when shaders trace without ray queries.
//
//   BLAS    a BVH of two-box nodes over triangles or boxes, built here on the CPU from the
//           geometry's host copy: binned SAH, at most TRACE_STACK deep. An update keeps the tree
//           and refits its boxes bottom-up. Nodes and primitives go through a staging slice of
//           the frame slot into the BLAS's buffer by a copy in the command stream, where a
//           hardware build would run: frames in flight read what their own commands wrote.
//   TLAS    the instances' records, copied likewise from the host buffer WriteInstances filled.

#include "rt_local.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <unordered_map>

namespace rt {

struct SoftAccel
{
	AccelKind kind = AccelKind::Triangles;
	std::string name;
	Buffer storage;
	uint32_t capacity = 0;		// primitives; as many nodes
	bool opaque = false;
	uint32_t count = 0;		// primitives in the tree
	uint32_t depth = 0;
	std::vector<GpuBvhNode> nodes;
	std::vector<uint32_t> order;	// the primitive at each leaf place

	uint32_t builds = 0, refits = 0;
	double buildMs = 0, refitMs = 0, buildMax = 0, refitMax = 0;
};

namespace {

constexpr VkDeviceSize kStageChunk = 1 << 20;
constexpr uint32_t kBins = 16;
constexpr uint32_t kLeafTarget = 4;
constexpr float kTraverseCost = 1.0f;

struct Box
{
	float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
	void Add(const float *p)
	{
		for (int a = 0; a < 3; a++)
		{
			lo[a] = std::min(lo[a], p[a]);
			hi[a] = std::max(hi[a], p[a]);
		}
	}
	void Add(const Box &b)
	{
		for (int a = 0; a < 3; a++)
		{
			lo[a] = std::min(lo[a], b.lo[a]);
			hi[a] = std::max(hi[a], b.hi[a]);
		}
	}
	float Area() const
	{
		const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
		return x < 0 ? 0 : x * y + y * z + z * x;
	}
};

struct Prim
{
	Box box;
	float centre[3];
	uint32_t index;
};

// Host-visible chunks of one frame slot, handed out in order and rewound when the slot comes round.
struct Stage
{
	std::vector<Buffer> chunks;
	VkDeviceSize used = 0;
};

struct Soft
{
	bool on = false;
	uint32_t slot = 0;
	Stage stages[kFramesInFlight];
	// The BLASes of the instances WriteInstances wrote into a host buffer, by its memory.
	std::unordered_map<const uint8_t *, std::vector<const SoftAccel *>> written;
	std::vector<float> boxes;	// a copy: the things' boxes lie in write-combined memory
	std::vector<Prim> prims;
	std::vector<Box> placed;
	std::vector<std::string> report;	// of the structures destroyed since
	bool warned = false;
};

Soft so;

uint8_t *StageAlloc(VkDeviceSize bytes, const Buffer *&buffer, VkDeviceSize &offset)
{
	Stage &st = so.stages[so.slot];
	bytes = (bytes + 15) & ~(VkDeviceSize)15;
	if (st.chunks.empty() || st.used + bytes > st.chunks.back().size)
	{
		Buffer chunk;
		if (!CreateBuffer(chunk, std::max(bytes, kStageChunk), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging,
				"soft.stage"))
			return nullptr;
		st.chunks.push_back(chunk);
		st.used = 0;
	}
	buffer = &st.chunks.back();
	offset = st.used;
	st.used += bytes;
	return st.chunks.back().mapped + offset;
}

struct Builder
{
	std::vector<Prim> &prims;
	std::vector<GpuBvhNode> &nodes;
	uint32_t sahDepth;
	uint32_t depth = 0;

	// The child for prims[first, first + count): a leaf or a node made here; box: its bounds.
	uint32_t Build(uint32_t first, uint32_t count, uint32_t level, Box &box)
	{
		Box centres;
		for (uint32_t i = first; i < first + count; i++)
		{
			box.Add(prims[i].box);
			centres.Add(prims[i].centre);
		}
		depth = std::max(depth, level);

		int axis = 0;
		uint32_t left = 0;
		bool split = false;
		if (level < sahDepth && count > 1)
		{
			// Binned SAH over the three axes of the centres' box.
			float best = count <= kLeafTarget ? (float)count : 1e30f;
			const float area = std::max(box.Area(), 1e-20f);
			for (int a = 0; a < 3; a++)
			{
				const float extent = centres.hi[a] - centres.lo[a];
				if (extent <= 0)
					continue;
				Box bins[kBins];
				uint32_t counts[kBins] = {};
				const float scale = kBins / extent;
				for (uint32_t i = first; i < first + count; i++)
				{
					const uint32_t b = std::min((uint32_t)((prims[i].centre[a] - centres.lo[a]) * scale), kBins - 1);
					bins[b].Add(prims[i].box);
					counts[b]++;
				}
				float rightArea[kBins];
				Box acc;
				for (uint32_t b = kBins - 1; b > 0; b--)
				{
					acc.Add(bins[b]);
					rightArea[b] = acc.Area();
				}
				acc = Box();
				uint32_t n = 0;
				for (uint32_t b = 0; b + 1 < kBins; b++)
				{
					acc.Add(bins[b]);
					n += counts[b];
					if (!n || n == count)
						continue;
					const float cost = kTraverseCost + (acc.Area() * n + rightArea[b + 1] * (count - n)) / area;
					if (cost < best)
					{
						best = cost;
						axis = a;
						left = b + 1;	// bins below go left
						split = true;
					}
				}
			}
			if (split)
			{
				const float lo = centres.lo[axis], scale = kBins / (centres.hi[axis] - centres.lo[axis]);
				const uint32_t bin = left;
				const int a = axis;
				left = (uint32_t)(std::partition(prims.begin() + first, prims.begin() + first + count,
					[=](const Prim &p) { return std::min((uint32_t)((p.centre[a] - lo) * scale), kBins - 1) < bin; })
					- (prims.begin() + first));
			}
		}
		if (!split)
		{
			if (count <= kLeafTarget || (level < sahDepth && count <= TRACE_LEAF_MAX))
				return TRACE_LEAF | (count - 1) << 28 | first;
			// Halves along the widest axis: past sahDepth, or where every centre shares a bin.
			for (int a = 1; a < 3; a++)
				if (centres.hi[a] - centres.lo[a] > centres.hi[axis] - centres.lo[axis])
					axis = a;
			left = count / 2;
			const int a = axis;
			std::nth_element(prims.begin() + first, prims.begin() + first + left, prims.begin() + first + count,
				[=](const Prim &x, const Prim &y) { return x.centre[a] < y.centre[a]; });
		}

		const uint32_t index = (uint32_t)nodes.size();
		nodes.emplace_back();
		Box l, r;
		const uint32_t lref = Build(first, left, level + 1, l);
		const uint32_t rref = Build(first + left, count - left, level + 1, r);
		SetNode(nodes[index], lref, l, rref, r);
		return index;
	}

	static void SetNode(GpuBvhNode &n, uint32_t left, const Box &l, uint32_t right, const Box &r)
	{
		n.lmin = { l.lo[0], l.lo[1], l.lo[2] };
		n.lmax = { l.hi[0], l.hi[1], l.hi[2] };
		n.rmin = { r.lo[0], r.lo[1], r.lo[2] };
		n.rmax = { r.hi[0], r.hi[1], r.hi[2] };
		n.left = left;
		n.right = right;
		n.pad0 = n.pad1 = 0;
	}
};

Box PrimBox(const AccelGeometry &g, AccelKind kind, uint32_t i)
{
	Box b;
	if (kind == AccelKind::Boxes)
	{
		const float *p = (const float *)g.host + (size_t)i * 6;
		b.Add(p);
		b.Add(p + 3);
		return b;
	}
	for (int k = 0; k < 3; k++)
		b.Add((const float *)((const uint8_t *)g.host + (size_t)g.hostIndices[(size_t)i * 3 + k] * g.vertexStride));
	return b;
}

void BuildTree(SoftAccel &sa, const AccelGeometry &g)
{
	const uint32_t n = g.count;
	so.prims.resize(n);
	for (uint32_t i = 0; i < n; i++)
	{
		Prim &p = so.prims[i];
		p.box = PrimBox(g, sa.kind, i);
		p.index = i;
		for (int a = 0; a < 3; a++)
			p.centre[a] = 0.5f * (p.box.lo[a] + p.box.hi[a]);
	}
	// Pure SAH may go deeper than the shader's stack on long thin geometry: then only its top is SAH.
	for (uint32_t sahDepth : { 64u, 8u })
	{
		sa.nodes.clear();
		sa.depth = 0;
		if (!n)
			break;
		Builder builder{ so.prims, sa.nodes, sahDepth };
		Box box;
		const uint32_t root = builder.Build(0, n, 1, box);
		if (root & TRACE_LEAF)
		{
			sa.nodes.emplace_back();
			Builder::SetNode(sa.nodes[0], root, box, 0xffffffffu, Box());
		}
		sa.depth = builder.depth;
		if (sa.depth <= TRACE_STACK - 2)
			break;
	}
	if (sa.nodes.empty())
	{
		sa.nodes.emplace_back();
		Builder::SetNode(sa.nodes[0], 0xffffffffu, Box(), 0xffffffffu, Box());
	}
	sa.order.resize(n);
	for (uint32_t i = 0; i < n; i++)
		sa.order[i] = so.prims[i].index;
	sa.count = n;
}

// The primitives in leaf order as the shader reads them; so.placed gets each one's box.
void WritePrims(const SoftAccel &sa, const AccelGeometry &g, uint8_t *out)
{
	so.placed.resize(sa.count);
	for (uint32_t i = 0; i < sa.count; i++)
	{
		const uint32_t prim = sa.order[i];
		so.placed[i] = PrimBox(g, sa.kind, prim);
		if (sa.kind == AccelKind::Boxes)
		{
			const float *p = (const float *)g.host + (size_t)prim * 6;
			const GpuBvhBox b = { { p[0], p[1], p[2] }, prim, { p[3], p[4], p[5] }, 0 };
			memcpy(out + (size_t)i * TRACE_BOX_BYTES, &b, sizeof(b));
			continue;
		}
		const float *v[3];
		for (int k = 0; k < 3; k++)
			v[k] = (const float *)((const uint8_t *)g.host + (size_t)g.hostIndices[(size_t)prim * 3 + k] * g.vertexStride);
		const GpuBvhTriangle t = { { v[0][0], v[0][1], v[0][2] },
			{ v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2] },
			{ v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2] }, prim };
		memcpy(out + (size_t)i * TRACE_TRIANGLE_BYTES, &t, sizeof(t));
	}
}

// Children come after their parents in the array, so one pass backwards refits every box.
void Refit(SoftAccel &sa)
{
	auto bounds = [&](uint32_t ref) {
		Box b;
		if (ref == 0xffffffffu)
			return b;
		if (ref & TRACE_LEAF)
		{
			const uint32_t first = ref & TRACE_LEAF_FIRST, count = ((ref >> 28) & 7) + 1;
			for (uint32_t i = first; i < first + count; i++)
				b.Add(so.placed[i]);
			return b;
		}
		const GpuBvhNode &c = sa.nodes[ref];
		if (c.left != 0xffffffffu)
		{
			b.Add(&c.lmin.x);
			b.Add(&c.lmax.x);
		}
		if (c.right != 0xffffffffu)
		{
			b.Add(&c.rmin.x);
			b.Add(&c.rmax.x);
		}
		return b;
	};
	for (size_t i = sa.nodes.size(); i-- > 0;)
	{
		GpuBvhNode &n = sa.nodes[i];
		Builder::SetNode(n, n.left, bounds(n.left), n.right, bounds(n.right));
	}
}

VkDeviceSize PrimBytes(AccelKind kind)
{
	return kind == AccelKind::Boxes ? TRACE_BOX_BYTES : TRACE_TRIANGLE_BYTES;
}

void AfterCopy(Cmd cmd)
{
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
		VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

std::string Describe(const SoftAccel &sa)
{
	char line[256];
	snprintf(line, sizeof(line), "RT soft: %s: %u primitives, %zu nodes, depth %u, %.2f MB; %u builds %.3f ms mean, "
		"%.3f max; %u refits %.3f ms mean, %.3f max", sa.name.c_str(), sa.count, sa.nodes.size(), sa.depth,
		(sa.nodes.size() * TRACE_NODE_BYTES + sa.count * PrimBytes(sa.kind)) / 1048576.0,
		sa.builds, sa.builds ? sa.buildMs / sa.builds : 0, sa.buildMax,
		sa.refits, sa.refits ? sa.refitMs / sa.refits : 0, sa.refitMax);
	return line;
}

}

static_assert(sizeof(GpuBvhNode) == TRACE_NODE_BYTES && sizeof(GpuBvhTriangle) == TRACE_TRIANGLE_BYTES);
static_assert(sizeof(GpuBvhBox) == TRACE_BOX_BYTES && sizeof(GpuBvhInstance) == TRACE_INSTANCE_BYTES);

void SetSoftTrace(bool on)
{
	so.on = on;
}

bool SoftTrace()
{
	return so.on;
}

void SoftBeginFrame(uint32_t slot)
{
	so.slot = slot;
	Stage &st = so.stages[slot];
	st.used = 0;
	if (st.chunks.size() < 2)
		return;
	// The slot's frame is done: one chunk for all it took.
	VkDeviceSize total = 0;
	for (Buffer &b : st.chunks)
	{
		total += b.size;
		DestroyBuffer(b);
	}
	st.chunks.clear();
	Buffer chunk;
	if (CreateBuffer(chunk, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::Staging, "soft.stage"))
		st.chunks.push_back(chunk);
}

void SoftShutdown()
{
	for (Stage &st : so.stages)
		for (Buffer &b : st.chunks)
			DestroyBuffer(b);
	const bool on = so.on;
	so = Soft();
	so.on = on;
}

void SoftReport()
{
	for (const std::string &line : so.report)
		printf("%s\n", line.c_str());
	so.report.clear();
}

AccelSizes SoftBuildSizes(const AccelGeometry *g, uint32_t count)
{
	AccelSizes sizes;
	const uint32_t n = std::max(count ? g[0].count : 0u, 1u);
	if (count && g[0].kind == AccelKind::Instances)
		sizes.size = (VkDeviceSize)n * TRACE_INSTANCE_BYTES;
	else
		sizes.size = (VkDeviceSize)n * (TRACE_NODE_BYTES + (count ? PrimBytes(g[0].kind) : TRACE_TRIANGLE_BYTES));
	return sizes;
}

bool SoftCreateAccel(Accel &as, AccelKind kind, VkDeviceSize size, const char *name)
{
	SoftAccel *sa = new SoftAccel;
	sa->kind = kind;
	sa->name = name ? name : "?";
	sa->capacity = (uint32_t)(size / (kind == AccelKind::Instances ? TRACE_INSTANCE_BYTES
		: TRACE_NODE_BYTES + PrimBytes(kind)));
	if (!CreateBuffer(sa->storage, std::max<VkDeviceSize>(size, 64),
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, name))
	{
		delete sa;
		return false;
	}
	as.soft = sa;
	as.address = sa->storage.address;
	return true;
}

void SoftDestroyAccel(Accel &as)
{
	if (as.soft)
	{
		if (as.soft->builds)
			so.report.push_back(Describe(*as.soft));
		for (auto &w : so.written)
			std::replace(w.second.begin(), w.second.end(), (const SoftAccel *)as.soft, (const SoftAccel *)nullptr);
		DestroyBuffer(as.soft->storage);
		delete as.soft;
	}
	as = Accel();
}

void SoftWriteInstances(const Buffer &instances, const AccelInstance *list, uint32_t count)
{
	std::vector<const SoftAccel *> &blases = so.written[instances.mapped];
	blases.assign(count, nullptr);
	GpuBvhInstance *out = (GpuBvhInstance *)instances.mapped;
	for (uint32_t i = 0; i < count; i++)
	{
		const SoftAccel *sa = list[i].blas ? list[i].blas->soft : nullptr;
		GpuBvhInstance v = {};
		if (sa && sa->kind != AccelKind::Instances)
		{
			v.nodes = Addr(sa->storage.address);
			v.prims = Addr(sa->storage.address + (VkDeviceSize)sa->capacity * TRACE_NODE_BYTES);
			v.mask = list[i].mask;
			v.customIndex = list[i].customIndex;
			v.kind = sa->kind == AccelKind::Boxes ? TRACE_KIND_BOXES : TRACE_KIND_TRIANGLES;
			blases[i] = list[i].noOpaque ? nullptr : sa;	// kept: opaque as its geometry says, at the TLAS build
		}
		out[i] = v;
	}
}

void SoftBuildAccel(Cmd cmd, Accel &as, const AccelGeometry *g, uint32_t count, bool update)
{
	SoftAccel *sa = as.soft;
	if (!sa || !count)
		return;
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	if (sa->kind == AccelKind::Instances)
	{
		// The BLASes are built by now: their geometry says whether they are opaque.
		const uint32_t n = std::min(g[0].count, sa->capacity);
		const auto it = so.written.find(g[0].buffer->mapped);
		GpuBvhInstance *v = (GpuBvhInstance *)g[0].buffer->mapped;
		for (uint32_t i = 0; it != so.written.end() && i < n && i < it->second.size(); i++)
			if (it->second[i] && it->second[i]->opaque)
				v[i].opaque = 1;
		FlushBuffer(*g[0].buffer);
		CopyBuffer(cmd, *g[0].buffer, 0, sa->storage, 0, (VkDeviceSize)n * TRACE_INSTANCE_BYTES);
		AfterCopy(cmd);
		return;
	}
	if (count != 1 || !g[0].host || (sa->kind == AccelKind::Triangles && !g[0].hostIndices) || g[0].count > sa->capacity)
	{
		if (!so.warned)
			printf("RT soft: %s can't be built in software (one geometry with a host copy, within its size)\n",
				sa->name.c_str());
		so.warned = true;
		return;
	}

	const auto start = std::chrono::steady_clock::now();
	AccelGeometry host = g[0];
	if (sa->kind == AccelKind::Boxes)
	{
		so.boxes.resize((size_t)host.count * 6);
		memcpy(so.boxes.data(), host.host, so.boxes.size() * sizeof(float));
		host.host = so.boxes.data();
	}
	const bool refit = update && sa->count == g[0].count && !sa->nodes.empty();
	if (!refit)
		BuildTree(*sa, host);
	sa->opaque = sa->kind == AccelKind::Triangles && g[0].opaque;
	const VkDeviceSize nodeBytes = sa->nodes.size() * TRACE_NODE_BYTES, primBytes = sa->count * PrimBytes(sa->kind);
	const Buffer *stage = nullptr;
	VkDeviceSize offset = 0;
	uint8_t *out = StageAlloc(nodeBytes + primBytes, stage, offset);
	if (!out)
		return;
	WritePrims(*sa, host, out + nodeBytes);
	if (refit)
		Refit(*sa);
	memcpy(out, sa->nodes.data(), nodeBytes);
	FlushBuffer(*stage);
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	(refit ? sa->refits : sa->builds)++;
	(refit ? sa->refitMs : sa->buildMs) += ms;
	double &max = refit ? sa->refitMax : sa->buildMax;
	max = std::max(max, ms);

	CopyBuffer(cmd, *stage, offset, sa->storage, 0, nodeBytes);
	if (primBytes)
		CopyBuffer(cmd, *stage, offset + nodeBytes, sa->storage, (VkDeviceSize)sa->capacity * TRACE_NODE_BYTES, primBytes);
	AfterCopy(cmd);
}

}
