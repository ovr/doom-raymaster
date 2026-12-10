// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// What the passes trace with: a ray query as HLSL's RayQuery gives it, behind macros that take
// the hardware's query or a walk of the software structures (trace.h), by kSoftTrace.
//
//   TRACE_QUERY(q, flags, mask, ray)    declares q and starts it; flags are RAY_FLAG_*
//   TRACE_PROCEED(q)                    true: a candidate waits; false: the query is done
//   TRACE_ABORT(q)                      ends it
//   TRACE_CANDIDATE_BOX(q)              the candidate is a box, else a triangle that is not opaque
//   TRACE_CANDIDATE_INSTANCE(q), _ID(q), _PRIMITIVE(q), _T(q) (triangles)
//   TRACE_COMMIT_TRIANGLE(q), TRACE_COMMIT_BOX(q, t)
//   TRACE_HIT(q), TRACE_HIT_TRIANGLE(q), TRACE_HIT_T(q), _INSTANCE(q), _ID(q), _GEOMETRY(q),
//   _PRIMITIVE(q), _OBJECT_ORIGIN(q), _OBJECT_DIRECTION(q), _TO_WORLD(q)     what was committed
//
// TRACE_ABORT and the commits are statements: brace them under an if. A shader holds both ways and
// a specialization constant picks (Vulkan), the hardware's alone (Metal), or with RT_TRACE_SOFT_ONLY
// the software's alone, for a target without ray queries. main calls TraceInit once.
//
// The software walks the TLAS's first TRACE_INSTANCES instances in their order, each a BVH of
// two-box nodes: an opaque one (the world) by itself to its closest or first hit, the others
// leaf by leaf, handing each box the ray enters and each triangle it crosses to the shader. One
// query runs at a time: its state is static. No voxel instances yet. It reads through RT_LOAD,
// in 32-bit integers and floats, with a fixed stack and TRACE_MAX_STEPS steps at most.

#ifndef RT_TRACE_HLSLI
#define RT_TRACE_HLSLI

#include "check.hlsli"
#include "trace.h"

#define RT_FILE RT_FILE_TRACE_HLSLI

// WebGPU has no ray queries.
#if defined(RT_WGPU) && !defined(RT_TRACE_SOFT_ONLY)
#define RT_TRACE_SOFT_ONLY
#endif

#if defined(RT_METAL) && !defined(RT_TRACE_SOFT_ONLY)
#define RT_TRACE_HARD_ONLY
#endif

#if defined(RT_TRACE_SOFT_ONLY)
static const bool kSoftTrace = true;
#elif defined(RT_TRACE_HARD_ONLY)
static const bool kSoftTrace = false;
#else
[[vk::constant_id(RT_SPEC_SOFT)]] const bool kSoftTrace = false;
#endif

// Metal declares it with the rest of set 0 (common.hlsli).
#if !defined(RT_TRACE_SOFT_ONLY) && !defined(RT_METAL)
[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
#endif

#ifdef RT_TRACE_HARD_ONLY

void TraceInit(rt_addr tlas)
{
}

#else

#define SOFT_NONE		0xffffffffu
#define SOFT_HIT_TRIANGLE	1u
#define SOFT_HIT_BOX		2u
// Barycentric slack: neighbours overlap by a hair rather than leave a crack between them.
#define SOFT_EDGE		1.0e-5

struct SoftWalk
{
	float3 origin, dir, inv;
	float tmin, tmax;	// tmax comes down to the committed hit
	uint mask, flags;
	uint instance;		// the one walked; TRACE_INSTANCES when done
	bool entered;
	uint ref;		// the child to visit next; SOFT_NONE: pop one
	uint sp;
	uint leaf, leafEnd;	// primitives of the leaf still to test
	uint steps;
	bool candidateBox;
	uint candidatePrim;
	float candidateT;
	uint committed;		// SOFT_HIT_*, 0 for nothing
	uint committedPrim, committedInstance;
	float committedT;
};

// The walked instances lie in the world's space.
static const float3x4 kSoftToWorld = float3x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);

static SoftWalk g_walk;
static uint g_walkStack[TRACE_STACK];
static GpuBvhInstance g_traceInstances[TRACE_INSTANCES];

// tlas: the software TLAS's records (ViewData::tlas).
void TraceInit(rt_addr tlas)
{
	if (kSoftTrace)
	{
		for (uint i = 0; i < TRACE_INSTANCES; i++)
			g_traceInstances[i] = RT_LOAD(GpuBvhInstance, tlas + i * TRACE_INSTANCE_BYTES);
	}
}

float3 SoftInverse(float3 d)
{
	return 1.0 / float3(abs(d.x) > 1.0e-20 ? d.x : 1.0e-20, abs(d.y) > 1.0e-20 ? d.y : 1.0e-20,
		abs(d.z) > 1.0e-20 ? d.z : 1.0e-20);
}

// Where the ray enters the box within tmin..tmax; -1 when it does not. tmin is never negative.
float SoftSlab(float3 lo, float3 hi, float3 o, float3 inv, float tmin, float tmax)
{
	const float3 a = (lo - o) * inv, b = (hi - o) * inv;
	const float3 n = min(a, b), f = max(a, b);
	const float tn = max(max(n.x, n.y), max(n.z, tmin));
	const float tf = min(min(f.x, f.y), min(f.z, tmax));
	return tn <= tf * 1.00001 ? tn : -1.0;
}

// Moeller-Trumbore, both faces.
bool SoftTriangle(GpuBvhTriangle tri, float3 o, float3 d, float tmin, float tmax, out float t)
{
	t = 0;
	const float3 p = cross(d, tri.e2);
	const float det = dot(tri.e1, p);
	if (det == 0.0)
		return false;
	const float inv = 1.0 / det;
	const float3 s = o - tri.v0;
	const float u = dot(s, p) * inv;
	const float3 q = cross(s, tri.e1);
	const float v = dot(d, q) * inv;
	t = dot(tri.e2, q) * inv;
	return u >= -SOFT_EDGE && v >= -SOFT_EDGE && u + v <= 1.0 + SOFT_EDGE && t > tmin && t < tmax;
}

// An opaque BLAS of triangles: the closest hit below tmax, which comes down to it, or with any
// the first one met. Nearer child first; a child left for later is dropped once a hit is nearer.
bool SoftTriangles(GpuBvhInstance blas, float3 o, float3 d, float tmin, inout float tmax, bool any, out uint prim)
{
	prim = 0;
	bool hit = false;
	const float3 inv = SoftInverse(d);
	// The walk's stack: empty when it enters an instance.
	uint sp = 0, ref = 0;
	for (uint step = 0; step < TRACE_MAX_STEPS; step++)
	{
		if (ref == SOFT_NONE)
		{
			if (sp == 0)
				return hit;
			sp--;
			ref = g_walkStack[sp];
		}
		if ((ref & TRACE_LEAF) != 0)
		{
			const uint first = ref & TRACE_LEAF_FIRST, count = ((ref >> 28) & 7u) + 1u;
			for (uint k = 0; k < count; k++)
			{
				const GpuBvhTriangle tri = RT_LOAD(GpuBvhTriangle, blas.prims + (first + k) * TRACE_TRIANGLE_BYTES);
				float t;
				if (SoftTriangle(tri, o, d, tmin, tmax, t))
				{
					tmax = t;
					prim = tri.prim;
					hit = true;
					if (any)
						return true;
				}
			}
			ref = SOFT_NONE;
			continue;
		}
		const GpuBvhNode n = RT_LOAD(GpuBvhNode, blas.nodes + ref * TRACE_NODE_BYTES);
		const float tl = n.left != SOFT_NONE ? SoftSlab(n.lmin, n.lmax, o, inv, tmin, tmax) : -1.0;
		const float tr = n.right != SOFT_NONE ? SoftSlab(n.rmin, n.rmax, o, inv, tmin, tmax) : -1.0;
		if (tl >= 0.0 && tr >= 0.0)
		{
			const bool leftFirst = tl <= tr;
			if (sp < TRACE_STACK)
			{
				g_walkStack[sp] = leftFirst ? n.right : n.left;
				sp++;
			}
			else
				RT_CHECK(false, RT_ERR_LOOP, sp, TRACE_STACK);
			ref = leftFirst ? n.left : n.right;
		}
		else
			ref = tl >= 0.0 ? n.left : tr >= 0.0 ? n.right : SOFT_NONE;
	}
	RT_CHECK(false, RT_ERR_LOOP, TRACE_MAX_STEPS, TRACE_MAX_STEPS);
	return hit;
}

void SoftBegin(uint flags, uint mask, RayDesc ray)
{
	g_walk.origin = ray.Origin;
	g_walk.dir = ray.Direction;
	g_walk.inv = SoftInverse(ray.Direction);
	g_walk.tmin = max(ray.TMin, 0.0);
	g_walk.tmax = ray.TMax;
	g_walk.mask = mask;
	g_walk.flags = flags;
	g_walk.instance = 0;
	g_walk.entered = false;
	g_walk.ref = SOFT_NONE;
	g_walk.sp = 0;
	g_walk.leaf = 0;
	g_walk.leafEnd = 0;
	g_walk.steps = 0;
	g_walk.committed = 0;
}

void SoftAbort()
{
	g_walk.instance = TRACE_INSTANCES;
}

void SoftCommit(uint kind, float t)
{
	g_walk.committed = kind;
	g_walk.committedPrim = g_walk.candidatePrim;
	g_walk.committedInstance = g_walk.instance;
	g_walk.committedT = t;
	g_walk.tmax = t;
	if ((g_walk.flags & (uint)RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0)
		g_walk.instance = TRACE_INSTANCES;
}

// On to the next candidate: a box the ray enters or a triangle it crosses, of an instance that is
// not opaque. Opaque instances are traced whole as the walk reaches them.
bool SoftProceed()
{
	for (; g_walk.steps < TRACE_MAX_STEPS; g_walk.steps++)
	{
		if (g_walk.instance >= TRACE_INSTANCES)
			return false;
		const GpuBvhInstance blas = g_traceInstances[g_walk.instance];
		if (!g_walk.entered)
		{
			g_walk.entered = true;
			g_walk.sp = 0;
			g_walk.ref = SOFT_NONE;
			if (blas.nodes != 0 && (blas.mask & g_walk.mask) != 0)
			{
				const bool opaque = blas.opaque != 0 || (g_walk.flags & (uint)RAY_FLAG_FORCE_OPAQUE) != 0;
				if (!opaque || blas.kind != TRACE_KIND_TRIANGLES)
					g_walk.ref = 0;
				else
				{
					float t = g_walk.tmax;
					if (SoftTriangles(blas, g_walk.origin, g_walk.dir, g_walk.tmin, t,
						(g_walk.flags & (uint)RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0, g_walk.candidatePrim))
					{
						SoftCommit(SOFT_HIT_TRIANGLE, t);
						continue;
					}
				}
			}
		}
		if (g_walk.leaf < g_walk.leafEnd)
		{
			const uint at = g_walk.leaf++;
			if (blas.kind == TRACE_KIND_BOXES)
			{
				const GpuBvhBox box = RT_LOAD(GpuBvhBox, blas.prims + at * TRACE_BOX_BYTES);
				if (SoftSlab(box.lo, box.hi, g_walk.origin, g_walk.inv, g_walk.tmin, g_walk.tmax) >= 0.0)
				{
					g_walk.candidateBox = true;
					g_walk.candidatePrim = box.prim;
					g_walk.steps++;
					return true;
				}
			}
			else
			{
				const GpuBvhTriangle tri = RT_LOAD(GpuBvhTriangle, blas.prims + at * TRACE_TRIANGLE_BYTES);
				float t;
				if (SoftTriangle(tri, g_walk.origin, g_walk.dir, g_walk.tmin, g_walk.tmax, t))
				{
					g_walk.candidateBox = false;
					g_walk.candidatePrim = tri.prim;
					g_walk.candidateT = t;
					g_walk.steps++;
					return true;
				}
			}
			continue;
		}
		if (g_walk.ref == SOFT_NONE)
		{
			if (g_walk.sp == 0)
			{
				g_walk.instance++;
				g_walk.entered = false;
				continue;
			}
			g_walk.sp--;
			g_walk.ref = g_walkStack[g_walk.sp];
		}
		const uint ref = g_walk.ref;
		if ((ref & TRACE_LEAF) != 0)
		{
			g_walk.leaf = ref & TRACE_LEAF_FIRST;
			g_walk.leafEnd = g_walk.leaf + ((ref >> 28) & 7u) + 1u;
			g_walk.ref = SOFT_NONE;
			continue;
		}
		const GpuBvhNode n = RT_LOAD(GpuBvhNode, blas.nodes + ref * TRACE_NODE_BYTES);
		const bool left = n.left != SOFT_NONE
			&& SoftSlab(n.lmin, n.lmax, g_walk.origin, g_walk.inv, g_walk.tmin, g_walk.tmax) >= 0.0;
		const bool right = n.right != SOFT_NONE
			&& SoftSlab(n.rmin, n.rmax, g_walk.origin, g_walk.inv, g_walk.tmin, g_walk.tmax) >= 0.0;
		if (left && right)
		{
			if (g_walk.sp < TRACE_STACK)
			{
				g_walkStack[g_walk.sp] = n.right;
				g_walk.sp++;
			}
			else
				RT_CHECK(false, RT_ERR_LOOP, g_walk.sp, TRACE_STACK);
			g_walk.ref = n.left;
		}
		else
			g_walk.ref = left ? n.left : right ? n.right : SOFT_NONE;
	}
	RT_CHECK(false, RT_ERR_LOOP, g_walk.steps, TRACE_MAX_STEPS);
	g_walk.instance = TRACE_INSTANCES;
	return false;
}

#endif

#if defined(RT_TRACE_HARD_ONLY)

#define TRACE_QUERY(q, flags, mask, ray) \
	RayQuery< flags > q; \
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, (mask), (ray))
#define TRACE_PROCEED(q)		q.Proceed()
#define TRACE_ABORT(q)			q.Abort()
#define TRACE_CANDIDATE_BOX(q)		(q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
#define TRACE_CANDIDATE_INSTANCE(q)	q.CandidateInstanceIndex()
#define TRACE_CANDIDATE_ID(q)		q.CandidateInstanceID()
#define TRACE_CANDIDATE_PRIMITIVE(q)	q.CandidatePrimitiveIndex()
#define TRACE_CANDIDATE_T(q)		q.CandidateTriangleRayT()
#define TRACE_COMMIT_TRIANGLE(q)	q.CommitNonOpaqueTriangleHit()
#define TRACE_COMMIT_BOX(q, t)		q.CommitProceduralPrimitiveHit(t)
#define TRACE_HIT(q)			(q.CommittedStatus() != COMMITTED_NOTHING)
#define TRACE_HIT_TRIANGLE(q)		(q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
#define TRACE_HIT_T(q)			q.CommittedRayT()
#define TRACE_HIT_INSTANCE(q)		q.CommittedInstanceIndex()
#define TRACE_HIT_ID(q)			q.CommittedInstanceID()
#define TRACE_HIT_GEOMETRY(q)		q.CommittedGeometryIndex()
#define TRACE_HIT_PRIMITIVE(q)		q.CommittedPrimitiveIndex()
#define TRACE_HIT_OBJECT_ORIGIN(q)	q.CommittedObjectRayOrigin()
#define TRACE_HIT_OBJECT_DIRECTION(q)	q.CommittedObjectRayDirection()
#define TRACE_HIT_TO_WORLD(q)		q.CommittedObjectToWorld3x4()

#elif defined(RT_TRACE_SOFT_ONLY)

#define TRACE_QUERY(q, flags, mask, ray)	SoftBegin((uint)(flags), (mask), (ray))
#define TRACE_PROCEED(q)		SoftProceed()
#define TRACE_ABORT(q)			SoftAbort()
#define TRACE_CANDIDATE_BOX(q)		g_walk.candidateBox
#define TRACE_CANDIDATE_INSTANCE(q)	g_walk.instance
#define TRACE_CANDIDATE_ID(q)		g_traceInstances[g_walk.instance].customIndex
#define TRACE_CANDIDATE_PRIMITIVE(q)	g_walk.candidatePrim
#define TRACE_CANDIDATE_T(q)		g_walk.candidateT
#define TRACE_COMMIT_TRIANGLE(q)	SoftCommit(SOFT_HIT_TRIANGLE, g_walk.candidateT)
#define TRACE_COMMIT_BOX(q, t)		SoftCommit(SOFT_HIT_BOX, (t))
#define TRACE_HIT(q)			(g_walk.committed != 0)
#define TRACE_HIT_TRIANGLE(q)		(g_walk.committed == SOFT_HIT_TRIANGLE)
#define TRACE_HIT_T(q)			g_walk.committedT
#define TRACE_HIT_INSTANCE(q)		g_walk.committedInstance
#define TRACE_HIT_ID(q)			g_traceInstances[g_walk.committedInstance].customIndex
#define TRACE_HIT_GEOMETRY(q)		0u
#define TRACE_HIT_PRIMITIVE(q)		g_walk.committedPrim
#define TRACE_HIT_OBJECT_ORIGIN(q)	g_walk.origin
#define TRACE_HIT_OBJECT_DIRECTION(q)	g_walk.dir
#define TRACE_HIT_TO_WORLD(q)		kSoftToWorld

#else

#define TRACE_QUERY(q, flags, mask, ray) \
	RayQuery< flags > q; \
	if (kSoftTrace) \
		SoftBegin((uint)(flags), (mask), (ray)); \
	else \
		q.TraceRayInline(g_tlas, RAY_FLAG_NONE, (mask), (ray))
#define TRACE_PROCEED(q)		(kSoftTrace ? SoftProceed() : q.Proceed())
#define TRACE_ABORT(q)			if (kSoftTrace) SoftAbort(); else q.Abort()
#define TRACE_CANDIDATE_BOX(q)		(kSoftTrace ? g_walk.candidateBox : q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
#define TRACE_CANDIDATE_INSTANCE(q)	(kSoftTrace ? g_walk.instance : q.CandidateInstanceIndex())
#define TRACE_CANDIDATE_ID(q)		(kSoftTrace ? 0u : q.CandidateInstanceID())
#define TRACE_CANDIDATE_PRIMITIVE(q)	(kSoftTrace ? g_walk.candidatePrim : q.CandidatePrimitiveIndex())
#define TRACE_CANDIDATE_T(q)		(kSoftTrace ? g_walk.candidateT : q.CandidateTriangleRayT())
#define TRACE_COMMIT_TRIANGLE(q) \
	if (kSoftTrace) SoftCommit(SOFT_HIT_TRIANGLE, g_walk.candidateT); else q.CommitNonOpaqueTriangleHit()
#define TRACE_COMMIT_BOX(q, t)		if (kSoftTrace) SoftCommit(SOFT_HIT_BOX, (t)); else q.CommitProceduralPrimitiveHit(t)
#define TRACE_HIT(q)			(kSoftTrace ? g_walk.committed != 0 : q.CommittedStatus() != COMMITTED_NOTHING)
#define TRACE_HIT_TRIANGLE(q) \
	(kSoftTrace ? g_walk.committed == SOFT_HIT_TRIANGLE : q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
#define TRACE_HIT_T(q)			(kSoftTrace ? g_walk.committedT : q.CommittedRayT())
#define TRACE_HIT_INSTANCE(q)		(kSoftTrace ? g_walk.committedInstance : q.CommittedInstanceIndex())
#define TRACE_HIT_ID(q)			(kSoftTrace ? 0u : q.CommittedInstanceID())
#define TRACE_HIT_GEOMETRY(q)		(kSoftTrace ? 0u : q.CommittedGeometryIndex())
#define TRACE_HIT_PRIMITIVE(q)		(kSoftTrace ? g_walk.committedPrim : q.CommittedPrimitiveIndex())
#define TRACE_HIT_OBJECT_ORIGIN(q)	(kSoftTrace ? g_walk.origin : q.CommittedObjectRayOrigin())
#define TRACE_HIT_OBJECT_DIRECTION(q)	(kSoftTrace ? g_walk.dir : q.CommittedObjectRayDirection())
#define TRACE_HIT_TO_WORLD(q)		(kSoftTrace ? kSoftToWorld : q.CommittedObjectToWorld3x4())

#endif

#undef RT_FILE

#endif
