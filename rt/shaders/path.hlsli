// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// What the path tracer's passes share: the G-buffer, the palette in linear light, id's light
// levels as a factor, the emitters' texels, light sampling with RIS and shadow rays.

#ifndef RT_PATH_HLSLI
#define RT_PATH_HLSLI

#include "view_trace.hlsli"
#include "path.h"

#define RT_FILE RT_FILE_PATH_HLSLI

[[vk::push_constant]] PathPush pc;

static PathData P;

static const float kPi = 3.14159265358979;

void LoadPath()
{
	P = RT_LOAD(PathData, pc.data);
	d = RT_LOAD(ViewData, P.view);
	v = RT_LOAD(GpuView, d.frame);
}

// ---- random numbers: PCG

uint Hash(uint x)
{
	const uint state = x * 747796405u + 2891336453u;
	const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

float Random(inout uint state)
{
	state = state * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	word = (word >> 22u) ^ word;
	return (float)(word >> 8) * (1.0 / 16777216.0);
}

// ---- the G-buffer

struct Surface
{
	uint texel;
	uint flags;	// PT_G_*
	uint entry;
	uint sector;
	int lightnum;
	uint thing;	// + 1; 0 for none
	float viewZ;
	float3 normal;
};

uint EncodeNormal(float3 n)
{
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	const int2 q = int2(round(clamp(e, -1.0, 1.0) * 32767.0));
	return ((uint)q.x & 0xffffu) | ((uint)q.y << 16);
}

float3 DecodeNormal(uint packed)
{
	const float2 e = float2((float)((int)(packed << 16) >> 16), (float)((int)packed >> 16)) / 32767.0;
	float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
	const float t = saturate(-n.z);
	n.x += n.x >= 0.0 ? -t : t;
	n.y += n.y >= 0.0 ? -t : t;
	return normalize(n);
}

uint64_t PixelAddress(uint64_t base, int2 p, uint bytes)
{
	return base + ((uint64_t)p.y * P.pitch + (uint)p.x) * bytes;
}

void StoreSurface(int2 p, Surface s)
{
	uint4 g;
	g.x = (s.texel & 0xffu) | (s.flags & 0xff00u) | (s.entry << 16);
	g.y = (s.sector & 0xffffu) | ((uint)clamp(s.lightnum, 0, 15) << 16) | (min(s.thing, PT_G_THINGS_MAX) << 20);
	g.z = asuint(s.viewZ);
	g.w = EncodeNormal(s.normal);
	RT_STORE(uint4, PixelAddress(P.gbuffer, p, 16u), g);
}

Surface DecodeSurface(uint4 g)
{
	Surface s;
	s.texel = g.x & 0xffu;
	s.flags = g.x & 0xff00u;
	s.entry = g.x >> 16;
	s.sector = g.y & 0xffffu;
	s.lightnum = (int)((g.y >> 16) & 15u);
	s.thing = g.y >> 20;
	s.viewZ = asfloat(g.z);
	s.normal = DecodeNormal(g.w);
	return s;
}

Surface LoadSurfaceAt(uint64_t gbuffer, int2 p)
{
	return DecodeSurface(RT_LOAD(uint4, PixelAddress(gbuffer, p, 16u)));
}

// The relief beside the G-buffer: its normal octahedral in 12:12 bits, its cavity (WorldHit's
// height) in the top 8. Light takes the relief's normal; ray origins and ReLAX's depth tests
// keep the surface's.
#define PT_NO_RELIEF	0xffffffffu	// the G-buffer's normal as it is: no relief, no rounding

void StoreShading(int2 p, float3 n, float3 ng, float height)
{
	uint packed = PT_NO_RELIEF;
	if (any(n != ng) || height < 1.0)
	{
		n /= abs(n.x) + abs(n.y) + abs(n.z);
		float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
		const int2 q = int2(round(clamp(e, -1.0, 1.0) * 2047.0));
		packed = ((uint)q.x & 0xfffu) | (((uint)q.y & 0xfffu) << 12) | ((uint)round(saturate(height) * 254.0) << 24);
	}
	RT_STORE(uint, PixelAddress(P.shading, p, 4u), packed);
}

// The relief's normal at p and its cavity; s's normal and 1 where it has none.
float3 LoadShading(int2 p, Surface s, out float height)
{
	height = 1.0;
	if (P.shading == 0)
		return s.normal;
	const uint packed = RT_LOAD(uint, PixelAddress(P.shading, p, 4u));
	if (packed == PT_NO_RELIEF)
		return s.normal;
	height = (float)(packed >> 24) / 254.0;
	const float2 e = float2((float)((int)(packed << 20) >> 20), (float)((int)(packed << 8) >> 20)) / 2047.0;
	float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
	const float t = saturate(-n.z);
	n.x += n.x >= 0.0 ? -t : t;
	n.y += n.y >= 0.0 ? -t : t;
	n = normalize(n);
	// A relief normal never turns away from the side the surface shows.
	return dot(n, s.normal) > 0.05 ? n : s.normal;
}

// The point the G-buffer's pixel shows, from its viewZ along the camera ray.
float3 SurfacePosition(int2 p, float viewZ)
{
	const RayDesc ray = ViewRay(d.camera, float2(p) + 0.5);
	return ray.Origin + viewZ * ray.Direction;
}

// ---- colours and emitters

float3 Linear(uint index)
{
	return RT_LOAD(float3, P.linearPalette + index * 12u);
}

float Luminance(float3 c)
{
	return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// id's COLORMAP at PT_FILL_ZLIGHT's distance for this light number, as linear light.
float LevelFactor(int lightnum)
{
	const uint c = ByteAt(d.frame, RT_VIEW_ZLIGHT + clamp(lightnum, 0, 15) * 128 + PT_FILL_ZLIGHT);
	return pow(max(32.0 - (float)c, 0.0) / 32.0, 2.2);
}

// The fill: id's light diminishing at the pixel's distance (zlight for flats, scalelight for
// walls and sprites); a level fixed in the world turned far rooms grey and flattened strobes.
// Nearer than PT_FILL_ZLIGHT it stays as there, so walls in your face don't flare up.
float FillFactor(int lightnum, float viewZ, float3 normal)
{
	const float depth = max(viewZ, 16.0 * PT_FILL_ZLIGHT);
	const uint c = abs(normal.z) > 0.5
		? ByteAt(d.frame, RT_VIEW_ZLIGHT + clamp(lightnum, 0, 15) * 128 + (uint)min(depth / 16.0, 127.0))
		: ScaleLight(lightnum, depth);
	return pow(max(32.0 - (float)c, 0.0) / 32.0, 2.2);
}

uint MaterialEntry(uint material)
{
	if (!RT_INDEX(material, g_limits.numtextures + g_limits.numflats, RT_ERR_MATERIAL))
		return 0;
	return RT_LOAD(uint, P.materialEntry + material * 4u);
}

bool EntryEmits(uint entry, uint index)
{
	return entry != 0
		&& ((RT_LOAD(uint, P.entries + entry * 36u + 4u + (index >> 5) * 4u) >> (index & 31u)) & 1u) != 0;
}

float EntryStrength(uint entry)
{
	return RT_LOAD(float, P.entries + entry * 36u);
}

// The sky as a light: its texel by the direction's slope over its own run.
float3 SkyRadiance(float3 dir)
{
	return P.sky * Linear(SkyTexel(dir, max(length(dir.xy), 1.0e-4 * length(dir))));
}

// What a world hit emits toward others, as rt_light.cpp scales its records.
float3 HitEmission(WorldHit h)
{
	if (!h.hit || h.sky)
		return 0;
	const uint entry = MaterialEntry(h.material);
	if (!EntryEmits(entry, h.texel))
		return 0;
	const Sector s = LoadSector(d.sectors, h.sector);
	return EntryStrength(entry) * LevelFactor(s.lightlevel >> 4) * P.emitLight * Linear(h.texel);
}

// ---- shadow rays

// Whether nothing blocks from a to b: walls, masked middles by their texels, things by their
// cards turned toward b (the shadow a billboard casts from that light). skip: thing indices.
bool Visible(float3 a, float3 b, uint skipA, uint skipB)
{
	RayDesc ray;
	ray.Origin = a;
	ray.Direction = b - a;
	ray.TMin = 0.0;
	ray.TMax = 0.999;
	// The world first, opaque: a ray it blocks never runs the card and masked texel tests of the
	// candidates the traversal meets before its first wall.
	RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> world;
	world.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD, ray);
	world.Proceed();
	if (world.CommittedStatus() != COMMITTED_NOTHING)
		return false;
	RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
	const uint mask = RT_MASK_MASKED | (d.numthings != 0 ? RT_MASK_THINGS : 0u);
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, mask, ray);
	uint visits = 0;
	while (q.Proceed())
	{
		if (!RT_LOOP(visits))
			q.Abort();
		else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
		{
			const uint i = q.CandidatePrimitiveIndex();
			if (i == skipA || i == skipB || d.numthings == 0)
				continue;
			const Thing t = LoadThing(d.things, i);
			float tcard;
			uint index;
			if ((t.flags & THING_SHADOW) == 0 && CardTexel(t, b, a - b, tcard, index) && tcard > 0.0 && tcard < 1.0)
				return false;
		}
		else
		{
			const float t = q.CandidateTriangleRayT();
			const uint prim = q.CandidatePrimitiveIndex();
			uint texel, material;
			int lightnum;
			if (RT_INDEX(prim, g_limits.nummasked, RT_ERR_MASKED) && MaskedTexelRaw(RT_LOAD(uint,
				d.maskedTriSurface + prim * 4u), a, a + t * ray.Direction, false, texel, lightnum, material))
				return false;
		}
	}
	return q.CommittedStatus() == COMMITTED_NOTHING;
}

// ---- light sampling

GpuLight LoadLight(uint i)
{
	if (!RT_INDEX(i, P.numlights, RT_ERR_LIGHT))
		return (GpuLight)0;
	return RT_LOAD(GpuLight, P.lights + (uint64_t)i * PT_LIGHT_BYTES);
}

uint PickLight(inout uint rng)
{
	const float u = Random(rng) * (float)P.numlights;
	const uint i = min((uint)u, P.numlights - 1u);
	if (!RT_INDEX(i, P.numlights, RT_ERR_LIGHT))
		return 0;
	const float2 pa = RT_LOAD(float2, P.lights + (uint64_t)i * PT_LIGHT_BYTES + PT_LIGHT_PROB);
	return frac(u) < pa.x ? i : asuint(pa.y);
}

float LightPdf(uint light)
{
	if (!RT_INDEX(light, P.numlights, RT_ERR_LIGHT))
		return 0;
	return RT_LOAD(float, P.lights + (uint64_t)light * PT_LIGHT_BYTES + PT_LIGHT_PDF);
}

// ---- the light grid: a cell's table picks a source cell near it by power over distance, then
// a light of that source cell by power.

// Cell c: uint4(first entry, entries, first light, lights).
uint4 GridCellAt(uint c)
{
	if (!RT_INDEX(c, P.gridWidth * P.gridHeight, RT_ERR_GRID_CELL))
		return 0;
	return RT_LOAD(uint4, P.gridCells + (uint64_t)c * 16u);
}

// The cell under x; 0 outside the grid or without it.
uint4 GridCell(float3 x)
{
	if (P.gridCells == 0)
		return 0;
	const int2 c = int2(floor((x.xy - P.gridOrigin) / PT_GRID_CELL));
	if (c.x < 0 || c.y < 0 || c.x >= (int)P.gridWidth || c.y >= (int)P.gridHeight)
		return 0;
	return GridCellAt((uint)c.y * P.gridWidth + (uint)c.x);
}

GpuGridEntry LoadGridEntry(uint i)
{
	if (!RT_INDEX(i, P.gridEntryCount, RT_ERR_GRID_ENTRY))
		return (GpuGridEntry)0;
	return RT_LOAD(GpuGridEntry, P.gridEntries + (uint64_t)i * 16u);
}

GpuGridLight LoadGridLight(uint light)
{
	if (!RT_INDEX(light, P.numlights, RT_ERR_LIGHT))
		return (GpuGridLight)0;
	return RT_LOAD(GpuGridLight, P.gridLights + (uint64_t)light * PT_GRID_LIGHT_BYTES);
}

// The chance the cell's table picks this light: 0 when its source cell is not listed; the
// level's chance in levelPdf.
float CellPdf(uint4 cell, uint light, out float levelPdf)
{
	const GpuGridLight g = LoadGridLight(light);
	levelPdf = g.levelPdf;
	uint lo = 0, hi = cell.y;
	while (lo < hi)
	{
		const uint mid = (lo + hi) >> 1;
		if (LoadGridEntry(cell.x + mid).cell < g.cell)
			lo = mid + 1;
		else
			hi = mid;
	}
	if (lo < cell.y)
	{
		const GpuGridEntry e = LoadGridEntry(cell.x + lo);
		if (e.cell == g.cell)
			return e.pdf * g.pdf;
	}
	return 0;
}

// A light from the level's table (so no light is ever out of reach) or the cell's; pmf: the
// chance of this pick in the mixture that takes share from the level's.
uint PickLightAt(uint4 cell, bool fromLevel, float share, inout uint rng, out float pmf)
{
	if (cell.y == 0)
	{
		const uint light = PickLight(rng);
		pmf = LightPdf(light);
		return light;
	}
	if (fromLevel)
	{
		const uint light = PickLight(rng);
		float levelPdf;
		const float cellPdf = CellPdf(cell, light, levelPdf);
		pmf = share * levelPdf + (1.0 - share) * cellPdf;
		return light;
	}
	const float u = Random(rng) * (float)cell.y;
	GpuGridEntry e = LoadGridEntry(cell.x + min((uint)u, cell.y - 1u));
	if (frac(u) >= e.prob)
		e = LoadGridEntry(cell.x + e.alias);
	const uint4 source = GridCellAt(e.cell);
	if (source.w == 0)
	{
		pmf = 0;	// can't happen: a cell that loses its lights leaves every table
		return 0;
	}
	const float v = Random(rng) * (float)source.w;
	uint light = source.z + min((uint)v, source.w - 1u);
	GpuGridLight g = LoadGridLight(light);
	if (frac(v) >= g.prob)
	{
		light = g.alias;
		g = LoadGridLight(light);
	}
	pmf = share * g.levelPdf + (1.0 - share) * e.pdf * g.pdf;
	return light;
}

struct LightSample
{
	bool valid;
	float3 position;	// on the light
	float3 radiance;	// toward the shading point
	float pdf;		// solid angle at the shading point
	uint thing;		// a sphere's thing, else ~0u
	bool sphere;
};

// A point on light l as seen from x, its radiance and pdf in solid angle, times pmf: the chance
// the light was picked.
LightSample SampleLight(uint index, float pmf, float3 x, inout uint rng)
{
	LightSample s = (LightSample)0;
	s.thing = ~0u;
	const GpuLight l = LoadLight(index);
	const float u1 = Random(rng), u2 = Random(rng);
	if (l.kind == PT_LIGHT_SPHERE)
	{
		// The cone the sphere fills, sampled uniformly.
		const float3 toward = l.p0 - x;
		const float dist2 = dot(toward, toward);
		const float r = l.e1.x;
		if (dist2 <= r * r * 1.01)
			return s;
		const float dist = sqrt(dist2);
		const float3 w = toward / dist;
		const float cosMax = sqrt(1.0 - r * r / dist2);
		const float cosT = 1.0 - u1 * (1.0 - cosMax);
		const float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
		const float phi = 2.0 * kPi * u2;
		const float3 a = abs(w.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0);
		const float3 t1 = normalize(cross(a, w)), t2 = cross(w, t1);
		const float3 dir = t1 * (cos(phi) * sinT) + t2 * (sin(phi) * sinT) + w * cosT;
		const float hit = dist * cosT - sqrt(max(r * r - dist2 * sinT * sinT, 0.0));
		s.position = x + dir * hit;
		s.radiance = l.color;
		s.pdf = pmf / (2.0 * kPi * (1.0 - cosMax));
		s.thing = l.slot;
		s.sphere = true;
		s.valid = true;
		return s;
	}

	float a = u1, b = u2;
	float area;
	float3 n;
	float3 y;
	const float3 c = cross(l.e1, l.e2);
	if (l.kind == PT_LIGHT_WALL)
	{
		area = length(c);
		n = c / area;
		y = l.p0 + a * l.e1 + b * l.e2;
	}
	else if (l.kind == PT_LIGHT_FLOOR_SQUARE || l.kind == PT_LIGHT_CEILING_SQUARE)
	{
		// One of the flat's emitting texels, a point in it: the texel (u, v) covers x in
		// [x0 + u, x0 + u + 1) and y in (y0 + 63 - v, y0 + 64 - v] (id's flats run down in y).
		const uint count = asuint(l.vtop);
		if (P.flatTexels == 0 || count == 0)
			return s;
		const uint t = RT_LOAD(uint, P.flatTexels + ((uint64_t)asuint(l.u0) + min((uint)(a * (float)count), count - 1u)) * 4u);
		y = float3(l.p0.x + (float)(t & 63u) + Random(rng), l.p0.y + 64.0 - (float)(t >> 6) - Random(rng), l.p0.z);
		area = (float)count;
		n = float3(0, 0, l.kind == PT_LIGHT_FLOOR_SQUARE ? 1.0 : -1.0);
	}
	else
	{
		if (a + b > 1.0)
		{
			a = 1.0 - a;
			b = 1.0 - b;
		}
		area = 0.5 * length(c);
		n = float3(0, 0, l.kind == PT_LIGHT_FLOOR ? 1.0 : -1.0);
		y = l.p0 + a * l.e1 + b * l.e2;
	}
	const float3 toward = y - x;
	const float dist2 = dot(toward, toward);
	const float3 w = toward * rsqrt(dist2);
	const float cosY = -dot(n, w);
	if (cosY <= 1.0e-4 || area <= 0.0)
		return s;

	// One texel read for every kind: lanes holding different kinds share it.
	uint slot = l.slot;
	int2 at;
	if (l.kind == PT_LIGHT_SKY)
		at = SkyTexelAt(w, max(length(w.xy), 1.0e-4), slot);
	else if (l.kind == PT_LIGHT_WALL)
		at = int2((int)floor(l.u0 + a * length(l.e1)) & l.widthmask, (int)floor(l.vtop - y.z) & 127);
	else
		at = int2((int)floor(y.x) & 63, (int)floor(-y.y) & 63);
	const uint texel = Texel(slot, at.x, at.y);
	if (l.kind != PT_LIGHT_SKY && !EntryEmits(l.entry, texel))
		return s;
	s.position = y;
	s.radiance = l.color.x * Linear(texel);
	s.pdf = pmf / area * dist2 / cosY;
	s.valid = true;
	return s;
}

// The chance DirectLight would have picked a light this bright in this direction: its RIS
// target over the target's integral, for MIS with a bounce that hit an emitter.
float DirectPdf(float3 radiance, float cosX, float normalisation)
{
	return normalisation > 0.0 ? Luminance(radiance) * cosX / normalisation : 0.0;
}

// Direct light at x by RIS over count candidates from x's grid cell and one shadow ray, over pi;
// normalisation (the RIS target's integral) is for MIS with the bounce. visible: 1 lit, 0 blocked,
// -1 no pick; near: the share of picks within PT_PICK_NEAR (PT_SIGNAL_PICKS only). ng: the
// surface's normal, which the shadow ray leaves by and no light behind reaches; n: the relief's.
float3 DirectLight(float3 x, float3 ng, float3 n, bool twoSided, uint selfThing, uint count, bool mis, inout uint rng,
	out float normalisation, out float visible, out float near)
{
	normalisation = 0;
	visible = -1;
	near = 0;
	if (P.numlights == 0 || P.lights == 0 || count == 0)
		return 0;
	const uint4 cell = GridCell(x);
	float wsum = 0, chosenTarget = 0;
	LightSample chosen = (LightSample)0;
	float3 chosenDir = 0;
	// Only the first candidate may come from the level's table, by the chance that keeps gridShare
	// of the picks; a choice per candidate ran both paths in a wave. RIS over the mixture's pdf
	// (the balance heuristic) stays unbiased.
	const float levelChance = min(P.gridShare * (float)count, 1.0);
	const float share = levelChance / (float)count;
	for (uint i = 0; i < count; i++)
	{
		float pmf;
		bool fromLevel = false;
		if (i == 0)
			fromLevel = Random(rng) < levelChance;
		const uint light = PickLightAt(cell, fromLevel, share, rng, pmf);
		const LightSample s = SampleLight(light, pmf, x, rng);
		if (P.signal == PT_SIGNAL_PICKS)
		{
			const float3 at = LoadLight(light).p0 - x;
			near += dot(at, at) < PT_PICK_NEAR * PT_PICK_NEAR ? 1.0 / (float)count : 0.0;
		}
		if (!s.valid)
			continue;
		const float3 w = normalize(s.position - x);
		float cosX = dot(n, w);
		if (twoSided)
			cosX = abs(cosX);
		else if (dot(ng, w) <= 0.0)
			continue;
		const float target = Luminance(s.radiance) * max(cosX, 0.0);
		if (target <= 0.0 || s.pdf <= 0.0)
			continue;
		const float weight = target / s.pdf;
		wsum += weight;
		if (Random(rng) * wsum < weight)
		{
			chosen = s;
			chosenTarget = target;
			chosenDir = w;
		}
	}
	normalisation = wsum / (float)count;
	if (chosenTarget <= 0.0)
		return 0;

	// Off the surface toward the light; a card is lit from either side.
	float3 origin = x + ng * (dot(ng, chosenDir) >= 0.0 ? 0.25 : -0.25);
	visible = 0;
	if (!Visible(origin, chosen.position, selfThing, chosen.thing))
		return 0;
	visible = 1;
	float cosX = dot(n, chosenDir);
	if (twoSided)
		cosX = abs(cosX);
	float3 result = chosen.radiance * (cosX / chosenTarget * normalisation / kPi);
	// Where pt_light's bounce can reach the light too (not a sprite: the bounce skips things), the
	// two share it by the power heuristic; unweighted, it counted 1-5 % twice. The RIS estimate in
	// both weights leaves about 1 % too little.
	if (mis && !chosen.sphere && dot(n, chosenDir) > 0.0)
	{
		const float lightPdf = DirectPdf(chosen.radiance, cosX, normalisation);
		const float bsdfPdf = dot(n, chosenDir) / kPi;
		result *= lightPdf * lightPdf / (lightPdf * lightPdf + bsdfPdf * bsdfPdf);
	}
	return result;
}

float3 CosineDirection(float3 n, inout uint rng)
{
	const float u1 = Random(rng), u2 = Random(rng);
	const float r = sqrt(u1), phi = 2.0 * kPi * u2;
	const float3 a = abs(n.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0);
	const float3 t1 = normalize(cross(a, n)), t2 = cross(n, t1);
	return normalize(t1 * (r * cos(phi)) + t2 * (r * sin(phi)) + n * sqrt(max(1.0 - u1, 0.0)));
}

// ---- the finish

// Khronos PBR Neutral's shoulder, scaling all three channels by the peak's so the hue stays.
float3 Tonemap(float3 color)
{
	// Without the toe: it takes up to 0.04 off every channel, which sinks the palette's dark
	// ramps (a 0.01 grey to 0.0006) and turns dim rooms black.
	const float startCompression = 0.8 - 0.04;
	const float peak = max(color.r, max(color.g, color.b));
	if (peak < startCompression)
		return color;
	const float dd = 1.0 - startCompression;
	const float newPeak = 1.0 - dd * dd / (peak + dd - startCompression);
	color *= newPeak / peak;
	// PBR Neutral's 0.15 desaturation washed red and blue lamps close up to pink and white;
	// only far past the shoulder does a light whiten a little.
	const float g = 1.0 - 1.0 / (0.03 * max(peak - 2.0, 0.0) + 1.0);
	return lerp(color, newPeak.xxx, g);
}

// ---- the fill's occlusion

// How open x is within range: a hit at t closes by (1 - t / range)^2 on average. Each ray is
// range (1 - sqrt(v)) long, which a hit at t outreaches with that chance, so any hit ends it.
// Walls, masked texels and things' cards turned toward x occlude.
float Occlusion(float3 x, float3 n, uint selfThing, float range, uint rays, inout uint rng)
{
	float closed = 0;
	const uint mask = RT_MASK_WORLD | RT_MASK_MASKED | (d.numthings != 0 ? RT_MASK_THINGS : 0u);
	for (uint i = 0; i < rays; i++)
	{
		RayDesc ray;
		ray.Origin = x + n * 0.5;
		ray.Direction = CosineDirection(n, rng);
		ray.TMin = 0.0;
		ray.TMax = range * (1.0 - sqrt(Random(rng)));
		RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
		q.TraceRayInline(g_tlas, RAY_FLAG_NONE, mask, ray);
		uint visits = 0;
		while (q.Proceed())
		{
			if (!RT_LOOP(visits))
				q.Abort();
			else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
			{
				const uint k = q.CandidatePrimitiveIndex();
				if (k == selfThing || d.numthings == 0)
					continue;
				const Thing t = LoadThing(d.things, k);
				float tcard;
				uint index;
				if ((t.flags & THING_SHADOW) == 0 && CardTexel(t, ray.Origin, ray.Direction, tcard, index)
					&& tcard > 0.0 && tcard < ray.TMax)
					q.CommitProceduralPrimitiveHit(tcard);
			}
			else
			{
				const float t = q.CandidateTriangleRayT();
				const uint prim = q.CandidatePrimitiveIndex();
				uint texel, material;
				int lightnum;
				if (RT_INDEX(prim, g_limits.nummasked, RT_ERR_MASKED) && MaskedTexelRaw(RT_LOAD(uint,
					d.maskedTriSurface + prim * 4u), ray.Origin, ray.Origin + t * ray.Direction, false, texel, lightnum,
					material))
					q.CommitNonOpaqueTriangleHit();
			}
		}
		if (q.CommittedStatus() != COMMITTED_NOTHING)
			closed += 1.0;
	}
	return 1.0 - closed / (float)max(rays, 1u);
}

#undef RT_FILE

#endif
