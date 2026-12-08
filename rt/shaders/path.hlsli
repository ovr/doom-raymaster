// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// What the path tracer's passes share: the G-buffer, the palette in linear light, id's light
// levels as a factor, the emitters' texels, light sampling with RIS and shadow rays.

#ifndef RT_PATH_HLSLI
#define RT_PATH_HLSLI

#include "view_trace.hlsli"
#include "path.h"

[[vk::push_constant]] PathPush pc;

static PathData P;

static const float kPi = 3.14159265358979;

void LoadPath()
{
	P = vk::RawBufferLoad<PathData>(pc.data);
	d = vk::RawBufferLoad<ViewData>(P.view);
	v = vk::RawBufferLoad<GpuView>(d.frame);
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
	vk::RawBufferStore<uint4>(PixelAddress(P.gbuffer, p, 16u), g);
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
	return DecodeSurface(vk::RawBufferLoad<uint4>(PixelAddress(gbuffer, p, 16u)));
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
	return vk::RawBufferLoad<float3>(P.linearPalette + index * 12u);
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
	return vk::RawBufferLoad<uint>(P.materialEntry + material * 4u);
}

bool EntryEmits(uint entry, uint index)
{
	return entry != 0
		&& ((vk::RawBufferLoad<uint>(P.entries + entry * 36u + 4u + (index >> 5) * 4u) >> (index & 31u)) & 1u) != 0;
}

float EntryStrength(uint entry)
{
	return vk::RawBufferLoad<float>(P.entries + entry * 36u);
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
	RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
	const uint mask = RT_MASK_WORLD | RT_MASK_MASKED | (d.numthings != 0 ? RT_MASK_THINGS : 0u);
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, mask, ray);
	while (q.Proceed())
	{
		if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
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
			const uint surface = vk::RawBufferLoad<uint>(d.maskedTriSurface + q.CandidatePrimitiveIndex() * 4u);
			uint texel, material;
			int lightnum;
			if (MaskedTexelRaw(surface, a, a + t * ray.Direction, false, texel, lightnum, material))
				return false;
		}
	}
	return q.CommittedStatus() == COMMITTED_NOTHING;
}

// ---- light sampling

GpuLight LoadLight(uint i)
{
	return vk::RawBufferLoad<GpuLight>(P.lights + (uint64_t)i * PT_LIGHT_BYTES);
}

uint PickLight(inout uint rng)
{
	const float u = Random(rng) * (float)P.numlights;
	const uint i = min((uint)u, P.numlights - 1u);
	const float2 pa = vk::RawBufferLoad<float2>(P.lights + (uint64_t)i * PT_LIGHT_BYTES + PT_LIGHT_PROB);
	return frac(u) < pa.x ? i : asuint(pa.y);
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

// A point on light l as seen from x, its radiance and pdf in solid angle (the alias table's
// pick included).
LightSample SampleLight(uint index, float3 x, inout uint rng)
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
		s.pdf = l.pdf / (2.0 * kPi * (1.0 - cosMax));
		s.thing = l.slot;
		s.sphere = true;
		s.valid = true;
		return s;
	}

	float a = u1, b = u2;
	float area;
	float3 n;
	const float3 c = cross(l.e1, l.e2);
	if (l.kind == PT_LIGHT_WALL)
	{
		area = length(c);
		n = c / area;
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
	}
	const float3 y = l.p0 + a * l.e1 + b * l.e2;
	const float3 toward = y - x;
	const float dist2 = dot(toward, toward);
	const float3 w = toward * rsqrt(dist2);
	const float cosY = -dot(n, w);
	if (cosY <= 1.0e-4 || area <= 0.0)
		return s;

	float3 radiance;
	if (l.kind == PT_LIGHT_SKY)
		radiance = l.color.x * Linear(SkyTexel(w, max(length(w.xy), 1.0e-4)));
	else
	{
		uint texel;
		if (l.kind == PT_LIGHT_WALL)
			texel = Texel(l.slot, (int)floor(l.u0 + a * length(l.e1)) & l.widthmask, (int)floor(l.vtop - y.z) & 127);
		else
			texel = Texel(l.slot, (int)floor(y.x) & 63, (int)floor(-y.y) & 63);
		if (!EntryEmits(l.entry, texel))
			return s;
		radiance = l.color.x * Linear(texel);
	}
	s.position = y;
	s.radiance = radiance;
	s.pdf = l.pdf / area * dist2 / cosY;
	s.valid = true;
	return s;
}

// Direct light at x with RIS over count candidates from the alias table, then one shadow ray:
// the irradiance over pi, so the albedo times it is what x sends on. normalisation estimates
// the RIS target's integral, which MIS with the bounce needs.
float3 DirectLight(float3 x, float3 n, bool twoSided, uint selfThing, uint count, inout uint rng,
	out float normalisation)
{
	normalisation = 0;
	if (P.numlights == 0 || P.lights == 0 || count == 0)
		return 0;
	float wsum = 0, chosenTarget = 0;
	LightSample chosen = (LightSample)0;
	float3 chosenDir = 0;
	for (uint i = 0; i < count; i++)
	{
		const LightSample s = SampleLight(PickLight(rng), x, rng);
		if (!s.valid)
			continue;
		const float3 w = normalize(s.position - x);
		float cosX = dot(n, w);
		if (twoSided)
			cosX = abs(cosX);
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
	float3 origin = x + n * (dot(n, chosenDir) >= 0.0 ? 0.25 : -0.25);
	if (!Visible(origin, chosen.position, selfThing, chosen.thing))
		return 0;
	float cosX = dot(n, chosenDir);
	if (twoSided)
		cosX = abs(cosX);
	return chosen.radiance * (cosX / chosenTarget * normalisation / kPi);
}

// The chance DirectLight would have picked a light this bright in this direction: its RIS
// target over the target's integral, for MIS with a bounce that hit an emitter.
float DirectPdf(float3 radiance, float cosX, float normalisation)
{
	return normalisation > 0.0 ? Luminance(radiance) * cosX / normalisation : 0.0;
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

// Khronos PBR Neutral.
float3 Tonemap(float3 color)
{
	// PBR Neutral's shoulder without its toe: the toe takes up to 0.04 off every channel,
	// which sinks the palette's dark ramps (a 0.01 grey to 0.0006) and turns dim rooms black.
	const float startCompression = 0.8 - 0.04;
	const float desaturation = 0.15;
	const float peak = max(color.r, max(color.g, color.b));
	if (peak < startCompression)
		return color;
	const float dd = 1.0 - startCompression;
	const float newPeak = 1.0 - dd * dd / (peak + dd - startCompression);
	color *= newPeak / peak;
	const float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
	return lerp(color, newPeak.xxx, g);
}

#endif
