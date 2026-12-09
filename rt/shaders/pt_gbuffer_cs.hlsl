// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The path tracer's first hit, per render pixel: what view_cs would show (the same world, cards
// hidden by id's rules, masked middles), stored unlit as a G-buffer, with viewZ and motion for
// the denoiser and the weapon in the overlay. Pixels outside the 3D view are left empty.

#include "path.hlsli"

#define RT_FILE RT_FILE_PT_GBUFFER_CS

// Where p was the frame before, in render pixels: moving planes and things moved it.
float2 PreviousPixel(float3 p, bool infinite)
{
	const ViewCamera c = d.previous;
	const float3 dir = infinite ? p - d.camera.origin : p - c.origin;
	const float z = max(dot(dir, c.forward), 1.0e-4);
	return c.center + float2(dot(dir, c.right), -dot(dir, c.up)) / z * c.focal;
}

void WriteEmpty(int2 p)
{
	Surface s = (Surface)0;
	s.viewZ = 1.0e7;
	s.normal = float3(0, 0, 1);
	StoreSurface(p, s);
	StoreShading(p, s.normal, s.normal, 1.0);
	RT_STORE(uint, PixelAddress(P.overlay, p, 4u), 0u);
	g_images[P.viewZImage][p] = float4(1.0e7, 0, 0, 0);
	g_images[P.motionImage][p] = float4(0, 0, 0, 0);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const int2 p = int2(id.xy);
	if (p.x >= (int)P.width || p.y >= (int)P.height)
		return;
	if (p.x < d.rect.x || p.y < d.rect.y || p.x >= d.rect.z || p.y >= d.rect.w)
	{
		WriteEmpty(p);
		return;
	}

	const float2 pixel = float2(p) + 0.5;
	const RayDesc ray = ViewRay(d.camera, pixel);
	WorldHit world = TraceWorld(ray, true);
	if (!world.hit)
		world = TraceWorld(ViewRay(d.camera, pixel + float2(0.31, 0.27)), true);

	Surface s = (Surface)0;
	s.normal = float3(0, 0, 1);
	s.viewZ = 1.0e7;
	float3 position = 0;
	float3 motion = 0;	// the surface's move since the frame before
	bool infinite = true;
	uint overlay = 0;
	float3 shading = s.normal;	// the world's relief; a card or a masked middle has none
	float height = 1.0;
	if (world.hit)
	{
		s.flags = PT_G_HIT | (world.sky ? PT_G_SKY : 0u);
		s.texel = world.sky ? world.index : world.texel;
		if (!world.sky)
		{
			position = world.position;
			s.normal = world.normal;
			shading = world.shading;
			height = world.height;
			s.sector = world.sector;
			s.lightnum = world.lightnum;
			s.entry = MaterialEntry(world.material);
			s.viewZ = dot(position - ray.Origin, d.camera.forward);
			infinite = false;
			if (world.plane != PLANE_NONE)
			{
				const Sector now = LoadSector(d.sectors, world.sector);
				const Sector before = LoadSector(P.prevSectors, world.sector);
				motion.z = (float)(world.plane == PLANE_FLOOR ? now.floorheight - before.floorheight
					: now.ceilingheight - before.ceilingheight) / 65536.0;
			}
		}
	}

	if (d.numthings != 0 || d.maskedTriSurface != 0)
	{
		RayDesc candidates = ray;
		candidates.TMax = world.hit ? world.t + 128.0 / length(ray.Direction) : 1.0e7;
		float bestCard = 1.0e30, maskedT = world.t;
		uint bestThing = 0, bestIndex = 0, maskedSurface = 0;
		bool thing = false, masked = false;
		RayQuery<RAY_FLAG_NONE> q;
		q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_THINGS | RT_MASK_MASKED, candidates);
		uint visits = 0;
		while (q.Proceed())
		{
			if (!RT_LOOP(visits))
				q.Abort();
			else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
			{
				const uint i = q.CandidatePrimitiveIndex();
				const Thing t = LoadThing(d.things, i);
				float tcard;
				uint texel;
				if (CardTexel(t, ray.Origin, ray.Direction, tcard, texel) && tcard < bestCard
					&& !HiddenBy(world, t, tcard, ray.Origin))
				{
					bestCard = tcard;
					bestThing = i;
					bestIndex = texel;
					thing = true;
				}
			}
			else
			{
				const float t = q.CandidateTriangleRayT();
				const uint prim = q.CandidatePrimitiveIndex();
				const bool known = RT_INDEX(prim, g_limits.nummasked, RT_ERR_MASKED);
				const uint surface = known ? RT_LOAD(uint, d.maskedTriSurface + prim * 4u) : 0u;
				uint texel, material;
				int lightnum;
				if (known && t < maskedT && MaskedTexelRaw(surface, ray.Origin, ray.Origin + t * ray.Direction, true,
					texel, lightnum, material))
				{
					maskedT = t;
					maskedSurface = surface;
					masked = true;
				}
			}
		}

		Thing t = (Thing)0;
		if (thing)
		{
			t = LoadThing(d.things, bestThing);
			if (masked && Separates(LoadSeg(LoadSurface(maskedSurface).index), ray.Origin.xy, float2(t.x, t.y) / 65536.0))
				thing = false;
		}
		if (thing && (t.flags & THING_SHADOW) != 0)
			overlay = PT_O_FUZZ | ((uint)(FuzzOffset(pixel) + 1) << 16);
		else if (thing)
		{
			const uint translation = (t.flags / THING_TRANSLATION) & 3u;
			if (translation != 0)
				bestIndex = ByteAt(d.translations, (translation - 1u) * 256u + bestIndex);
			position = ray.Origin + bestCard * ray.Direction;
			const float2 toEye = ray.Origin.xy - float2(t.x, t.y) / 65536.0;
			s.flags = PT_G_HIT | PT_G_CARD | ((t.flags & THING_FULLBRIGHT) != 0 ? PT_G_FULLBRIGHT : 0u);
			s.texel = bestIndex;
			s.normal = length(toEye) > 1.0e-3 ? float3(normalize(toEye), 0) : -d.camera.forward;
			s.sector = t.sector;
			s.lightnum = (LoadSector(d.sectors, t.sector).lightlevel >> 4) + v.extralight;
			s.entry = RT_LOAD(uint, P.frameEntry + t.frame * 4u);
			s.thing = bestThing + 1u;
			s.viewZ = dot(position - ray.Origin, d.camera.forward);
			infinite = false;
			motion = P.thingMotion != 0 ? RT_LOAD(float3, P.thingMotion + bestThing * 12u) : 0;
			shading = s.normal;
			height = 1.0;
		}
		else if (masked)
		{
			position = ray.Origin + maskedT * ray.Direction;
			uint texel, material;
			int lightnum;
			MaskedTexelRaw(maskedSurface, ray.Origin, position, true, texel, lightnum, material);
			const GpuSurface surface = LoadSurface(maskedSurface);
			float3 n = SegNormal(LoadSeg(surface.index));
			s.flags = PT_G_HIT;
			s.texel = texel;
			s.normal = dot(n, ray.Direction) > 0.0 ? -n : n;
			s.sector = surface.sector;
			s.lightnum = lightnum;
			s.entry = MaterialEntry(material);
			s.viewZ = dot(position - ray.Origin, d.camera.forward);
			infinite = false;
			motion = 0;
			shading = s.normal;
			height = 1.0;
		}
	}

	if (d.psprites != 0)
	{
		for (uint i = 0; i < 2; i++)
		{
			uint weapon;
			bool fuzz;
			if (WeaponTexel(i, pixel, weapon, fuzz))
				overlay = fuzz ? PT_O_FUZZ | ((uint)(FuzzOffset(pixel) + 1) << 16) : PT_O_WEAPON | weapon;
		}
	}

	StoreSurface(p, s);
	StoreShading(p, shading, s.normal, height);
	RT_STORE(uint, PixelAddress(P.overlay, p, 4u), overlay);
	const float2 before = PreviousPixel(infinite ? ray.Origin + ray.Direction : position - motion, infinite);
	const float2 size = float2(P.width, P.height);
	g_images[P.viewZImage][p] = float4(s.viewZ, 0, 0, 0);
	g_images[P.motionImage][p] = float4((before - pixel) / size, 0, 0);
}

#undef RT_FILE
