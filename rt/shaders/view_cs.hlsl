// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view: a ray per render pixel, textured with nearest texels and lit by id's COLORMAP
// from the sector's light and the distance at that pixel, into an RGBA8 image through the palette.
// A second ray visits the things' cards and the masked middles; the world in front of a thing
// hides it by id's rules rather than by the card's depth, so sprites keep their look by walls:
//
//   a wall or tier hit first     if its line has the thing's centre on the far side from the eye
//   a floor hit first            if it is above the thing's feet
//   a ceiling hit first          if it is below the ceiling of the thing's sector
//   a masked middle              if its line has the thing's centre on the far side
//   a voxel thing                by depth: it is part of the world the first ray meets
//
// The weapon is id's 320x200 sprite scaled into the 4:3 area, over everything. The tracing
// itself is in view_trace.hlsli, which the path tracer shares.

#include "view_trace.hlsli"

#define RT_FILE RT_FILE_VIEW_CS

[[vk::push_constant]] ViewPush pc;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	d = RT_LOAD(ViewData, pc.data);
	const int2 p = d.rect.xy + int2(id.xy);
	if (p.x >= d.rect.z || p.y >= d.rect.w)
		return;
	g_checkThread = uint2(p);
	v = RT_LOAD(GpuView, d.frame);

	const float2 pixel = float2(p) + 0.5;
	const RayDesc ray = ViewRay(d.camera, pixel);
	WorldHit world = TraceWorld(ray);
	// Flats of neighbouring subsectors meet with T-junctions, which a ray can slip through.
	if (!world.hit)
		world = TraceWorld(ViewRay(d.camera, pixel + float2(0.31, 0.27)));
	bool shown = world.hit;		// out of the map stays black: id's renderer would smear
	uint index = world.index;

	if (d.numthings != 0 || d.maskedTriSurface != 0)
	{
		// A thing just behind a wall may still show by the rules above: the search runs past it.
		RayDesc candidates = ray;
		candidates.TMax = world.hit ? world.t + 128.0 / length(ray.Direction) : 1.0e7;
		float bestCard = 1.0e30, maskedT = world.t;
		uint bestThing = 0, bestIndex = 0, maskedIndex = 0, maskedSurface = 0;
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
				// Drawn back to front: the nearest card wins.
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
				uint surface = 0;
				if (RT_INDEX(prim, g_limits.nummasked, RT_ERR_MASKED))
					surface = RT_LOAD(uint, d.maskedTriSurface + prim * 4u);
				uint texel;
				if (t < maskedT && MaskedTexel(surface, ray.Origin, ray.Origin + t * ray.Direction, texel))
				{
					maskedT = t;
					maskedIndex = texel;
					maskedSurface = surface;
					masked = true;
				}
			}
		}

		// Without things d.things is 0: read it only for a card that was found.
		Thing t = (Thing)0;
		if (thing)
		{
			t = LoadThing(d.things, bestThing);
			if (masked && Separates(LoadSeg(LoadSurface(maskedSurface).index), ray.Origin.xy, float2(t.x, t.y) / 65536.0))
				thing = false;
		}
		if (thing)
		{
			if (t.flags & THING_SHADOW)
				index = Fuzz(pixel);
			else
			{
				const uint translation = (t.flags / THING_TRANSLATION) & 3u;
				if (translation != 0)
					bestIndex = ByteAt(d.translations, (translation - 1u) * 256u + bestIndex);
				uint colormap = (uint)v.fixedcolormap;
				if (colormap == 0 && (t.flags & THING_FULLBRIGHT) == 0)
				{
					// spritelights by the scale at the thing's distance along the view.
					const int lightnum = (LoadSector(d.sectors, t.sector).lightlevel >> 4) + v.extralight;
					colormap = ScaleLight(lightnum, Depth(float2(t.x, t.y) / 65536.0, ray.Origin));
				}
				index = Shade(colormap, bestIndex);
			}
			shown = true;
		}
		else if (masked)
		{
			index = maskedIndex;
			shown = true;
		}
	}

	if (d.psprites != 0)
	{
		uint weapon;
		bool fuzz;
		if (WeaponTexel(0, pixel, weapon, fuzz))
		{
			index = fuzz ? Fuzz(pixel) : weapon;
			shown = true;
		}
		if (WeaponTexel(1, pixel, weapon, fuzz))
		{
			index = fuzz ? Fuzz(pixel) : weapon;
			shown = true;
		}
	}

	if (RT_IMAGE_SLOT(d.dstImage))
		g_images[d.dstImage][p] = float4(shown ? Color(index) : float3(0, 0, 0), 1.0);
}

#undef RT_FILE
