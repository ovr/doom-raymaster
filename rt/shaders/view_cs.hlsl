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
//
// The weapon is id's 320x200 sprite scaled into the 4:3 area, over everything.

#include "things.hlsli"
#include "world.hlsli"
#include "view.hlsli"

[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
[[vk::push_constant]] ViewPush pc;

#define ML_DONTPEGTOP		8
#define ML_DONTPEGBOTTOM	16
#define FUZZ_COLORMAP		6

static ViewData d;
static GpuView v;

// R_DrawFuzzColumn's offsets, a row up or down.
static const int kFuzz[50] = {
	1, -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1,
	1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1 };

uint ByteAt(uint64_t base, uint offset)
{
	return (vk::RawBufferLoad<uint>(base + (offset & ~3u)) >> ((offset & 3u) * 8u)) & 0xffu;
}

uint Texel(uint slot, int x, int y)
{
	return (uint)(g_textures[NonUniformResourceIndex(slot)].Load(int3(x, y, 0)).r * 255.0 + 0.5);
}

float3 Color(uint index)
{
	const uint rgb = vk::RawBufferLoad<uint>(d.palette + index * 4u);
	return float3((rgb >> 16) & 0xffu, (rgb >> 8) & 0xffu, rgb & 0xffu) / 255.0;
}

uint Shade(uint colormap, uint index)
{
	return ByteAt(d.colormaps, colormap * 256u + index);
}

// id's distance is the depth along the view; along the unpitched forward, so looking up or
// down does not relight the room.
float Depth(float2 p, float3 eye)
{
	return max(dot(p - eye.xy, d.camera.yaw), 0.0);
}

// scalelight at the wall scale this distance gives, as R_ScaleFromGlobalAngle clamps it.
uint ScaleLight(int lightnum, float depth)
{
	const float scale = clamp(d.projection * 65536.0 / max(depth, 1.0 / 65536.0), 256.0, 64.0 * 65536.0);
	return ByteAt(d.frame, RT_VIEW_SCALELIGHT + clamp(lightnum, 0, 15) * 48 + min((uint)scale >> 12, 47u));
}

uint ZLight(int lightlevel, float depth)
{
	const int lightnum = clamp((lightlevel >> 4) + v.extralight, 0, 15);
	return ByteAt(d.frame, RT_VIEW_ZLIGHT + lightnum * 128 + (uint)min(depth / 16.0, 127.0));
}

// R_DrawSpan: xfrac is the map's x, yfrac its -y.
uint FlatTexel(int pic, float2 p)
{
	const uint flat = vk::RawBufferLoad<uint>(d.translation + (d.numtextures + (uint)pic) * 4u);
	const uint slot = vk::RawBufferLoad<uint>(d.textures + d.numtextures * 16u + flat * 4u);
	return Texel(slot, (int)floor(p.x) & 63, (int)floor(-p.y) & 63);
}

// R_DrawPlanes' sky, full bright: a column per 1/1024 turn, rows by the slope over the
// unpitched forward, 160 texels per unit as at screenblocks 11; above row 0 the top row stays.
uint SkyIndex(float3 dir)
{
	const GpuTexture t = vk::RawBufferLoad<GpuTexture>(d.textures + (uint)v.skytexture * 16u);
	const float turn = frac(atan2(dir.y, dir.x) * (0.5 / 3.14159265358979));
	const uint angle = (uint)(turn * 4294967296.0);
	const float run = max(dot(dir.xy, d.camera.yaw), 1.0e-6 * length(dir));
	const float row = clamp((float)v.skytexturemid / 65536.0 - dir.z / run * 160.0, 0.0, 1.0e6);
	return Shade(0, Texel(t.columnsSlot, (int)((angle >> 22) & (uint)t.widthmask), (int)row & 127));
}

float Cross(float2 a, float2 b)
{
	return a.x * b.y - a.y * b.x;
}

float2 SegV1(GpuSeg seg)
{
	return float2(seg.v1x, seg.v1y) / 65536.0;
}

float2 SegV2(GpuSeg seg)
{
	return float2(seg.v2x, seg.v2y) / 65536.0;
}

// Whether the seg's line has a and b on different sides.
bool Separates(GpuSeg seg, float2 a, float2 b)
{
	const float2 v1 = SegV1(seg), dir = SegV2(seg) - v1;
	return (Cross(dir, a - v1) < 0.0) != (Cross(dir, b - v1) < 0.0);
}

GpuSurface LoadSurface(uint index)
{
	return vk::RawBufferLoad<GpuSurface>(d.surfaces + index * 16u);
}

GpuSeg LoadSeg(uint index)
{
	return vk::RawBufferLoad<GpuSeg>(d.segs + index * 32u);
}

int WallLight(int lightlevel, GpuSeg seg)
{
	int lightnum = (lightlevel >> 4) + v.extralight;
	if (seg.v1y == seg.v2y)
		lightnum--;
	else if (seg.v1x == seg.v2x)
		lightnum++;
	return lightnum;
}

struct WorldHit
{
	bool hit;
	float t;
	uint surface;
	uint index;	// palette index, after the colormap
};

// The world along a ray, shaded as id would.
WorldHit TraceWorld(RayDesc ray)
{
	WorldHit h = { false, 1.0e30, 0u, 0u };
	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD, ray);
	q.Proceed();
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		return h;
	h.hit = true;
	h.t = q.CommittedRayT();
	h.surface = vk::RawBufferLoad<uint>(d.triSurface + q.CommittedPrimitiveIndex() * 4u);

	const GpuSurface surface = LoadSurface(h.surface);
	const Sector front = LoadSector(d.sectors, surface.sector);
	const float3 p = ray.Origin + h.t * ray.Direction;
	bool sky = false;
	uint texel = 0, colormap = 0;
	if (surface.kind <= RT_SURF_CEILING)
	{
		const int pic = surface.kind == RT_SURF_FLOOR ? front.floorpic : front.ceilingpic;
		sky = pic == v.skyflatnum;
		if (!sky)
		{
			texel = FlatTexel(pic, p.xy);
			colormap = ZLight(front.lightlevel, Depth(p.xy, ray.Origin));
		}
	}
	else
	{
		const GpuSeg seg = LoadSeg(surface.index);
		const Side side = LoadSide(d.sides, seg.sidedef);
		Sector back = front;
		if (surface.kind != RT_SURF_MID)
			back = LoadSector(d.sectors, surface.back);
		const bool bothSky = front.ceilingpic == v.skyflatnum && back.ceilingpic == v.skyflatnum;
		sky = surface.kind == RT_SURF_UPPER && bothSky;
		if (!sky && ((surface.kind == RT_SURF_UPPER && side.toptexture == 0)
			|| (surface.kind == RT_SURF_LOWER && side.bottomtexture == 0)))
		{
			// No texture: the back sector's plane, which id's visplanes fill there (bleed), met
			// where the ray crosses its height.
			const bool floor = surface.kind == RT_SURF_LOWER;
			const int pic = floor ? back.floorpic : back.ceilingpic;
			sky = pic == v.skyflatnum;
			if (!sky)
			{
				const float height = (float)(floor ? back.floorheight : back.ceilingheight) / 65536.0;
				const float t = abs(ray.Direction.z) > 1.0e-6 ? abs((height - ray.Origin.z) / ray.Direction.z) : h.t;
				const float3 plane = ray.Origin + t * ray.Direction;
				texel = FlatTexel(pic, plane.xy);
				colormap = ZLight(back.lightlevel, Depth(plane.xy, ray.Origin));
			}
		}
		else if (!sky)
		{
			// R_StoreWallRange's texturemid, as a map height: the texture's row 0 is there.
			const int worldtop = bothSky ? back.ceilingheight : front.ceilingheight;
			uint texture;
			int top;
			if (surface.kind == RT_SURF_MID)
			{
				texture = (uint)side.midtexture;
				top = (seg.lineflags & ML_DONTPEGBOTTOM)
					? front.floorheight + vk::RawBufferLoad<GpuTexture>(d.textures + texture * 16u).heightfixed
					: front.ceilingheight;
			}
			else if (surface.kind == RT_SURF_UPPER)
			{
				texture = (uint)side.toptexture;
				top = (seg.lineflags & ML_DONTPEGTOP)
					? worldtop
					: back.ceilingheight + vk::RawBufferLoad<GpuTexture>(d.textures + texture * 16u).heightfixed;
			}
			else
			{
				texture = (uint)side.bottomtexture;
				top = (seg.lineflags & ML_DONTPEGBOTTOM) ? worldtop : back.floorheight;
			}
			top += side.rowoffset;

			// The column: the distance along the seg from its v1, plus the seg's and the side's offsets.
			const float2 v1 = SegV1(seg);
			const float u = dot(p.xy - v1, normalize(SegV2(seg) - v1)) + (float)(seg.offset + side.textureoffset) / 65536.0;
			const GpuTexture t = vk::RawBufferLoad<GpuTexture>(d.textures
				+ vk::RawBufferLoad<uint>(d.translation + texture * 4u) * 16u);
			texel = Texel(t.columnsSlot, (int)floor(u) & t.widthmask, (int)floor((float)top / 65536.0 - p.z) & 127);
			colormap = ScaleLight(WallLight(front.lightlevel, seg), Depth(p.xy, ray.Origin));
		}
	}

	if (sky)
		h.index = SkyIndex(ray.Direction);
	else
		h.index = Shade(v.fixedcolormap != 0 ? (uint)v.fixedcolormap : colormap, texel);
	return h;
}

// R_RenderMaskedSegRange where the ray crosses the strip: pegged and lit as the seg's middle,
// drawn once (no tiling) and only from the seg's front.
bool MaskedTexel(uint surfaceIndex, float3 eye, float3 p, out uint index)
{
	index = 0;
	const GpuSurface surface = LoadSurface(surfaceIndex);
	const GpuSeg seg = LoadSeg(surface.index);
	const float2 v1 = SegV1(seg), along = SegV2(seg) - v1;
	if (Cross(along, eye.xy - v1) >= 0.0)
		return false;
	const Side side = LoadSide(d.sides, seg.sidedef);
	const Sector front = LoadSector(d.sectors, surface.sector);
	const Sector back = LoadSector(d.sectors, surface.back);
	const GpuTexture tex = vk::RawBufferLoad<GpuTexture>(d.textures
		+ vk::RawBufferLoad<uint>(d.translation + (uint)side.midtexture * 4u) * 16u);
	int top = (seg.lineflags & ML_DONTPEGBOTTOM)
		? max(front.floorheight, back.floorheight) + tex.heightfixed
		: min(front.ceilingheight, back.ceilingheight);
	top += side.rowoffset;

	uint width, height;
	g_textures[NonUniformResourceIndex(tex.compositeSlot)].GetDimensions(width, height);
	const float u = dot(p.xy - v1, normalize(along)) + (float)(seg.offset + side.textureoffset) / 65536.0;
	const int column = (int)floor(u) & tex.widthmask;
	const int row = (int)floor((float)top / 65536.0 - p.z);
	if (column >= (int)width || row < 0 || row >= (int)height)
		return false;
	const uint2 texel = PatchTexel(tex.compositeSlot, column, row);
	if (texel.y == 0)
		return false;
	const uint colormap = v.fixedcolormap != 0 ? (uint)v.fixedcolormap
		: ScaleLight(WallLight(front.lightlevel, seg), Depth(p.xy, eye));
	index = Shade(colormap, texel.x);
	return true;
}

// The thing's card where the ray crosses it: upright through its centre, facing the eye, with
// the rotation the eye sees. index is before translation and colormap.
bool CardTexel(Thing t, float3 eye, float3 dir, out float tcard, out uint index)
{
	tcard = 0;
	index = 0;
	const float2 centre = float2(t.x, t.y) / 65536.0;
	const float2 toward = centre - eye.xy;
	const float dist = length(toward);
	if (dist < 1.0e-3)
		return false;
	const float2 n = toward / dist;
	const float run = dot(dir.xy, n);
	if (run <= 1.0e-6)
		return false;
	tcard = dist / run;
	const float3 p = eye + tcard * dir;

	const uint64_t frame = d.spriteFrames + t.frame * RT_SPRITE_FRAME_BYTES;
	uint rot = 0;
	if (vk::RawBufferLoad<uint>(frame) != 0)
	{
		const uint angle = (uint)(frac(atan2(toward.y, toward.x) * (0.5 / 3.14159265358979)) * 4294967296.0);
		rot = (angle - t.angle + (ANG45 / 2u) * 9u) >> 29;
	}
	const uint entry = vk::RawBufferLoad<uint>(frame + 4u + rot * 4u);
	const SpriteLump l = LoadSpriteLump(d.spriteLumps, entry & 0x7fffffffu);
	if (l.width <= 0)
		return false;
	const int c = (int)floor(dot(p.xy - centre, float2(n.y, -n.x)) + (float)l.leftoffset);
	const int column = (entry >> 31) != 0 ? l.width - 1 - c : c;
	const int row = (int)floor((float)l.topoffset + (float)t.z / 65536.0 - p.z);
	if (column < 0 || column >= l.width || row < 0 || row >= l.height || !CellCovered(l, column, row))
		return false;
	const uint2 texel = PatchTexel(l.slot, column, row);
	index = texel.x;
	return texel.y != 0;
}

// Whether the world the first ray hit hides the thing (see the top of the file).
bool HiddenBy(WorldHit world, Thing t, float tcard, float3 eye)
{
	if (!world.hit || world.t >= tcard)
		return false;
	const GpuSurface surface = LoadSurface(world.surface);
	if (surface.kind == RT_SURF_FLOOR)
		return LoadSector(d.sectors, surface.sector).floorheight > t.z;
	if (surface.kind == RT_SURF_CEILING)
		return LoadSector(d.sectors, surface.sector).ceilingheight < LoadSector(d.sectors, t.sector).ceilingheight;
	return Separates(LoadSeg(surface.index), eye.xy, float2(t.x, t.y) / 65536.0);
}

// The world a 200-space row above or below, through colormap 6; the pattern moves every frame.
uint Fuzz(float2 pixel)
{
	const int2 cell = int2(floor((pixel - float2(d.area.xy)) * float2(320.0, 200.0) / float2(d.area.zw)));
	const int offset = kFuzz[((uint)(cell.x * 7 + cell.y + 100000) + d.seed * 13u) % 50u];
	const WorldHit h = TraceWorld(ViewRay(d.camera, pixel + float2(0.0, (float)offset * (float)d.area.w / 200.0)));
	return Shade(FUZZ_COLORMAP, h.index);
}

// R_DrawPSprite's vissprite at this pixel: the 4:3 area is id's screen, so the pixel is taken
// to the view window's columns and rows and the patch read where id would read it.
bool WeaponTexel(uint i, float2 pixel, out uint index)
{
	index = 0;
	const uint64_t p = d.psprites + i * RT_PSPRITE_BYTES;
	const int4 a = vk::RawBufferLoad<int4>(p);
	const int4 b = vk::RawBufferLoad<int4>(p + 16u);
	const int lump = a.x, x1 = a.y, startfrac = a.w;
	const int xiscale = b.x, texturemid = b.y, scale = b.z, colormap = b.w;
	if (lump < 0 || scale <= 0)
		return false;
	// Less half a pixel, so a pixel centre of a 320x200 frame reads id's texel.
	const float2 screen = (pixel - float2(d.area.xy)) * float2(320.0, 200.0) / float2(d.area.zw);
	const float x = screen.x - (float)v.windowx - 0.5;	// at high detail, as the game exports it
	const float y = screen.y - (float)v.windowy - 0.5;
	if (y < -0.5 || y >= (float)v.height - 0.5)
		return false;
	const SpriteLump l = LoadSpriteLump(d.spriteLumps, (uint)lump);
	const int column = (int)floor(((float)startfrac + (x - (float)x1) * (float)xiscale) / 65536.0);
	const int row = (int)floor((float)texturemid / 65536.0 + (y - (float)v.centery) * 65536.0 / (float)scale);
	if (column < 0 || column >= l.width || row < 0 || row >= l.height)
		return false;
	const uint2 texel = PatchTexel(l.slot, column, row);
	if (texel.y == 0)
		return false;
	index = colormap < 0 ? Fuzz(pixel) : Shade((uint)colormap, texel.x);
	return true;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	d = vk::RawBufferLoad<ViewData>(pc.data);
	const int2 p = d.rect.xy + int2(id.xy);
	if (p.x >= d.rect.z || p.y >= d.rect.w)
		return;
	v = vk::RawBufferLoad<GpuView>(d.frame);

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
		while (q.Proceed())
		{
			if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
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
				const uint surface = vk::RawBufferLoad<uint>(d.maskedTriSurface + q.CandidatePrimitiveIndex() * 4u);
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
		if (WeaponTexel(0, pixel, weapon))
		{
			index = weapon;
			shown = true;
		}
		if (WeaponTexel(1, pixel, weapon))
		{
			index = weapon;
			shown = true;
		}
	}

	g_images[d.dstImage][p] = float4(shown ? Color(index) : float3(0, 0, 0), 1.0);
}
