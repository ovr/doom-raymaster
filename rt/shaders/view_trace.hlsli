// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern view's world as id draws it (view_cs) and as the path tracer sees it (pt_*_cs):
// WorldHit carries both, the shaded palette index for view_cs and the texel and surface for the
// paths. The includer sets d and v before tracing.

#ifndef RT_VIEW_TRACE_HLSLI
#define RT_VIEW_TRACE_HLSLI

#include "things.hlsli"
#include "world.hlsli"
#include "view.hlsli"

#define RT_FILE RT_FILE_VIEW_TRACE_HLSLI

[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;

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
	return (RT_LOAD(uint, base + (offset & ~3u)) >> ((offset & 3u) * 8u)) & 0xffu;
}

uint Texel(uint slot, int x, int y)
{
	if (!RT_TEXTURE_SLOT(slot))
		return 0;
	return (uint)(g_textures[NonUniformResourceIndex(slot)].Load(int3(x, y, 0)).r * 255.0 + 0.5);
}

// A texture's record, after texturetranslation when translate; texture becomes the one read.
GpuTexture LoadTexture(inout uint texture, bool translate)
{
	if (!RT_INDEX(texture, d.numtextures, RT_ERR_TEXTURE))
		return (GpuTexture)0;
	if (translate)
		texture = RT_LOAD(uint, d.translation + texture * 4u);
	if (!RT_INDEX(texture, d.numtextures, RT_ERR_TEXTURE))
		return (GpuTexture)0;
	return RT_LOAD(GpuTexture, d.textures + texture * 16u);
}

float3 Color(uint index)
{
	const uint rgb = RT_LOAD(uint, d.palette + index * 4u);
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

// R_DrawSpan: xfrac is the map's x, yfrac its -y. flat: after flattranslation.
uint FlatTexel(int pic, float2 p, out uint flat)
{
	flat = 0;
	if (!RT_INDEX(pic, d.numflats, RT_ERR_FLAT))
		return 0;
	flat = RT_LOAD(uint, d.translation + (d.numtextures + (uint)pic) * 4u);
	if (!RT_INDEX(flat, d.numflats, RT_ERR_FLAT))
		return 0;
	const uint slot = RT_LOAD(uint, d.textures + d.numtextures * 16u + flat * 4u);
	return Texel(slot, (int)floor(p.x) & 63, (int)floor(-p.y) & 63);
}

// A translated flat's texel at uv, as R_DrawSpan reads it: u the map's x, v its -y.
uint FlatTexelAt(uint flat, float2 uv)
{
	const uint slot = RT_LOAD(uint, d.textures + d.numtextures * 16u + flat * 4u);
	return Texel(slot, (int)floor(uv.x) & 63, (int)floor(uv.y) & 63);
}

// The sky texture's column and row for a direction; rows by the slope over run, 160 texels a
// unit as at screenblocks 11; above row 0 the top row stays.
int2 SkyTexelAt(float3 dir, float run, out uint slot)
{
	uint sky = (uint)v.skytexture;
	const GpuTexture t = LoadTexture(sky, false);
	const float turn = frac(atan2(dir.y, dir.x) * (0.5 / 3.14159265358979));
	const uint angle = (uint)(turn * 4294967296.0);
	const float row = clamp((float)v.skytexturemid / 65536.0 - dir.z / run * 160.0, 0.0, 1.0e6);
	slot = t.columnsSlot;
	return int2((int)((angle >> 22) & (uint)t.widthmask), (int)row & 127);
}

uint SkyTexel(float3 dir, float run)
{
	uint slot;
	const int2 at = SkyTexelAt(dir, run, slot);
	return Texel(slot, at.x, at.y);
}

// R_DrawPlanes' sky, full bright: a column per 1/1024 turn, rows over the unpitched forward.
uint SkyIndex(float3 dir)
{
	return Shade(0, SkyTexel(dir, max(dot(dir.xy, d.camera.yaw), 1.0e-6 * length(dir))));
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

// The side the seg's front faces: right of v1 -> v2.
float3 SegNormal(GpuSeg seg)
{
	const float2 dir = normalize(SegV2(seg) - SegV1(seg));
	return float3(dir.y, -dir.x, 0.0);
}

GpuSurface LoadSurface(uint index)
{
	if (!RT_INDEX(index, g_limits.numsurfaces, RT_ERR_SURFACE))
		return (GpuSurface)0;
	return RT_LOAD(GpuSurface, d.surfaces + index * 16u);
}

GpuSeg LoadSeg(uint index)
{
	if (!RT_INDEX(index, g_limits.numsegs, RT_ERR_SEG))
		return (GpuSeg)0;
	return RT_LOAD(GpuSeg, d.segs + index * 32u);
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

#define PLANE_NONE	0
#define PLANE_FLOOR	1
#define PLANE_CEILING	2

struct WorldHit
{
	bool hit;
	float t;
	uint surface;
	uint index;	// palette index, after the colormap
	// What the path tracer lights: the texel before the colormap and the surface it lies on.
	uint texel;
	bool sky;
	float3 position;
	float3 normal;	// toward the ray's side
	uint sector;
	int lightnum;	// id's light number with extralight and the walls' fake contrast; not clamped
	uint material;	// translated texture, or numtextures + translated flat
	uint plane;	// PLANE_*: a floor or ceiling of sector, which may move
	float height;	// 1 down to the relief's median (and without relief), 0 RELIEF_CAVITY_DEPTH below it
	float3 shading;	// the relief's normal, toward the ray's side; normal without relief
};

// Colormaps a cavity RELIEF_CAVITY_DEPTH map units deep darkens id's lighting by, so the relief
// reads in classic light too.
#define RELIEF_CAVITY_MAPS	2.0
#define RELIEF_CAVITY_DEPTH	4.0
#define RELIEF_HALVINGS		5

float3 Facing(float3 n, RayDesc ray)
{
	return dot(n, ray.Direction) > 0.0 ? -n : n;
}

float ReliefHeight(GpuRelief r, float2 uv)
{
	return g_textures[NonUniformResourceIndex(r.slot)].SampleLevel(g_samplers[RT_SAMPLER_LINEAR_WRAP],
		uv / float2(r.width, r.height), 0).r;
}

// Parallax occlusion mapping: from uv (texels) where the ray meets the surface down to where it
// meets the relief's heights. T, B: the directions u and v grow in; n: the normal on the ray's
// side; t: the hit along the ray. False where the material has no relief or it has faded out.
bool Relief(uint material, RayDesc ray, float t, float3 T, float3 B, float3 n, inout float2 uv, inout WorldHit h)
{
	if (d.relief == 0 || d.reliefDepth <= 0.0 || !RT_INDEX(material, d.numtextures + d.numflats, RT_ERR_MATERIAL))
		return false;
	const GpuRelief r = RT_LOAD(GpuRelief, d.relief + material * 20u);
	if (r.scale <= 0.0 || !RT_TEXTURE_SLOT(r.slot))
		return false;
	// Full while a map unit covers 2 pixels, none at half a pixel, where it would only shimmer.
	const float viewZ = max(t * dot(ray.Direction, d.camera.forward), 1.0);
	const float depth = d.reliefDepth * r.scale * saturate((d.camera.focal.y / viewZ - 0.5) / 1.5);
	const float3 dir = normalize(ray.Direction);
	const float into = -dot(dir, n);
	if (depth < 0.05 || into <= 0.0)
		return false;
	// The texels the ray crosses from the top of the relief to its bottom; grazing angles are cut
	// at 2.5 depths: DOOM's details are a few texels, and shifted further they melt into waves.
	const float2 shift = float2(dot(dir, T), dot(dir, B)) / max(into, 0.4) * depth;
	const uint steps = (uint)lerp(24.0, 8.0, into);
	const float layer = 1.0 / (float)steps;
	float dPrev = 0.0, hPrev = ReliefHeight(r, uv), dCur = 0.0, hCur = hPrev;
	[loop] for (uint i = 0; i < steps && dCur < 1.0 - hCur; i++)
	{
		dPrev = dCur;
		hPrev = hCur;
		dCur += layer;
		hCur = ReliefHeight(r, uv + shift * dCur);
	}
	// Halving between the last two steps first (the last layer is the bottom, so they straddle the
	// heights): a straight line between layers a slope apart cut saw teeth along the rims.
	[unroll] for (uint j = 0; j < RELIEF_HALVINGS; j++)
	{
		const float dMid = 0.5 * (dPrev + dCur), hMid = ReliefHeight(r, uv + shift * dMid);
		if (dMid >= 1.0 - hMid)
		{
			dCur = dMid;
			hCur = hMid;
		}
		else
		{
			dPrev = dMid;
			hPrev = hMid;
		}
	}
	// Then where the ray's depth meets the heights', on the line between the two.
	const float a = dPrev - (1.0 - hPrev), b = dCur - (1.0 - hCur);
	const float dHit = b > a ? lerp(dPrev, dCur, saturate(a / (a - b))) : dCur;
	uv += shift * dHit;
	// In map units below the median, so the cavities fade out with the relief instead of at a line
	// and the surface at large keeps its light.
	h.height = 1.0 - saturate((dHit - (1.0 - r.rest)) * depth / RELIEF_CAVITY_DEPTH);
	// The slope in map units per texel, no steeper than 60 degrees.
	float2 g = float2(ReliefHeight(r, uv + float2(1, 0)) - ReliefHeight(r, uv - float2(1, 0)),
		ReliefHeight(r, uv + float2(0, 1)) - ReliefHeight(r, uv - float2(0, 1))) * (0.5 * depth);
	const float slope = length(g);
	if (slope > 1.732)
		g *= 1.732 / slope;
	h.shading = normalize(n - g.x * T - g.y * B);
	return true;
}

// The world along a ray, shaded as id would; relief: walls and flats with parallax (eye rays).
WorldHit TraceWorld(RayDesc ray, bool relief = false)
{
	WorldHit h = (WorldHit)0;
	h.t = 1.0e30;
	h.height = 1.0;
	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD, ray);
	q.Proceed();
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		return h;
	h.hit = true;
	h.t = q.CommittedRayT();
	const uint prim = q.CommittedPrimitiveIndex();
	if (RT_INDEX(prim, g_limits.numtriangles, RT_ERR_TRIANGLE))
		h.surface = RT_LOAD(uint, d.triSurface + prim * 4u);

	const GpuSurface surface = LoadSurface(h.surface);
	const Sector front = LoadSector(d.sectors, surface.sector);
	const float3 p = ray.Origin + h.t * ray.Direction;
	h.position = p;
	h.sector = surface.sector;
	bool sky = false;
	uint texel = 0, colormap = 0;
	if (surface.kind <= RT_SURF_CEILING)
	{
		const int pic = surface.kind == RT_SURF_FLOOR ? front.floorpic : front.ceilingpic;
		h.normal = float3(0, 0, surface.kind == RT_SURF_FLOOR ? 1.0 : -1.0);
		h.plane = surface.kind == RT_SURF_FLOOR ? PLANE_FLOOR : PLANE_CEILING;
		sky = pic == v.skyflatnum;
		if (!sky)
		{
			uint flat;
			texel = FlatTexel(pic, p.xy, flat);
			colormap = ZLight(front.lightlevel, Depth(p.xy, ray.Origin));
			h.material = d.numtextures + flat;
			h.lightnum = (front.lightlevel >> 4) + v.extralight;
			float2 uv = float2(p.x, -p.y);
			if (relief && Relief(h.material, ray, h.t, float3(1, 0, 0), float3(0, -1, 0), Facing(h.normal, ray), uv, h))
				texel = FlatTexelAt(flat, uv);
		}
	}
	else
	{
		const GpuSeg seg = LoadSeg(surface.index);
		const Side side = LoadSide(d.sides, seg.sidedef);
		h.normal = SegNormal(seg);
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
			h.sector = surface.back;
			h.normal = float3(0, 0, floor ? 1.0 : -1.0);
			h.plane = floor ? PLANE_FLOOR : PLANE_CEILING;
			if (!sky)
			{
				const float height = (float)(floor ? back.floorheight : back.ceilingheight) / 65536.0;
				const float t = abs(ray.Direction.z) > 1.0e-6 ? abs((height - ray.Origin.z) / ray.Direction.z) : h.t;
				const float3 plane = ray.Origin + t * ray.Direction;
				uint flat;
				texel = FlatTexel(pic, plane.xy, flat);
				colormap = ZLight(back.lightlevel, Depth(plane.xy, ray.Origin));
				h.position = plane;
				h.material = d.numtextures + flat;
				h.lightnum = (back.lightlevel >> 4) + v.extralight;
				float2 uv = float2(plane.x, -plane.y);
				if (relief && Relief(h.material, ray, t, float3(1, 0, 0), float3(0, -1, 0), Facing(h.normal, ray), uv, h))
					texel = FlatTexelAt(flat, uv);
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
					? front.floorheight + LoadTexture(texture, false).heightfixed
					: front.ceilingheight;
			}
			else if (surface.kind == RT_SURF_UPPER)
			{
				texture = (uint)side.toptexture;
				top = (seg.lineflags & ML_DONTPEGTOP)
					? worldtop
					: back.ceilingheight + LoadTexture(texture, false).heightfixed;
			}
			else
			{
				texture = (uint)side.bottomtexture;
				top = (seg.lineflags & ML_DONTPEGBOTTOM) ? worldtop : back.floorheight;
			}
			top += side.rowoffset;

			// The column: the distance along the seg from its v1, plus the seg's and the side's offsets.
			const float2 v1 = SegV1(seg);
			const float2 along = normalize(SegV2(seg) - v1);
			float2 uv = float2(dot(p.xy - v1, along) + (float)(seg.offset + side.textureoffset) / 65536.0,
				(float)top / 65536.0 - p.z);
			uint translated = texture;
			const GpuTexture t = LoadTexture(translated, true);
			h.material = translated;
			// The row grows downward.
			if (relief)
				Relief(h.material, ray, h.t, float3(along, 0), float3(0, 0, -1), Facing(h.normal, ray), uv, h);
			texel = Texel(t.columnsSlot, (int)floor(uv.x) & t.widthmask, (int)floor(uv.y) & 127);
			h.lightnum = WallLight(front.lightlevel, seg);
			colormap = ScaleLight(h.lightnum, Depth(p.xy, ray.Origin));
		}
	}
	if (dot(h.normal, ray.Direction) > 0.0)
		h.normal = -h.normal;
	if (dot(h.shading, h.shading) == 0.0)
		h.shading = h.normal;
	if (h.height < 1.0)
		colormap = min(colormap + (uint)round((1.0 - h.height) * RELIEF_CAVITY_MAPS), 31u);

	h.sky = sky;
	h.texel = texel;
	if (sky)
		h.index = SkyIndex(ray.Direction);
	else
		h.index = Shade(v.fixedcolormap != 0 ? (uint)v.fixedcolormap : colormap, texel);
	return h;
}

// R_RenderMaskedSegRange where the ray crosses the strip: pegged as the seg's middle, drawn once
// (no tiling); frontOnly: only from the seg's front, as id draws it. texel is before the colormap.
bool MaskedTexelRaw(uint surfaceIndex, float3 eye, float3 p, bool frontOnly, out uint texel, out int lightnum,
	out uint material)
{
	texel = 0;
	lightnum = 0;
	material = 0;
	const GpuSurface surface = LoadSurface(surfaceIndex);
	const GpuSeg seg = LoadSeg(surface.index);
	const float2 v1 = SegV1(seg), along = SegV2(seg) - v1;
	if (frontOnly && Cross(along, eye.xy - v1) >= 0.0)
		return false;
	const Side side = LoadSide(d.sides, seg.sidedef);
	const Sector front = LoadSector(d.sectors, surface.sector);
	const Sector back = LoadSector(d.sectors, surface.back);
	material = (uint)side.midtexture;
	const GpuTexture tex = LoadTexture(material, true);
	int top = (seg.lineflags & ML_DONTPEGBOTTOM)
		? max(front.floorheight, back.floorheight) + tex.heightfixed
		: min(front.ceilingheight, back.ceilingheight);
	top += side.rowoffset;

	uint width, height;
	if (!RT_TEXTURE_SLOT(tex.compositeSlot))
		return false;
	g_textures[NonUniformResourceIndex(tex.compositeSlot)].GetDimensions(width, height);
	const float u = dot(p.xy - v1, normalize(along)) + (float)(seg.offset + side.textureoffset) / 65536.0;
	const int column = (int)floor(u) & tex.widthmask;
	const int row = (int)floor((float)top / 65536.0 - p.z);
	if (column >= (int)width || row < 0 || row >= (int)height)
		return false;
	const uint2 t = PatchTexel(tex.compositeSlot, column, row);
	if (t.y == 0)
		return false;
	texel = t.x;
	lightnum = WallLight(front.lightlevel, seg);
	return true;
}

// The masked middle shaded as id draws it.
bool MaskedTexel(uint surfaceIndex, float3 eye, float3 p, out uint index)
{
	index = 0;
	uint texel, material;
	int lightnum;
	if (!MaskedTexelRaw(surfaceIndex, eye, p, true, texel, lightnum, material))
		return false;
	const uint colormap = v.fixedcolormap != 0 ? (uint)v.fixedcolormap : ScaleLight(lightnum, Depth(p.xy, eye));
	index = Shade(colormap, texel);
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

	uint rot = 0;
	if (SpriteFrameWord(d.spriteFrames, t.frame, 0u) != 0)
	{
		const uint angle = (uint)(frac(atan2(toward.y, toward.x) * (0.5 / 3.14159265358979)) * 4294967296.0);
		rot = (angle - t.angle + (ANG45 / 2u) * 9u) >> 29;
	}
	const uint entry = SpriteFrameWord(d.spriteFrames, t.frame, 1u + rot);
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

// Whether the world the first ray hit hides the thing: a wall or tier whose line has the
// thing's centre beyond it, a floor above its feet, a ceiling below its sector's ceiling.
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

// R_DrawFuzzColumn's offset at this pixel, in 200-space rows; the pattern moves every frame.
int FuzzOffset(float2 pixel)
{
	const int2 cell = int2(floor((pixel - float2(d.area.xy)) * float2(320.0, 200.0) / float2(d.area.zw)));
	return kFuzz[((uint)(cell.x * 7 + cell.y + 100000) + d.seed * 13u) % 50u];
}

// The world a 200-space row above or below, through colormap 6.
uint Fuzz(float2 pixel)
{
	const int offset = FuzzOffset(pixel);
	const WorldHit h = TraceWorld(ViewRay(d.camera, pixel + float2(0.0, (float)offset * (float)d.area.w / 200.0)));
	return Shade(FUZZ_COLORMAP, h.index);
}

// R_DrawPSprite's vissprite at this pixel: the 4:3 area is id's screen, so the pixel is taken
// to the view window's columns and rows and the patch read where id would read it. fuzz: the
// shadow's, which the caller draws; index is then 0.
bool WeaponTexel(uint i, float2 pixel, out uint index, out bool fuzz)
{
	index = 0;
	fuzz = false;
	const uint64_t p = d.psprites + i * RT_PSPRITE_BYTES;
	const int4 a = RT_LOAD(int4, p);
	const int4 b = RT_LOAD(int4, p + 16u);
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
	fuzz = colormap < 0;
	if (!fuzz)
		index = Shade((uint)colormap, texel.x);
	return true;
}

#undef RT_FILE

#endif
