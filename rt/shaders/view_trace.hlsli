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

#ifndef RT_METAL
[[vk::binding(RT_BINDING_TLAS, 0)]] RaytracingAccelerationStructure g_tlas;
#endif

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
	bool voxel;	// a voxel thing: thing numbers it in d.things, sector is its sector
	uint thing;
};

// Colormap steps darker by a voxel face's direction, in the way of id's fake contrast on walls: the
// top as lit, the sides along one axis 4 and the other 7, the underside 6; a volume then reads
// under a light that has no direction.
uint VoxelShade(float3 n)
{
	return (uint)round(3.0 * (1.0 - n.z) * (1.0 - 0.5 * abs(n.x) - 0.17 * abs(n.y)) + 2.0 * abs(n.x) + 5.0 * abs(n.y));
}

// The cell behind the face a ray hit on a voxel thing (object: the hit in the model's grid, face:
// the geometry, RT_VOXEL_FACE_*), lit as the thing's card would be: spritelights at the depth of
// its centre, fullbright, its translation.
void ShadeVoxel(inout WorldHit h, RayDesc ray, uint thing, uint face, float3 object, float3x4 toWorld)
{
	const Thing t = LoadThing(d.things, thing);
	const float s = (face & 1u) != 0 ? -1.0 : 1.0;
	const uint axis = face >> 1;
	const float3 n = float3(axis == 0 ? s : 0.0, axis == 1 ? s : 0.0, axis == 2 ? s : 0.0);
	uint texel = 0, round = 0;
	if (RT_INDEX(t.frame, g_limits.numframes, RT_ERR_FRAME))
	{
		const GpuVoxelModel m = RT_LOAD(GpuVoxelModel, d.voxelModels + t.frame * 24u);
		const int3 size = int3(m.sx, m.sy, m.sz);
		const int3 cell = clamp(int3(floor(object - 0.5 * n)), int3(0, 0, 0), max(size - 1, int3(0, 0, 0)));
		if (m.volume != 0)
		{
			const uint at = (uint)(cell.x + size.x * (cell.y + size.y * cell.z));
			texel = ByteAt(m.volume, at);
			round = ByteAt(m.volume, (uint)(size.x * size.y * size.z) + at);
		}
	}
	const uint translation = (t.flags / THING_TRANSLATION) & 3u;
	if (translation != 0)
		texel = ByteAt(d.translations, (translation - 1u) * 256u + texel);

	h.voxel = true;
	h.thing = thing;
	h.position = ray.Origin + h.t * ray.Direction;
	h.normal = normalize(mul(toWorld, float4(n, 0.0)));
	if (dot(h.normal, ray.Direction) > 0.0)
		h.normal = -h.normal;
	// The cell's smoothed normal (4 + 4 bits, octahedral) where it faces the ray: a round model
	// then shades as round, not in the steps of its cubes.
	if (round != 0)
	{
		const float2 o = float2(round & 15u, round >> 4) / 7.5 - 1.0;
		float3 r = float3(o, 1.0 - abs(o.x) - abs(o.y));
		if (r.z < 0.0)
			r.xy = (1.0 - abs(r.yx)) * float2(r.x >= 0.0 ? 1.0 : -1.0, r.y >= 0.0 ? 1.0 : -1.0);
		r = normalize(mul(toWorld, float4(r, 0.0)));
		if (dot(r, ray.Direction) < -0.1)
			h.normal = r;
	}
	h.sector = t.sector;
	h.lightnum = (LoadSector(d.sectors, t.sector).lightlevel >> 4) + v.extralight;
	h.texel = texel;
	uint colormap = (uint)v.fixedcolormap;
	if (colormap == 0 && (t.flags & THING_FULLBRIGHT) == 0)
		colormap = min(ScaleLight(h.lightnum, Depth(float2(t.x, t.y) / 65536.0, ray.Origin)) + VoxelShade(h.normal), 31u);
	h.index = Shade(colormap, texel);
}

// The world along a ray, shaded as id would; voxel things are part of it.
WorldHit TraceWorld(RayDesc ray)
{
	WorldHit h = (WorldHit)0;
	h.t = 1.0e30;
	RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
	q.TraceRayInline(g_tlas, RAY_FLAG_NONE, RT_MASK_WORLD | RT_MASK_VOXEL | RT_MASK_VOXEL_EMIT, ray);
	q.Proceed();
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		return h;
	h.hit = true;
	h.t = q.CommittedRayT();
	if (q.CommittedInstanceIndex() >= RT_VOXEL_INSTANCE_BASE)
	{
		ShadeVoxel(h, ray, q.CommittedInstanceID(), q.CommittedGeometryIndex(),
			q.CommittedObjectRayOrigin() + h.t * q.CommittedObjectRayDirection(), q.CommittedObjectToWorld3x4());
		return h;
	}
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
			const float u = dot(p.xy - v1, normalize(SegV2(seg) - v1)) + (float)(seg.offset + side.textureoffset) / 65536.0;
			uint translated = texture;
			const GpuTexture t = LoadTexture(translated, true);
			texel = Texel(t.columnsSlot, (int)floor(u) & t.widthmask, (int)floor((float)top / 65536.0 - p.z) & 127);
			h.lightnum = WallLight(front.lightlevel, seg);
			colormap = ScaleLight(h.lightnum, Depth(p.xy, ray.Origin));
			h.material = translated;
		}
	}
	if (dot(h.normal, ray.Direction) > 0.0)
		h.normal = -h.normal;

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
// thing's centre beyond it, a floor above its feet, a ceiling below its sector's ceiling; a
// voxel thing by depth.
bool HiddenBy(WorldHit world, Thing t, float tcard, float3 eye)
{
	if (!world.hit || world.t >= tcard)
		return false;
	if (world.voxel)
		return true;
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
