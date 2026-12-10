// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Included by both the HLSL and the C++: bindless slots, push constant blocks and the records
// shaders read from buffers. Shaders use the scalar layout (-fvk-use-scalar-layout), so the
// C++ structs match as written.

#ifndef RT_SHARED_H
#define RT_SHARED_H

#ifndef __HLSL_VERSION
#include <cstdint>
namespace rt {
using uint = uint32_t;
struct float2 { float x, y; };
#endif

#define RT_SCREEN_WIDTH		320
#define RT_SCREEN_HEIGHT	200

// A buffer's address as shaders take it: a device address, or on WebGPU (RT_WGPU), which has
// none, a byte offset into the heap: the one storage buffer every buffer of the layer is a range of.
#ifdef __HLSL_VERSION
#ifdef RT_WGPU
typedef uint rt_addr;
#else
typedef uint64_t rt_addr;
#endif
#elif defined(RT_WGPU)
using rt_addr = uint32_t;
#else
using rt_addr = uint64_t;
#endif

// Set 0, the same in every pipeline. On Metal the bindings are the argument buffer's ids
// (spirv-cross --msl-decoration-binding), so the arrays take one id per element.
#ifdef RT_METAL
#define RT_BINDING_SAMPLERS	0
#define RT_BINDING_TLAS		4
#define RT_BINDING_IMAGES	5
#define RT_BINDING_TEXTURES	69
#define RT_ARGUMENT_IDS		4165	// the argument buffer's ids
#elif defined(RT_WGPU)
// WebGPU has no bindless arrays: group 0 of a compute pipeline is the first four, present's the
// push block, the shown image and its sampler. Other images and textures live in the heap.
#define RT_BINDING_HEAP		0	// read-write storage: every buffer, by offset (rt_addr)
#define RT_BINDING_PUSH		1	// the 128-byte push block as a uniform, a dynamic offset per dispatch
#define RT_BINDING_CHECKS	2	// the shader checks' buffer: atomics can't share the heap
#define RT_BINDING_TARGET	3	// the shown image as a write-only storage texture (RT_IMAGE_TARGET)
#define RT_BINDING_SHOWN	4	// the shown image, sampled by present
#define RT_BINDING_SHOWN_SAMPLER 5
#else
#define RT_BINDING_SAMPLERS	0	// immutable, RT_SAMPLER_*
#define RT_BINDING_IMAGES	1	// storage images, any format
#define RT_BINDING_TLAS		2	// the world's top-level acceleration structure
#define RT_BINDING_TEXTURES	3	// sampled images; last, as its count is variable
#endif

#define RT_SAMPLER_POINT_CLAMP	0
#define RT_SAMPLER_LINEAR_CLAMP	1
#define RT_SAMPLER_POINT_WRAP	2
#define RT_SAMPLER_LINEAR_WRAP	3
#define RT_SAMPLER_COUNT	4
#define RT_MAX_IMAGES		64	// storage image slots
#define RT_MAX_TEXTURES		4096	// sampled image slots

// RT_WGPU: the heap begins with a GpuSlot per sampled image slot, then one per storage image slot
// (common.hlsli's TextureLoad, ImageLoad, ImageStore); offset 0 stays unused, so 0 is no address.
#define RT_HEAP_TEXTURES	16
#define RT_HEAP_IMAGES		(RT_HEAP_TEXTURES + RT_MAX_TEXTURES * 16)
#define RT_HEAP_HEAD		(RT_HEAP_IMAGES + RT_MAX_IMAGES * 16)
#define RT_IMAGE_TARGET		RT_MAX_IMAGES	// the imageSlot of the shown image, a real texture

#define RT_SLOT_R8		0	// GpuSlot::format; the first three are never written by shaders
#define RT_SLOT_RG8		1
#define RT_SLOT_RGB10A2		2
#define RT_SLOT_RGBA8		3
#define RT_SLOT_R32F		4
#define RT_SLOT_RG16F		5
#define RT_SLOT_RGBA16F		6
#define RT_SLOT_RGBA32F		7

struct GpuSlot
{
	uint offset;		// the heap offset of its texels, rows tightly packed
	uint width, height;
	uint format;		// RT_SLOT_*
};

// What the modern canvas holds left and right of the 320x200 screen (PalettePush::sides).
#define RT_SIDES_NONE		0	// transparent: the 3D view, the melt or black shows
#define RT_SIDES_FLAT		1	// the border flat, the whole height (a view with id's border)
#define RT_SIDES_STATUSBAR	2	// the border flat beside the status bar only
#define RT_STATUSBAR_Y		168

struct PalettePush
{
	rt_addr screen;		// device address of 320x200 palette indices
	rt_addr palette;	// device address of 256 x 0x00RRGGBB
	rt_addr view;		// 320x200 uints from the classic trace pass, 0 when there is none
	rt_addr mask;		// 320x200 bytes, screenmask: 0 where the 3D view or the melt shows
	uint dstImage;		// RT_BINDING_IMAGES slot
	uint viewX, viewY, viewW, viewH;	// the view window the traced indices fill
	uint canvasX0;		// the canvas column of the screen's x 0
	uint canvasWidth;
	uint sides;		// RT_SIDES_*
	uint flatTexture;	// RT_BINDING_TEXTURES slot of the border flat, R8 indices
};

struct PresentPush
{
	float2 srcSize;		// the source's pixels shown: the image or a corner of it
	float2 prescale;	// whole part of the scale per axis, at least 1
	float2 srcScale;	// srcSize / the image's size
	uint srcTexture;	// RT_BINDING_TEXTURES slot; last: a WGSL uniform's float2 sits at multiples of 8
};

// What a world triangle belongs to (GpuSurface::kind).
#define RT_SURF_FLOOR		0
#define RT_SURF_CEILING		1
#define RT_SURF_MID		2	// one-sided wall
#define RT_SURF_UPPER		3
#define RT_SURF_LOWER		4
#define RT_SURF_MASKED		5	// a two-sided line's middle texture, in the masked BLAS

// TLAS instance masks.
#define RT_MASK_WORLD		1	// opaque walls, floors and ceilings
#define RT_MASK_THINGS		2	// an AABB per thing: its sprite is a card tested in the candidate loop
#define RT_MASK_MASKED		4	// masked middles: non-opaque, their texels tested in the candidate loop
#define RT_MASK_VOXEL		8	// an instance per thing drawn as a voxel model: opaque triangles
#define RT_MASK_VOXEL_EMIT	16	// one whose frame emits: not opaque, so its own light's rays pass
#define RT_MAX_VOXEL_THINGS	16384	// more stay cards
#define RT_VOXEL_INSTANCE_BASE	3	// the TLAS's first voxel instance, after the world, things, masked

struct GpuSurface
{
	uint kind;
	uint index;		// seg for walls, subsector for flats
	uint sector;		// front sector of a wall
	uint back;		// back sector of a two-sided wall
};

// Per-vertex height rules of the world mesh, evaluated every frame from the sector heights.
// a and b are sectors (front, back), c the wall's sidedef.
#define RT_RULE_FLOOR		0	// a's floor
#define RT_RULE_CEILING		1	// a's ceiling
#define RT_RULE_MID_TOP		2	// a's ceiling with a middle texture, else a's floor
#define RT_RULE_UPPER_BOTTOM	3	// b's ceiling within a's floor..ceiling
#define RT_RULE_UPPER_TOP	4	// a's ceiling with a top texture or sky on both, else UPPER_BOTTOM
#define RT_RULE_LOWER_TOP	5	// b's floor within a's floor..ceiling
#define RT_RULE_MASKED_BOTTOM	6	// the opening's bottom: the higher floor, below the lower ceiling
#define RT_RULE_MASKED_TOP	7	// the opening's top with a middle texture, else MASKED_BOTTOM

struct GpuRule
{
	uint op, a, b, c;
};

struct GpuSeg
{
	int v1x, v1y, v2x, v2y;	// fixed point
	uint angle;
	int offset;
	uint sidedef;
	uint lineflags;
};

// Per texture number; flats follow as one uint slot each.
struct GpuTexture
{
	uint columnsSlot;	// (widthmask+1) x 128, R8_UNORM: what the column drawer reads
	uint compositeSlot;	// width x height, R8G8_UNORM: index and coverage
	int widthmask;
	int heightfixed;
};

// The scalar head of rt_view_t (rt_api.h); its tables follow at these byte offsets.
struct GpuView
{
	int x, y, z;
	uint angle;
	int extralight, fixedcolormap;
	int skytexture, skyflatnum, skytexturemid;
	int windowx, windowy, scaledwidth, height;
	int width, detailshift, centerx, centery;
};

#define RT_VIEW_XTOVIEWANGLE	68
#define RT_VIEW_YSLOPE		(RT_VIEW_XTOVIEWANGLE + 321 * 4)
#define RT_VIEW_DISTSCALE	(RT_VIEW_YSLOPE + 200 * 4)
#define RT_VIEW_SCALELIGHT	(RT_VIEW_DISTSCALE + 320 * 4)
#define RT_VIEW_ZLIGHT		(RT_VIEW_SCALELIGHT + 16 * 48)

// The game's trig tables in one buffer.
#define RT_TABLE_FINESINE	0
#define RT_TABLE_FINETANGENT	(10240 * 4)
#define RT_TABLE_TANTOANGLE	((10240 + 4096) * 4)
#define RT_TABLE_BYTES		((10240 + 4096 + 2049) * 4)

struct HeightsPush
{
	uint64_t xy;		// float2 per vertex
	uint64_t rules;		// GpuRule per vertex
	uint64_t vertices;	// float3 per vertex, written
	uint64_t sectors;	// rt_sector_state_t
	uint64_t sides;		// rt_side_state_t
	uint count;
	uint skyflatnum;
};

// What a pixel of TracePush::dst or ThingsPush::dst shows, in bits 8-11, for -rtcompare.
#define RT_HIT_MISS	0
#define RT_HIT_SKY	1
#define RT_HIT_FLAT	2
#define RT_HIT_WALL	3
#define RT_HIT_BLEED	4	// a missing upper or lower texture: the plane behind shows through
#define RT_HIT_THING	5
#define RT_HIT_MASKED	6
#define RT_HIT_WEAPON	7
#define RT_HIT_FUZZ	8	// the shadow's fuzz, approximated: left out of the comparison
#define RT_HIT_KINDS	9

struct TracePush
{
	uint64_t view;		// rt_view_t
	uint64_t sectors;	// rt_sector_state_t
	uint64_t sides;		// rt_side_state_t
	uint64_t translation;	// texturetranslation, then flattranslation
	uint64_t segs;		// GpuSeg
	uint64_t surfaces;	// GpuSurface
	uint64_t triSurface;	// surface per triangle
	uint64_t textures;	// GpuTexture per texture, then a slot per flat
	uint64_t colormaps;	// 34 x 256 bytes
	uint64_t tables;	// RT_TABLE_*
	uint64_t dst;		// 320x200 uints: a palette index per pixel, RT_HIT_* << 8
	uint64_t hits;		// 320x200 uints by view pixel: surface + 1, 0 for none
	uint64_t segColumns;	// 320 uints per seg: nonzero where the seg shows in that column
	uint64_t depth;		// 320x200 floats by view pixel: the hit's distance along the view axis
	uint numtextures;
	uint numflats;
};

// Sprites (rt_things.cpp). A frame is 9 uints: rotate, then lump | flip << 31 per rotation.
#define RT_SPRITE_FRAME_BYTES	36

struct GpuSpriteLump
{
	uint slot;		// R8G8 image: index, coverage
	int width, height;
	int leftoffset, topoffset;
	uint mask[2];		// 8x8 cells of the patch, bit y*8+x set where a texel is covered
	uint pad;
};

// A voxel model (rt_voxel_gpu.cpp). Its BLAS has one opaque geometry per face direction, the
// geometry index being RT_VOXEL_FACE_*, the vertices in voxels from the grid's corner.
#define RT_VOXEL_FACE_POS_X	0
#define RT_VOXEL_FACE_NEG_X	1
#define RT_VOXEL_FACE_POS_Y	2
#define RT_VOXEL_FACE_NEG_Y	3
#define RT_VOXEL_FACE_POS_Z	4
#define RT_VOXEL_FACE_NEG_Z	5

struct GpuVoxelModel
{
	// A word per brick of 4x4x4 cells, x fastest: the offset of its 64 PLAYPAL indices and 64
	// smoothed normals (x | y << 2 | z << 4), 0 for a brick off the surface. 0: not built.
	rt_addr volume;
	uint sx, sy, sz;
	uint pad;
};
#ifdef RT_WGPU
#define RT_VOXEL_MODEL_BYTES	20
#else
#define RT_VOXEL_MODEL_BYTES	24
#endif

// rt_thing_t and rt_psprite_t (rt_api.h) as they are uploaded.
#define RT_THING_BYTES		32
#define RT_PSPRITE_BYTES	32

struct ThingsPush
{
	uint64_t trace;		// this frame's TracePush, in the upload ring
	uint64_t things;	// rt_thing_t
	uint64_t frames;	// RT_SPRITE_FRAME_BYTES per sprite frame
	uint64_t lumps;		// GpuSpriteLump per sprite lump
	uint64_t translations;	// 3 x 256 bytes
	uint64_t psprites;	// 2 x rt_psprite_t
	uint64_t maskedTriSurface;	// surface per triangle of the masked BLAS
	uint64_t dst;		// 320x200 uints as TracePush::dst, with things, masked middles and weapon
	uint numthings;
};

// Shader checks (check.hlsli, rt_diag.cpp): specialization constants every pipeline gets.
#define RT_SPEC_CHECKS		0	// bool: -rtchecks
#define RT_SPEC_CHECK_LO	1	// the check buffer's device address, low and high words
#define RT_SPEC_CHECK_HI	2
#define RT_SPEC_SHADER		3	// the pipeline's number in the diagnostics' list, for reports

#define RT_CHECK_MAX		16	// failures kept per frame; the count goes on
#define RT_LOOP_MAX		4096	// candidates one ray query may visit with checks on

// What a check found (GpuCheck::code); a and b are the index and the count unless said.
#define RT_ERR_ADDRESS		1	// a load from no buffer: a, b the address's low and high words
#define RT_ERR_PAST_END		2	// a load past a buffer's end: a the offset, b the buffer's size
#define RT_ERR_SECTOR		3
#define RT_ERR_SIDE		4
#define RT_ERR_SEG		5
#define RT_ERR_SURFACE		6
#define RT_ERR_TRIANGLE		7	// a world triangle (primitive index)
#define RT_ERR_MASKED		8	// a masked middle's triangle
#define RT_ERR_TEXTURE		9	// a texture number
#define RT_ERR_FLAT		10
#define RT_ERR_SLOT		11	// a sampled image slot past those written
#define RT_ERR_IMAGE		12	// a storage image slot past those written
#define RT_ERR_THING		13
#define RT_ERR_LUMP		14	// a sprite lump
#define RT_ERR_FRAME		15	// a sprite frame
#define RT_ERR_VERTEX		16
#define RT_ERR_LOOP		17	// a ray query's candidate loop: a the candidates, b the cap
#define RT_ERR_FAULT		18	// -rtfault check
#define RT_ERR_LIGHT		19	// a light of the path tracer's table
#define RT_ERR_GRID_CELL	20	// a cell of the light grid
#define RT_ERR_GRID_ENTRY	21	// an entry of a cell's table
#define RT_ERR_MATERIAL		22	// a texture or flat as the path tracer numbers them
#define RT_ERR_CODES		23

// The files with checks, for the CPU to name a failure's file (RT_FILE in the shader).
#define RT_FILE_VIEW_CS		1
#define RT_FILE_THINGS_CS	2
#define RT_FILE_TRACE_CS	3
#define RT_FILE_SHADE_CS	4
#define RT_FILE_HEIGHTS_CS	5
#define RT_FILE_FAULT_CS	6
#define RT_FILE_WORLD_HLSLI	7
#define RT_FILE_THINGS_HLSLI	8
#define RT_FILE_CLASSIC_HLSLI	9
#define RT_FILE_VIEW_TRACE_HLSLI	10
#define RT_FILE_PATH_HLSLI	11
#define RT_FILE_PT_GBUFFER_CS	12
#define RT_FILE_PT_LIGHT_CS	13
#define RT_FILE_PT_ACCUM_CS	14
#define RT_FILE_PT_RESOLVE_CS	15
#define RT_FILE_PT_NRD_CS	16
#define RT_FILE_PT_AO_CS	17
#define RT_FILE_TRACE_HLSLI	18
#define RT_FILE_PT_FILTER_CS	19
#define RT_FILE_COUNT		20

struct GpuCheck
{
	uint shader;		// RT_SPEC_SHADER of the pipeline
	uint fileId, lineNo;	// RT_FILE_*, __LINE__
	uint code;		// RT_ERR_*
	uint a, b;
	uint x, y;		// the pixel or thread
};

// The check buffer: this header, then RT_CHECK_MAX GpuChecks. The frame writes it first.
struct GpuCheckHeader
{
	uint count;		// failures this frame, also those not kept
	uint frame;		// the frame's serial
	uint64_t limits;	// GpuLimits
};

#define RT_CHECK_HEADER_BYTES	16
#define RT_CHECK_BYTES		(RT_CHECK_HEADER_BYTES + RT_CHECK_MAX * 32)

// A live buffer of the registry: base address and size.
struct GpuRange
{
	uint64_t base;
	uint64_t size;
};

// What the checks hold indices and addresses against, made each frame.
struct GpuLimits
{
	rt_addr ranges;	// GpuRange per live buffer, sorted by base
	uint numranges;
	uint numsectors, numsides, numsegs, numsurfaces;
	uint numtriangles, nummasked, numvertices;
	uint numtextures, numflats;
	uint numthings, numlumps, numframes;	// lumps with the stand-in one at the end
	uint textureSlots, imageSlots;		// slots of set 0 written so far
};

// -rtfault: a tiny dispatch that breaks the GPU on purpose.
#define RT_FAULT_NONE		0
#define RT_FAULT_OOB		1	// reads past the end of a buffer, where nothing is mapped
#define RT_FAULT_ADDR		2	// reads through a device address cut to 32 bits
#define RT_FAULT_HANG		3	// loops until the driver resets the GPU
#define RT_FAULT_CHECK		4	// an RT_CHECK that fails: the read is skipped

struct FaultPush
{
	uint64_t address;	// what the dispatch reads
	uint64_t result;		// where it writes what it read
	uint mode;		// RT_FAULT_*
	uint index, count;	// RT_FAULT_CHECK: an index and the count it fails against
};

#ifndef __HLSL_VERSION
}
#endif

#endif
