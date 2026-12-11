// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The Vulkan renderer (rt/, C++) as the game's C code sees it. Fixed-width types only:
// the C++ side never includes the game's headers, where boolean is an enum in C.
//
// The world reaches the renderer through rt_game.c: the map once per level (RT_LoadLevel),
// textures once (RT_LoadResources), and every frame the state that moves (RT_SetFrame).
// Positions and heights are the game's 16.16 fixed point, angles 32-bit BAM.

#ifndef RT_API_H
#define RT_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum
{
    RT_INIT_DEBUG	= 1,	// validation layer: messages printed, validation ones counted
    RT_INIT_NOVSYNC	= 2,	// MAILBOX or IMMEDIATE instead of FIFO
    RT_INIT_CHECK	= 4,	// at frame 100 compare the GPU palette pass with the CPU
    RT_INIT_NRDTEST	= 8,	// the NRD smoke test instead of the game (DOOM_NRD builds)
    RT_INIT_NONRD	= 16,	// no denoiser, as in a build without NRD
    RT_INIT_COMPARE	= 32,	// every 3D frame: the GPU view against the software one
    RT_INIT_CLASSIC	= 64,	// the classic view: id's 320x200 projection, as -rtcompare needs
    RT_INIT_STATS	= 128,	// GPU time per pass, summed up at RT_Shutdown
    RT_INIT_CHECKS	= 256,	// shader checks (RT_CHECK): failures printed; DEBUG implies it
    RT_INIT_ROBUST	= 512,	// robustBufferAccess2 and robustImageAccess2 (not buffer device addresses)
    RT_INIT_GPUAV	= 1024,	// with DEBUG: GPU-assisted validation
    RT_INIT_PRINTF	= 2048,	// with DEBUG: shader debug printf
    RT_INIT_NOBREADCRUMBS = 4096,	// no markers around the passes, to measure what they cost
    RT_INIT_SOFT	= 8192	// the modern view traces in software, without ray queries
};

// How the modern view lights the world (-rtlight, the config's rtlight).
enum
{
    RT_LIGHT_CLASSIC	= 0,	// id's COLORMAP by sector light and distance
    RT_LIGHT_PATH	= 1	// path traced: emitters, sky, shadows, a bounce, over a fill from the sector light
};

// How the path tracer's denoiser trades time for quality (-rtdenoise).
enum
{
    RT_DENOISE_FULL	= 0,	// NRD's defaults but 3 a-trous passes, the pre-pass blur
    RT_DENOISE_FAST	= 1,	// no pre-pass
    RT_DENOISE_HALF	= 2	// light and its denoiser at half size, upsampled by plane and normal
};

typedef struct
{
    int32_t	lighting;	// RT_LIGHT_* at start; RT_SetShowcase switches it live
    int32_t	refsamples;	// -rtref N: no denoiser; frames the harness captures take N samples a pixel
    const char	*lightsfile;	// -rtlights: a table read instead of the built-in rt/data/lights.txt; NULL
    float	fill, emit, sky;	// -rtfill, -rtemit, -rtsky: k_f, the emitters' and the sky's scale; 0 default
    int32_t	lightgrid;	// -rtgrid 0: lights picked from the whole level, not from the 128-unit grid
    int32_t	denoise;	// RT_DENOISE_*
} rt_path_options_t;

// Before RT_Init.
void RT_SetPathOptions (const rt_path_options_t *options);

// Voxel models for things in the modern view. Before RT_Init.
typedef struct
{
    const char	*pack;		// -voxels: a folder, .pk3 or WAD with KVX models and VOXELDEF; NULL
    int32_t	generate;	// 1: frames the pack lacks are made from their sprites (rt/data/voxels.txt)
    const char	*dump;		// -rtvoxdump: every model written there as MagicaVoxel .vox; NULL
} rt_voxel_options_t;

void RT_SetVoxelOptions (const rt_voxel_options_t *options);

// What the modern view shows (the showcase keys, -rtsplit, -rtshow, -rtao): set every frame,
// it changes nothing in the game.
enum
{
    RT_SHOW_FINAL,	// the lit view
    RT_SHOW_RAW,	// one path a pixel, as traced: no denoiser
    RT_SHOW_PATH,	// the path traced light alone: no sector fill
    RT_SHOW_FILL,	// the sector light's fill alone, occlusion included
    RT_SHOW_DIRECT,	// direct light alone, denoised
    RT_SHOW_BOUNCE,	// the bounce alone, denoised
    RT_SHOW_ALBEDO,	// the texels' colour, unlit
    RT_SHOW_NORMALS,	// world normals as colour
    RT_SHOW_SHADOW,	// shadow rays: warm where the picked light is seen, blue where blocked
    RT_SHOW_PICKS,	// how many lights a pixel picks from, a heat map
    RT_SHOW_AO,		// the fill's occlusion
    RT_SHOW_COUNT
};

typedef struct
{
    int32_t	lighting;	// RT_LIGHT_*
    int32_t	split;		// 1: id's lighting left of the divider, path traced right of it
    float	divider;	// where, 0..1 of the 3D view's width
    int32_t	show;		// RT_SHOW_*, right of the divider
    float	ao;		// the fill's occlusion: 0 none, 1 full
    float	aorange;	// its rays' length, map units
    int32_t	voxels;		// 1: things with a voxel model drawn as the model, 0: all as cards
    int32_t	filter;		// 1: without NRD, the filter over the accumulated light; 0: that alone
} rt_showcase_t;

void RT_SetShowcase (const rt_showcase_t *showcase);

// 1 when the modern view can path trace: the showcase's switches have something to show.
int RT_PathReady (void);

// 1 when the path tracer denoises with its own accumulation: the filter can be switched.
int RT_PathFilters (void);

// 1 when the modern view has voxel models of sprite frames to show.
int RT_VoxelsReady (void);

// The modern view's render size: width x height, or 0x0 to follow the window. Its targets are made
// at maxwidth x maxheight (the monitor), so resizes and fullscreen keep them. Before RT_Init.
void RT_SetRenderSize (int width, int height, int maxwidth, int maxheight);

// A render size that follows the window: the window's times scale (0.25 to 1), and no more pixels
// than maxpixels (0: no limit), its shape kept. Present fits it to the window. Before RT_Init.
void RT_SetRenderScale (float scale, int maxpixels);

// The command line, for the crash report. Before RT_Init.
void RT_SetArgs (int argc, char **argv);

// Before the window is made: loads what the renderer draws with. 0 if there is none, 1 for
// Vulkan (the loader, for SDL and the renderer), 2 for Metal, 3 for WebGPU (its device).
int RT_LoadBackend (void);

// window: the SDL_Window, made with SDL_WINDOW_VULKAN or SDL_WINDOW_METAL as RT_LoadBackend
// said (WebGPU takes a plain one). 1 on success. On failure it prints why,
// frees what it made and returns 0.
int RT_Init (void *window, int flags);

// 1 when the GPU traces the 3D view; 0 when it only presents the screen the game drew, as
// on a GPU without ray queries: the software renderer draws the view, the game melts.
int RT_CanTrace (void);

// What the renderer draws, which the options alone don't say (-rtsoft and WebGPU have no
// classic view): 1 for the modern view; 1 when it compares with the software view each frame.
int RT_ModernView (void);
int RT_Compares (void);

// 1 while the renderer runs: initialised and not stopped by an error.
int RT_Active (void);

// The window's new client size; 0x0 (minimised) pauses presenting.
void RT_Resize (int width, int height);

// 320x200 palette indices and 256 colours 0x00RRGGBB, gamma applied. With a frame set by
// RT_SetFrame, the traced view shows where RT_SetScreenMask's mask is 0.
void RT_PresentScreen (const uint8_t *screen, const uint32_t *palette);

// The last presented image with its black bars, RGBA8 top-down. Sets *width and *height and
// returns the bytes written: 0 without a frame or when maxbytes is short (rgba may be NULL).
int RT_ReadLastFrame (void *rgba, int maxbytes, int *width, int *height);

// The last composed frame, RGBA8 top-down: 320x200 in the classic view, the render size in the
// modern one. Sets *width and *height and returns the bytes written, as RT_ReadLastFrame.
int RT_ReadFrame (void *rgba, int maxbytes, int *width, int *height);

// A test asked for at RT_Init: 1 passed, -1 failed, 0 still running or none.
int RT_TestResult (void);

// The screen melt (f_wipe.c). RT_WipeStart keeps the last presented frame, RT_WipeEnd composes
// the new screen without presenting it. While RT_SetMelt has columns (160 offsets in rows of 200,
// as f_wipe.c's), frames show the melt of the two under what the mask marks; NULL ends it.
void RT_WipeStart (void);
void RT_WipeEnd (const uint8_t *screen, const uint32_t *palette);
void RT_SetMelt (const int32_t *columns);

void RT_Shutdown (void);

// -rtfault: before RT_Init. The first frame with a 3D view from gametic tic on breaks the GPU on
// purpose ("oob", "addr", "hang" or "check"), to see what the crash tools report. 0 if unknown.
int RT_SetFault (const char *mode, int tic);

// Once the GPU crashed, hung or failed -rtfault check: the crash report's path, else NULL.
// The renderer has stopped by then; the game should quit.
const char *RT_CrashReport (void);

// The view and the render size of the frame drawn last, for the crash replay's command line.
void RT_GetView (int *modern, int *width, int *height);


// The map as P_SetupLevel left it. Indices refer to the game's arrays.
typedef struct
{
    int32_t	x, y;
} rt_vertex_t;

typedef struct
{
    int32_t	v1, v2;
    int32_t	flags;		// ML_*
} rt_line_t;

typedef struct
{
    int32_t	v1, v2;		// the seg's own vertices: the nodes builder rounded split points
    uint32_t	angle;		// from the SEGS lump
    int32_t	offset;		// from the line's start to v1
    int32_t	line;
    int32_t	side;		// 0: the line's front, 1: its back
    int32_t	sidedef;
    int32_t	frontsector;	// the sector of the seg's subsector, which the renderer lights it by
    int32_t	backsector;	// -1 for a one-sided line
} rt_seg_t;

typedef struct
{
    int32_t	firstseg, numsegs;
    int32_t	sector;
} rt_subsector_t;

// Child 0 lies right of (x,y)->(x+dx,y+dy), as R_PointOnSide's front.
#define RT_NODE_SUBSECTOR	0x8000

typedef struct
{
    int32_t	x, y, dx, dy;
    int32_t	children[2];
} rt_node_t;

typedef struct
{
    const char		*name;		// E1M1, MAP01
    int32_t		numvertexes, numlines, numsides, numsectors;
    int32_t		numsegs, numsubsectors, numnodes;
    const rt_vertex_t	*vertexes;
    const rt_line_t	*lines;
    const rt_seg_t	*segs;
    const rt_subsector_t *subsectors;
    const rt_node_t	*nodes;
    const int16_t	*midtextures;	// numsides, at load: two-sided lines with one get a masked middle
} rt_level_t;

// Builds the level's geometry; frames before the next RT_LoadLevel refer to it.
void RT_LoadLevel (const rt_level_t *level);

// -rtcoverage: random points against the level's floor polygons, printed per level.
// locate is R_PointInSubsector; returns 1 when every point checks out.
int RT_CheckCoverage (const rt_level_t *level, int samples, int32_t (*locate) (int32_t x, int32_t y));


// Pixels are palette indices, images row-major.
typedef struct
{
    int32_t	width, height;		// the texture's own size
    int32_t	widthmask;		// R_GetColumn's mask: a power of two minus one
    int32_t	heightfixed;		// textureheight[], which pegging uses
    const uint8_t *columns;		// (widthmask+1) x 128: the bytes R_GetColumn gives the column drawer
    const uint8_t *composite;		// width x height x 2: index, coverage 0 or 255
} rt_texture_t;

typedef struct
{
    int32_t		numtextures, numflats;
    const rt_texture_t	*textures;
    const uint8_t	*flats;		// numflats x 64x64
    const uint8_t	*colormaps;	// 34 x 256: 32 light levels, invulnerability, black
    const int32_t	*finesine;	// 10240
    const int32_t	*finetangent;	// 4096
    const uint32_t	*tantoangle;	// 2049
    const char		(*texturenames)[8];	// numtextures, NUL-padded
    const char		(*flatnames)[8];	// numflats, NUL-padded
    const uint8_t	*playpal;		// numpalettes x 768, PLAYPAL as in the WAD
    int32_t		numpalettes;
} rt_resources_t;

// Once, before the first level: the renderer keeps its own copies.
void RT_LoadResources (const rt_resources_t *resources);


// A sprite patch (S_START..S_END) as R_DrawMaskedColumn sees its posts.
typedef struct
{
    int32_t	width, height;
    int32_t	leftoffset, topoffset;	// spriteoffset, spritetopoffset in whole units
    const uint8_t *pixels;		// width x height x 2: index, coverage 0 or 255
} rt_sprite_lump_t;

// spriteframe_t: lump[r] for rotation r, the same in all eight when it does not rotate.
typedef struct
{
    int32_t	rotate;
    int32_t	lump[8];		// into rt_sprites_t::lumps
    uint8_t	flip[8];
} rt_sprite_frame_t;

typedef struct
{
    int32_t			numlumps, numframes;
    const rt_sprite_lump_t	*lumps;
    const rt_sprite_frame_t	*frames;	// the frames of every sprite, sprite after sprite
    const uint8_t		*translations;	// 3 x 256: the green ramp to gray, brown, red
    int32_t			numsprites;
    const char			(*spritenames)[4];	// TROO, BAL1, ...
    const int32_t		*firstframe;	// per sprite: its frame A in frames
} rt_sprites_t;

// Once, with RT_LoadResources.
void RT_LoadSprites (const rt_sprites_t *sprites);

// After RT_LoadLevel: every sprite frame (rt_sprites_t's numbering) the level's things can show.
// The modern view builds their voxel models now and frees those of other levels.
void RT_SetLevelFrames (const int32_t *frames, int32_t count);


enum
{
    RT_THING_FULLBRIGHT	= 1,	// FF_FULLBRIGHT: colormap 0
    RT_THING_SHADOW	= 2,	// MF_SHADOW: fuzz
    RT_THING_TRANSLATION = 4	// times 1..3: MF_TRANSLATION's table
};

// A mobj linked into a sector, at r_frac (R_InterpMobj).
typedef struct
{
    int32_t	x, y, z;
    uint32_t	angle;
    int32_t	frame;		// into rt_sprites_t::frames
    int32_t	sector;		// whose thing list holds it: its light
    int32_t	flags;		// RT_THING_*
    int32_t	id;		// the same mobj in the frames before, for motion vectors
} rt_thing_t;

// A weapon sprite as R_DrawPSprite projects it; lump -1 for none.
typedef struct
{
    int32_t	lump;
    int32_t	x1, x2;		// the vissprite's columns, x1 before clipping to the view
    int32_t	startfrac, xiscale;
    int32_t	texturemid, scale;
    int32_t	colormap;	// -1 for the shadow's fuzz
} rt_psprite_t;

typedef struct
{
    int32_t		numthings;
    const rt_thing_t	*things;
    rt_psprite_t	psprites[2];	// drawn in order: the weapon, its flash
} rt_things_t;


typedef struct
{
    int32_t	floorheight, ceilingheight;
    int16_t	floorpic, ceilingpic;	// before flattranslation
    int16_t	lightlevel, pad;
} rt_sector_state_t;

typedef struct
{
    int32_t	textureoffset, rowoffset;
    int16_t	toptexture, bottomtexture, midtexture;	// before texturetranslation; 0 is none
    int16_t	pad;
} rt_side_state_t;

// The view as R_SetupFrame takes it, and R_ExecuteSetViewSize's window and tables.
typedef struct
{
    int32_t	x, y, z;
    uint32_t	angle;
    int32_t	extralight;
    int32_t	fixedcolormap;		// colormap number, 0 for none
    int32_t	skytexture, skyflatnum, skytexturemid;
    int32_t	windowx, windowy;	// the view window on the 320x200 screen
    int32_t	scaledwidth, height;
    int32_t	width, detailshift;	// width = scaledwidth >> detailshift
    int32_t	centerx, centery;
    uint32_t	xtoviewangle[321];
    int32_t	yslope[200];
    int32_t	distscale[320];
    uint8_t	scalelight[16][48];	// colormap numbers
    uint8_t	zlight[16][128];
} rt_view_t;

typedef struct
{
    int32_t			tic;		// gametic, for reports
    rt_view_t			view;
    const rt_sector_state_t	*sectors;	// numsectors of the level loaded
    const rt_side_state_t	*sides;		// numsides
    const int32_t		*texturetranslation;
    const int32_t		*flattranslation;
    const uint8_t		*screen;	// 320x200 the software drew, for -rtcompare
    const rt_things_t		*things;	// NULL: walls, flats and sky only (-rtcompare world)
} rt_frame_t;

// The view for the next RT_PresentScreen and the repaints after it; NULL for none.
void RT_SetFrame (const rt_frame_t *frame);

// Before each RT_PresentScreen: screenmask (v_video.h) when the frame has a 3D view or melts,
// else NULL. The traced view or the melt shows where the mask is 0.
void RT_SetScreenMask (const uint8_t *mask);

// What the modern view takes besides the frame, every D_Display: the camera's pitch, the shape
// of id's pixels and what lies left and right of the 4:3 area.
typedef struct
{
    int32_t	pitch;		// freelook's lookpitch: angle units, up positive
    int32_t	aspectcorrect;	// 1: id's pixels are 1.2 times taller than wide, as on a 4:3 CRT
    int32_t	statusbar;	// the status bar shows: beside it the border flat tiles the sides
    int32_t	bordered;	// a 3D view in id's border (screenblocks 3..9): the flat tiles the whole sides
    int32_t	borderflat;	// R_FillBackScreen's flat, a flat number; -1 for none
    int32_t	palette;	// the PLAYPAL palette set (ST_doPaletteStuff): 0, or a red, gold or green flash
    const uint32_t *basepalette;	// palette 0 with the gamma, 256 x 0x00RRGGBB
    int32_t	frametics;	// game time since the last frame, tics in 16.16
    int32_t	capture;	// the harness captures this frame
} rt_screen_t;

void RT_SetScreen (const rt_screen_t *screen);

// -rtcalib: a point in each sector, at eye height.
typedef struct
{
    int32_t	x, y, z;
    int32_t	sector;
} rt_probe_t;

// -rtcalib: from every probe in 8 directions, the path traced view's brightness (-rtref samples)
// against the classic lighting's, per sector; printed. frame: the one just given to RT_SetFrame.
void RT_Calibrate (const rt_frame_t *frame, const rt_probe_t *probes, int count);

#ifdef __cplusplus
}
#endif

#endif
