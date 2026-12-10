// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The bridge from the game to the Vulkan renderer: rt_game.h, rt_api.h.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define strcasecmp	_stricmp
#else
#include <strings.h>
#endif

#include "doomdef.h"
#include "doomstat.h"
#include "i_system.h"
#include "m_argv.h"
#include "m_swap.h"
#include "p_setup.h"
#include "r_interp.h"
#include "r_local.h"
#include "r_sky.h"
#include "tables.h"
#include "v_video.h"
#include "w_wad.h"
#include "z_zone.h"

#include "d_harness.h"
#include "g_game.h"
#include "st_stuff.h"
#include "rt_game.h"

// The config's aspect_correct: id's pixels 1.2 times taller than wide, as a 4:3 CRT showed them.
int		aspect_correct = 1;
// The config's rtlight: the modern view path traced (1) or lit by id's COLORMAP (0).
int		rt_lighting = 1;
// The config's voxels: a voxel pack for things in the modern view; "" for none.
char		*rt_voxelpack = "";

// The showcase's config: its state at start and its keys.
int		rt_split = 0;
int		rt_splitpos = 50;
int		rt_show = 0;
int		rt_ao = 60;
int		rt_aorange = 96;
int		rt_voxels = 1;
int		rt_filter = 1;
int		key_rtlight = KEY_INS;
int		key_rtsplit = KEY_HOME;
int		key_rtshow = '\\';
int		key_rtao = ';';
int		key_rtsplitleft = '[';
int		key_rtsplitright = ']';
int		key_rtvoxels = '\'';
int		key_rtfilter = '/';

int RTG_StartLighting (void)
{
    int		p;

    p = M_CheckParm ("-rtlight");
    if (p && p < myargc-1 && !strcmp (myargv[p+1], "classic"))
	return 0;
    if (p && p < myargc-1 && !strcmp (myargv[p+1], "path"))
	return 1;
    if (p)
	I_Error ("-rtlight classic|path");
    return rt_lighting != 0;
}

#ifdef DOOM_RT
#include "rt_api.h"
#include "rt_sprites.h"

// The GPU traces the 3D view: else it only presents the screen the game drew (RT_CanTrace).
static boolean RTG_Traces (void)
{
    return RT_Active () && RT_CanTrace ();
}

#define RTG_COLUMNROWS	128	// R_DrawColumn reads (frac>>FRACBITS)&127
#define RTG_COLORMAPS	34

static boolean		rtg_resources;
static char		rtg_levelname[9];
static int		rtg_levelkey[8];

static rt_vertex_t*	rtg_vertexes;
static rt_line_t*	rtg_lines;
static rt_seg_t*	rtg_segs;
static rt_subsector_t*	rtg_subsectors;
static rt_node_t*	rtg_nodes;
static int16_t*		rtg_midtextures;
static rt_sector_state_t* rtg_sectors;
static rt_side_state_t*	rtg_sides;
static int32_t*		rtg_translation;
static rt_frame_t	rtg_frame;


static void* RTG_Alloc (void* p, size_t bytes)
{
    p = realloc (p, bytes ? bytes : 1);
    if (!p)
	I_Error ("RTG_Alloc: out of memory (%u bytes)", (unsigned) bytes);
    return p;
}


// The 128 bytes the column drawer reads for a column: past a column's height they run on
// into whatever follows it (tutti-frutti), here bounded by the lump or the composite.
static void RTG_ClassicColumn (int tex, int col, byte* out, int stride)
{
    int		lump, ofs, size, row;
    byte*	data;

    lump = texturecolumnlump[tex][col];
    ofs = texturecolumnofs[tex][col];
    if (lump > 0 && lump < numlumps)
    {
	data = W_CacheLumpNum (lump, PU_CACHE);
	size = W_LumpLength (lump);
    }
    else
    {
	R_GetColumn (tex, col);
	data = texturecomposite[tex];
	size = texturecompositesize[tex];
    }
    for (row = 0 ; row < RTG_COLUMNROWS ; row++)
	out[row * stride] = (data && ofs + row < size) ? data[ofs + row] : 0;
}

// The texture as its patches cover it, with the holes R_GenerateComposite leaves undefined.
static void RTG_Composite (int tex, byte* out)
{
    texture_t*	texture;
    texpatch_t*	patch;
    patch_t*	realpatch;
    column_t*	column;
    byte*	source;
    int		i, x, x1, x2, y, n, w, h;

    texture = textures[tex];
    w = texture->width;
    h = texture->height;
    memset (out, 0, w * h * 2);
    for (i = 0, patch = texture->patches ; i < texture->patchcount ; i++, patch++)
    {
	realpatch = W_CacheLumpNum (patch->patch, PU_CACHE);
	x1 = patch->originx;
	x2 = x1 + SHORT(realpatch->width);
	for (x = x1 < 0 ? 0 : x1 ; x < x2 && x < w ; x++)
	{
	    column = (column_t *) ((byte *) realpatch + LONG(realpatch->columnofs[x - x1]));
	    while (column->topdelta != 0xff)
	    {
		source = (byte *) column + 3;
		for (n = 0 ; n < column->length ; n++)
		{
		    y = patch->originy + column->topdelta + n;
		    if (y >= 0 && y < h)
		    {
			out[(y * w + x) * 2] = source[n];
			out[(y * w + x) * 2 + 1] = 255;
		    }
		}
		column = (column_t *) ((byte *) column + column->length + 4);
	    }
	}
    }
}

static void RTG_LoadResources (void)
{
    rt_resources_t	r;
    rt_texture_t*	tex;
    byte*		flats;
    byte*		pixels;
    char		(*texturenames)[8];
    char		(*flatnames)[8];
    int			i, col, lump, len, mask;

    texturenames = RTG_Alloc (NULL, numtextures * sizeof(*texturenames));
    flatnames = RTG_Alloc (NULL, numflats * sizeof(*flatnames));
    for (i = 0 ; i < numtextures ; i++)
	strncpy (texturenames[i], textures[i]->name, 8);
    for (i = 0 ; i < numflats ; i++)
	strncpy (flatnames[i], lumpinfo[firstflat + i].name, 8);

    tex = RTG_Alloc (NULL, numtextures * sizeof(*tex));
    for (i = 0 ; i < numtextures ; i++)
    {
	mask = texturewidthmask[i];
	tex[i].width = textures[i]->width;
	tex[i].height = textures[i]->height;
	tex[i].widthmask = mask;
	tex[i].heightfixed = textureheight[i];

	pixels = RTG_Alloc (NULL, (mask + 1) * RTG_COLUMNROWS);
	for (col = 0 ; col <= mask ; col++)
	    RTG_ClassicColumn (i, col, pixels + col, mask + 1);
	tex[i].columns = pixels;

	pixels = RTG_Alloc (NULL, tex[i].width * tex[i].height * 2);
	RTG_Composite (i, pixels);
	tex[i].composite = pixels;
    }

    flats = RTG_Alloc (NULL, numflats * 4096);
    for (i = 0 ; i < numflats ; i++)
    {
	lump = firstflat + i;
	len = W_LumpLength (lump);
	memset (flats + i * 4096, 0, 4096);
	if (len > 0)
	    memcpy (flats + i * 4096, W_CacheLumpNum (lump, PU_CACHE), len < 4096 ? len : 4096);
    }

    r.numtextures = numtextures;
    r.numflats = numflats;
    r.textures = tex;
    r.flats = flats;
    r.colormaps = colormaps;
    r.finesine = finesine;
    r.finetangent = finetangent;
    r.tantoangle = tantoangle;
    r.texturenames = (const char (*)[8]) texturenames;
    r.flatnames = (const char (*)[8]) flatnames;
    lump = W_GetNumForName ("PLAYPAL");
    r.playpal = W_CacheLumpNum (lump, PU_CACHE);
    r.numpalettes = W_LumpLength (lump) / 768;
    RT_LoadResources (&r);

    for (i = 0 ; i < numtextures ; i++)
    {
	free ((void *) tex[i].columns);
	free ((void *) tex[i].composite);
    }
    free (tex);
    free (flats);
    free (texturenames);
    free (flatnames);
}


static void RTG_LevelName (int episode, int map, char* name)
{
    if (gamemode == commercial)
	sprintf (name, "MAP%02d", map);
    else
	sprintf (name, "E%dM%d", episode, map);
}

static void RTG_ExportLevel (rt_level_t* level)
{
    line_t*	line;
    seg_t*	seg;
    int		i, j;

    rtg_vertexes = RTG_Alloc (rtg_vertexes, numvertexes * sizeof(*rtg_vertexes));
    for (i = 0 ; i < numvertexes ; i++)
    {
	rtg_vertexes[i].x = vertexes[i].x;
	rtg_vertexes[i].y = vertexes[i].y;
    }

    rtg_lines = RTG_Alloc (rtg_lines, numlines * sizeof(*rtg_lines));
    for (i = 0 ; i < numlines ; i++)
    {
	rtg_lines[i].v1 = (int32_t) (lines[i].v1 - vertexes);
	rtg_lines[i].v2 = (int32_t) (lines[i].v2 - vertexes);
	rtg_lines[i].flags = lines[i].flags;
    }

    rtg_segs = RTG_Alloc (rtg_segs, numsegs * sizeof(*rtg_segs));
    for (i = 0 ; i < numsegs ; i++)
    {
	seg = &segs[i];
	line = seg->linedef;
	rtg_segs[i].v1 = (int32_t) (seg->v1 - vertexes);
	rtg_segs[i].v2 = (int32_t) (seg->v2 - vertexes);
	rtg_segs[i].angle = seg->angle;
	rtg_segs[i].offset = seg->offset;
	rtg_segs[i].line = (int32_t) (line - lines);
	rtg_segs[i].sidedef = (int32_t) (seg->sidedef - sides);
	// Both sides may share a sidedef: then the seg's direction tells.
	if (line->sidenum[0] != line->sidenum[1])
	    rtg_segs[i].side = seg->sidedef != &sides[line->sidenum[0]];
	else
	    rtg_segs[i].side = (double) (seg->v2->x - seg->v1->x) * line->dx
			     + (double) (seg->v2->y - seg->v1->y) * line->dy < 0;
	rtg_segs[i].frontsector = (int32_t) (seg->frontsector - sectors);
	rtg_segs[i].backsector = seg->backsector ? (int32_t) (seg->backsector - sectors) : -1;
    }

    rtg_subsectors = RTG_Alloc (rtg_subsectors, numsubsectors * sizeof(*rtg_subsectors));
    for (i = 0 ; i < numsubsectors ; i++)
    {
	rtg_subsectors[i].firstseg = subsectors[i].firstline;
	rtg_subsectors[i].numsegs = subsectors[i].numlines;
	rtg_subsectors[i].sector = (int32_t) (subsectors[i].sector - sectors);
	// R_Subsector lights and pegs every seg by its subsector's sector.
	for (j = 0 ; j < subsectors[i].numlines ; j++)
	    rtg_segs[subsectors[i].firstline + j].frontsector = rtg_subsectors[i].sector;
    }

    rtg_nodes = RTG_Alloc (rtg_nodes, numnodes * sizeof(*rtg_nodes));
    for (i = 0 ; i < numnodes ; i++)
    {
	rtg_nodes[i].x = nodes[i].x;
	rtg_nodes[i].y = nodes[i].y;
	rtg_nodes[i].dx = nodes[i].dx;
	rtg_nodes[i].dy = nodes[i].dy;
	rtg_nodes[i].children[0] = nodes[i].children[0];
	rtg_nodes[i].children[1] = nodes[i].children[1];
    }

    rtg_midtextures = RTG_Alloc (rtg_midtextures, numsides * sizeof(*rtg_midtextures));
    for (i = 0 ; i < numsides ; i++)
	rtg_midtextures[i] = sides[i].midtexture;

    level->name = rtg_levelname;
    level->numvertexes = numvertexes;
    level->numlines = numlines;
    level->numsides = numsides;
    level->numsectors = numsectors;
    level->numsegs = numsegs;
    level->numsubsectors = numsubsectors;
    level->numnodes = numnodes;
    level->vertexes = rtg_vertexes;
    level->lines = rtg_lines;
    level->segs = rtg_segs;
    level->subsectors = rtg_subsectors;
    level->nodes = rtg_nodes;
    level->midtextures = rtg_midtextures;
}


static int32_t RTG_Locate (int32_t x, int32_t y)
{
    return (int32_t) (R_PointInSubsector (x, y) - subsectors);
}

// -rtcoverage [samples]: every level of the IWAD through RT_CheckCoverage, then quit.
static void RTG_Coverage (int p)
{
    rt_level_t	level;
    int		samples, episode, map, levels, passed;

    samples = 1000000;
    if (p < myargc - 1 && atoi (myargv[p + 1]) > 0)
	samples = atoi (myargv[p + 1]);

    levels = passed = 0;
    for (episode = 1 ; episode <= (gamemode == commercial ? 1 : 4) ; episode++)
    {
	for (map = 1 ; map <= (gamemode == commercial ? 32 : 9) ; map++)
	{
	    RTG_LevelName (episode, map, rtg_levelname);
	    if (W_CheckNumForName (rtg_levelname) < 0)
		continue;
	    // S_Start in P_SetupLevel picks the music by these.
	    gameepisode = episode;
	    gamemap = map;
	    P_SetupLevel (episode, map, 0, sk_medium);
	    RTG_ExportLevel (&level);
	    levels++;
	    passed += RT_CheckCoverage (&level, samples, RTG_Locate);
	}
    }
    printf ("RT coverage: %d of %d levels ok\n", passed, levels);
    I_Quit ();
}


// -rtcalib: a probe per sector at eye height, in the middle of its largest subsector; then quit.
static void RTG_Calibrate (void)
{
    rt_probe_t*	probes;
    fixed_t*	best;
    int*	pick;
    fixed_t	x0, y0, x1, y1, area;
    int64_t	sx, sy;
    sector_t*	sec;
    seg_t*	seg;
    int		i, j, s, n;

    best = RTG_Alloc (NULL, numsectors * sizeof(*best));
    pick = RTG_Alloc (NULL, numsectors * sizeof(*pick));
    for (i = 0 ; i < numsectors ; i++)
    {
	best[i] = -1;
	pick[i] = -1;
    }
    for (i = 0 ; i < numsubsectors ; i++)
    {
	x0 = y0 = MAXINT;
	x1 = y1 = MININT;
	for (j = 0 ; j < subsectors[i].numlines ; j++)
	{
	    seg = &segs[subsectors[i].firstline + j];
	    x0 = seg->v1->x < x0 ? seg->v1->x : x0;
	    y0 = seg->v1->y < y0 ? seg->v1->y : y0;
	    x1 = seg->v1->x > x1 ? seg->v1->x : x1;
	    y1 = seg->v1->y > y1 ? seg->v1->y : y1;
	}
	area = ((x1 - x0) >> FRACBITS) * ((y1 - y0) >> FRACBITS);
	s = (int) (subsectors[i].sector - sectors);
	if (subsectors[i].numlines >= 3 && area > best[s])
	{
	    best[s] = area;
	    pick[s] = i;
	}
    }

    probes = RTG_Alloc (NULL, numsectors * sizeof(*probes));
    for (i = n = 0 ; i < numsectors ; i++)
    {
	sec = &sectors[i];
	if (pick[i] < 0 || sec->ceilingheight - sec->floorheight < 24*FRACUNIT)
	    continue;
	sx = sy = 0;
	for (j = 0 ; j < subsectors[pick[i]].numlines ; j++)
	{
	    seg = &segs[subsectors[pick[i]].firstline + j];
	    sx += seg->v1->x;
	    sy += seg->v1->y;
	}
	probes[n].x = (int32_t) (sx / subsectors[pick[i]].numlines);
	probes[n].y = (int32_t) (sy / subsectors[pick[i]].numlines);
	if (R_PointInSubsector (probes[n].x, probes[n].y)->sector != sec)
	    continue;
	probes[n].z = sec->floorheight + 41*FRACUNIT;
	if (probes[n].z > sec->ceilingheight - 4*FRACUNIT)
	    probes[n].z = (sec->floorheight + sec->ceilingheight) / 2;
	probes[n].sector = i;
	n++;
    }
    RT_Calibrate (&rtg_frame, probes, n);
    free (probes);
    free (best);
    free (pick);
    I_Quit ();
}

// A new P_SetupLevel gives new arrays or another map; the same map again needs nothing.
static void RTG_CheckLevel (void)
{
    rt_level_t	level;
    int		key[8];

    key[0] = gameepisode;
    key[1] = gamemap;
    key[2] = numsectors;
    key[3] = numsegs;
    key[4] = numsides;
    key[5] = numsubsectors;
    key[6] = (int) (intptr_t) segs;
    key[7] = (int) (intptr_t) sectors;
    if (!memcmp (key, rtg_levelkey, sizeof(key)))
	return;
    memcpy (rtg_levelkey, key, sizeof(key));

    RTG_LevelName (gameepisode, gamemap, rtg_levelname);
    RTG_ExportLevel (&level);
    RT_LoadLevel (&level);
    RTG_LevelFrames ();
}

// The software view's eye (R_SetupFrame), at r_frac.
static void RTG_ExportView (rt_view_t* view, player_t* player)
{
    fixed_t	x, y, z;
    angle_t	angle;
    int		i, j;

    R_InterpView (player, &x, &y, &z, &angle);
    view->x = x;
    view->y = y;
    view->z = z;
    view->angle = angle + viewangleoffset;
    view->extralight = player->extralight;
    view->fixedcolormap = player->fixedcolormap;
    view->skytexture = skytexture;
    view->skyflatnum = skyflatnum;
    view->skytexturemid = skytexturemid;
    view->windowx = viewwindowx;
    view->windowy = viewwindowy;
    view->scaledwidth = scaledviewwidth;
    view->height = viewheight;
    view->width = viewwidth;
    view->detailshift = detailshift;
    view->centerx = centerx;
    view->centery = centery;
    memcpy (view->xtoviewangle, xtoviewangle, sizeof(view->xtoviewangle));
    memcpy (view->yslope, yslope, sizeof(view->yslope));
    memcpy (view->distscale, distscale, sizeof(view->distscale));
    for (i = 0 ; i < LIGHTLEVELS ; i++)
    {
	for (j = 0 ; j < MAXLIGHTSCALE ; j++)
	    view->scalelight[i][j] = (uint8_t) ((scalelight[i][j] - colormaps) / 256);
	for (j = 0 ; j < MAXLIGHTZ ; j++)
	    view->zlight[i][j] = (uint8_t) ((zlight[i][j] - colormaps) / 256);
    }
}

// What lies beside the 4:3 area in the modern view, and its camera's pitch and pixel shape.
static void RTG_ExportScreen (void)
{
    static int		borderflat = -2;
    static uint32_t	basepalette[256];
    static int64_t	lasttime;
    rt_screen_t		screen;
    byte*		playpal;
    int64_t		now;
    int			lump, i;

    if (borderflat == -2)
    {
	// R_FillBackScreen's flat.
	lump = W_CheckNumForName (gamemode == commercial ? "GRNROCK" : "FLOOR7_2");
	borderflat = lump >= firstflat && lump < firstflat + numflats ? lump - firstflat : -1;
    }
    // Palette 0 through the gamma, as I_SetPalette gives it: the path tracer's albedo.
    playpal = W_CacheLumpName ("PLAYPAL", PU_CACHE);
    for (i = 0 ; i < 256 ; i++)
	basepalette[i] = (uint32_t) gammatable[usegamma][playpal[i*3]] << 16
	    | (uint32_t) gammatable[usegamma][playpal[i*3+1]] << 8 | gammatable[usegamma][playpal[i*3+2]];
    now = I_GetTimeFixed ();
    screen.pitch = lookpitch;
    screen.aspectcorrect = aspect_correct != 0;
    screen.statusbar = gamestate == GS_LEVEL && (viewheight != SCREENHEIGHT || automapactive);
    screen.bordered = gamestate == GS_LEVEL && !automapactive && scaledviewwidth != SCREENWIDTH;
    screen.borderflat = borderflat;
    screen.palette = gamestate == GS_LEVEL ? ST_Palette () : 0;
    screen.basepalette = basepalette;
    screen.frametics = lasttime && now > lasttime ? (int32_t) (now - lasttime < 8*FRACUNIT ? now - lasttime : 8*FRACUNIT) : 0;
    screen.capture = D_HarnessCaptureDue ();
    lasttime = now;
    RT_SetScreen (&screen);
}

// ---- The showcase: what the modern view shows, switched live by keys, options and -script.

extern boolean	message_dontfuckwithme;
extern boolean	chat_on;
extern boolean	gamekeydown[];

#define RTG_SWEEPSECONDS	8.0
#define RTG_SWEEPSPAN		0.42
#define RTG_DIVIDERSTEP		0.025

static char*	rtg_shownames[RT_SHOW_COUNT] =
{
    "final", "raw", "path", "fill", "direct", "bounce", "albedo", "normals", "shadow", "picks", "ao"
};

static char*	rtg_showtitles[RT_SHOW_COUNT] =
{
    "View: final",
    "View: raw, one path a pixel, no denoiser",
    "View: path traced light only, no fill",
    "View: sector fill only",
    "View: direct light only",
    "View: bounce light only, four times as bright",
    "View: albedo",
    "View: normals",
    "View: shadow rays, lit or blocked",
    "View: light picks near the pixel, a heat map",
    "View: fill occlusion",
};

static rt_showcase_t	rtg_show;
static boolean		rtg_showinit;
static boolean		rtg_sweep;
static double		rtg_sweepphase;
static int64_t		rtg_sweepstart;
static float		rtg_aoon;		// the strength the ao key gives back

static float RTG_Clamp (double v, double lo, double hi)
{
    return (float) (v < lo ? lo : v > hi ? hi : v);
}

static int RTG_ShowByName (char* name)
{
    int		i;

    for (i = 0 ; i < RT_SHOW_COUNT ; i++)
	if (!strcasecmp (name, rtg_shownames[i]))
	    return i;
    return -1;
}

static boolean RTG_Number (char* s, double* v)
{
    char*	end;

    *v = strtod (s, &end);
    return end != s && *end == 0;
}

// The divider runs 0.5 -+ RTG_SWEEPSPAN, starting where it stands.
static void RTG_StartSweep (void)
{
    double	c;

    c = (0.5 - rtg_show.divider) / RTG_SWEEPSPAN;
    rtg_sweep = true;
    rtg_sweepphase = acos (c < -1 ? -1 : c > 1 ? 1 : c);
    rtg_sweepstart = I_GetTimeFixed ();
}

static void RTG_ShowcaseInit (void)
{
    double	v;
    int		p;
    boolean	sweep;

    if (rtg_showinit)
	return;
    rtg_showinit = true;
    rtg_show.lighting = RTG_StartLighting () ? RT_LIGHT_PATH : RT_LIGHT_CLASSIC;
    rtg_show.split = rt_split != 0;
    sweep = rt_split == 2;
    rtg_show.divider = RTG_Clamp (rt_splitpos / 100.0, 0, 1);
    rtg_show.show = rt_show >= 0 && rt_show < RT_SHOW_COUNT ? rt_show : RT_SHOW_FINAL;
    rtg_show.ao = RTG_Clamp (rt_ao / 100.0, 0, 1);
    rtg_show.aorange = RTG_Clamp (rt_aorange, 8, 1024);
    rtg_show.voxels = rt_voxels != 0;
    rtg_show.filter = rt_filter != 0;

    // -rtsplit [<0..1>|sweep]
    p = M_CheckParm ("-rtsplit");
    if (p)
    {
	rtg_show.split = 1;
	if (p < myargc-1 && !strcmp (myargv[p+1], "sweep"))
	    sweep = true;
	else if (p < myargc-1 && RTG_Number (myargv[p+1], &v))
	{
	    if (v < 0 || v > 1)
		I_Error ("-rtsplit [<0..1>|sweep]");
	    rtg_show.divider = (float) v;
	    sweep = false;
	}
    }
    p = M_CheckParm ("-rtshow");
    if (p)
    {
	if (p == myargc-1 || RTG_ShowByName (myargv[p+1]) < 0)
	    I_Error ("-rtshow final|raw|path|fill|direct|bounce|albedo|normals|shadow|picks|ao");
	rtg_show.show = RTG_ShowByName (myargv[p+1]);
    }
    p = M_CheckParm ("-rtao");
    if (p)
    {
	if (p == myargc-1 || !RTG_Number (myargv[p+1], &v) || v < 0 || v > 1)
	    I_Error ("-rtao <strength, 0 to 1>");
	rtg_show.ao = (float) v;
    }
    p = M_CheckParm ("-rtaorange");
    if (p)
    {
	if (p == myargc-1 || !RTG_Number (myargv[p+1], &v) || v < 8 || v > 1024)
	    I_Error ("-rtaorange <map units, 8 to 1024>");
	rtg_show.aorange = (float) v;
    }
    p = M_CheckParm ("-rtvoxels");
    if (p)
    {
	if (p == myargc-1 || (strcmp (myargv[p+1], "0") && strcmp (myargv[p+1], "1")))
	    I_Error ("-rtvoxels 0|1");
	rtg_show.voxels = myargv[p+1][0] == '1';
    }
    p = M_CheckParm ("-rtfilter");
    if (p)
    {
	if (p == myargc-1 || (strcmp (myargv[p+1], "0") && strcmp (myargv[p+1], "1")))
	    I_Error ("-rtfilter 0|1");
	rtg_show.filter = myargv[p+1][0] == '1';
    }
    rtg_aoon = rtg_show.ao > 0 ? rtg_show.ao : rt_ao > 0 ? rt_ao / 100.0f : 0.6f;
    if (rtg_show.split && sweep)
	RTG_StartSweep ();
}

static void RTG_ExportShowcase (void)
{
    double	t;

    RTG_ShowcaseInit ();
    if (rtg_sweep)
    {
	t = (I_GetTimeFixed () - rtg_sweepstart) / (double) FRACUNIT / TICRATE;
	rtg_show.divider = (float) (0.5 - RTG_SWEEPSPAN * cos (rtg_sweepphase + 6.283185307179586 * t / RTG_SWEEPSECONDS));
    }
    RT_SetShowcase (&rtg_show);
}

static void RTG_Message (char* text)
{
    static char	buf[80];

    strncpy (buf, text, sizeof(buf) - 1);
    players[consoleplayer].message = buf;
    message_dontfuckwithme = true;
}

boolean RTG_Responder (event_t* ev)
{
    char	buf[80];
    int		key;

    if (ev->type != ev_keydown || menuactive || chat_on || !RTG_ModernView ())
	return false;
    key = ev->data1;
    if (key == key_rtvoxels)
    {
	RTG_ShowcaseInit ();
	if (!RT_VoxelsReady ())
	    RTG_Message ("No voxel models: see -voxels");
	else
	{
	    rtg_show.voxels = !rtg_show.voxels;
	    RTG_Message (rtg_show.voxels ? "Things: voxel models" : "Things: sprites, as id drew them");
	}
	return true;
    }
    if (key != key_rtlight && key != key_rtsplit && key != key_rtshow && key != key_rtao
	&& key != key_rtsplitleft && key != key_rtsplitright && key != key_rtfilter)
	return false;
    RTG_ShowcaseInit ();
    if (!RT_PathReady ())
    {
	RTG_Message ("Path tracing is not available");
	return true;
    }

    if (key == key_rtlight)
    {
	rtg_show.lighting = rtg_show.lighting == RT_LIGHT_PATH ? RT_LIGHT_CLASSIC : RT_LIGHT_PATH;
	RTG_Message (rtg_show.lighting == RT_LIGHT_PATH ? "Lighting: path traced" : "Lighting: classic, id's colormap");
    }
    else if (key == key_rtsplit)
    {
	// off, a fixed divider, a sweeping one
	if (!rtg_show.split)
	{
	    rtg_show.split = 1;
	    rtg_sweep = false;
	    RTG_Message ("Split: classic left, path traced right");
	}
	else if (!rtg_sweep)
	{
	    RTG_StartSweep ();
	    RTG_Message ("Split: sweeping");
	}
	else
	{
	    rtg_show.split = 0;
	    rtg_sweep = false;
	    RTG_Message ("Split: off");
	}
    }
    else if (key == key_rtshow)
    {
	rtg_show.show = (rtg_show.show + (gamekeydown[KEY_RSHIFT] ? RT_SHOW_COUNT - 1 : 1)) % RT_SHOW_COUNT;
	if (!rtg_show.split)
	    rtg_show.lighting = RT_LIGHT_PATH;
	RTG_Message (rtg_showtitles[rtg_show.show]);
    }
    else if (key == key_rtfilter)
    {
	if (!RT_PathFilters ())
	    RTG_Message ("Light filter: NRD denoises here");
	else
	{
	    rtg_show.filter = !rtg_show.filter;
	    RTG_Message (rtg_show.filter ? "Light filter: on" : "Light filter: off, the frames' average alone");
	}
    }
    else if (key == key_rtao)
    {
	if (rtg_show.ao > 0)
	{
	    rtg_aoon = rtg_show.ao;
	    rtg_show.ao = 0;
	    RTG_Message ("Fill occlusion: off");
	}
	else
	{
	    rtg_show.ao = rtg_aoon;
	    sprintf (buf, "Fill occlusion: on, %d%%", (int) (rtg_show.ao * 100 + 0.5f));
	    RTG_Message (buf);
	}
    }
    else
    {
	rtg_show.split = 1;
	rtg_sweep = false;
	rtg_show.divider = RTG_Clamp (rtg_show.divider + (key == key_rtsplitleft ? -RTG_DIVIDERSTEP : RTG_DIVIDERSTEP), 0, 1);
    }
    return true;
}

boolean RTG_ScriptCommand (int argc, char** argv, boolean run)
{
    double	v;
    int		show;

    if (argc != 2)
	return false;
    if (!strcmp (argv[0], "light"))
    {
	if (strcmp (argv[1], "classic") && strcmp (argv[1], "path"))
	    return false;
	if (!run)
	    return true;
	RTG_ShowcaseInit ();
	rtg_show.lighting = argv[1][0] == 'p' ? RT_LIGHT_PATH : RT_LIGHT_CLASSIC;
    }
    else if (!strcmp (argv[0], "split"))
    {
	if (strcmp (argv[1], "off") && strcmp (argv[1], "on") && strcmp (argv[1], "sweep")
	    && (!RTG_Number (argv[1], &v) || v < 0 || v > 1))
	    return false;
	if (!run)
	    return true;
	RTG_ShowcaseInit ();
	rtg_show.split = strcmp (argv[1], "off") != 0;
	rtg_sweep = false;
	if (!strcmp (argv[1], "sweep"))
	    RTG_StartSweep ();
	else if (RTG_Number (argv[1], &v))
	    rtg_show.divider = (float) v;
    }
    else if (!strcmp (argv[0], "show"))
    {
	show = RTG_ShowByName (argv[1]);
	if (show < 0)
	    return false;
	if (!run)
	    return true;
	RTG_ShowcaseInit ();
	rtg_show.show = show;
    }
    else if (!strcmp (argv[0], "voxels") || !strcmp (argv[0], "filter"))
    {
	if (strcmp (argv[1], "on") && strcmp (argv[1], "off"))
	    return false;
	if (!run)
	    return true;
	RTG_ShowcaseInit ();
	if (argv[0][0] == 'v')
	    rtg_show.voxels = argv[1][1] == 'n';
	else
	    rtg_show.filter = argv[1][1] == 'n';
    }
    else if (!strcmp (argv[0], "ao") || !strcmp (argv[0], "aorange"))
    {
	if (!RTG_Number (argv[1], &v) || (argv[0][2] ? v < 8 || v > 1024 : v < 0 || v > 1))
	    return false;
	if (!run)
	    return true;
	RTG_ShowcaseInit ();
	if (argv[0][2])
	    rtg_show.aorange = (float) v;
	else
	    rtg_show.ao = (float) v;
    }
    else
	return false;
    return true;
}


void RTG_LevelLoaded (void)
{
    if (!RTG_Traces ())
	return;
    if (!rtg_resources)
    {
	RTG_LoadResources ();
	RTG_LoadSprites ();
	rtg_resources = true;
    }
    RTG_CheckLevel ();
}

void RTG_Frame (boolean viewdrawn)
{
    static boolean	first = true;
    int			i, p;

    if (first)
    {
	first = false;
	p = M_CheckParm ("-rtcoverage");
	if (p)
	    RTG_Coverage (p);
    }

    if (!RTG_Traces ())
	return;
    RTG_ExportScreen ();
    RTG_ExportShowcase ();
    if (!viewdrawn)
    {
	RT_SetFrame (NULL);
	return;
    }

    RTG_LevelLoaded ();

    rtg_sectors = RTG_Alloc (rtg_sectors, numsectors * sizeof(*rtg_sectors));
    for (i = 0 ; i < numsectors ; i++)
    {
	rtg_sectors[i].floorheight = R_InterpFloor (&sectors[i]);
	rtg_sectors[i].ceilingheight = R_InterpCeiling (&sectors[i]);
	rtg_sectors[i].floorpic = sectors[i].floorpic;
	rtg_sectors[i].ceilingpic = sectors[i].ceilingpic;
	rtg_sectors[i].lightlevel = sectors[i].lightlevel;
	rtg_sectors[i].pad = 0;
    }

    rtg_sides = RTG_Alloc (rtg_sides, numsides * sizeof(*rtg_sides));
    for (i = 0 ; i < numsides ; i++)
    {
	rtg_sides[i].textureoffset = sides[i].textureoffset;
	rtg_sides[i].rowoffset = sides[i].rowoffset;
	rtg_sides[i].toptexture = sides[i].toptexture;
	rtg_sides[i].bottomtexture = sides[i].bottomtexture;
	rtg_sides[i].midtexture = sides[i].midtexture;
	rtg_sides[i].pad = 0;
    }

    rtg_translation = RTG_Alloc (rtg_translation, (numtextures + numflats) * sizeof(*rtg_translation));
    memcpy (rtg_translation, texturetranslation, numtextures * sizeof(*rtg_translation));
    memcpy (rtg_translation + numtextures, flattranslation, numflats * sizeof(*rtg_translation));

    rtg_frame.tic = gametic;
    RTG_ExportView (&rtg_frame.view, &players[displayplayer]);
    rtg_frame.sectors = rtg_sectors;
    rtg_frame.sides = rtg_sides;
    rtg_frame.texturetranslation = rtg_translation;
    rtg_frame.flattranslation = rtg_translation + numtextures;
    rtg_frame.screen = screens[0];
    rtg_frame.things = RTG_WorldOnly () ? NULL : RTG_ExportThings (&players[displayplayer]);
    RT_SetFrame (&rtg_frame);

    // A second into the level: doors and lights have settled into their first state.
    if (gamestate == GS_LEVEL && leveltime >= TICRATE && M_CheckParm ("-rtcalib"))
	RTG_Calibrate ();
}

boolean RTG_WorldOnly (void)
{
    static int	worldonly = -1;
    int		p;

    if (worldonly < 0)
    {
	p = M_CheckParm ("-rtcompare");
	worldonly = p && p < myargc - 1 && !strcmp (myargv[p + 1], "world");
    }
    return worldonly;
}

boolean RTG_SoftwareView (void)
{
    static int	compare = -1;

    if (compare < 0)
	compare = M_CheckParm ("-rtcompare") != 0;
    return !RTG_Traces () || compare;
}

boolean RTG_ModernView (void)
{
    static int	modern = -1;
    int		p;

    if (modern < 0)
    {
	p = M_CheckParm ("-rtview");
	modern = !M_CheckParm ("-rtcompare") && !(p && p < myargc - 1 && !strcmp (myargv[p + 1], "classic"));
    }
    return RTG_Traces () && modern;
}

#else

boolean RTG_Responder (event_t* ev)
{
    return false;
}

boolean RTG_ScriptCommand (int argc, char** argv, boolean run)
{
    return argc == 2;
}

void RTG_LevelLoaded (void)
{
}

void RTG_Frame (boolean viewdrawn)
{
}

boolean RTG_WorldOnly (void)
{
    return false;
}

boolean RTG_SoftwareView (void)
{
    return true;
}

boolean RTG_ModernView (void)
{
    return false;
}

#endif
