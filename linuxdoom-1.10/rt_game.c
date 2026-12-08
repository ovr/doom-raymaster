// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The bridge from the game to the Vulkan renderer: rt_game.h, rt_api.h.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#include "g_game.h"
#include "rt_game.h"

// The config's aspect_correct: id's pixels 1.2 times taller than wide, as a 4:3 CRT showed them.
int		aspect_correct = 1;

#ifdef DOOM_RT

#include "rt_api.h"
#include "rt_sprites.h"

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
    int			i, col, lump, len, mask;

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
    RT_LoadResources (&r);

    for (i = 0 ; i < numtextures ; i++)
    {
	free ((void *) tex[i].columns);
	free ((void *) tex[i].composite);
    }
    free (tex);
    free (flats);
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
    rt_screen_t		screen;
    int			lump;

    if (borderflat == -2)
    {
	// R_FillBackScreen's flat.
	lump = W_CheckNumForName (gamemode == commercial ? "GRNROCK" : "FLOOR7_2");
	borderflat = lump >= firstflat && lump < firstflat + numflats ? lump - firstflat : -1;
    }
    screen.pitch = lookpitch;
    screen.aspectcorrect = aspect_correct != 0;
    screen.statusbar = gamestate == GS_LEVEL && (viewheight != SCREENHEIGHT || automapactive);
    screen.bordered = gamestate == GS_LEVEL && !automapactive && scaledviewwidth != SCREENWIDTH;
    screen.borderflat = borderflat;
    RT_SetScreen (&screen);
}

void RTG_LevelLoaded (void)
{
    if (!RT_Active ())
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

    if (!RT_Active ())
	return;
    RTG_ExportScreen ();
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
    return !RT_Active () || compare;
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
    return RT_Active () && modern;
}

#else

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
