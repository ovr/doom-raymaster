// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The sprite side of the Vulkan renderer's bridge: patches and frames once, then every frame
// the mobjs of each sector's thing list (R_AddSprites' set) and the weapon as R_DrawPSprite
// projects it. rt_sprites.h.

#include <stdlib.h>
#include <string.h>

#include "doomdef.h"
#include "doomstat.h"
#include "i_system.h"
#include "m_swap.h"
#include "p_local.h"
#include "r_draw.h"
#include "r_interp.h"
#include "r_local.h"
#include "w_wad.h"
#include "z_zone.h"

#ifdef DOOM_RT

#include "rt_game.h"
#include "rt_sprites.h"

#define RTG_BASEYCENTER	100	// r_things.c's BASEYCENTER

static int*		rtg_framebase;	// per sprite: its first frame in rt_sprites_t::frames
static int		rtg_numframes;
static rt_thing_t*	rtg_things;
static int		rtg_maxthings;
static rt_things_t	rtg_set;


static void* RTG_Grow (void* p, size_t bytes)
{
    p = realloc (p, bytes ? bytes : 1);
    if (!p)
	I_Error ("RTG_Grow: out of memory (%u bytes)", (unsigned) bytes);
    return p;
}

// The posts of a patch, as R_DrawMaskedColumn would draw them; bad offsets end a column.
static void RTG_Patch (const byte* lump, int size, int width, int height, byte* out)
{
    const patch_t*	patch = (const patch_t *) lump;
    int			x, n, y, ofs, length;

    memset (out, 0, width * height * 2);
    for (x = 0 ; x < width ; x++)
    {
	ofs = LONG(patch->columnofs[x]);
	while (ofs >= 0 && ofs + 3 < size && lump[ofs] != 0xff)
	{
	    length = lump[ofs + 1];
	    for (n = 0 ; n < length && ofs + 3 + n < size ; n++)
	    {
		y = lump[ofs] + n;
		if (y < height)
		{
		    out[(y * width + x) * 2] = lump[ofs + 3 + n];
		    out[(y * width + x) * 2 + 1] = 255;
		}
	    }
	    ofs += length + 4;
	}
    }
}

void RTG_LoadSprites (void)
{
    rt_sprites_t	s;
    rt_sprite_lump_t*	lumps;
    rt_sprite_frame_t*	frames;
    spriteframe_t*	sf;
    patch_t*		patch;
    char		(*names)[4];
    int			i, j, r, n, size;

    lumps = RTG_Grow (NULL, numspritelumps * sizeof(*lumps));
    memset (lumps, 0, numspritelumps * sizeof(*lumps));
    for (i = 0 ; i < numspritelumps ; i++)
    {
	size = W_LumpLength (firstspritelump + i);
	if (size < 8)
	    continue;
	patch = W_CacheLumpNum (firstspritelump + i, PU_CACHE);
	lumps[i].width = SHORT(patch->width);
	lumps[i].height = SHORT(patch->height);
	lumps[i].leftoffset = SHORT(patch->leftoffset);
	lumps[i].topoffset = SHORT(patch->topoffset);
	if (lumps[i].width <= 0 || lumps[i].height <= 0 || size < 8 + 4 * lumps[i].width)
	{
	    lumps[i].width = lumps[i].height = 0;
	    continue;
	}
	lumps[i].pixels = RTG_Grow (NULL, lumps[i].width * lumps[i].height * 2);
	RTG_Patch ((byte *) patch, size, lumps[i].width, lumps[i].height, (byte *) lumps[i].pixels);
    }

    rtg_framebase = RTG_Grow (rtg_framebase, numsprites * sizeof(*rtg_framebase));
    for (i = n = 0 ; i < numsprites ; i++)
    {
	rtg_framebase[i] = n;
	n += sprites[i].numframes;
    }
    frames = RTG_Grow (NULL, n * sizeof(*frames));
    for (i = n = 0 ; i < numsprites ; i++)
    {
	for (j = 0 ; j < sprites[i].numframes ; j++, n++)
	{
	    sf = &sprites[i].spriteframes[j];
	    frames[n].rotate = sf->rotate;
	    for (r = 0 ; r < 8 ; r++)
	    {
		frames[n].lump[r] = sf->lump[r];
		frames[n].flip[r] = sf->flip[r];
	    }
	}
    }

    names = RTG_Grow (NULL, numsprites * sizeof(*names));
    for (i = 0 ; i < numsprites ; i++)
	memcpy (names[i], sprnames[i], 4);

    s.numlumps = numspritelumps;
    s.numframes = n;
    s.lumps = lumps;
    s.frames = frames;
    s.translations = translationtables;
    s.numsprites = numsprites;
    s.spritenames = (const char (*)[4]) names;
    s.firstframe = rtg_framebase;
    RT_LoadSprites (&s);
    rtg_numframes = n;

    for (i = 0 ; i < numspritelumps ; i++)
	free ((void *) lumps[i].pixels);
    free (lumps);
    free (frames);
    free (names);
}


static int RTG_Colormap (lighttable_t* map)
{
    return (int) ((map - colormaps) / 256);
}

// R_DrawPSprite's vissprite, drawn when lump is not -1.
static void RTG_ExportPSprite (player_t* player, pspdef_t* psp, rt_psprite_t* out)
{
    spriteframe_t*	sprframe;
    fixed_t		tx, sx, sy, cxfrac, scale, iscale;
    int			lump, x1, x2, lightnum, width, shift;
    boolean		flip;

    // R_ExecuteSetViewSize's values, at high detail in the modern view: low detail means nothing there.
    shift = RTG_ModernView () ? 0 : detailshift;
    width = scaledviewwidth >> shift;
    cxfrac = (width / 2) << FRACBITS;
    scale = FRACUNIT * width / SCREENWIDTH;
    iscale = FRACUNIT * SCREENWIDTH / width;

    out->lump = -1;
    if (!psp->state || viewangleoffset)
	return;
    if ((unsigned) psp->state->sprite >= (unsigned) numsprites
	|| (psp->state->frame & FF_FRAMEMASK) >= sprites[psp->state->sprite].numframes)
	return;

    R_InterpPSprite (psp, &sx, &sy);
    sprframe = &sprites[psp->state->sprite].spriteframes[psp->state->frame & FF_FRAMEMASK];
    lump = sprframe->lump[0];
    flip = (boolean) sprframe->flip[0];

    tx = sx - 160*FRACUNIT - spriteoffset[lump];
    x1 = (cxfrac + FixedMul (tx, scale)) >> FRACBITS;
    if (x1 > width)
	return;
    tx += spritewidth[lump];
    x2 = ((cxfrac + FixedMul (tx, scale)) >> FRACBITS) - 1;
    if (x2 < 0)
	return;

    out->lump = lump;
    out->x1 = x1;
    out->x2 = x2 >= width ? width - 1 : x2;
    out->texturemid = (RTG_BASEYCENTER << FRACBITS) + FRACUNIT/2 - (sy - spritetopoffset[lump]);
    out->scale = scale << shift;
    out->xiscale = flip ? -iscale : iscale;
    out->startfrac = flip ? spritewidth[lump] - 1 : 0;

    if (player->powers[pw_invisibility] > 4*32 || player->powers[pw_invisibility] & 8)
	out->colormap = -1;
    // The player's own values, which R_SetupFrame copies: the modern view does not run it.
    else if (player->fixedcolormap)
	out->colormap = player->fixedcolormap;
    else if (psp->state->frame & FF_FULLBRIGHT)
	out->colormap = 0;
    else
    {
	lightnum = (player->mo->subsector->sector->lightlevel >> LIGHTSEGSHIFT) + player->extralight;
	lightnum = lightnum < 0 ? 0 : lightnum >= LIGHTLEVELS ? LIGHTLEVELS - 1 : lightnum;
	out->colormap = RTG_Colormap (scalelight[lightnum][MAXLIGHTSCALE - 1]);
    }
}

const rt_things_t* RTG_ExportThings (player_t* player)
{
    mobj_t*	thing;
    rt_thing_t*	t;
    fixed_t	x, y, z;
    angle_t	angle;
    int		i, n;

    n = 0;
    for (i = 0 ; i < numsectors ; i++)
    {
	for (thing = sectors[i].thinglist ; thing ; thing = thing->snext)
	{
	    // The viewer's own mobj: the software view finds it behind MINZ.
	    if (thing == player->mo)
		continue;
	    if ((unsigned) thing->sprite >= (unsigned) numsprites
		|| (thing->frame & FF_FRAMEMASK) >= sprites[thing->sprite].numframes)
		continue;
	    if (n == rtg_maxthings)
	    {
		rtg_maxthings = rtg_maxthings ? rtg_maxthings * 2 : 256;
		rtg_things = RTG_Grow (rtg_things, rtg_maxthings * sizeof(*rtg_things));
	    }
	    R_InterpMobj (thing, &x, &y, &z, &angle);
	    t = &rtg_things[n++];
	    t->x = x;
	    t->y = y;
	    t->z = z;
	    t->angle = angle;
	    t->frame = rtg_framebase[thing->sprite] + (thing->frame & FF_FRAMEMASK);
	    t->sector = i;
	    t->flags = ((thing->frame & FF_FULLBRIGHT) ? RT_THING_FULLBRIGHT : 0)
		| ((thing->flags & MF_SHADOW) ? RT_THING_SHADOW : 0)
		| (int) ((thing->flags & MF_TRANSLATION) >> MF_TRANSSHIFT) * RT_THING_TRANSLATION;
	    // The address: a mobj freed and another made there only loses one frame's motion.
	    t->id = (int32_t) (intptr_t) thing;
	}
    }

    rtg_set.numthings = n;
    rtg_set.things = rtg_things;
    for (i = 0 ; i < 2 ; i++)
	RTG_ExportPSprite (player, &player->psprites[i], &rtg_set.psprites[i]);
    return &rtg_set;
}

// The types on the map, what they drop or spawn, and the states their chains reach: every
// frame the level can show without a cheat or a savegame from elsewhere.
void RTG_LevelFrames (void)
{
    static const mobjtype_t	spitted[] = { MT_TROOP, MT_SERGEANT, MT_SHADOWS, MT_PAIN, MT_HEAD,
					      MT_VILE, MT_UNDEAD, MT_BABY, MT_FATSO, MT_KNIGHT, MT_BRUISER };
    static boolean	types[NUMMOBJTYPES];
    static boolean	seen[NUMSTATES];
    static byte*	marked;
    static int32_t*	list;
    thinker_t*		th;
    mobjinfo_t*		info;
    statenum_t		start[10];
    int			i, j, s, n, frame;

    if (!rtg_numframes)
	return;
    memset (types, 0, sizeof(types));
    memset (seen, 0, sizeof(seen));
    for (th = thinkercap.next ; th != &thinkercap ; th = th->next)
	if (th->function.acp1 == (actionf_p1) P_MobjThinker)
	    types[((mobj_t *) th)->type] = true;
    types[MT_PLAYER] = true;
    if (types[MT_BOSSSPIT])
	for (i = 0 ; i < (int) (sizeof(spitted) / sizeof(spitted[0])) ; i++)
	    types[spitted[i]] = true;
    types[MT_CLIP] |= types[MT_POSSESSED] || types[MT_WOLFSS];
    types[MT_SHOTGUN] |= types[MT_SHOTGUY];
    types[MT_CHAINGUN] |= types[MT_CHAINGUY];
    types[MT_SKULL] |= types[MT_PAIN];

    marked = RTG_Grow (marked, rtg_numframes);
    list = RTG_Grow (list, rtg_numframes * sizeof(*list));
    memset (marked, 0, rtg_numframes);
    n = 0;
    for (i = 0 ; i < NUMMOBJTYPES ; i++)
    {
	if (!types[i])
	    continue;
	info = &mobjinfo[i];
	start[0] = info->spawnstate;
	start[1] = info->seestate;
	start[2] = info->painstate;
	start[3] = info->meleestate;
	start[4] = info->missilestate;
	start[5] = info->deathstate;
	start[6] = info->xdeathstate;
	start[7] = info->raisestate;
	start[8] = S_GIBS;	// a crushed body
	start[9] = i == MT_VILE ? S_VILE_HEAL1 : S_NULL;	// entered by A_VileChase, in no chain
	for (j = 0 ; j < 10 ; j++)
	    for (s = start[j] ; s > S_NULL && s < NUMSTATES && !seen[s] ; s = states[s].nextstate)
	    {
		seen[s] = true;
		frame = states[s].frame & FF_FRAMEMASK;
		if (states[s].sprite >= numsprites || frame >= sprites[states[s].sprite].numframes)
		    continue;
		frame += rtg_framebase[states[s].sprite];
		if (!marked[frame])
		{
		    marked[frame] = 1;
		    list[n++] = frame;
		}
	    }
    }
    RT_SetLevelFrames (list, n);
}

#endif
