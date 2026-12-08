// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Interpolation between the start and the end of the last tic (r_interp.h).

#include <stdlib.h>

#include "doomstat.h"
#include "i_system.h"
#include "p_local.h"
#include "r_local.h"
#include "r_state.h"
#include "r_interp.h"
#include "g_game.h"

#define MAXSTEP		(64*FRACUNIT)

boolean		r_interpfrozen;

// gametic when a player's view was snapped at a spawn or a load: the viewz the
// next tic starts from is then stale (P_SetupLevel's 1, a reborn's 0).
static int	viewsnaptic[MAXPLAYERS];

static fixed_t*	savedheights;
static int	savedcount;
static boolean	swapped;


static boolean Jumped (fixed_t old, fixed_t cur)
{
    return llabs ((int64_t) cur - old) > MAXSTEP;
}

static fixed_t Lerp (fixed_t old, fixed_t cur)
{
    if (r_frac >= FRACUNIT || Jumped (old, cur))
	return cur;
    return old + FixedMul (cur - old, r_frac);
}

void R_InterpSnapMobj (mobj_t* mo)
{
    mo->oldx = mo->x;
    mo->oldy = mo->y;
    mo->oldz = mo->z;
    mo->oldangle = mo->angle;
    if (mo->player)
	mo->player->oldviewz = mo->player->viewz;
}

void R_InterpSnapPlayer (player_t* player)
{
    int		i;

    player->oldviewz = player->viewz;
    for (i = 0 ; i < NUMPSPRITES ; i++)
    {
	player->psprites[i].oldsx = player->psprites[i].sx;
	player->psprites[i].oldsy = player->psprites[i].sy;
    }
    viewsnaptic[player - players] = gametic;
}

void R_InterpSnapSector (sector_t* sector)
{
    sector->oldfloorheight = sector->floorheight;
    sector->oldceilingheight = sector->ceilingheight;
}

void R_InterpSaveTic (void)
{
    thinker_t*	th;
    player_t*	player;
    int		i;
    int		j;

    for (th = thinkercap.next ; th != &thinkercap ; th = th->next)
	if (th->function.acp1 == (actionf_p1) P_MobjThinker)
	    R_InterpSnapMobj ((mobj_t *) th);

    for (i = 0 ; i < MAXPLAYERS ; i++)
    {
	if (!playeringame[i])
	    continue;
	player = &players[i];
	player->oldviewz = player->viewz;
	for (j = 0 ; j < NUMPSPRITES ; j++)
	{
	    player->psprites[j].oldsx = player->psprites[j].sx;
	    player->psprites[j].oldsy = player->psprites[j].sy;
	}
    }

    for (i = 0 ; i < numsectors ; i++)
	R_InterpSnapSector (&sectors[i]);
}

void R_InterpMobj (mobj_t* mo, fixed_t* x, fixed_t* y, fixed_t* z, angle_t* angle)
{
    if (r_frac >= FRACUNIT
	|| Jumped (mo->oldx, mo->x) || Jumped (mo->oldy, mo->y) || Jumped (mo->oldz, mo->z))
    {
	*x = mo->x;
	*y = mo->y;
	*z = mo->z;
    }
    else
    {
	*x = mo->oldx + FixedMul (mo->x - mo->oldx, r_frac);
	*y = mo->oldy + FixedMul (mo->y - mo->oldy, r_frac);
	*z = mo->oldz + FixedMul (mo->z - mo->oldz, r_frac);
    }

    // The difference as signed: the short way round.
    if (angle)
	*angle = r_frac >= FRACUNIT ? mo->angle
	    : mo->oldangle + (angle_t) FixedMul ((int) (mo->angle - mo->oldangle), r_frac);
}

void R_InterpView (player_t* player, fixed_t* x, fixed_t* y, fixed_t* z, angle_t* angle)
{
    fixed_t	mz;

    R_InterpMobj (player->mo, x, y, &mz, angle);
    G_FrameViewAngle (player, angle);
    if (viewsnaptic[player - players] >= gametic - 1)
	*z = player->viewz;
    else
	*z = Lerp (player->oldviewz, player->viewz);
}

void R_InterpPSprite (pspdef_t* psp, fixed_t* sx, fixed_t* sy)
{
    if (r_frac >= FRACUNIT || Jumped (psp->oldsx, psp->sx) || Jumped (psp->oldsy, psp->sy))
    {
	*sx = psp->sx;
	*sy = psp->sy;
	return;
    }
    *sx = psp->oldsx + FixedMul (psp->sx - psp->oldsx, r_frac);
    *sy = psp->oldsy + FixedMul (psp->sy - psp->oldsy, r_frac);
}

fixed_t R_InterpFloor (sector_t* sector)
{
    return Lerp (sector->oldfloorheight, sector->floorheight);
}

fixed_t R_InterpCeiling (sector_t* sector)
{
    return Lerp (sector->oldceilingheight, sector->ceilingheight);
}

void R_InterpSectorsBegin (void)
{
    sector_t*	sector;
    int		i;

    swapped = false;
    if (r_frac >= FRACUNIT)
	return;
    if (savedcount < numsectors)
    {
	savedheights = realloc (savedheights, numsectors * 2 * sizeof(*savedheights));
	if (!savedheights)
	    I_Error ("R_InterpSectorsBegin: no memory for %d sectors", numsectors);
	savedcount = numsectors;
    }

    for (i = 0, sector = sectors ; i < numsectors ; i++, sector++)
    {
	savedheights[i*2] = sector->floorheight;
	savedheights[i*2+1] = sector->ceilingheight;
	sector->floorheight = R_InterpFloor (sector);
	sector->ceilingheight = R_InterpCeiling (sector);
    }
    swapped = true;
}

void R_InterpSectorsEnd (void)
{
    sector_t*	sector;
    int		i;

    if (!swapped)
	return;
    for (i = 0, sector = sectors ; i < numsectors ; i++, sector++)
    {
	sector->floorheight = savedheights[i*2];
	sector->ceilingheight = savedheights[i*2+1];
    }
    swapped = false;
}
