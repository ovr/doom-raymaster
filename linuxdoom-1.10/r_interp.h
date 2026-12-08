// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Frames between tics (r_frac, r_main.h) show things between where the last tic
// started and where it ended. P_Ticker keeps the start (the old* fields) before it
// runs a tic; a jump (spawn, teleport, load) snaps old to new. The software
// renderer and the GPU bridge ask here for positions at r_frac.

#ifndef __R_INTERP__
#define __R_INTERP__

#include "d_player.h"
#include "r_defs.h"

// P_Ticker skipped its tic (paused, menu): frames show the state as it is.
extern boolean	r_interpfrozen;

// P_Ticker, once the tic will run: what is now becomes the old state.
void R_InterpSaveTic (void);

// A jump, not a move: until the next tic the thing shows where it is.
void R_InterpSnapMobj (mobj_t* mo);
void R_InterpSnapPlayer (player_t* player);	// viewz and psprites
void R_InterpSnapSector (sector_t* sector);

// At r_frac. Whatever moved more than 64 units in the tic shows where it is.
void R_InterpMobj (mobj_t* mo, fixed_t* x, fixed_t* y, fixed_t* z, angle_t* angle);
void R_InterpPSprite (pspdef_t* psp, fixed_t* sx, fixed_t* sy);
fixed_t R_InterpFloor (sector_t* sector);
fixed_t R_InterpCeiling (sector_t* sector);

// The eye of a player: the mobj's x and y, viewz, and the angle; the console
// player's angle turns at frame rate with the mouse (G_FrameViewAngle).
void R_InterpView (player_t* player, fixed_t* x, fixed_t* y, fixed_t* z, angle_t* angle);

// Around R_RenderPlayerView: every sector's heights at r_frac, then back. The
// NetUpdate calls inside only build ticcmds, so no game code sees them.
void R_InterpSectorsBegin (void);
void R_InterpSectorsEnd (void);

#endif
