// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Things, the weapon and the sprite patches for the Vulkan renderer (rt_sprites.c), as
// rt_game.c hands them over. DOOM_RT builds only.

#ifndef __RT_SPRITES__
#define __RT_SPRITES__

#include "d_player.h"
#include "rt_api.h"

// Once, with the textures: every sprite patch, the sprite frames, the translation tables.
void RTG_LoadSprites (void);

// After a new level: the frames its things can show, for RT_SetLevelFrames.
void RTG_LevelFrames (void);

// The mobjs the software view would project for this player, and its weapon, at r_frac.
const rt_things_t* RTG_ExportThings (player_t* player);

#endif
