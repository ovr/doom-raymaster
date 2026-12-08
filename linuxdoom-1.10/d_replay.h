// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The crash replay: the ticcmds since the last G_InitNew are kept in memory as a demo
// (version 111, long tics) with the view per tic. When the renderer stops after a GPU
// crash they are written beside its report, with the command line that plays them back.

#ifndef __D_REPLAY__
#define __D_REPLAY__

#include "d_ticcmd.h"

// In G_InitNew: a new recording, from the game's options as they are now.
void D_ReplayStart (int skill, int episode, int map);

// The title loop: nothing to replay.
void D_ReplayStop (void);

// The game changed outside the ticcmds (a savegame, a cheat): the replay won't match.
void D_ReplayTaint (const char *why);

// In G_Ticker, once per player in the game, once the ticcmd is final.
void D_ReplayTiccmd (const ticcmd_t *cmd);

// At the end of G_Ticker: the view of the tic; under -viewlog the logged pitch is put back.
void D_ReplayTicEnd (void);

// After the renderer wrote report (rtcrash-<stamp>.txt): the .lmp, the .view.txt and the
// replay command line, printed and added to the report.
void D_ReplayCrash (const char *report);

#endif
