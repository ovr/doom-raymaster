// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The test harness: repeatable runs (-fixedfps), frame captures (-capture,
// -captureat, -captureexit), a hash of the game state per tic (-statehash),
// a placed player (-camera), -notarget and -screenblocks. AGENTS.md lists them.

#ifndef __D_HARNESS__
#define __D_HARNESS__

#include "doomtype.h"

// -fixedfps is on: the virtual clock runs and window input is dropped.
extern boolean	harness_fixedfps;

// -camera's pitch in degrees as given, kept for freelook; nothing reads it yet.
extern double	harness_camerapitch;

// Once the config is loaded, before R_Init and M_Init.
void D_HarnessInit (void);

// After each presented frame: the captures that fall due on it.
void D_HarnessFrame (void);

// After P_SetupLevel: -camera and -notarget.
void D_HarnessLevelLoaded (void);

// At the end of every G_Ticker: a -statehash line while in a level.
void D_HarnessTic (void);

// Before the config is written: -screenblocks lasts one run.
void D_HarnessRestoreDefaults (void);

#endif
