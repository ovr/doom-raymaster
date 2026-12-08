// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The test harness: repeatable runs (-fixedfps), frame captures (-capture,
// -captureat, -captureexit), a hash of the game state per tic (-statehash),
// a placed player (-camera), -notarget, -screenblocks, -hud and scripted input
// (-script). AGENTS.md lists them.

#ifndef __D_HARNESS__
#define __D_HARNESS__

#include "doomtype.h"

// -fixedfps is on: the virtual clock runs and window input is dropped.
extern boolean	harness_fixedfps;

// Set while the script posts an event: D_PostEvent keeps it under -fixedfps.
extern boolean	harness_scriptinput;

// -hud 0 clears it: no HU messages drawn.
extern boolean	harness_hudmessages;

// -camera's pitch in degrees as given; placing the camera puts it in lookpitch.
extern double	harness_camerapitch;

// Once the config is loaded, before R_Init and M_Init.
void D_HarnessInit (void);

// At the start of every frame of D_DoomLoop: the script commands due.
void D_HarnessFrameStart (void);

// After each presented frame: the captures that fall due on it, the script's quit.
void D_HarnessFrame (void);

// Before the frame is drawn: D_HarnessFrame will capture it.
boolean D_HarnessCaptureDue (void);

// After P_SetupLevel: -camera and -notarget.
void D_HarnessLevelLoaded (void);

// At the end of every G_Ticker: a -statehash line while in a level.
void D_HarnessTic (void);

// In I_Quit: under -fixedfps the count of frames presented and tics run.
void D_HarnessQuit (void);

// Before the config is written: -screenblocks lasts one run.
void D_HarnessRestoreDefaults (void);

#endif
