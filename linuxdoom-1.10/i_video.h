// Emacs style mode select   -*- C++ -*- 
//-----------------------------------------------------------------------------
//
// $Id:$
//
// Copyright (C) 1993-1996 by id Software, Inc.
//
// This source is available for distribution and/or modification
// only under the terms of the DOOM Source Code License as
// published by id Software. All rights reserved.
//
// The source is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// FITNESS FOR A PARTICULAR PURPOSE. See the DOOM Source Code License
// for more details.
//
// DESCRIPTION:
//	System specific interface stuff.
//
//-----------------------------------------------------------------------------


#ifndef __I_VIDEO__
#define __I_VIDEO__


#include "doomtype.h"

#ifdef __GNUG__
#pragma interface
#endif


// Called by D_DoomMain,
// determines the hardware configuration
// and sets up the video mode
void I_InitGraphics (void);


void I_ShutdownGraphics(void);

// Takes full 8 bit values.
void I_SetPalette (byte* palette);

void I_UpdateNoBlit (void);
void I_FinishUpdate (void);

// Wait for vertical retrace or pause a bit.
void I_WaitVBL(int count);

void I_ReadScreen (byte* scr);

// The screen melt with rt, which melts on the GPU at the render size: the start screen
// (end false) and the end screen are kept as composed; every melt frame passes f_wipe.c's
// column offsets before M_Drawer, and NULL after the last.
void I_WipeScreen (boolean end);
void I_MeltFrame (const int* columns);

// The script's window command: borderless fullscreen (toggled, as Alt+Enter), or a client size.
void I_SetWindow (boolean fullscreen, int width, int height);

// True when Vulkan draws: then the view (classic or modern) and its render size.
boolean I_GetView (int *modern, int *width, int *height);

// The presented frame in its palette, gamma applied, as a PNG file: 320x200, or with the
// modern rt view the render size. Returns 0 when the file can't be written.
int I_CaptureFrame (const char* path);

// 8-bit RGB rows without padding (i_png.c).
int I_WritePNG (const char* path, int width, int height, const byte* rgb);

void I_BeginRead (void);
void I_EndRead (void);



#endif
//-----------------------------------------------------------------------------
//
// $Log:$
//
//-----------------------------------------------------------------------------
