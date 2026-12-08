// Emacs style mode select   -*- C++ -*-
//-----------------------------------------------------------------------------
//
// $Id:$
//
// Copyright (C) 1993-1996 by id Software, Inc.
// Copyright (C) 2026 Dmitry Patsura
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
// $Log:$
//
// DESCRIPTION:
//	System interface: time, memory, quit and errors, on Windows.
//
//-----------------------------------------------------------------------------

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdarg.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>

#include "doomdef.h"
#include "m_fixed.h"
#include "m_misc.h"
#include "i_video.h"
#include "i_sound.h"

#include "d_net.h"
#include "g_game.h"
#include "d_harness.h"

#include "i_system.h"


// The DOS game had 6 MB; 64-bit structs and big PWADs need more.
int	mb_used = 32;


void
I_Tactile
( int	on,
  int	off,
  int	total )
{
  // UNUSED.
  on = off = total = 0;
}

ticcmd_t	emptycmd;
ticcmd_t*	I_BaseTiccmd(void)
{
    return &emptycmd;
}


int  I_GetHeapSize (void)
{
    return mb_used*1024*1024;
}

byte* I_ZoneBase (int*	size)
{
    *size = mb_used*1024*1024;
    return (byte *) malloc (*size);
}



// -fixedfps: the virtual clock, in units of 1/(1000*fixedfps) s, so that
// both a frame (1000 units) and a millisecond of I_Sleep (fixedfps units) are exact.
static int	fixedfps;
static int64_t	virtualclock;

void I_SetFixedFPS (int fps)
{
    fixedfps = fps;
    virtualclock = 0;
}

void I_AdvanceFrameTime (void)
{
    if (fixedfps)
	virtualclock += 1000;
}

int64_t I_GetTimeFixed (void)
{
    static LARGE_INTEGER	freq;
    static LARGE_INTEGER	base;
    LARGE_INTEGER		now;
    int64_t			ticks;

    if (fixedfps)
	return virtualclock * TICRATE * FRACUNIT / (1000 * (int64_t) fixedfps);

    if (!freq.QuadPart)
    {
	QueryPerformanceFrequency (&freq);
	QueryPerformanceCounter (&base);
    }
    QueryPerformanceCounter (&now);

    // Whole seconds apart, or counter * 35 * 65536 overflows after days.
    ticks = now.QuadPart - base.QuadPart;
    return ticks / freq.QuadPart * TICRATE * FRACUNIT
	+ ticks % freq.QuadPart * TICRATE * FRACUNIT / freq.QuadPart;
}

int  I_GetTime (void)
{
    return (int) (I_GetTimeFixed () >> FRACBITS);
}

void I_Sleep (int ms)
{
    if (fixedfps)
	virtualclock += (int64_t) ms * fixedfps;
    else
	Sleep (ms);
}

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION	0x00000002
#endif

void I_LimitFrameRate (int fps)
{
    static HANDLE		timer;
    static LARGE_INTEGER	freq;
    static int64_t		next;	// counter value the next frame may start at
    LARGE_INTEGER		now;
    LARGE_INTEGER		due;
    int64_t			period;

    if (fixedfps || fps <= 0)
    {
	next = 0;
	return;
    }
    if (!timer)
    {
	QueryPerformanceFrequency (&freq);
	// High resolution since Windows 10 1803; an older one gets the plain timer.
	timer = CreateWaitableTimerExW (NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
	if (!timer)
	    timer = CreateWaitableTimerW (NULL, TRUE, NULL);
	if (!timer)
	    return;
    }

    period = freq.QuadPart / fps;
    QueryPerformanceCounter (&now);
    if (next && now.QuadPart < next)
    {
	due.QuadPart = -((next - now.QuadPart) * 10000000 / freq.QuadPart);
	if (due.QuadPart < 0 && SetWaitableTimer (timer, &due, 0, NULL, NULL, FALSE))
	    WaitForSingleObject (timer, INFINITE);
	next += period;
    }
    else if (next && now.QuadPart - next < period)
	next += period;
    else
	next = now.QuadPart + period;
}



//
// I_Init
//
void I_Init (void)
{
    // Sleep(1) sleeps 1 ms, not a 15.6 ms scheduler quantum.
    timeBeginPeriod (1);
    I_GetTime ();
    I_InitSound();
}

//
// I_Quit
//
void I_Quit (void)
{
    D_HarnessQuit ();
    D_QuitNetGame ();
    I_ShutdownSound();
    I_ShutdownMusic();
    M_SaveDefaults ();
    I_ShutdownGraphics();
    exit(0);
}

void I_WaitVBL(int count)
{
    Sleep (count * 1000 / 70);
}

void I_BeginRead(void)
{
}

void I_EndRead(void)
{
}

byte*	I_AllocLow(int length)
{
    byte*	mem;

    mem = (byte *)malloc (length);
    memset (mem,0,length);
    return mem;
}


//
// I_Error
//
extern boolean demorecording;
extern boolean timingdemo;

// A message box for a game started from the desktop or a console, not for a run whose output
// goes to a file or a pipe: scripts and the harness wait for the exit, not for a click.
static boolean I_ErrorBox (void)
{
    DWORD	type;

    type = GetFileType (GetStdHandle (STD_ERROR_HANDLE));
    return !timingdemo && type != FILE_TYPE_DISK && type != FILE_TYPE_PIPE;
}

void I_Error (char *error, ...)
{
    va_list	argptr;
    char	text[1024];

    // Message first.
    va_start (argptr,error);
    vsnprintf (text, sizeof(text), error, argptr);
    va_end (argptr);
    fprintf (stderr, "Error: %s\n", text);

    fflush( stderr );

    // Shutdown. Here might be other errors.
    if (demorecording)
	G_CheckDemoStatus();

    D_QuitNetGame ();
    I_ShutdownSound ();
    I_ShutdownGraphics();

    if (I_ErrorBox ())
	MessageBoxA (NULL, text, "DOOM", MB_OK | MB_ICONERROR);
    exit(-1);
}
