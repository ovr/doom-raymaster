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
//	System interface: time, memory, quit and errors, on SDL3.
//
//-----------------------------------------------------------------------------

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdarg.h>

#ifdef _WIN32
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

#include "doomdef.h"
#include "m_fixed.h"
#include "m_misc.h"
#include "i_video.h"
#include "i_sound.h"

#include "d_net.h"
#include "g_game.h"
#include "d_harness.h"

#include "i_system.h"

// After the game's headers: SDL's stdbool.h would break doomtype.h's boolean.
#include <SDL3/SDL.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

// The browser's next frame: its vsync, and the page's events run meanwhile; node has none. A
// hidden tab has no frames: the game waits here until it shows again (Module.runHidden: tests
// in a background tab, 100 ms a frame) and gets back the ms it has spent hidden so far.
EM_ASYNC_JS(double, I_WebFrame, (void), {
    if (typeof requestAnimationFrame != 'function')
    {
	await new Promise((resolve) => setTimeout(resolve, 0));
	return 0;
    }
    // For the page's frame graph: this frame's work ended here, its wait begins.
    let begun = performance.now();
    if (document.hidden && !Module.runHidden)
    {
	const since = performance.now();
	begun = 0;
	await new Promise((resolve) => {
	    const shown = () => {
		if (document.hidden)
		    return;
		document.removeEventListener('visibilitychange', shown);
		resolve();
	    };
	    document.addEventListener('visibilitychange', shown);
	});
	Module.hiddenMs = (Module.hiddenMs || 0) + performance.now() - since;
    }
    await new Promise((resolve) => {
	const timer = setTimeout(resolve, 100);
	requestAnimationFrame(() => { clearTimeout(timer); resolve(); });
    });
    if (Module.frameTimed)
	Module.frameTimed(begun, performance.now());
    return Module.hiddenMs || 0;
});

EM_JS(int, I_WebHidden, (void), {
    return typeof document == 'object' && document.hidden && !Module.runHidden ? 1 : 0;
});

// The time the tab was hidden is not the game's: the clock stands still for it.
static double	web_hidden_ms;
#endif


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
    static uint64_t	freq;
    static uint64_t	base;
    int64_t		ticks;

    if (fixedfps)
	return virtualclock * TICRATE * FRACUNIT / (1000 * (int64_t) fixedfps);

    if (!freq)
    {
	freq = SDL_GetPerformanceFrequency ();
	base = SDL_GetPerformanceCounter ();
    }

    // Whole seconds apart, or counter * 35 * 65536 overflows after days.
    ticks = (int64_t) (SDL_GetPerformanceCounter () - base);
#ifdef __EMSCRIPTEN__
    ticks -= (int64_t) (web_hidden_ms * (double) freq / 1000.0);
#endif
    return ticks / (int64_t) freq * TICRATE * FRACUNIT
	+ ticks % (int64_t) freq * TICRATE * FRACUNIT / (int64_t) freq;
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
    {
#ifdef __EMSCRIPTEN__
	// Capped frames wait here, not for the browser's frame.
	if (I_WebHidden ())
	    web_hidden_ms = I_WebFrame ();
#endif
	SDL_Delay (ms);
    }
}

void I_LimitFrameRate (int fps)
{
    static uint64_t	freq;
    static int64_t	next;	// counter value the next frame may start at
    int64_t		now;
    int64_t		period;

#ifdef __EMSCRIPTEN__
    // Every frame, presented or not: a loop that never waits would freeze the page.
    if (!fixedfps)
	web_hidden_ms = I_WebFrame ();
#endif
    if (fixedfps || fps <= 0)
    {
	next = 0;
	return;
    }
    if (!freq)
	freq = SDL_GetPerformanceFrequency ();

    period = (int64_t) freq / fps;
    now = (int64_t) SDL_GetPerformanceCounter ();
    if (next && now < next)
    {
	// Sleeps most of the wait and spins the rest: a plain sleep overshoots by up to a ms.
	SDL_DelayPrecise ((uint64_t) ((next - now) * 1000000000 / (int64_t) freq));
	next += period;
    }
    else if (next && now - next < period)
	next += period;
    else
	next = now + period;
}



//
// I_Init
//
void I_Init (void)
{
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
    SDL_Quit ();
    exit(0);
}

void I_WaitVBL(int count)
{
    SDL_Delay (count * 1000 / 70);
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
    // A page's box is alert(), which stops the tab; the page shows the log instead.
#ifdef __EMSCRIPTEN__
    return false;
#endif
    return !timingdemo && isatty (fileno (stderr));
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
	SDL_ShowSimpleMessageBox (SDL_MESSAGEBOX_ERROR, "DOOM", text, NULL);
    SDL_Quit ();
    exit(-1);
}
