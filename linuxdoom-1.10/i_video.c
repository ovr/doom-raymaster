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
//	The game window on SDL3: palette blit, keyboard and mouse.
//
//	Each frame the 8-bit screen goes through the palette into a
//	32-bit texture, which SDL's renderer stretches to the window at 4:3,
//	the shape of the CRT the 320x200 picture was drawn for. With
//	-renderer rt the Vulkan renderer (rt/, rt_api.h) presents instead.
//
//-----------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "doomstat.h"
#include "i_system.h"
#include "v_video.h"
#include "m_argv.h"
#include "d_main.h"
#include "d_replay.h"
#include "m_menu.h"

#include "doomdef.h"

#include "i_video.h"

// After the game's headers: SDL's stdbool.h would break doomtype.h's boolean.
#include <SDL3/SDL.h>

#ifdef DOOM_RT
#include "rt_api.h"
#include "rt_game.h"
#else
// Without the Vulkan renderer win_rt stays false and these are never reached.
#define RT_Resize(w, h)
#define RT_PresentScreen(screen, palette)
#define RT_TestResult() 0
#define RT_ReadFrame(rgba, maxbytes, w, h) 0
#define RT_SetScreenMask(mask)
#define RT_WipeStart()
#define RT_WipeEnd(screen, palette)
#define RT_SetMelt(columns)
#define RT_Shutdown()
#define RT_CrashReport() NULL
#define RT_GetView(modern, width, height)
#endif


extern int	usemouse;

static SDL_Window*	win_window;
static SDL_Renderer*	win_renderer;	// the software presenter; NULL while rt presents
static SDL_Texture*	win_texture;
static uint32_t		win_palette[256];
static uint32_t		win_pixels[SCREENWIDTH*SCREENHEIGHT];

static boolean		win_ready;	// a frame may be presented: the presenter is chosen
static uint64_t		win_novsync;	// sw: ns between presents not to wait for, 0 to present all
static boolean		win_rt;		// Vulkan presents, not SDL's renderer
static boolean		win_trace;	// rt traces the 3D view, else the software one is presented
static boolean		win_melting;	// rt: the GPU melts, screens[0] holds only the menu
static boolean		win_active;
static boolean		win_quit;

static boolean		win_usemouse;
static boolean		win_grabbed;
static int		win_mousebuttons;
static float		win_mousedx;	// relative motion comes in fractions of a count
static float		win_mousedy;

// Keys held down, released by hand when the window loses focus.
static byte		win_keydown[256];

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/html5.h>

// A page holds the mouse only under pointer lock, which the browser gives on a click and takes
// back on Esc without a key event; unlocked, the cursor moving over the canvas is not a turn.
// Bit 0: locked; bit 1: the page has the focus (the lock went by Esc, not to another window).
EM_JS(int, I_WebLocked, (void), {
    if (typeof document != 'object')
	return 0;
    return (document.pointerLockElement === Module.canvas ? 1 : 0) | (document.hasFocus() ? 2 : 0);
});

void M_ClearMenus (void);
extern int		messageToPrint;

// The page's own fullscreen (boot.js): the whole document, so its overlays stay; -1 without it.
EM_JS(int, I_WebFullscreen, (int toggle), {
    if (typeof document != 'object' || !Module.pageFullscreen)
	return -1;
    if (toggle)
	Module.pageFullscreen();
    return document.fullscreenElement ? 1 : 0;
});

static int		web_width;	// the canvas in device pixels as the page measured it
static int		web_height;
static boolean		win_locked;
static boolean		win_lockmenu;	// the menu is up because the lock went: a click resumes
static uint64_t		win_esc;	// when Esc last came as a key (fullscreen locks the keyboard)
#define I_MouseHeld()	(win_usemouse && win_locked)
#else
#define I_MouseHeld()	win_grabbed
#endif


// Translates a key by its position (US layout) to a DOOM key, 0 for none,
// so that ',' and '.' strafe on a Russian keyboard too.
static int I_TranslateKey (SDL_Scancode sc)
{
    switch (sc)
    {
      case SDL_SCANCODE_LEFT:	return KEY_LEFTARROW;
      case SDL_SCANCODE_RIGHT:	return KEY_RIGHTARROW;
      case SDL_SCANCODE_DOWN:	return KEY_DOWNARROW;
      case SDL_SCANCODE_UP:	return KEY_UPARROW;
      case SDL_SCANCODE_ESCAPE:	return KEY_ESCAPE;
      case SDL_SCANCODE_RETURN:
      case SDL_SCANCODE_KP_ENTER: return KEY_ENTER;
      case SDL_SCANCODE_TAB:	return KEY_TAB;
      case SDL_SCANCODE_F1:	return KEY_F1;
      case SDL_SCANCODE_F2:	return KEY_F2;
      case SDL_SCANCODE_F3:	return KEY_F3;
      case SDL_SCANCODE_F4:	return KEY_F4;
      case SDL_SCANCODE_F5:	return KEY_F5;
      case SDL_SCANCODE_F6:	return KEY_F6;
      case SDL_SCANCODE_F7:	return KEY_F7;
      case SDL_SCANCODE_F8:	return KEY_F8;
      case SDL_SCANCODE_F9:	return KEY_F9;
      case SDL_SCANCODE_F10:	return KEY_F10;
      case SDL_SCANCODE_F11:	return KEY_F11;
      case SDL_SCANCODE_F12:	return KEY_F12;

      case SDL_SCANCODE_BACKSPACE:
      case SDL_SCANCODE_DELETE:	return KEY_BACKSPACE;

      case SDL_SCANCODE_PAUSE:	return KEY_PAUSE;

      case SDL_SCANCODE_HOME:	return KEY_HOME;
      case SDL_SCANCODE_PAGEUP:	return KEY_PGUP;
      case SDL_SCANCODE_END:	return KEY_END;
      case SDL_SCANCODE_PAGEDOWN: return KEY_PGDN;
      case SDL_SCANCODE_INSERT:	return KEY_INS;

      case SDL_SCANCODE_EQUALS:
      case SDL_SCANCODE_KP_PLUS: return KEY_EQUALS;

      case SDL_SCANCODE_MINUS:
      case SDL_SCANCODE_KP_MINUS: return KEY_MINUS;

      case SDL_SCANCODE_LSHIFT:
      case SDL_SCANCODE_RSHIFT:	return KEY_RSHIFT;
      case SDL_SCANCODE_LCTRL:
      case SDL_SCANCODE_RCTRL:	return KEY_RCTRL;
      case SDL_SCANCODE_LALT:
      case SDL_SCANCODE_RALT:	return KEY_RALT;

      case SDL_SCANCODE_SPACE:	return ' ';

      case SDL_SCANCODE_COMMA:	return ',';
      case SDL_SCANCODE_PERIOD:	return '.';
      case SDL_SCANCODE_SEMICOLON: return ';';
      case SDL_SCANCODE_SLASH:	return '/';
      case SDL_SCANCODE_GRAVE:	return '`';
      case SDL_SCANCODE_LEFTBRACKET: return '[';
      case SDL_SCANCODE_BACKSLASH: return '\\';
      case SDL_SCANCODE_RIGHTBRACKET: return ']';
      case SDL_SCANCODE_APOSTROPHE: return '\'';

      case SDL_SCANCODE_0:	return '0';
      default:			break;
    }

    if (sc >= SDL_SCANCODE_A && sc <= SDL_SCANCODE_Z)
	return 'a' + (sc - SDL_SCANCODE_A);
    if (sc >= SDL_SCANCODE_1 && sc <= SDL_SCANCODE_9)
	return '1' + (sc - SDL_SCANCODE_1);
    return 0;
}

static void I_PostKey (evtype_t type, SDL_Scancode sc)
{
    event_t	event;
    int		key;

    key = I_TranslateKey (sc);
    if (!key)
	return;
    win_keydown[key] = (type == ev_keydown);

    event.type = type;
    event.data1 = key;
    event.data2 = event.data3 = 0;
    D_PostEvent (&event);
}

static void I_PostMouse (void)
{
    event_t	event;
    int		dx, dy;

    // Whole counts go out, the fractions wait for the next motion.
    dx = (int) win_mousedx;
    dy = (int) win_mousedy;
    win_mousedx -= dx;
    win_mousedy -= dy;

    event.type = ev_mouse;
    event.data1 = win_mousebuttons;
    event.data2 = dx;
    event.data3 = -dy;
    D_PostEvent (&event);
}

// Without focus no key-up arrives: the game would keep running or firing.
static void I_ReleaseInput (void)
{
    event_t	event;
    int		key;

    for (key=0 ; key<256 ; key++)
    {
	if (!win_keydown[key])
	    continue;
	win_keydown[key] = 0;
	event.type = ev_keyup;
	event.data1 = key;
	event.data2 = event.data3 = 0;
	D_PostEvent (&event);
    }

    win_mousedx = win_mousedy = 0;
    if (win_mousebuttons)
    {
	win_mousebuttons = 0;
	I_PostMouse ();
    }
}


// The mouse is the game's while the window has focus: hidden, held, relative.
static void I_UpdateGrab (void)
{
    boolean	grab;

    grab = win_usemouse && win_active;
    if (grab == win_grabbed)
	return;
    win_grabbed = grab;
#ifdef __EMSCRIPTEN__
    // The page asks for the pointer lock itself, on a click (boot.js): two askers would race.
    if (!strcmp (SDL_GetCurrentVideoDriver (), "emscripten"))
	return;
#endif
    SDL_SetWindowRelativeMouseMode (win_window, grab);
}

#ifdef __EMSCRIPTEN__
// The browser keeps the Esc that ends the lock, so the lock's end stands for the key: the menu
// opens, or an open one steps back. To another window it only opens; a click then resumes.
static void I_WebLock (void)
{
    event_t	event;
    int		state;

    state = I_WebLocked ();
    if (!menuactive)
	win_lockmenu = false;
    if (win_locked == (state & 1))
	return;
    win_locked = state & 1;
    if (win_locked)
    {
	if (win_lockmenu && menuactive && !messageToPrint)
	    M_ClearMenus ();
	win_lockmenu = false;
	return;
    }
    I_ReleaseInput ();
    // Fullscreen locks the keyboard: Esc came as a key and did it all itself.
    if (SDL_GetTicks () - win_esc < 500)
	return;
    if (!menuactive)
    {
	M_StartControlPanel ();
	win_lockmenu = true;
    }
    else if (state & 2)
    {
	event.type = ev_keydown;
	event.data1 = KEY_ESCAPE;
	event.data2 = event.data3 = 0;
	D_PostEvent (&event);
	event.type = ev_keyup;
	D_PostEvent (&event);
    }
}
#endif

static void I_MouseButton (int button, boolean down)
{
    int		bit;

    // DOS order of the buttons: left, right, middle.
    switch (button)
    {
      case SDL_BUTTON_LEFT:	bit = 1; break;
      case SDL_BUTTON_RIGHT:	bit = 2; break;
      case SDL_BUTTON_MIDDLE:	bit = 4; break;
      default:			return;
    }
    // A click shorter than a tic must still reach the game.
    if (down == !!(win_mousebuttons & bit))
	return;
    win_mousebuttons ^= bit;
    I_PostMouse ();
}


static boolean I_Fullscreen (void)
{
#ifdef __EMSCRIPTEN__
    if (I_WebFullscreen (0) >= 0)
	return I_WebFullscreen (0);
#endif
    return (SDL_GetWindowFlags (win_window) & SDL_WINDOW_FULLSCREEN) != 0;
}

// Borderless fullscreen on the window's display and back.
static void I_ToggleFullscreen (void)
{
#ifdef __EMSCRIPTEN__
    if (I_WebFullscreen (1) >= 0)
	return;
#endif
    SDL_SetWindowFullscreen (win_window, !I_Fullscreen ());
    SDL_SyncWindow (win_window);
}


// Stretches the last frame to the window at 4:3, black bars around it.
static void I_Blit (void)
{
    SDL_FRect	dst;
    int		cw, ch;
    int		w, h;

    static uint64_t	last;
    uint64_t		now;

    if (!win_renderer || !SDL_GetCurrentRenderOutputSize (win_renderer, &cw, &ch)
	|| cw <= 0 || ch <= 0)
	return;
    // A window's present waits for the display's refresh on macOS: without vsync, frames that
    // come sooner are not shown.
    now = SDL_GetTicksNS ();
    if (win_novsync && now - last < win_novsync)
	return;
    last = now;

    if (cw * 3 > ch * 4)
    {
	h = ch;
	w = ch * 4 / 3;
    }
    else
    {
	w = cw;
	h = cw * 3 / 4;
    }
    dst.x = (float) ((cw - w) / 2);
    dst.y = (float) ((ch - h) / 2);
    dst.w = (float) w;
    dst.h = (float) h;

    SDL_UpdateTexture (win_texture, NULL, win_pixels, SCREENWIDTH * sizeof(win_pixels[0]));
    SDL_SetRenderDrawColor (win_renderer, 0, 0, 0, 255);
    SDL_RenderClear (win_renderer);
    SDL_RenderTexture (win_renderer, win_texture, NULL, &dst);
    SDL_RenderPresent (win_renderer);
}

static void I_Present (void)
{
    if (win_rt)
	RT_PresentScreen (screens[0], win_palette);
    else
	I_Blit ();
}


#ifdef __EMSCRIPTEN__
// The page's ResizeObserver (boot.js): the canvas' box in device pixels, which SDL's size of
// whole CSS pixels times the ratio misses by one. Called between frames, from JavaScript.
EMSCRIPTEN_KEEPALIVE void I_WebResize (int width, int height)
{
    web_width = width;
    web_height = height;
    if (!win_ready)
	return;
    emscripten_set_canvas_element_size ("#canvas", width, height);
    if (win_rt)
	RT_Resize (width, height);
}
#endif

// Called as each event is pushed, also from inside a move or a live resize, while the game loop
// waits there (Windows' modal loop, macOS live resize): the size follows and the last frame shows.
static bool SDLCALL I_EventWatch (void* unused, SDL_Event* ev)
{
    if (!win_ready || ev->window.windowID != SDL_GetWindowID (win_window))
	return true;
    switch (ev->type)
    {
      case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
#ifdef __EMSCRIPTEN__
	// The page's size follows (I_WebResize), and is the exact one.
	if (web_width)
	    break;
#endif
	if (win_rt)
	    RT_Resize (ev->window.data1, ev->window.data2);
	break;
      // Minimising keeps the size: the renderer skips frames until the window is back.
      case SDL_EVENT_WINDOW_MINIMIZED:
	if (win_rt)
	    RT_Resize (0, 0);
	break;
      case SDL_EVENT_WINDOW_RESTORED:
	if (win_rt)
	{
	    int w = 0, h = 0;
	    SDL_GetWindowSizeInPixels (win_window, &w, &h);
	    RT_Resize (w, h);
	}
	break;
      case SDL_EVENT_WINDOW_EXPOSED:
#ifdef __EMSCRIPTEN__
	// A page's events come from JavaScript, where rt's waits can't suspend the wasm; the
	// canvas keeps its picture anyway.
	if (win_rt)
	    break;
#endif
	I_Present ();
	break;
      default:
	break;
    }
    return true;
}


void I_ShutdownGraphics(void)
{
    if (!win_window)
	return;

    win_ready = false;
    SDL_RemoveEventWatch (I_EventWatch, NULL);
    win_usemouse = false;
    I_UpdateGrab ();
    if (win_rt)
    {
	RT_Shutdown ();
	win_rt = false;
    }
    if (win_texture)
	SDL_DestroyTexture (win_texture);
    if (win_renderer)
	SDL_DestroyRenderer (win_renderer);
    win_texture = NULL;
    win_renderer = NULL;
    SDL_DestroyWindow (win_window);
    win_window = NULL;
}



//
// I_StartFrame
//
void I_StartFrame (void)
{
}


//
// I_StartTic
//
void I_StartTic (void)
{
    if (!win_window)
	return;

    I_PumpEvents ();
    if ((int) win_mousedx || (int) win_mousedy)
	I_PostMouse ();
}


void I_PumpEvents (void)
{
    SDL_Event	ev;

    if (!win_window)
	return;

    while (SDL_PollEvent (&ev))
    {
	switch (ev.type)
	{
	  case SDL_EVENT_QUIT:
	  case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
	    // Quit from the game loop, between frames.
	    win_quit = true;
	    break;

	  case SDL_EVENT_WINDOW_FOCUS_GAINED:
	  case SDL_EVENT_WINDOW_FOCUS_LOST:
	    win_active = ev.type == SDL_EVENT_WINDOW_FOCUS_GAINED;
	    if (!win_active)
		I_ReleaseInput ();
	    I_UpdateGrab ();
	    break;

	  case SDL_EVENT_KEY_DOWN:
	    // Alt+Enter (Option+Enter on a Mac) toggles fullscreen and does not reach the game.
	    if (ev.key.scancode == SDL_SCANCODE_RETURN && (ev.key.mod & SDL_KMOD_ALT))
	    {
		if (!ev.key.repeat)
		    I_ToggleFullscreen ();
		break;
	    }
#ifdef __EMSCRIPTEN__
	    if (ev.key.scancode == SDL_SCANCODE_ESCAPE)
		win_esc = SDL_GetTicks ();
#endif
	    if (!ev.key.repeat)
		I_PostKey (ev_keydown, ev.key.scancode);
	    break;

	  case SDL_EVENT_KEY_UP:
	    I_PostKey (ev_keyup, ev.key.scancode);
	    break;

	  case SDL_EVENT_MOUSE_MOTION:
	    if (I_MouseHeld ())
	    {
		win_mousedx += ev.motion.xrel;
		win_mousedy += ev.motion.yrel;
	    }
	    break;

	  case SDL_EVENT_MOUSE_BUTTON_DOWN:
	  case SDL_EVENT_MOUSE_BUTTON_UP:
	    if (I_MouseHeld ())
		I_MouseButton (ev.button.button, ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
	    break;

	  default:
	    break;
	}
    }

#ifdef __EMSCRIPTEN__
    if (win_usemouse)
	I_WebLock ();
#endif

    if (win_quit)
	I_Quit ();
}


//
// I_UpdateNoBlit
//
void I_UpdateNoBlit (void)
{
}

//
// I_FinishUpdate
//
void I_FinishUpdate (void)
{

    static int	lasttic;
    int		tics;
    int		i;
    byte*	screen;

    // draws little dots on the bottom of the screen
    if (devparm)
    {

	i = I_GetTime();
	tics = i - lasttic;
	lasttic = i;
	if (tics > 20) tics = 20;

	for (i=0 ; i<tics*2 ; i+=2)
	    screens[0][ (SCREENHEIGHT-1)*SCREENWIDTH + i] = 0xff;
	for ( ; i<20*2 ; i+=2)
	    screens[0][ (SCREENHEIGHT-1)*SCREENWIDTH + i] = 0x0;
	for (i=0 ; i<20*2 ; i+=2)
	    screenmask[ (SCREENHEIGHT-1)*SCREENWIDTH + i] = 1;

    }

    if (!win_window)
	return;

    if (win_rt)
    {
	RT_SetScreenMask (win_trace && (d_view3d || win_melting) ? screenmask : NULL);
	RT_PresentScreen (screens[0], win_palette);
	// A GPU crash or hang, or -rtfault check: the replay beside the report, then quit.
	if (RT_CrashReport ())
	{
	    D_ReplayCrash (RT_CrashReport ());
	    I_Error ("the renderer stopped: the GPU crashed or hung, or a shader check failed.\n"
		     "Report: %s", RT_CrashReport ());
	}
	// -rtnrdtest ends the program once it has its numbers.
	if (RT_TestResult () > 0)
	    I_Quit ();
	if (RT_TestResult () < 0)
	    I_Error ("I_FinishUpdate: the renderer's test failed");
	return;
    }

    screen = V_ComposedScreen ();
    for (i=0 ; i<SCREENWIDTH*SCREENHEIGHT ; i++)
	win_pixels[i] = win_palette[screen[i]];

    I_Blit ();
}


//
// I_ReadScreen
//
void I_ReadScreen (byte* scr)
{
    memcpy (scr, V_ComposedScreen (), SCREENWIDTH*SCREENHEIGHT);
}


void I_WipeScreen (boolean end)
{
    if (!win_trace)
	return;
    if (!end)
    {
	RT_WipeStart ();
	return;
    }
    RT_SetScreenMask (d_view3d ? screenmask : NULL);
    RT_WipeEnd (screens[0], win_palette);
}


void I_MeltFrame (const int* columns)
{
    if (!win_trace)
	return;
    win_melting = columns != NULL;
    // Only what is drawn over the melt from here on (the menu) covers it.
    if (columns)
	memset (screenmask, 0, sizeof(screenmask));
    RT_SetMelt ((const int32_t*) columns);
}


int I_CaptureFrame (const char* path)
{
    static byte	rgb[SCREENWIDTH*SCREENHEIGHT*3];
    uint32_t	color;
    byte*	screen;
    int		i;

    // With rt the frame as the GPU composed it: 320x200 in the classic view, the render size
    // in the modern one.
    if (win_rt)
    {
	int	w = 0, h = 0, ok;
	byte*	frame;

	RT_ReadFrame (NULL, 0, &w, &h);
	if (w <= 0 || h <= 0)
	    return 0;
	frame = malloc ((size_t) w * h * 4);
	if (!frame)
	    return 0;
	ok = RT_ReadFrame (frame, w * h * 4, &w, &h) > 0;
	for (i=0 ; ok && i<w*h ; i++)
	    memmove (frame + i*3, frame + i*4, 3);	// RGBA to RGB in place, front to back
	ok = ok && I_WritePNG (path, w, h, frame);
	free (frame);
	return ok;
    }

    screen = V_ComposedScreen ();
    for (i=0 ; i<SCREENWIDTH*SCREENHEIGHT ; i++)
    {
	color = win_palette[screen[i]];
	rgb[i*3+0] = (byte) (color >> 16);
	rgb[i*3+1] = (byte) (color >> 8);
	rgb[i*3+2] = (byte) color;
    }
    return I_WritePNG (path, SCREENWIDTH, SCREENHEIGHT, rgb);
}


//
// I_SetPalette
// Takes the 768-byte PLAYPAL, applies the gamma; the next frame shows it.
//
void I_SetPalette (byte* palette)
{
    int		i;
    uint32_t	r, g, b;

    for (i=0 ; i<256 ; i++)
    {
	r = gammatable[usegamma][*palette++];
	g = gammatable[usegamma][*palette++];
	b = gammatable[usegamma][*palette++];
	win_palette[i] = (r << 16) | (g << 8) | b;
    }
}


#ifdef DOOM_RT
// The size of the window's display in pixels.
static void I_DisplayPixels (int *width, int *height)
{
    const SDL_DisplayMode	*mode;

    mode = SDL_GetCurrentDisplayMode (SDL_GetDisplayForWindow (win_window));
    *width = mode ? (int) (mode->w * mode->pixel_density + 0.5f) : 0;
    *height = mode ? (int) (mode->h * mode->pixel_density + 0.5f) : 0;
}

// -rtsize WxH fixes the modern view's size; its targets are as large as the monitor, or larger.
// -rtscale <0.25..1> renders a window's share instead; a page without it at most 1920x1080 pixels.
static void I_InitRenderSize (void)
{
    int		p, w, h, mw, mh;
    float	scale;

    p = M_CheckParm ("-rtscale");
    scale = p && p < myargc-1 ? (float) atof (myargv[p+1]) : 1.0f;
    if (p && (p == myargc-1 || scale < 0.25f || scale > 1.0f))
	I_Error ("I_InitGraphics: -rtscale <0.25 to 1>");
#ifdef __EMSCRIPTEN__
    RT_SetRenderScale (scale, p ? 0 : 1920 * 1080);
#else
    RT_SetRenderScale (scale, 0);
#endif

    w = h = 0;
    p = M_CheckParm ("-rtsize");
    if (p && (p == myargc-1 || sscanf (myargv[p+1], "%dx%d", &w, &h) != 2 || w < 64 || h < 64
	      || w > 8192 || h > 8192))
	I_Error ("I_InitGraphics: -rtsize <width>x<height>, 64 to 8192 each");
    I_DisplayPixels (&mw, &mh);
    RT_SetRenderSize (w, h, mw, mh);
}

static float I_FloatParm (char* name)
{
    int		p;

    p = M_CheckParm (name);
    if (p && (p == myargc-1 || atof (myargv[p+1]) <= 0))
	I_Error ("I_InitGraphics: %s <a number above 0>", name);
    return p ? (float) atof (myargv[p+1]) : 0.0f;
}

// -rtlight classic|path (else the config's rtlight), -rtref N, -rtlights <file> and the scales.
static void I_InitPathOptions (void)
{
    rt_path_options_t	o;
    int			p;

    memset (&o, 0, sizeof(o));
    o.lighting = RTG_StartLighting () ? RT_LIGHT_PATH : RT_LIGHT_CLASSIC;
    p = M_CheckParm ("-rtgrid");
    if (p && (p == myargc-1 || (strcmp (myargv[p+1], "0") && strcmp (myargv[p+1], "1"))))
	I_Error ("I_InitGraphics: -rtgrid 0|1");
    o.lightgrid = p ? atoi (myargv[p+1]) : 1;
    p = M_CheckParm ("-rtdenoise");
    if (p && p < myargc-1 && !strcmp (myargv[p+1], "full"))
	o.denoise = RT_DENOISE_FULL;
    else if (p && p < myargc-1 && !strcmp (myargv[p+1], "fast"))
	o.denoise = RT_DENOISE_FAST;
    else if (p && p < myargc-1 && !strcmp (myargv[p+1], "half"))
	o.denoise = RT_DENOISE_HALF;
    else if (p)
	I_Error ("I_InitGraphics: -rtdenoise full|fast|half");
    p = M_CheckParm ("-rtref");
    if (p && (p == myargc-1 || atoi (myargv[p+1]) < 1 || atoi (myargv[p+1]) > 65536))
	I_Error ("I_InitGraphics: -rtref <samples, 1 to 65536>");
    o.refsamples = p ? atoi (myargv[p+1]) : 0;
    if (!o.refsamples && M_CheckParm ("-rtcalib"))
	o.refsamples = 32;
    p = M_CheckParm ("-rtlights");
    if (p && p == myargc-1)
	I_Error ("I_InitGraphics: -rtlights <file>");
    o.lightsfile = p ? myargv[p+1] : NULL;
    o.fill = I_FloatParm ("-rtfill");
    o.emit = I_FloatParm ("-rtemit");
    o.sky = I_FloatParm ("-rtsky");
    RT_SetPathOptions (&o);
}

// -voxels <folder|.pk3|.wad> (else the config's voxels), -novoxelgen, -rtvoxdump <dir>.
static void I_InitVoxelOptions (void)
{
    rt_voxel_options_t	o;
    int			p;

    memset (&o, 0, sizeof(o));
    p = M_CheckParm ("-voxels");
    if (p && p == myargc-1)
	I_Error ("I_InitGraphics: -voxels <folder|.pk3|.wad>");
    o.pack = p ? myargv[p+1] : rt_voxelpack && rt_voxelpack[0] ? rt_voxelpack : NULL;
    o.generate = !M_CheckParm ("-novoxelgen");
    p = M_CheckParm ("-rtvoxdump");
    if (p && p == myargc-1)
	I_Error ("I_InitGraphics: -rtvoxdump <dir>");
    o.dump = p ? myargv[p+1] : NULL;
    RT_SetVoxelOptions (&o);
}
#endif


boolean I_GetView (int *modern, int *width, int *height)
{
    *modern = *width = *height = 0;
    if (win_rt)
	RT_GetView (modern, width, height);
    return win_rt;
}


// The script's window command: fullscreen as Alt+Enter toggles it, or a client size in pixels.
void I_SetWindow (boolean fullscreen, int width, int height)
{
    float	density;

    if (fullscreen != I_Fullscreen ())
	I_ToggleFullscreen ();
    if (fullscreen)
	return;
    // Window sizes are in points on a Mac: 2 pixels each on a Retina display.
    density = SDL_GetWindowPixelDensity (win_window);
    if (density <= 0)
	density = 1;
    SDL_SetWindowSize (win_window, (int) (width / density + 0.5f), (int) (height / density + 0.5f));
    SDL_SyncWindow (win_window);
}


// The window, centred, its client the largest whole multiple of 320x240 that takes at most 3/4
// of the display. backend: RT_LoadBackend's, for rt's surface or layer; 0 for SDL's renderer.
static void I_CreateWindow (int backend)
{
    SDL_Rect		work;
    SDL_WindowFlags	flags;
    int			scale;

    if (!SDL_GetDisplayUsableBounds (SDL_GetPrimaryDisplay (), &work))
    {
	work.x = work.y = 0;
	work.w = 1280;
	work.h = 960;
    }
    scale = work.w * 3 / 4 / 320;
    if (scale > work.h * 3 / 4 / 240)
	scale = work.h * 3 / 4 / 240;
    if (scale < 1)
	scale = 1;

    flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN;
    if (backend == 1)
	flags |= SDL_WINDOW_VULKAN;
    else if (backend == 2)
	flags |= SDL_WINDOW_METAL;
    // WebGPU (3) makes its surface from the plain window, or the page's canvas.
#ifdef __EMSCRIPTEN__
    // SDL's renderer is WebGL on a page (node has the dummy driver). Asked for later, SDL makes
    // the window again, and the canvas, which it can't destroy, is left with no size.
    if (!backend && !strcmp (SDL_GetCurrentVideoDriver (), "emscripten"))
	flags |= SDL_WINDOW_OPENGL;
#endif
    win_window = SDL_CreateWindow ("DOOM", 320 * scale, 240 * scale, flags);
    if (!win_window)
	I_Error ("I_InitGraphics: SDL_CreateWindow failed (%s)", SDL_GetError ());
    SDL_SetWindowPosition (win_window, work.x + (work.w - 320 * scale) / 2,
			   work.y + (work.h - 240 * scale) / 2);
    SDL_ShowWindow (win_window);
    if (M_CheckParm ("-fullscreen"))
	SDL_SetWindowFullscreen (win_window, true);
    SDL_SyncWindow (win_window);

    printf ("I_InitGraphics: %dx%d window, %d x 320x240, %.0fx pixels\n",
	    320 * scale, 240 * scale, scale, SDL_GetWindowPixelDensity (win_window));
}


// The software presenter: SDL's renderer and a 320x200 texture, stretched nearest.
static void I_CreateRenderer (void)
{
    const SDL_DisplayMode	*mode;

    // A timedemo measures the game, not the display's refresh rate; -fixedfps runs as fast.
    if (M_CheckParm ("-novsync") || M_CheckParm ("-timedemo") || M_CheckParm ("-fixedfps"))
    {
	mode = SDL_GetCurrentDisplayMode (SDL_GetDisplayForWindow (win_window));
	win_novsync = 1000000000 / (mode && mode->refresh_rate > 0 ? mode->refresh_rate : 60);
    }
    win_renderer = SDL_CreateRenderer (win_window, NULL);
    if (!win_renderer)
	I_Error ("I_InitGraphics: SDL_CreateRenderer failed (%s)", SDL_GetError ());
    win_texture = SDL_CreateTexture (win_renderer, SDL_PIXELFORMAT_XRGB8888,
				     SDL_TEXTUREACCESS_STREAMING, SCREENWIDTH, SCREENHEIGHT);
    if (!win_texture)
	I_Error ("I_InitGraphics: SDL_CreateTexture failed (%s)", SDL_GetError ());
    SDL_SetTextureScaleMode (win_texture, SDL_SCALEMODE_NEAREST);
    printf ("I_InitGraphics: SDL renderer %s\n", SDL_GetRendererName (win_renderer));
}


// -renderer sw (the default) blits with SDL's renderer; rt presents with Vulkan, or falls back to
// SDL's renderer. swsplit blits too, the 3D view drawn into a screen of its own and composed.
static void I_InitRenderer (void)
{
    char	*name;
    int		p;
#ifdef DOOM_RT
    int		flags = 0;
    int		backend;
#endif

    p = M_CheckParm ("-renderer");
    name = (p && p < myargc-1) ? myargv[p+1] : "sw";
    if (!strcmp (name, "swsplit"))
    {
	d_splitview = true;
	viewscreen = I_AllocLow (SCREENWIDTH*SCREENHEIGHT);
    }
    else if (strcmp (name, "sw") && strcmp (name, "rt"))
	I_Error ("I_InitGraphics: unknown renderer %s (sw, swsplit or rt)", name);
    if (strcmp (name, "rt"))
    {
	I_CreateWindow (0);
	I_CreateRenderer ();
	return;
    }

#ifdef DOOM_RT
    p = M_CheckParm ("-rtdebug");
    if (p)
    {
	flags |= RT_INIT_DEBUG;
	if (p < myargc-1 && !strcmp (myargv[p+1], "gpuav"))
	    flags |= RT_INIT_GPUAV;
	else if (p < myargc-1 && !strcmp (myargv[p+1], "printf"))
	    flags |= RT_INIT_PRINTF;
	else if (p < myargc-1 && myargv[p+1][0] != '-')
	    I_Error ("I_InitGraphics: -rtdebug [gpuav|printf]");
    }
    if (M_CheckParm ("-rtchecks"))
	flags |= RT_INIT_CHECKS;
    if (M_CheckParm ("-rtrobust"))
	flags |= RT_INIT_ROBUST;
    if (M_CheckParm ("-nobreadcrumbs"))
	flags |= RT_INIT_NOBREADCRUMBS;
    p = M_CheckParm ("-rtfault");
    if (p && (p == myargc-1 || !RT_SetFault (myargv[p+1], p < myargc-2 && myargv[p+2][0] != '-'
					      ? atoi (myargv[p+2]) : 0)))
	I_Error ("I_InitGraphics: -rtfault oob|addr|hang|check [gametic]");
    // A timedemo measures the game, not the display's refresh rate; -fixedfps runs as fast.
    if (M_CheckParm ("-novsync") || M_CheckParm ("-timedemo") || M_CheckParm ("-fixedfps"))
	flags |= RT_INIT_NOVSYNC;
    p = M_CheckParm ("-rtview");
    if (p && p < myargc-1 && !strcmp (myargv[p+1], "classic"))
	flags |= RT_INIT_CLASSIC;
    else if (p && (p == myargc-1 || strcmp (myargv[p+1], "modern")))
	I_Error ("I_InitGraphics: -rtview classic|modern");
    if (M_CheckParm ("-rtstats"))
	flags |= RT_INIT_STATS;
    if (M_CheckParm ("-rtcheck"))
	flags |= RT_INIT_CHECK;
    if (M_CheckParm ("-rtnrdtest"))
	flags |= RT_INIT_NRDTEST;
    if (M_CheckParm ("-nonrd"))
	flags |= RT_INIT_NONRD;
    if (M_CheckParm ("-rtcompare"))
	flags |= RT_INIT_COMPARE;
    if (M_CheckParm ("-rtsoft"))
	flags |= RT_INIT_SOFT;
    RT_SetArgs (myargc, myargv);
    backend = RT_LoadBackend ();
    if (backend)
    {
	I_CreateWindow (backend);
	I_InitRenderSize ();
	I_InitPathOptions ();
	I_InitVoxelOptions ();
	win_rt = RT_Init (win_window, flags) != 0;
	win_trace = win_rt && RT_CanTrace ();
	// The GPU draws the 3D view where screenmask leaves it; only -rtcompare has the
	// software view draw into screens[0] under it, to compare with.
	d_splitview = win_trace;
	if (!win_trace && (flags & RT_INIT_NRDTEST))
	    I_Error ("I_InitGraphics: -rtnrdtest needs the rt renderer with ray tracing");
	if (win_rt)
	    return;
#ifdef __EMSCRIPTEN__
	// The canvas is WebGPU's from the moment rt asked for its surface: no WebGL after that.
	I_Error ("I_InitGraphics: the rt renderer failed after it took the canvas; start with "
		 "-renderer sw");
#endif
	// A Vulkan or Metal window may not take SDL's renderer: a plain one instead.
	SDL_DestroyWindow (win_window);
    }
    if (flags & RT_INIT_NRDTEST)
	I_Error ("I_InitGraphics: -rtnrdtest needs the rt renderer with ray tracing");
    printf ("I_InitGraphics: no rt renderer, SDL's renderer draws the window\n");
    I_CreateWindow (0);
#else
    printf ("I_InitGraphics: built without DOOM_RT, SDL's renderer draws the window\n");
    I_CreateWindow (0);
#endif
    I_CreateRenderer ();
}


void I_InitGraphics(void)
{
    static int		firsttime=1;

    if (!firsttime)
	return;
    firsttime = 0;

    // Borderless fullscreen in place, not a Space of its own with an animation.
    SDL_SetHint (SDL_HINT_VIDEO_MAC_FULLSCREEN_SPACES, "0");
    // -noactivate shows the window without taking the focus.
    if (M_CheckParm ("-noactivate"))
	SDL_SetHint (SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    if (!SDL_InitSubSystem (SDL_INIT_VIDEO))
	I_Error ("I_InitGraphics: SDL video failed (%s)", SDL_GetError ());

    I_InitRenderer ();

    // -nomouse leaves the mouse to the desktop, for runs beside other work.
    win_usemouse = usemouse && !M_CheckParm ("-nomouse");
    win_active = (SDL_GetWindowFlags (win_window) & SDL_WINDOW_INPUT_FOCUS) != 0;
    I_UpdateGrab ();

    SDL_AddEventWatch (I_EventWatch, NULL);
    win_ready = true;
#ifdef __EMSCRIPTEN__
    if (web_width)
	I_WebResize (web_width, web_height);
#endif
}
