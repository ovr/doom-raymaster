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
//	The game window on Windows: palette blit, keyboard and mouse.
//
//	Each frame the 8-bit screen goes through the palette into a
//	32-bit DIB, which GDI stretches to the window at 4:3, the shape
//	of the CRT the 320x200 picture was drawn for. With -renderer rt
//	the Vulkan renderer (rt/, rt_api.h) presents the screen instead.
//
//-----------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "doomstat.h"
#include "i_system.h"
#include "v_video.h"
#include "m_argv.h"
#include "d_main.h"
#include "d_replay.h"

#include "doomdef.h"

#include "i_video.h"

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

static HWND		win_hwnd;
static HDC		win_dc;
static BITMAPINFO	win_bmi;
static uint32_t		win_palette[256];
static uint32_t		win_pixels[SCREENWIDTH*SCREENHEIGHT];

static boolean		win_rt;		// Vulkan presents, not GDI
static boolean		win_melting;	// rt: the GPU melts, screens[0] holds only the menu
static boolean		win_active;
static boolean		win_fullscreen;
static WINDOWPLACEMENT	win_placement;
static boolean		win_quit;

static boolean		win_usemouse;
static boolean		win_grabbed;
static int		win_mousebuttons;
static int		win_mousedx;
static int		win_mousedy;

// Keys held down, released by hand when the window loses focus.
static byte		win_keydown[256];


// Translates a virtual key to a DOOM key, 0 for none.
static int I_TranslateKey (WPARAM vk)
{
    switch (vk)
    {
      case VK_LEFT:	return KEY_LEFTARROW;
      case VK_RIGHT:	return KEY_RIGHTARROW;
      case VK_DOWN:	return KEY_DOWNARROW;
      case VK_UP:	return KEY_UPARROW;
      case VK_ESCAPE:	return KEY_ESCAPE;
      case VK_RETURN:	return KEY_ENTER;
      case VK_TAB:	return KEY_TAB;
      case VK_F1:	return KEY_F1;
      case VK_F2:	return KEY_F2;
      case VK_F3:	return KEY_F3;
      case VK_F4:	return KEY_F4;
      case VK_F5:	return KEY_F5;
      case VK_F6:	return KEY_F6;
      case VK_F7:	return KEY_F7;
      case VK_F8:	return KEY_F8;
      case VK_F9:	return KEY_F9;
      case VK_F10:	return KEY_F10;
      case VK_F11:	return KEY_F11;
      case VK_F12:	return KEY_F12;

      case VK_BACK:
      case VK_DELETE:	return KEY_BACKSPACE;

      case VK_PAUSE:	return KEY_PAUSE;

      case VK_HOME:	return KEY_HOME;
      case VK_PRIOR:	return KEY_PGUP;
      case VK_END:	return KEY_END;
      case VK_NEXT:	return KEY_PGDN;
      case VK_INSERT:	return KEY_INS;

      case VK_OEM_PLUS:
      case VK_ADD:	return KEY_EQUALS;

      case VK_OEM_MINUS:
      case VK_SUBTRACT:	return KEY_MINUS;

      case VK_SHIFT:	return KEY_RSHIFT;
      case VK_CONTROL:	return KEY_RCTRL;
      case VK_MENU:	return KEY_RALT;

      case VK_SPACE:	return ' ';

      // The US characters of these keys under any layout, so that
      //  ',' and '.' strafe on a Russian keyboard too.
      case VK_OEM_COMMA:	return ',';
      case VK_OEM_PERIOD:	return '.';
      case VK_OEM_1:		return ';';
      case VK_OEM_2:		return '/';
      case VK_OEM_3:		return '`';
      case VK_OEM_4:		return '[';
      case VK_OEM_5:		return '\\';
      case VK_OEM_6:		return ']';
      case VK_OEM_7:		return '\'';
    }

    if (vk >= 'A' && vk <= 'Z')
	return (int) (vk - 'A' + 'a');
    if (vk >= '0' && vk <= '9')
	return (int) vk;
    return 0;
}

static void I_PostKey (evtype_t type, WPARAM vk)
{
    event_t	event;
    int		key;

    key = I_TranslateKey (vk);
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

    event.type = ev_mouse;
    event.data1 = win_mousebuttons;
    event.data2 = win_mousedx;
    event.data3 = -win_mousedy;
    D_PostEvent (&event);
    win_mousedx = win_mousedy = 0;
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

    if (win_mousebuttons)
    {
	win_mousebuttons = 0;
	I_PostMouse ();
    }
    win_mousedx = win_mousedy = 0;
}


static void I_ClipMouse (void)
{
    RECT	rect;

    GetClientRect (win_hwnd, &rect);
    MapWindowPoints (win_hwnd, NULL, (POINT *) &rect, 2);
    ClipCursor (&rect);
}

// The mouse is the game's while the window has focus.
static void I_UpdateGrab (void)
{
    boolean	grab;

    grab = win_usemouse && win_active;
    if (grab == win_grabbed)
	return;
    win_grabbed = grab;

    if (grab)
    {
	I_ClipMouse ();
	SetCursor (NULL);
    }
    else
    {
	ClipCursor (NULL);
	SetCursor (LoadCursor (NULL, IDC_ARROW));
    }
}

static void I_ReadRawMouse (HRAWINPUT input)
{
    RAWINPUT	raw;
    UINT	size;
    USHORT	flags;
    int		buttons;

    size = sizeof(raw);
    if (GetRawInputData (input, RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER)) == (UINT) -1)
	return;
    if (raw.header.dwType != RIM_TYPEMOUSE || !win_grabbed)
	return;

    if (!(raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE))
    {
	win_mousedx += raw.data.mouse.lLastX;
	win_mousedy += raw.data.mouse.lLastY;
    }

    // DOS order of the buttons: left, right, middle.
    flags = raw.data.mouse.usButtonFlags;
    buttons = win_mousebuttons;
    if (flags & RI_MOUSE_LEFT_BUTTON_DOWN)	buttons |= 1;
    if (flags & RI_MOUSE_LEFT_BUTTON_UP)	buttons &= ~1;
    if (flags & RI_MOUSE_RIGHT_BUTTON_DOWN)	buttons |= 2;
    if (flags & RI_MOUSE_RIGHT_BUTTON_UP)	buttons &= ~2;
    if (flags & RI_MOUSE_MIDDLE_BUTTON_DOWN)	buttons |= 4;
    if (flags & RI_MOUSE_MIDDLE_BUTTON_UP)	buttons &= ~4;

    // A click shorter than a tic must still reach the game.
    if (buttons != win_mousebuttons)
    {
	win_mousebuttons = buttons;
	I_PostMouse ();
    }
}


// Borderless fullscreen on the window's monitor and back.
static void I_ToggleFullscreen (void)
{
    DWORD		style;
    MONITORINFO		monitor;

    style = GetWindowLong (win_hwnd, GWL_STYLE);
    if (!win_fullscreen)
    {
	monitor.cbSize = sizeof(monitor);
	win_placement.length = sizeof(win_placement);
	GetWindowPlacement (win_hwnd, &win_placement);
	GetMonitorInfo (MonitorFromWindow (win_hwnd, MONITOR_DEFAULTTOPRIMARY), &monitor);
	SetWindowLong (win_hwnd, GWL_STYLE, style & ~WS_OVERLAPPEDWINDOW);
	SetWindowPos (win_hwnd, HWND_TOP,
		      monitor.rcMonitor.left, monitor.rcMonitor.top,
		      monitor.rcMonitor.right - monitor.rcMonitor.left,
		      monitor.rcMonitor.bottom - monitor.rcMonitor.top,
		      SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
    }
    else
    {
	SetWindowLong (win_hwnd, GWL_STYLE, style | WS_OVERLAPPEDWINDOW);
	SetWindowPlacement (win_hwnd, &win_placement);
	SetWindowPos (win_hwnd, NULL, 0, 0, 0, 0,
		      SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER
		      | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
    }
    win_fullscreen = !win_fullscreen;
}


// Stretches the last frame to the window at 4:3, black bars around it.
static void I_Blit (void)
{
    RECT	client;
    int		cw, ch;
    int		w, h;
    int		x, y;

    GetClientRect (win_hwnd, &client);
    cw = client.right;
    ch = client.bottom;
    if (cw <= 0 || ch <= 0)
	return;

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
    x = (cw - w) / 2;
    y = (ch - h) / 2;

    StretchDIBits (win_dc, x, y, w, h, 0, 0, SCREENWIDTH, SCREENHEIGHT,
		   win_pixels, &win_bmi, DIB_RGB_COLORS, SRCCOPY);

    if (x > 0)
    {
	PatBlt (win_dc, 0, 0, x, ch, BLACKNESS);
	PatBlt (win_dc, x + w, 0, cw - x - w, ch, BLACKNESS);
    }
    if (y > 0)
    {
	PatBlt (win_dc, 0, 0, cw, y, BLACKNESS);
	PatBlt (win_dc, 0, y + h, cw, ch - y - h, BLACKNESS);
    }
}


static LRESULT CALLBACK
I_WindowProc
( HWND		hwnd,
  UINT		msg,
  WPARAM	wparam,
  LPARAM	lparam )
{
    PAINTSTRUCT	paint;

    switch (msg)
    {
      case WM_ACTIVATE:
	win_active = LOWORD(wparam) != WA_INACTIVE && !HIWORD(wparam);
	if (!win_active)
	    I_ReleaseInput ();
	I_UpdateGrab ();
	return 0;

      case WM_SIZE:
	if (win_rt)
	    RT_Resize (LOWORD(lparam), HIWORD(lparam));
	if (win_grabbed)
	    I_ClipMouse ();
	break;

      case WM_MOVE:
	if (win_grabbed)
	    I_ClipMouse ();
	break;

      case WM_SETCURSOR:
	if (win_grabbed && LOWORD(lparam) == HTCLIENT)
	{
	    SetCursor (NULL);
	    return TRUE;
	}
	break;

      case WM_PAINT:
	BeginPaint (hwnd, &paint);
	// While the window is dragged or sized the game loop waits: show the last frame.
	if (win_rt)
	    RT_PresentScreen (screens[0], win_palette);
	else
	    I_Blit ();
	EndPaint (hwnd, &paint);
	return 0;

      case WM_ERASEBKGND:
	return 1;

      case WM_KEYDOWN:
      case WM_SYSKEYDOWN:
	// Alt+Enter toggles fullscreen, Alt+F4 closes: neither reaches the game.
	if (wparam == VK_RETURN && (lparam & (1 << 29)))
	{
	    if (!(lparam & (1 << 30)))
		I_ToggleFullscreen ();
	    return 0;
	}
	if (wparam == VK_F4 && (lparam & (1 << 29)))
	    break;
	I_PostKey (ev_keydown, wparam);
	return 0;

      case WM_KEYUP:
      case WM_SYSKEYUP:
	I_PostKey (ev_keyup, wparam);
	return 0;

      case WM_SYSCOMMAND:
	// Alt and F10 would open the window menu and stop the game loop.
	if ((wparam & 0xfff0) == SC_KEYMENU)
	    return 0;
	break;

      case WM_INPUT:
	I_ReadRawMouse ((HRAWINPUT) lparam);
	break;

      case WM_CLOSE:
	// Quit from the game loop, not from inside the window procedure.
	win_quit = true;
	return 0;
    }

    return DefWindowProc (hwnd, msg, wparam, lparam);
}


void I_ShutdownGraphics(void)
{
    if (!win_hwnd)
	return;

    win_usemouse = false;
    I_UpdateGrab ();
    if (win_rt)
    {
	RT_Shutdown ();
	win_rt = false;
    }
    ReleaseDC (win_hwnd, win_dc);
    DestroyWindow (win_hwnd);
    win_hwnd = NULL;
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
    if (!win_hwnd)
	return;

    I_PumpEvents ();
    if (win_mousedx || win_mousedy)
	I_PostMouse ();
}


void I_PumpEvents (void)
{
    MSG		msg;

    if (!win_hwnd)
	return;

    while (PeekMessage (&msg, NULL, 0, 0, PM_REMOVE))
	DispatchMessage (&msg);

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

    if (!win_hwnd)
	return;

    if (win_rt)
    {
	RT_SetScreenMask (d_view3d || win_melting ? screenmask : NULL);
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
    if (!win_rt)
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
    if (!win_rt)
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
// -rtsize WxH fixes the modern view's size; its targets are as large as the monitor, or larger.
static void I_InitRenderSize (void)
{
    MONITORINFO	monitor;
    int		p, w, h;

    w = h = 0;
    p = M_CheckParm ("-rtsize");
    if (p && (p == myargc-1 || sscanf (myargv[p+1], "%dx%d", &w, &h) != 2 || w < 64 || h < 64
	      || w > 8192 || h > 8192))
	I_Error ("I_InitGraphics: -rtsize <width>x<height>, 64 to 8192 each");
    monitor.cbSize = sizeof(monitor);
    GetMonitorInfo (MonitorFromWindow (win_hwnd, MONITOR_DEFAULTTOPRIMARY), &monitor);
    RT_SetRenderSize (w, h, monitor.rcMonitor.right - monitor.rcMonitor.left,
		      monitor.rcMonitor.bottom - monitor.rcMonitor.top);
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


// The script's window command: fullscreen as Alt+Enter toggles it, or a client size.
void I_SetWindow (boolean fullscreen, int width, int height)
{
    RECT	rect;

    if (fullscreen || win_fullscreen)
	I_ToggleFullscreen ();
    if (fullscreen)
	return;
    rect.left = rect.top = 0;
    rect.right = width;
    rect.bottom = height;
    AdjustWindowRect (&rect, GetWindowLong (win_hwnd, GWL_STYLE), FALSE);
    SetWindowPos (win_hwnd, NULL, 0, 0, rect.right - rect.left, rect.bottom - rect.top,
		  SWP_NOMOVE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_NOACTIVATE);
}


// -renderer sw (the default) blits with GDI; rt presents with Vulkan, or falls back to GDI.
// swsplit blits with GDI too, the 3D view drawn into a screen of its own and composed.
static void I_InitRenderer (void)
{
    char	*name;
    int		p;
#ifdef DOOM_RT
    int		flags = 0;
#endif

    p = M_CheckParm ("-renderer");
    name = (p && p < myargc-1) ? myargv[p+1] : "sw";
    if (!strcmp (name, "sw"))
	return;
    if (!strcmp (name, "swsplit"))
    {
	d_splitview = true;
	viewscreen = I_AllocLow (SCREENWIDTH*SCREENHEIGHT);
	return;
    }
    if (strcmp (name, "rt"))
	I_Error ("I_InitGraphics: unknown renderer %s (sw, swsplit or rt)", name);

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
    I_InitRenderSize ();
    if (M_CheckParm ("-rtcheck"))
	flags |= RT_INIT_CHECK;
    if (M_CheckParm ("-rtnrdtest"))
	flags |= RT_INIT_NRDTEST;
    if (M_CheckParm ("-nonrd"))
	flags |= RT_INIT_NONRD;
    if (M_CheckParm ("-rtcompare"))
	flags |= RT_INIT_COMPARE;
    I_InitPathOptions ();
    I_InitVoxelOptions ();
    win_rt = RT_Init (win_hwnd, flags) != 0;
    // The GPU draws the 3D view where screenmask leaves it; only -rtcompare has the
    // software view draw into screens[0] under it, to compare with.
    d_splitview = win_rt;
    if (!win_rt && (flags & RT_INIT_NRDTEST))
	I_Error ("I_InitGraphics: -rtnrdtest needs the Vulkan renderer");
    if (!win_rt)
	printf ("I_InitGraphics: no Vulkan renderer, GDI draws the window\n");
#else
    printf ("I_InitGraphics: built without DOOM_RT, GDI draws the window\n");
#endif
}


void I_InitGraphics(void)
{
    static int		firsttime=1;
    WNDCLASSEXA		wc;
    MONITORINFO		monitor;
    POINT		origin = { 0, 0 };
    RAWINPUTDEVICE	mouse;
    RECT		rect;
    DWORD		style;
    int			workw, workh;
    int			scale;
    int			w, h;

    if (!firsttime)
	return;
    firsttime = 0;

    // Real pixels on a scaled desktop, not a blurred bitmap.
    SetProcessDpiAwarenessContext (DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    memset (&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_OWNDC | CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = I_WindowProc;
    wc.hInstance = GetModuleHandle (NULL);
    wc.hIcon = LoadIcon (NULL, IDI_APPLICATION);
    wc.hCursor = LoadCursor (NULL, IDC_ARROW);
    wc.lpszClassName = "DoomWindow";
    if (!RegisterClassExA (&wc))
	I_Error ("I_InitGraphics: RegisterClassEx failed (%lu)", GetLastError ());

    // The largest whole multiple of 320x240 that takes at most 3/4 of the screen.
    monitor.cbSize = sizeof(monitor);
    GetMonitorInfo (MonitorFromPoint (origin, MONITOR_DEFAULTTOPRIMARY), &monitor);
    workw = monitor.rcWork.right - monitor.rcWork.left;
    workh = monitor.rcWork.bottom - monitor.rcWork.top;
    scale = workw * 3 / 4 / 320;
    if (scale > workh * 3 / 4 / 240)
	scale = workh * 3 / 4 / 240;
    if (scale < 1)
	scale = 1;

    style = WS_OVERLAPPEDWINDOW;
    rect.left = rect.top = 0;
    rect.right = 320 * scale;
    rect.bottom = 240 * scale;
    AdjustWindowRect (&rect, style, FALSE);
    w = rect.right - rect.left;
    h = rect.bottom - rect.top;

    win_hwnd = CreateWindowExA (0, wc.lpszClassName, "DOOM", style,
				monitor.rcWork.left + (workw - w) / 2,
				monitor.rcWork.top + (workh - h) / 2,
				w, h, NULL, NULL, wc.hInstance, NULL);
    if (!win_hwnd)
	I_Error ("I_InitGraphics: CreateWindowEx failed (%lu)", GetLastError ());

    win_dc = GetDC (win_hwnd);
    SetStretchBltMode (win_dc, COLORONCOLOR);

    memset (&win_bmi, 0, sizeof(win_bmi));
    win_bmi.bmiHeader.biSize = sizeof(win_bmi.bmiHeader);
    win_bmi.bmiHeader.biWidth = SCREENWIDTH;
    win_bmi.bmiHeader.biHeight = -SCREENHEIGHT;		// top-down
    win_bmi.bmiHeader.biPlanes = 1;
    win_bmi.bmiHeader.biBitCount = 32;
    win_bmi.bmiHeader.biCompression = BI_RGB;

    // -nomouse leaves the mouse to the desktop, for runs beside other work.
    win_usemouse = usemouse && !M_CheckParm ("-nomouse");
    if (win_usemouse)
    {
	mouse.usUsagePage = 0x01;	// generic desktop
	mouse.usUsage = 0x02;		// mouse
	mouse.dwFlags = 0;
	mouse.hwndTarget = win_hwnd;
	if (!RegisterRawInputDevices (&mouse, 1, sizeof(mouse)))
	    win_usemouse = false;
    }

    // -noactivate shows the window without taking the focus.
    ShowWindow (win_hwnd, M_CheckParm ("-noactivate") ? SW_SHOWNOACTIVATE : SW_SHOW);
    if (M_CheckParm ("-fullscreen"))
	I_ToggleFullscreen ();

    printf ("I_InitGraphics: %dx%d window, %d x 320x240\n",
	    320 * scale, 240 * scale, scale);

    I_InitRenderer ();
    UpdateWindow (win_hwnd);
}
