// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "i_port.h"
#include "doomdef.h"
#include "doomstat.h"
#include "d_event.h"
#include "i_system.h"
#include "i_video.h"
#include "m_argv.h"
#include "g_game.h"
#include "d_replay.h"

#define REPLAY_VERSION	111	// long tics: the angleturn in 2 bytes, exactly as the game turned
#define DEMOMARKER	0x80
#define REPLAY_TAIL	70	// tics

typedef struct
{
    int		gametic;
    int		pitch;
    int		modern, width, height;
    boolean	rt;
} replayview_t;

static boolean		recording;
static byte		header[13];
static byte*		cmds;
static size_t		cmdbytes, cmdcap;
static replayview_t*	views;
static int		numviews, viewcap;
static boolean		ticrecorded;
static int		startgametic;
static char		taint[80];

// -viewlog: the pitch per demo tic, put back while the demo plays.
static int*		logpitch;
static int		numlogpitch;
static int		playtic;
static boolean		logloaded;

static void* D_Grow (void *p, size_t bytes)
{
    p = realloc (p, bytes);
    if (!p)
	I_Error ("D_Replay: out of memory");
    return p;
}

static void D_LoadViewLog (void)
{
    FILE*	f;
    char	line[256];
    int		p, index, tic, pitch, cap;

    logloaded = true;
    p = M_CheckParm ("-viewlog");
    if (!p || p == myargc-1)
	return;
    f = fopen (myargv[p+1], "r");
    if (!f)
	I_Error ("D_ReplayStart: can't open the -viewlog %s", myargv[p+1]);
    cap = 0;
    while (fgets (line, sizeof(line), f))
	if (sscanf (line, "%d %d %d", &index, &tic, &pitch) == 3 && index == numlogpitch)
	{
	    if (numlogpitch == cap)
	    {
		cap = cap ? cap*2 : 4096;
		logpitch = D_Grow (logpitch, cap * sizeof(*logpitch));
	    }
	    logpitch[numlogpitch++] = pitch;
	}
    fclose (f);
    printf ("D_ReplayStart: the pitch of %d tics from %s\n", numlogpitch, myargv[p+1]);
}

void D_ReplayStart (int skill, int episode, int map)
{
    byte*	p;
    int		i;

    p = header;
    *p++ = REPLAY_VERSION;
    *p++ = skill;
    *p++ = episode;
    *p++ = map;
    *p++ = deathmatch;
    *p++ = respawnparm;
    *p++ = fastparm;
    *p++ = nomonsters;
    *p++ = consoleplayer;
    for (i=0 ; i<MAXPLAYERS ; i++)
	*p++ = playeringame[i];
    recording = true;
    cmdbytes = 0;
    numviews = 0;
    ticrecorded = false;
    startgametic = gametic;
    taint[0] = 0;
    playtic = 0;
    if (!logloaded)
	D_LoadViewLog ();
}

void D_ReplayStop (void)
{
    recording = false;
}

void D_ReplayTaint (const char *why)
{
    if (recording && !taint[0])
	snprintf (taint, sizeof(taint), "%s at gametic %d", why, gametic);
}

void D_ReplayTiccmd (const ticcmd_t *cmd)
{
    byte*	p;
    byte	buttons;

    // P_Ticker stands still while the menu is up; in the replay such tics would run.
    if (!recording || (gamestate == GS_LEVEL && !netgame && menuactive && !demoplayback
		       && players[consoleplayer].viewz != 1))
	return;
    if (cmdbytes + 5 > cmdcap)
    {
	cmdcap = cmdcap ? cmdcap*2 : 65536;
	cmds = D_Grow (cmds, cmdcap);
    }
    // A replay must not overwrite a savegame.
    buttons = cmd->buttons;
    if ((buttons & BT_SPECIAL) && (buttons & BT_SPECIALMASK) == BTS_SAVEGAME)
	buttons = 0;
    p = cmds + cmdbytes;
    p[0] = cmd->forwardmove;
    p[1] = cmd->sidemove;
    p[2] = cmd->angleturn & 255;
    p[3] = (cmd->angleturn >> 8) & 255;
    p[4] = buttons;
    cmdbytes += 5;
    ticrecorded = true;
}

void D_ReplayTicEnd (void)
{
    replayview_t*	v;

    if (demoplayback && logpitch)
    {
	if (playtic < numlogpitch)
	    G_SetLookPitch (logpitch[playtic]);
	playtic++;
    }
    if (!ticrecorded)
	return;
    ticrecorded = false;
    if (numviews == viewcap)
    {
	viewcap = viewcap ? viewcap*2 : 4096;
	views = D_Grow (views, viewcap * sizeof(*views));
    }
    v = &views[numviews++];
    v->gametic = gametic;
    v->pitch = lookpitch;
    v->rt = I_GetView (&v->modern, &v->width, &v->height);
}

// The options a replay leaves out: what starts a game, scripts it or records it.
static const char* dropped[] =
{
    "-playdemo", "-timedemo", "-record", "-warp", "-skill", "-episode", "-loadgame",
    "-script", "-capture", "-captureat", "-captureexit", "-statehash", "-rtdebug",
    "-viewlog", "-rtfault", "-maxdemo", "-rtsize", NULL
};

static boolean D_IsOption (const char *arg)
{
    return arg[0] == '-' && !isdigit ((unsigned char) arg[1]) && arg[1] != '.';
}

static void D_Append (char *out, size_t size, const char *arg)
{
    size_t	n;

    n = strlen (out);
    snprintf (out + n, size - n, strchr (arg, ' ') ? "%s\"%s\"" : "%s%s", n ? " " : "", arg);
}

static void D_ReplayCommand (char *out, size_t size, const char *base)
{
    char	arg[600];
    int		i, j, modern, width, height, tic;
    boolean	drop;

    out[0] = 0;
    D_Append (out, size, myargv[0]);
    for (i=1 ; i<myargc ; )
    {
	drop = false;
	for (j=0 ; dropped[j] ; j++)
	    if (!strcasecmp (myargv[i], dropped[j]))
		drop = true;
	// The fault's tic counts from the replay's start.
	if (!strcasecmp (myargv[i], "-rtfault") && i < myargc-1)
	{
	    tic = i < myargc-2 && !D_IsOption (myargv[i+2]) ? atoi (myargv[i+2]) : 0;
	    snprintf (arg, sizeof(arg), "%d", tic > startgametic ? tic - startgametic : 0);
	    D_Append (out, size, "-rtfault");
	    D_Append (out, size, myargv[i+1]);
	    D_Append (out, size, arg);
	}
	if (!drop)
	    D_Append (out, size, myargv[i]);
	for (i++ ; i<myargc && !D_IsOption (myargv[i]) ; i++)
	    if (!drop)
		D_Append (out, size, myargv[i]);
    }
    snprintf (arg, sizeof(arg), "%s.lmp", base);
    D_Append (out, size, "-playdemo");
    D_Append (out, size, arg);
    snprintf (arg, sizeof(arg), "%s.view.txt", base);
    D_Append (out, size, "-viewlog");
    D_Append (out, size, arg);
    if (I_GetView (&modern, &width, &height))
    {
	snprintf (arg, sizeof(arg), "%dx%d", width, height);
	D_Append (out, size, "-rtsize");
	D_Append (out, size, arg);
    }
    D_Append (out, size, "-rtdebug");
    D_Append (out, size, "gpuav");
}

void D_ReplayCrash (const char *report)
{
    char		base[512], path[600], command[4096];
    FILE*		f;
    size_t		n;
    int			i;
    replayview_t*	v;

    if (!recording)
    {
	printf ("D_ReplayCrash: no game since the title loop, nothing to replay\n");
	return;
    }
    n = strlen (report);
    if (n > 4 && !strcmp (report + n - 4, ".txt"))
	n -= 4;
    if (n >= sizeof(base))
	return;
    memcpy (base, report, n);
    base[n] = 0;

    snprintf (path, sizeof(path), "%s.lmp", base);
    f = fopen (path, "wb");
    if (!f)
    {
	printf ("D_ReplayCrash: can't write %s\n", path);
	return;
    }
    fwrite (header, 1, sizeof(header), f);
    fwrite (cmds, 1, cmdbytes, f);
    // Then standing still: a GPU page fault shows frames after it, past the tics recorded.
    for (i=0 ; i<REPLAY_TAIL*5 ; i++)
	fputc (0, f);
    fputc (DEMOMARKER, f);
    fclose (f);

    snprintf (path, sizeof(path), "%s.view.txt", base);
    f = fopen (path, "w");
    if (f)
    {
	fprintf (f, "# demo tic, gametic, lookpitch, renderer and 3D view\n");
	for (i=0 ; i<numviews ; i++)
	{
	    v = &views[i];
	    if (v->rt)
		fprintf (f, "%d %d %d rt %s %dx%d\n", i, v->gametic, v->pitch,
			 v->modern ? "modern" : "classic", v->width, v->height);
	    else
		fprintf (f, "%d %d %d sw\n", i, v->gametic, v->pitch);
	}
	fclose (f);
    }

    D_ReplayCommand (command, sizeof(command), base);
    printf ("D_ReplayCrash: %s.lmp holds %d tics from gametic %d on, then %d standing still\n", base, numviews,
	    startgametic, REPLAY_TAIL);
    printf ("D_ReplayCrash: replay: %s\n", command);
    if (taint[0])
	printf ("D_ReplayCrash: the replay won't match: %s\n", taint);
    fflush (stdout);
    f = fopen (report, "a");
    if (f)
    {
	fprintf (f, "\nReplay: %s.lmp, %d tics from gametic %d on (the demo's tic 0), then %d standing still\n",
		 base, numviews, startgametic, REPLAY_TAIL);
	fprintf (f, "  %s\n", command);
	if (taint[0])
	    fprintf (f, "  It won't match: %s\n", taint);
	fclose (f);
    }
}
