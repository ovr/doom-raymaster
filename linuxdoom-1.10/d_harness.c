// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The test harness. Rendering work is judged on frames that repeat byte for
// byte: -fixedfps replaces the clock, -captureat names the frames to write,
// -statehash proves the game itself did not change, -script plays input.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
// Not i_port.h: its io.h and fcntl.h declare open and close, which clash with p_spec.h.
#ifdef _WIN32
#include <direct.h>
#define mkdir(path, mode)	_mkdir (path)
#define strcasecmp		_stricmp
#define strdup			_strdup
#else
#include <sys/stat.h>
#include <strings.h>
#endif

#include "doomdef.h"
#include "doomstat.h"
#include "d_main.h"
#include "m_argv.h"
#include "i_system.h"
#include "i_video.h"
#include "p_local.h"
#include "g_game.h"

#include "d_harness.h"
#include "rt_game.h"

extern int	prndindex;
extern int	screenblocks;
extern int	key_use;

boolean		harness_fixedfps;
boolean		harness_scriptinput;
boolean		harness_hudmessages = true;
double		harness_camerapitch;

static int		fixedfps;

#define MAXCAPTURES	256

typedef struct
{
    boolean	tic;		// tic:N, else frame:N
    int		n;
    boolean	done;
} capture_t;

static capture_t	captures[MAXCAPTURES];
static int		numcaptures;
static int		capturesleft;
static char*		capturedir = ".";
static boolean		captureexit;
static int		framecount;

static FILE*		statehash;
static uint32_t		crctable[256];

typedef struct
{
    fixed_t	x;
    fixed_t	y;
    fixed_t	z;
    angle_t	angle;
    boolean	zgiven;
    boolean	pitchgiven;
    double	pitch;
} camera_t;

static boolean		camera;
static camera_t		cameraarg;

static boolean		notarget;

static int		screenblocks_cfg;
static int		screenblocks_arg;

// -script: one command per line, run at the start of the frame it falls due on.
#define MAXSCRIPT	16384	// a camera path sets the camera every tic
#define MAXARGS		8
#define MAXPENDING	16

typedef enum { when_start, when_tic, when_frame } when_t;

typedef struct
{
    when_t	when;
    int		n;
    int		argc;
    char*	argv[MAXARGS];
    int		line;
    boolean	done;
} scriptcmd_t;

static scriptcmd_t	script[MAXSCRIPT];
static int		scriptlength;
static char*		scriptname;

static char*		pendingcaptures[MAXPENDING];
static int		numpendingcaptures;
static boolean		pendingquit;
static boolean		usekeyheld;
static int		usemaketic;


// A number on its own, so that "-1024" is a coordinate and not an option.
static boolean ParseNumber (char* s, double* value)
{
    char*	end;

    *value = strtod (s, &end);
    return end != s && *end == 0;
}

static fixed_t ToFixed (double v)
{
    return (fixed_t) floor (v * FRACUNIT + 0.5);
}

// Degrees, 0 = east, counter-clockwise, to a BAM angle.
static angle_t ToAngle (double degrees)
{
    degrees = fmod (degrees, 360.0);
    if (degrees < 0)
	degrees += 360.0;
    return (angle_t) (uint64_t) floor (degrees / 360.0 * 4294967296.0 + 0.5);
}

// Creates the folder and its parents; existing ones are fine.
static void MakeDir (char* path)
{
    char	buf[1024];
    char*	p;

    if (strlen (path) >= sizeof(buf))
	I_Error ("-capture: path too long");
    strcpy (buf, path);
    for (p = buf + 1 ; *p ; p++)
    {
	if (*p != '/' && *p != '\\')
	    continue;
	*p = 0;
	if (p[-1] != ':')
	    mkdir (buf, 0777);
	*p = '/';
    }
    mkdir (buf, 0777);
}

static void ParseCaptures (char* list)
{
    char	buf[1024];
    char*	item;
    char*	end;
    capture_t*	c;

    if (strlen (list) >= sizeof(buf))
	I_Error ("-captureat: list too long");
    strcpy (buf, list);

    for (item = strtok (buf, ",") ; item ; item = strtok (NULL, ","))
    {
	if (numcaptures == MAXCAPTURES)
	    I_Error ("-captureat: more than %d captures", MAXCAPTURES);
	c = &captures[numcaptures];
	if (!strncmp (item, "tic:", 4))
	    c->tic = true;
	else if (!strncmp (item, "frame:", 6))
	    c->tic = false;
	else
	    I_Error ("-captureat: \"%s\" is not tic:<N> or frame:<N>", item);

	c->n = strtol (strchr (item, ':') + 1, &end, 10);
	if (*end || end == strchr (item, ':') + 1 || c->n < 0)
	    I_Error ("-captureat: bad number in \"%s\"", item);
	numcaptures++;
    }
    capturesleft = numcaptures;
}

// <x> <y> <angle> [<z> [<pitch>]]; returns the count of numbers taken, 0 if too few.
static int ParseCamera (char** argv, int argc, camera_t* cam)
{
    double	v[5];
    int		n;

    for (n = 0 ; n < 5 && n < argc ; n++)
	if (!ParseNumber (argv[n], &v[n]))
	    break;
    if (n < 3)
	return 0;

    memset (cam, 0, sizeof(*cam));
    cam->x = ToFixed (v[0]);
    cam->y = ToFixed (v[1]);
    cam->angle = ToAngle (v[2]);
    if (n > 3)
    {
	cam->zgiven = true;
	cam->z = ToFixed (v[3]);
    }
    if (n > 4)
    {
	cam->pitchgiven = true;
	cam->pitch = v[4];
    }
    return n;
}

// Freelook's pitch in degrees, up positive; G_SetLookPitch keeps it within 60.
static void SetPitch (double degrees)
{
    degrees = degrees > 90 ? 90 : degrees < -90 ? -90 : degrees;
    G_SetLookPitch ((int) (degrees * (ANG90 / 90.0)));
}

// Puts the console player there: not P_TeleportMove, so no telefrag, and any spot will do.
static void PlaceCamera (camera_t* cam)
{
    player_t*	player;
    mobj_t*	mo;

    player = &players[consoleplayer];
    mo = player->mo;
    if (gamestate != GS_LEVEL || !mo)
    {
	printf ("D_Harness: camera ignored, no level\n");
	return;
    }

    P_UnsetThingPosition (mo);
    mo->x = cam->x;
    mo->y = cam->y;
    P_SetThingPosition (mo);
    mo->floorz = mo->subsector->sector->floorheight;
    mo->ceilingz = mo->subsector->sector->ceilingheight;
    mo->z = cam->zgiven ? cam->z : mo->floorz;
    mo->angle = cam->angle;
    mo->momx = mo->momy = mo->momz = 0;

    player->viewheight = VIEWHEIGHT;
    player->deltaviewheight = 0;
    player->viewz = mo->z + VIEWHEIGHT;
    R_InterpSnapMobj (mo);
    R_InterpSnapPlayer (player);
    if (cam->pitchgiven)
	SetPitch (cam->pitch);
}


static const struct
{
    char*	name;
    int		key;
} keynames[] =
{
    {"escape", KEY_ESCAPE}, {"esc", KEY_ESCAPE}, {"enter", KEY_ENTER},
    {"tab", KEY_TAB}, {"space", ' '}, {"backspace", KEY_BACKSPACE},
    {"pause", KEY_PAUSE}, {"minus", KEY_MINUS}, {"equals", KEY_EQUALS},
    {"up", KEY_UPARROW}, {"down", KEY_DOWNARROW},
    {"left", KEY_LEFTARROW}, {"right", KEY_RIGHTARROW},
    {"ctrl", KEY_RCTRL}, {"shift", KEY_RSHIFT}, {"alt", KEY_RALT},
    {"f1", KEY_F1}, {"f2", KEY_F2}, {"f3", KEY_F3}, {"f4", KEY_F4},
    {"f5", KEY_F5}, {"f6", KEY_F6}, {"f7", KEY_F7}, {"f8", KEY_F8},
    {"f9", KEY_F9}, {"f10", KEY_F10}, {"f11", KEY_F11}, {"f12", KEY_F12},
    {"home", KEY_HOME}, {"end", KEY_END}, {"pgup", KEY_PGUP}, {"pgdn", KEY_PGDN},
    {"ins", KEY_INS},
};

// A name from the table or a single character: the DOOM key, 0 for none.
static int KeyByName (char* name)
{
    int		i;

    for (i = 0 ; i < sizeof(keynames)/sizeof(keynames[0]) ; i++)
	if (!strcasecmp (name, keynames[i].name))
	    return keynames[i].key;
    if (strlen (name) == 1 && isprint ((unsigned char) name[0]))
	return tolower ((unsigned char) name[0]);
    return 0;
}

// Script lines are checked at load, so that a typo fails before the run, not in it.
static void CheckCommand (scriptcmd_t* c)
{
    camera_t	cam;
    double	pitch;
    char*	cmd;
    int		w, h;

    cmd = c->argv[0];
    if (!strcmp (cmd, "key"))
    {
	if (c->argc != 3 || (strcmp (c->argv[1], "down") && strcmp (c->argv[1], "up"))
	    || !KeyByName (c->argv[2]))
	    I_Error ("%s:%d: key down|up <name>", scriptname, c->line);
    }
    else if (!strcmp (cmd, "use") || !strcmp (cmd, "quit"))
    {
	if (c->argc != 1)
	    I_Error ("%s:%d: %s takes no arguments", scriptname, c->line, cmd);
    }
    else if (!strcmp (cmd, "camera"))
    {
	if (ParseCamera (c->argv + 1, c->argc - 1, &cam) != c->argc - 1)
	    I_Error ("%s:%d: camera <x> <y> <angle> [<z> [<pitch>]]", scriptname, c->line);
    }
    else if (!strcmp (cmd, "capture"))
    {
	if (c->argc != 2)
	    I_Error ("%s:%d: capture <name>", scriptname, c->line);
    }
    else if (!strcmp (cmd, "pitch"))
    {
	if (c->argc != 2 || !ParseNumber (c->argv[1], &pitch))
	    I_Error ("%s:%d: pitch <degrees>", scriptname, c->line);
    }
    else if (!strcmp (cmd, "window"))
    {
	if (c->argc != 2 || (strcmp (c->argv[1], "fullscreen")
			     && (sscanf (c->argv[1], "%dx%d", &w, &h) != 2 || w < 64 || h < 64)))
	    I_Error ("%s:%d: window fullscreen|<width>x<height>", scriptname, c->line);
    }
    else if (!strcmp (cmd, "rt"))
    {
	if (!RTG_ScriptCommand (c->argc - 1, c->argv + 1, false))
	    I_Error ("%s:%d: rt light classic|path, split off|on|sweep|<0..1>, show <view>, "
		     "ao <0..1>, aorange <8..1024>, voxels on|off or filter on|off", scriptname, c->line);
    }
    else
	I_Error ("%s:%d: unknown command \"%s\"", scriptname, c->line, cmd);
}

static void LoadScript (char* name)
{
    FILE*	f;
    char	line[512];
    char*	tok[MAXARGS + 2];
    char*	end;
    int		ntok;
    int		lineno;
    int		first;
    scriptcmd_t*	c;

    scriptname = name;
    f = fopen (name, "r");
    if (!f)
	I_Error ("-script: can't open %s", name);

    for (lineno = 1 ; fgets (line, sizeof(line), f) ; lineno++)
    {
	if (strchr (line, '#'))
	    *strchr (line, '#') = 0;
	ntok = 0;
	for (tok[ntok] = strtok (line, " \t\r\n") ; tok[ntok] ; tok[ntok] = strtok (NULL, " \t\r\n"))
	    if (++ntok == MAXARGS + 2)
		I_Error ("%s:%d: too many words", name, lineno);
	if (!ntok)
	    continue;
	if (scriptlength == MAXSCRIPT)
	    I_Error ("%s: more than %d commands", name, MAXSCRIPT);

	c = &script[scriptlength];
	c->line = lineno;
	if (!strcmp (tok[0], "start"))
	{
	    c->when = when_start;
	    first = 1;
	}
	else if (!strcmp (tok[0], "tic") || !strcmp (tok[0], "frame"))
	{
	    c->when = tok[0][0] == 't' ? when_tic : when_frame;
	    if (ntok < 2 || (c->n = strtol (tok[1], &end, 10), *end) || c->n < 0)
		I_Error ("%s:%d: %s <N> <command>", name, lineno, tok[0]);
	    first = 2;
	}
	else
	    I_Error ("%s:%d: a line starts with start, tic <N> or frame <N>", name, lineno);

	if (ntok <= first)
	    I_Error ("%s:%d: no command", name, lineno);
	for (c->argc = 0 ; first + c->argc < ntok ; c->argc++)
	    c->argv[c->argc] = strdup (tok[first + c->argc]);
	CheckCommand (c);
	scriptlength++;
    }
    fclose (f);
}

// Under -fixedfps window input is dropped; the script's goes through.
static void PostKey (evtype_t type, int key)
{
    event_t	event;

    event.type = type;
    event.data1 = key;
    event.data2 = event.data3 = 0;
    harness_scriptinput = true;
    D_PostEvent (&event);
    harness_scriptinput = false;
}

static void RunCommand (scriptcmd_t* c)
{
    camera_t	cam;
    double	pitch;
    char*	cmd;
    int		w, h;

    cmd = c->argv[0];
    if (!strcmp (cmd, "key"))
	PostKey (c->argv[1][0] == 'd' ? ev_keydown : ev_keyup, KeyByName (c->argv[2]));
    else if (!strcmp (cmd, "use"))
    {
	PostKey (ev_keydown, key_use);
	usekeyheld = true;
	usemaketic = maketic;
    }
    else if (!strcmp (cmd, "camera"))
    {
	ParseCamera (c->argv + 1, c->argc - 1, &cam);
	PlaceCamera (&cam);
    }
    else if (!strcmp (cmd, "capture"))
    {
	if (numpendingcaptures == MAXPENDING)
	    I_Error ("%s:%d: more than %d captures in a frame", scriptname, c->line, MAXPENDING);
	pendingcaptures[numpendingcaptures++] = c->argv[1];
    }
    else if (!strcmp (cmd, "pitch"))
    {
	ParseNumber (c->argv[1], &pitch);
	SetPitch (pitch);
    }
    else if (!strcmp (cmd, "window"))
    {
	if (!strcmp (c->argv[1], "fullscreen"))
	    I_SetWindow (true, 0, 0);
	else if (sscanf (c->argv[1], "%dx%d", &w, &h) == 2)
	    I_SetWindow (false, w, h);
    }
    else if (!strcmp (cmd, "rt"))
	RTG_ScriptCommand (c->argc - 1, c->argv + 1, true);
    else if (!strcmp (cmd, "quit"))
	pendingquit = true;
}

void D_HarnessInit (void)
{
    int		p;
    int		i;
    uint32_t	c;

    p = M_CheckParm ("-fixedfps");
    if (p)
    {
	if (p < myargc - 1)
	    fixedfps = atoi (myargv[p + 1]);
	if (fixedfps < 1)
	    I_Error ("-fixedfps needs a frame rate of 1 or more");
	harness_fixedfps = true;
	I_SetFixedFPS (fixedfps);
    }

    p = M_CheckParm ("-capture");
    if (p && p < myargc - 1)
    {
	capturedir = myargv[p + 1];
	MakeDir (capturedir);
    }
    p = M_CheckParm ("-captureat");
    if (p && p < myargc - 1)
	ParseCaptures (myargv[p + 1]);
    captureexit = M_CheckParm ("-captureexit") && numcaptures;

    p = M_CheckParm ("-statehash");
    if (p && p < myargc - 1)
    {
	// Binary: LF lines, the same file on every system.
	statehash = fopen (myargv[p + 1], "wb");
	if (!statehash)
	    I_Error ("-statehash: can't create %s", myargv[p + 1]);
	for (i = 0 ; i < 256 ; i++)
	{
	    c = i;
	    for (p = 0 ; p < 8 ; p++)
		c = c & 1 ? 0xedb88320 ^ (c >> 1) : c >> 1;
	    crctable[i] = c;
	}
    }

    p = M_CheckParm ("-camera");
    if (p)
    {
	if (!ParseCamera (myargv + p + 1, myargc - p - 1, &cameraarg))
	    I_Error ("-camera needs <x> <y> <angle> [<z> [<pitch>]]");
	camera = true;
	harness_camerapitch = cameraarg.pitch;
    }

    notarget = M_CheckParm ("-notarget") != 0;

    p = M_CheckParm ("-screenblocks");
    if (p)
    {
	if (p >= myargc - 1 || atoi (myargv[p + 1]) < 3 || atoi (myargv[p + 1]) > 11)
	    I_Error ("-screenblocks needs a size from 3 to 11");
	screenblocks_cfg = screenblocks;
	screenblocks = screenblocks_arg = atoi (myargv[p + 1]);
    }

    p = M_CheckParm ("-hud");
    if (p && p < myargc - 1)
	harness_hudmessages = atoi (myargv[p + 1]) != 0;

    p = M_CheckParm ("-script");
    if (p)
    {
	if (p >= myargc - 1)
	    I_Error ("-script needs a file");
	LoadScript (myargv[p + 1]);
    }

    // -nodraw has no window: nothing to capture or resize.
    for (i = 0 ; nodrawers && i < scriptlength ; i++)
	if (!strcmp (script[i].argv[0], "capture") || !strcmp (script[i].argv[0], "window"))
	    I_Error ("%s:%d: -nodraw has no frame to %s", scriptname, script[i].line, script[i].argv[0]);
    if (nodrawers && numcaptures)
	I_Error ("-captureat: -nodraw has no frame to capture");

    if (fixedfps || numcaptures || statehash || camera || scriptlength)
	printf ("D_HarnessInit: fixedfps %d, %d captures in %s%s%s, %d script commands\n",
		fixedfps, numcaptures, capturedir,
		statehash ? ", state hash" : "", camera ? ", camera" : "", scriptlength);
}

void D_HarnessRestoreDefaults (void)
{
    if (screenblocks_arg && screenblocks == screenblocks_arg)
	screenblocks = screenblocks_cfg;
}

void D_HarnessFrameStart (void)
{
    scriptcmd_t*	c;
    int		i;

    // The use key goes up once a ticcmd has been built with it down.
    if (usekeyheld && maketic > usemaketic)
    {
	PostKey (ev_keyup, key_use);
	usekeyheld = false;
    }

    for (i = 0 ; i < scriptlength ; i++)
    {
	c = &script[i];
	if (c->done)
	    continue;
	if (c->when == when_tic && gametic < c->n)
	    continue;
	if (c->when == when_frame && framecount < c->n)
	    continue;
	c->done = true;
	RunCommand (c);
    }
}

void D_HarnessFrame (void)
{
    char	path[1100];
    capture_t*	c;
    int		i;

    for (i = 0 ; i < numpendingcaptures ; i++)
    {
	sprintf (path, "%s/%s.png", capturedir, pendingcaptures[i]);
	if (!I_CaptureFrame (path))
	    I_Error ("D_HarnessFrame: can't write %s", path);
    }
    numpendingcaptures = 0;

    for (i = 0 ; i < numcaptures && capturesleft ; i++)
    {
	c = &captures[i];
	if (c->done || (c->tic ? gametic < c->n : framecount != c->n))
	    continue;
	sprintf (path, "%s/%c%05d.png", capturedir, c->tic ? 't' : 'f', c->n);
	if (!I_CaptureFrame (path))
	    I_Error ("D_HarnessFrame: can't write %s", path);
	c->done = true;
	capturesleft--;
	if (!capturesleft && captureexit)
	    I_Quit ();
    }
    framecount++;

    if (pendingquit)
	I_Quit ();
}

boolean D_HarnessCaptureDue (void)
{
    capture_t*	c;
    int		i;

    if (numpendingcaptures)
	return true;
    for (i = 0 ; i < numcaptures && capturesleft ; i++)
    {
	c = &captures[i];
	if (!c->done && (c->tic ? gametic >= c->n : framecount == c->n))
	    return true;
    }
    return false;
}

void D_HarnessQuit (void)
{
    uint32_t	sum;
    int		count;
    int		i;

    if (!harness_fixedfps)
	return;
    printf ("D_Harness: %d frames, gametic %d\n", framecount, gametic);

    // The automap's lines, to compare the renderers' ML_MAPPED.
    if (gamestate != GS_LEVEL)
	return;
    sum = count = 0;
    for (i = 0 ; i < numlines ; i++)
	if (lines[i].flags & ML_MAPPED)
	{
	    count++;
	    sum = sum*31 + i;
	}
    printf ("D_Harness: %d of %d lines mapped (%08x)\n", count, numlines, sum);
}

void D_HarnessLevelLoaded (void)
{
    player_t*	player;

    player = &players[consoleplayer];
    if (notarget)
	player->cheats |= CF_NOTARGET;
    if (camera && player->mo)
	PlaceCamera (&cameraarg);
}

// CRC-32 (zlib's) over the value's 4 bytes, little-endian.
static uint32_t HashInt (uint32_t crc, int value)
{
    uint32_t	v;
    int		i;

    v = (uint32_t) value;
    for (i = 0 ; i < 4 ; i++, v >>= 8)
	crc = crctable[(crc ^ v) & 0xff] ^ (crc >> 8);
    return crc;
}

void D_HarnessTic (void)
{
    thinker_t*	th;
    mobj_t*	mo;
    player_t*	player;
    uint32_t	crc;
    int		i;
    int		j;

    if (!statehash || gamestate != GS_LEVEL)
	return;

    crc = 0xffffffff;
    for (th = thinkercap.next ; th != &thinkercap ; th = th->next)
    {
	if (th->function.acp1 != (actionf_p1) P_MobjThinker)
	    continue;
	mo = (mobj_t *) th;
	crc = HashInt (crc, mo->type);
	crc = HashInt (crc, mo->x);
	crc = HashInt (crc, mo->y);
	crc = HashInt (crc, mo->z);
	crc = HashInt (crc, (int) mo->angle);
	crc = HashInt (crc, mo->momx);
	crc = HashInt (crc, mo->momy);
	crc = HashInt (crc, mo->momz);
	crc = HashInt (crc, mo->health);
	crc = HashInt (crc, (int) (mo->state - states));
	crc = HashInt (crc, mo->flags);
    }

    for (i = 0 ; i < MAXPLAYERS ; i++)
    {
	if (!playeringame[i])
	    continue;
	player = &players[i];
	crc = HashInt (crc, player->health);
	crc = HashInt (crc, player->armorpoints);
	for (j = 0 ; j < NUMAMMO ; j++)
	    crc = HashInt (crc, player->ammo[j]);
	crc = HashInt (crc, player->readyweapon);
    }

    crc = HashInt (crc, prndindex);
    fprintf (statehash, "%d %08x\n", gametic, crc ^ 0xffffffff);
}
