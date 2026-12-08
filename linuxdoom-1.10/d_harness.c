// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The test harness. Rendering work is judged on frames that repeat byte for
// byte: -fixedfps replaces the clock, -captureat names the frames to write,
// -statehash proves the game itself did not change.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <direct.h>	// not i_port.h: io.h's open and close clash with p_spec.h

#include "doomdef.h"
#include "doomstat.h"
#include "m_argv.h"
#include "i_system.h"
#include "i_video.h"
#include "p_local.h"

#include "d_harness.h"

extern int	prndindex;
extern int	screenblocks;

boolean		harness_fixedfps;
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

static boolean		camera;
static boolean		cameraz_given;
static fixed_t		camerax;
static fixed_t		cameray;
static fixed_t		cameraz;
static angle_t		cameraangle;

static boolean		notarget;

static int		screenblocks_cfg;
static int		screenblocks_arg;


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
	    _mkdir (buf);
	*p = '/';
    }
    _mkdir (buf);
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

static void ParseCamera (int p)
{
    double	v[5];
    int		n;

    for (n = 0 ; n < 5 && p + 1 + n < myargc ; n++)
	if (!ParseNumber (myargv[p + 1 + n], &v[n]))
	    break;
    if (n < 3)
	I_Error ("-camera needs <x> <y> <angle> [<z> [<pitch>]]");

    camera = true;
    camerax = ToFixed (v[0]);
    cameray = ToFixed (v[1]);
    cameraangle = ToAngle (v[2]);
    if (n > 3)
    {
	cameraz_given = true;
	cameraz = ToFixed (v[3]);
    }
    if (n > 4)
	harness_camerapitch = v[4];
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
	ParseCamera (p);

    notarget = M_CheckParm ("-notarget") != 0;

    p = M_CheckParm ("-screenblocks");
    if (p)
    {
	if (p >= myargc - 1 || atoi (myargv[p + 1]) < 3 || atoi (myargv[p + 1]) > 11)
	    I_Error ("-screenblocks needs a size from 3 to 11");
	screenblocks_cfg = screenblocks;
	screenblocks = screenblocks_arg = atoi (myargv[p + 1]);
    }

    if (fixedfps || numcaptures || statehash || camera)
	printf ("D_HarnessInit: fixedfps %d, %d captures in %s%s%s\n",
		fixedfps, numcaptures, capturedir,
		statehash ? ", state hash" : "", camera ? ", camera" : "");
}

void D_HarnessRestoreDefaults (void)
{
    if (screenblocks_arg && screenblocks == screenblocks_arg)
	screenblocks = screenblocks_cfg;
}

void D_HarnessFrame (void)
{
    char	path[1100];
    capture_t*	c;
    int		i;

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
}

void D_HarnessLevelLoaded (void)
{
    player_t*	player;
    mobj_t*	mo;

    player = &players[consoleplayer];
    if (notarget)
	player->cheats |= CF_NOTARGET;

    mo = player->mo;
    if (!camera || !mo)
	return;

    // Not P_TeleportMove: no telefrag, and any spot will do.
    P_UnsetThingPosition (mo);
    mo->x = camerax;
    mo->y = cameray;
    P_SetThingPosition (mo);
    mo->floorz = mo->subsector->sector->floorheight;
    mo->ceilingz = mo->subsector->sector->ceilingheight;
    mo->z = cameraz_given ? cameraz : mo->floorz;
    mo->angle = cameraangle;
    mo->momx = mo->momy = mo->momz = 0;

    player->viewheight = VIEWHEIGHT;
    player->deltaviewheight = 0;
    player->viewz = mo->z + VIEWHEIGHT;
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
