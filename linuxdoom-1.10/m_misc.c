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
//
// $Log:$
//
// DESCRIPTION:
//	Main loop menu stuff.
//	Default Config File.
//	PNG Screenshots.
//
//-----------------------------------------------------------------------------

static const char
rcsid[] = "$Id: m_misc.c,v 1.6 1997/02/03 22:45:10 b1 Exp $";

#include <stdlib.h>
#include <string.h>
#include "i_port.h"

#include <ctype.h>


#include "doomdef.h"

#include "z_zone.h"

#include "m_swap.h"
#include "m_argv.h"

#include "w_wad.h"

#include "i_system.h"
#include "i_video.h"
#include "v_video.h"

#include "hu_stuff.h"

// State.
#include "doomstat.h"

// Data.
#include "dstrings.h"

#include "m_misc.h"
#include "d_harness.h"
#include "d_main.h"
#include "rt_game.h"

//
// M_DrawText
// Returns the final X coordinate
// HU_Init must have been called to init the font
//
extern patch_t*		hu_font[HU_FONTSIZE];

int
M_DrawText
( int		x,
  int		y,
  boolean	direct,
  char*		string )
{
    int 	c;
    int		w;

    while (*string)
    {
	c = toupper(*string) - HU_FONTSTART;
	string++;
	if (c < 0 || c> HU_FONTSIZE)
	{
	    x += 4;
	    continue;
	}
		
	w = SHORT (hu_font[c]->width);
	if (x+w > SCREENWIDTH)
	    break;
	if (direct)
	    V_DrawPatchDirect(x, y, 0, hu_font[c]);
	else
	    V_DrawPatch(x, y, 0, hu_font[c]);
	x+=w;
    }

    return x;
}




//
// M_WriteFile
//
#ifndef O_BINARY
#define O_BINARY 0
#endif

boolean
M_WriteFile
( char const*	name,
  void*		source,
  int		length )
{
    int		handle;
    int		count;
	
    handle = open ( name, O_WRONLY | O_CREAT | O_TRUNC | O_BINARY, 0666);

    if (handle == -1)
	return false;

    count = write (handle, source, length);
    close (handle);
	
    if (count < length)
	return false;
		
    return true;
}


//
// M_ReadFile
//
int
M_ReadFile
( char const*	name,
  byte**	buffer )
{
    int	handle, count, length;
    struct stat	fileinfo;
    byte		*buf;
	
    handle = open (name, O_RDONLY | O_BINARY, 0666);
    if (handle == -1)
	I_Error ("Couldn't read file %s", name);
    if (fstat (handle,&fileinfo) == -1)
	I_Error ("Couldn't read file %s", name);
    length = fileinfo.st_size;
    buf = Z_Malloc (length, PU_STATIC, NULL);
    count = read (handle, buf, length);
    close (handle);
	
    if (count < length)
	I_Error ("Couldn't read file %s", name);
		
    *buffer = buf;
    return length;
}


//
// DEFAULTS
//
int		usemouse;
int		usejoystick;

extern int	key_right;
extern int	key_left;
extern int	key_up;
extern int	key_down;

extern int	key_strafeleft;
extern int	key_straferight;

extern int	key_fire;
extern int	key_use;
extern int	key_strafe;
extern int	key_speed;
extern int	key_lookup;
extern int	key_lookdown;
extern int	key_lookcenter;
extern int	key_up2;
extern int	key_down2;
extern int	key_strafeleft2;
extern int	key_straferight2;
extern int	key_use2;
extern int	mouselook;

extern int	mousebfire;
extern int	mousebstrafe;
extern int	mousebforward;

extern int	joybfire;
extern int	joybstrafe;
extern int	joybuse;
extern int	joybspeed;

extern int	viewwidth;
extern int	viewheight;

extern int	mouseSensitivity;
extern int	showMessages;

extern int	detailLevel;

extern int	screenblocks;

extern int	showMessages;

// machine-independent sound params
extern	int	numChannels;


// UNIX hack, to be removed.
#ifdef SNDSERV
extern char*	sndserver_filename;
extern int	mb_used;
#endif

#ifdef LINUX
char*		mousetype;
char*		mousedev;
#endif

extern char*	chat_macros[];



// A string default keeps its pointer in defaultvalue and points
// location at a char*; numbers stay within +-0xfff (see DEFAULT_ISSTRING).
typedef struct
{
    char*	name;
    void*	location;
    intptr_t	defaultvalue;
    int		scantranslate;		// PC scan code hack
    int		untranslated;		// lousy hack
} default_t;

#define DEFAULT_ISSTRING(d)	((d)->defaultvalue <= -0xfff || (d)->defaultvalue >= 0xfff)

default_t	defaults[] =
{
    {"mouse_sensitivity",&mouseSensitivity, 5},
    {"sfx_volume",&snd_SfxVolume, 8},
    {"music_volume",&snd_MusicVolume, 8},
    {"show_messages",&showMessages, 1},


    {"key_right",&key_right, KEY_RIGHTARROW},
    {"key_left",&key_left, KEY_LEFTARROW},
    {"key_up",&key_up, KEY_UPARROW},
    {"key_down",&key_down, KEY_DOWNARROW},
    {"key_strafeleft",&key_strafeleft, ','},
    {"key_straferight",&key_straferight, '.'},

    {"key_fire",&key_fire, KEY_RCTRL},
    {"key_use",&key_use, ' '},
    {"key_strafe",&key_strafe, KEY_RALT},
    {"key_speed",&key_speed, KEY_RSHIFT},
    {"key_lookup",&key_lookup, KEY_PGUP},
    {"key_lookdown",&key_lookdown, KEY_PGDN},
    {"key_lookcenter",&key_lookcenter, KEY_END},
    {"key_up2",&key_up2, 'w'},
    {"key_down2",&key_down2, 's'},
    {"key_strafeleft2",&key_strafeleft2, 'a'},
    {"key_straferight2",&key_straferight2, 'd'},
    {"key_use2",&key_use2, 'e'},

// UNIX hack, to be removed.
#ifdef SNDSERV
    {"sndserver", &sndserver_filename, (intptr_t) "sndserver"},
    {"mb_used", &mb_used, 2},
#endif

#ifdef LINUX
    {"mousedev", &mousedev, (intptr_t)"/dev/ttyS0"},
    {"mousetype", &mousetype, (intptr_t)"microsoft"},
#endif

    {"use_mouse",&usemouse, 1},
    {"mouseb_fire",&mousebfire,0},
    {"mouseb_strafe",&mousebstrafe,1},
    {"mouseb_forward",&mousebforward,2},
    {"mouselook",&mouselook, 1},

    {"use_joystick",&usejoystick, 0},
    {"joyb_fire",&joybfire,0},
    {"joyb_strafe",&joybstrafe,1},
    {"joyb_use",&joybuse,3},
    {"joyb_speed",&joybspeed,2},

    {"screenblocks",&screenblocks, 9},
    {"detaillevel",&detailLevel, 0},

    {"snd_channels",&numChannels, 3},



    {"usegamma",&usegamma, 0},

    {"uncapped",&uncapped, 1},
    {"fps_limit",&fps_limit, 0},
    {"aspect_correct",&aspect_correct, 1},
    {"rtlight",&rt_lighting, 1},
    {"voxels",&rt_voxelpack, (intptr_t) ""},
    {"rtsplit",&rt_split, 0},
    {"rtsplitpos",&rt_splitpos, 50},
    {"rtshow",&rt_show, 0},
    {"rtao",&rt_ao, 60},
    {"rtaorange",&rt_aorange, 96},
    {"rtvoxels",&rt_voxels, 1},
    {"rtfilter",&rt_filter, 1},
    {"key_rtlight",&key_rtlight, KEY_INS},
    {"key_rtsplit",&key_rtsplit, KEY_HOME},
    {"key_rtshow",&key_rtshow, '\\'},
    {"key_rtao",&key_rtao, ';'},
    {"key_rtsplitleft",&key_rtsplitleft, '['},
    {"key_rtsplitright",&key_rtsplitright, ']'},
    {"key_rtvoxels",&key_rtvoxels, '\''},
    {"key_rtfilter",&key_rtfilter, '/'},

    {"chatmacro0", &chat_macros[0], (intptr_t) HUSTR_CHATMACRO0 },
    {"chatmacro1", &chat_macros[1], (intptr_t) HUSTR_CHATMACRO1 },
    {"chatmacro2", &chat_macros[2], (intptr_t) HUSTR_CHATMACRO2 },
    {"chatmacro3", &chat_macros[3], (intptr_t) HUSTR_CHATMACRO3 },
    {"chatmacro4", &chat_macros[4], (intptr_t) HUSTR_CHATMACRO4 },
    {"chatmacro5", &chat_macros[5], (intptr_t) HUSTR_CHATMACRO5 },
    {"chatmacro6", &chat_macros[6], (intptr_t) HUSTR_CHATMACRO6 },
    {"chatmacro7", &chat_macros[7], (intptr_t) HUSTR_CHATMACRO7 },
    {"chatmacro8", &chat_macros[8], (intptr_t) HUSTR_CHATMACRO8 },
    {"chatmacro9", &chat_macros[9], (intptr_t) HUSTR_CHATMACRO9 }

};

int	numdefaults;
char*	defaultfile;


//
// M_SaveDefaults
//
void M_SaveDefaults (void)
{
    int		i;
    int		v;
    FILE*	f;
	
    D_HarnessRestoreDefaults ();

    f = fopen (defaultfile, "w");
    if (!f)
	return; // can't write the file, but don't complain

    for (i=0 ; i<numdefaults ; i++)
    {
	if (!DEFAULT_ISSTRING(&defaults[i]))
	{
	    v = *(int *) defaults[i].location;
	    fprintf (f,"%s\t\t%i\n",defaults[i].name,v);
	} else {
	    fprintf (f,"%s\t\t\"%s\"\n",defaults[i].name,
		     * (char **) (defaults[i].location));
	}
    }
	
    fclose (f);
}


//
// M_LoadDefaults
//
extern byte	scantokey[128];

void M_LoadDefaults (void)
{
    int		i;
    int		len;
    FILE*	f;
    char	def[80];
    char	strparm[512];	// a path fits: the voxels key holds one
    char*	newstring;
    int		parm;
    boolean	isstring;
    
    // set everything to base values
    numdefaults = sizeof(defaults)/sizeof(defaults[0]);
    for (i=0 ; i<numdefaults ; i++)
    {
	if (DEFAULT_ISSTRING(&defaults[i]))
	    *(char **) defaults[i].location = (char *) defaults[i].defaultvalue;
	else
	    *(int *) defaults[i].location = (int) defaults[i].defaultvalue;
    }
    
    // check for a custom default file
    i = M_CheckParm ("-config");
    if (i && i<myargc-1)
    {
	defaultfile = myargv[i+1];
	printf ("	default file: %s\n",defaultfile);
    }
    else
	defaultfile = basedefault;
    
    // read the file in, overriding any set defaults
    f = fopen (defaultfile, "r");
    if (f)
    {
	while (!feof(f))
	{
	    isstring = false;
	    if (fscanf (f, "%79s %511[^\n]\n", def, strparm) == 2)
	    {
		if (strparm[0] == '"')
		{
		    // get a string default
		    isstring = true;
		    len = strlen(strparm);
		    newstring = (char *) malloc(len);
		    strparm[len-1] = 0;
		    strcpy(newstring, strparm+1);
		}
		else if (strparm[0] == '0' && strparm[1] == 'x')
		    sscanf(strparm+2, "%x", &parm);
		else
		    sscanf(strparm, "%i", &parm);
		for (i=0 ; i<numdefaults ; i++)
		    if (!strcmp(def, defaults[i].name))
		    {
			// A value of the wrong kind for its entry is dropped.
			if (isstring != DEFAULT_ISSTRING(&defaults[i]))
			    break;
			if (!isstring)
			    *(int *) defaults[i].location = parm;
			else
			    *(char **) defaults[i].location = newstring;
			break;
		    }
	    }
	}
		
	fclose (f);
    }
}


//
// SCREEN SHOTS
//

// The last presented frame as the player saw it (gamma too), as DOOMnn.png.
void M_ScreenShot (void)
{
    int		i;
    char	name[16];

    // find a file name to save it to
    for (i=0 ; i<=99 ; i++)
    {
	sprintf (name, "DOOM%02d.png", i);
	if (access(name,0) == -1)
	    break;	// file doesn't exist
    }
    if (i==100)
	I_Error ("M_ScreenShot: Couldn't create a PNG");

    if (I_CaptureFrame (name))
	players[consoleplayer].message = "screen shot";
    else
	players[consoleplayer].message = "screen shot failed";
}


