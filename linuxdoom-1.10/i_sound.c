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
//	System interface for sound: the id mixer, played through waveOut.
//
//	The game thread starts, moves and stops sounds in the channels;
//	an audio thread mixes them into a short queue of waveOut buffers
//	whenever the device hands one back. One lock guards the channels.
//
//-----------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>

#include "z_zone.h"

#include "i_system.h"
#include "i_sound.h"
#include "m_argv.h"
#include "m_misc.h"
#include "w_wad.h"

#include "doomdef.h"
#include "doomstat.h"


// Sound effects are padded to whole SAMPLECOUNT blocks.
#define SAMPLECOUNT		512
#define NUM_CHANNELS		8

#define SAMPLERATE		11025	// Hz

// The waveOut queue: OUT_BUFFERS of OUT_FRAMES stereo frames, 23 ms each.
#define OUT_BUFFERS		4
#define OUT_FRAMES		256

// The actual lengths of all sound effects.
int 		lengths[NUMSFX];

// The channel step amount...
unsigned int	channelstep[NUM_CHANNELS];
// ... and a 0.16 bit remainder of last step.
unsigned int	channelstepremainder[NUM_CHANNELS];


// The channel data pointers, start and end.
unsigned char*	channels[NUM_CHANNELS];
unsigned char*	channelsend[NUM_CHANNELS];


// Time/gametic that the channel started playing,
//  used to determine oldest, which automatically
//  has lowest priority.
// In case number of active sounds exceeds
//  available channels.
int		channelstart[NUM_CHANNELS];

// The sound in channel handles,
//  determined on registration,
//  used to stop or move a playing sound.
int 		channelhandles[NUM_CHANNELS];

// SFX id of the playing sound effect.
// Used to catch duplicates (like chainsaw).
int		channelids[NUM_CHANNELS];

// Pitch to stepping lookup.
int		steptable[256];

// Volume lookups.
int		vol_lookup[128*256];

// Hardware left and right channel volume lookup.
int*		channelleftvol_lookup[NUM_CHANNELS];
int*		channelrightvol_lookup[NUM_CHANNELS];


static HWAVEOUT		out_device;
static WAVEHDR		out_headers[OUT_BUFFERS];
static short		out_samples[OUT_BUFFERS][OUT_FRAMES*2];
static int		out_next;
static HANDLE		out_event;
static HANDLE		out_thread;
static volatile LONG	out_quit;

static CRITICAL_SECTION	sound_lock;
static boolean		sound_ready;

// For the shutdown log: buffers mixed, and how many carried any sound.
static int		mixed_buffers;
static int		audible_buffers;

// -soundpipe <name>: the mix as raw s16le stereo into \\.\pipe\<name> for a recorder.
// A thread of its own writes it, so a slow reader drops whole buffers, never stalls the mix.
#define PIPE_RING		256
static HANDLE		pipe_handle = INVALID_HANDLE_VALUE;
static HANDLE		pipe_thread;
static HANDLE		pipe_event;
static short		pipe_ring[PIPE_RING][OUT_FRAMES*2];
static volatile LONG	pipe_head;
static volatile LONG	pipe_tail;
static volatile LONG	pipe_connected;
static int		pipe_dropped;



//
// This function loads the sound data from the WAD lump,
//  for single sound.
//
void*
getsfx
( char*         sfxname,
  int*          len )
{
    unsigned char*      sfx;
    unsigned char*      paddedsfx;
    int                 i;
    int                 size;
    int                 paddedsize;
    char                name[20];
    int                 sfxlump;


    // Get the sound data from the WAD, allocate lump
    //  in zone memory.
    sprintf(name, "ds%s", sfxname);

    // Now, there is a severe problem with the
    //  sound handling, in it is not (yet/anymore)
    //  gamemode aware. That means, sounds from
    //  DOOM II will be requested even with DOOM
    //  shareware.
    // The sound list is wired into sounds.c,
    //  which sets the external variable.
    // I do not do runtime patches to that
    //  variable. Instead, we will use a
    //  default sound for replacement.
    if ( W_CheckNumForName(name) == -1 )
      sfxlump = W_GetNumForName("dspistol");
    else
      sfxlump = W_GetNumForName(name);

    size = W_LumpLength( sfxlump );

    sfx = (unsigned char*)W_CacheLumpNum( sfxlump, PU_STATIC );

    // Pads the sound effect out to the mixing buffer size.
    // The original realloc would interfere with zone memory.
    paddedsize = ((size-8 + (SAMPLECOUNT-1)) / SAMPLECOUNT) * SAMPLECOUNT;

    // Allocate from zone memory.
    paddedsfx = (unsigned char*)Z_Malloc( paddedsize+8, PU_STATIC, 0 );

    // Now copy and pad.
    memcpy(  paddedsfx, sfx, size );
    for (i=size ; i<paddedsize+8 ; i++)
        paddedsfx[i] = 128;

    // Remove the cached lump.
    Z_Free( sfx );

    // Preserve padded length.
    *len = paddedsize;

    // Return allocated padded data.
    return (void *) (paddedsfx + 8);
}



// Left and right volume of a channel from volume (0-127) and separation (0-255).
static void
setchannelvolume
( int		slot,
  int		volume,
  int		seperation )
{
    int		rightvol;
    int		leftvol;

    // Separation, that is, orientation/stereo.
    //  range is: 1 - 256
    seperation += 1;

    // Per left/right channel.
    //  x^2 seperation,
    //  adjust volume properly.
    leftvol =
	volume - ((volume*seperation*seperation) >> 16); ///(256*256);
    seperation = seperation - 257;
    rightvol =
	volume - ((volume*seperation*seperation) >> 16);

    // Clamp, not I_Error: that would stop the audio thread while
    //  this one holds sound_lock, and the two would wait forever.
    if (rightvol < 0) rightvol = 0;
    if (rightvol > 127) rightvol = 127;
    if (leftvol < 0) leftvol = 0;
    if (leftvol > 127) leftvol = 127;

    // Get the proper lookup table piece
    //  for this volume level???
    channelleftvol_lookup[slot] = &vol_lookup[leftvol*256];
    channelrightvol_lookup[slot] = &vol_lookup[rightvol*256];
}


static int findchannel (int handle)
{
    int		i;

    for (i=0 ; i<NUM_CHANNELS ; i++)
	if (channels[i] && channelhandles[i] == handle)
	    return i;
    return -1;
}


//
// This function adds a sound to the
//  list of currently active sounds,
//  which is maintained as a given number
//  (eight, usually) of internal channels.
// Returns a handle.
// Called with sound_lock held.
//
int
addsfx
( int		sfxid,
  int		volume,
  int		step,
  int		seperation )
{
    static unsigned short	handlenums = 0;

    int		i;
    int		rc = -1;

    int		oldest = gametic;
    int		oldestnum = 0;
    int		slot;

    // Chainsaw troubles.
    // Play these sound effects only one at a time.
    if ( sfxid == sfx_sawup
	 || sfxid == sfx_sawidl
	 || sfxid == sfx_sawful
	 || sfxid == sfx_sawhit
	 || sfxid == sfx_stnmov
	 || sfxid == sfx_pistol	 )
    {
	// Loop all channels, check.
	for (i=0 ; i<NUM_CHANNELS ; i++)
	{
	    // Active, and using the same SFX?
	    if ( (channels[i])
		 && (channelids[i] == sfxid) )
	    {
		// Reset.
		channels[i] = 0;
		// We are sure that iff,
		//  there will only be one.
		break;
	    }
	}
    }

    // Loop all channels to find oldest SFX.
    for (i=0; (i<NUM_CHANNELS) && (channels[i]); i++)
    {
	if (channelstart[i] < oldest)
	{
	    oldestnum = i;
	    oldest = channelstart[i];
	}
    }

    // Tales from the cryptic.
    // If we found a channel, fine.
    // If not, we simply overwrite the first one, 0.
    // Probably only happens at startup.
    if (i == NUM_CHANNELS)
	slot = oldestnum;
    else
	slot = i;

    // Okay, in the less recent channel,
    //  we will handle the new SFX.
    // Set pointer to raw data.
    channels[slot] = (unsigned char *) S_sfx[sfxid].data;
    // Set pointer to end of raw data.
    channelsend[slot] = channels[slot] + lengths[sfxid];

    // Reset current handle number, limited to 0..100.
    if (!handlenums)
	handlenums = 100;

    // Assign current handle number.
    // Preserved so sounds could be stopped (unused).
    channelhandles[slot] = rc = handlenums++;

    // Set stepping???
    // Kinda getting the impression this is never used.
    channelstep[slot] = step;
    // ???
    channelstepremainder[slot] = 0;
    // Should be gametic, I presume.
    channelstart[slot] = gametic;

    setchannelvolume (slot, volume, seperation);

    // Preserve sound SFX id,
    //  e.g. for avoiding duplicates of chainsaw.
    channelids[slot] = sfxid;

    // You tell me.
    return rc;
}



//
// SFX API
// Note: this was called by S_Init.
// However, whatever they did in the
// old DPMS based DOS version, this
// were simply dummies in the Linux
// version.
// See soundserver initdata().
//
void I_SetChannels()
{
  // Init internal lookups (raw data, mixing buffer, channels).
  // This function sets up internal lookups used during
  //  the mixing process.
  int		i;
  int		j;

  int*	steptablemid = steptable + 128;

  // This table provides step widths for pitch parameters.
  for (i=-128 ; i<128 ; i++)
    steptablemid[i] = (int)(pow(2.0, (i/64.0))*65536.0);


  // Generates volume lookup tables
  //  which also turn the unsigned samples
  //  into signed samples.
  for (i=0 ; i<128 ; i++)
    for (j=0 ; j<256 ; j++)
      vol_lookup[i*256+j] = (i*(j-128)*256)/127;
}


void I_SetSfxVolume(int volume)
{
  // Identical to DOS.
  // Basically, this should propagate
  //  the menu/config file setting
  //  to the state variable used in
  //  the mixing.
  snd_SfxVolume = volume;
}

// MUSIC API - dummy. Some code from DOS version.
void I_SetMusicVolume(int volume)
{
  // Internal state variable.
  snd_MusicVolume = volume;
}


//
// Retrieve the raw data lump index
//  for a given SFX name.
//
int I_GetSfxLumpNum(sfxinfo_t* sfx)
{
    char namebuf[9];
    sprintf(namebuf, "ds%s", sfx->name);
    return W_GetNumForName(namebuf);
}

//
// Starting a sound means adding it
//  to the current list of active sounds
//  in the internal channels.
// As our sound handling does not handle
//  priority, it is ignored.
// Pitching (that is, increased speed of playback)
//  is set and used by the mixing.
//
int
I_StartSound
( int		id,
  int		vol,
  int		sep,
  int		pitch,
  int		priority )
{
    int		handle;

    // UNUSED
    priority = 0;

    if (!sound_ready)
	return 0;

    EnterCriticalSection (&sound_lock);
    handle = addsfx( id, vol, steptable[pitch], sep );
    LeaveCriticalSection (&sound_lock);

    return handle;
}



void I_StopSound (int handle)
{
    int		slot;

    if (!sound_ready)
	return;

    EnterCriticalSection (&sound_lock);
    slot = findchannel (handle);
    if (slot >= 0)
	channels[slot] = 0;
    LeaveCriticalSection (&sound_lock);
}


int I_SoundIsPlaying(int handle)
{
    int		slot;

    if (!sound_ready)
	return 0;

    EnterCriticalSection (&sound_lock);
    slot = findchannel (handle);
    LeaveCriticalSection (&sound_lock);

    return slot >= 0;
}



//
// This function loops all active (internal) sound
//  channels, retrieves a given number of samples
//  from the raw sound data, modifies it according
//  to the current (internal) channel parameters,
//  mixes the per channel samples into the given
//  stereo buffer, clamping it to the allowed range.
// Called with sound_lock held.
//
static void I_MixSound (signed short* out, int frames)
{
  // Mix current sound data.
  // Data, from raw sound, for right and left.
  register unsigned int	sample;
  register int		dl;
  register int		dr;

  // Pointers in the buffer, left, right, end.
  signed short*		leftout;
  signed short*		rightout;
  signed short*		leftend;
  // Step in the buffer, left and right, thus two.
  int				step;

  // Mixing channel index.
  int				chan;
  boolean			audible = false;

    // Left and right channel
    //  are in the buffer, alternating.
    leftout = out;
    rightout = out+1;
    step = 2;

    // Determine end, for left channel only
    //  (right channel is implicit).
    leftend = out + frames*step;

    // Mix sounds into the buffer.
    while (leftout != leftend)
    {
	// Reset left/right value.
	dl = 0;
	dr = 0;

	// Love thy L2 chache - made this a loop.
	// Now more channels could be set at compile time
	//  as well. Thus loop those  channels.
	for ( chan = 0; chan < NUM_CHANNELS; chan++ )
	{
	    // Check channel, if active.
	    if (channels[ chan ])
	    {
		// Get the raw data from the channel.
		sample = *channels[ chan ];
		// Add left and right part
		//  for this channel (sound)
		//  to the current data.
		// Adjust volume accordingly.
		dl += channelleftvol_lookup[ chan ][sample];
		dr += channelrightvol_lookup[ chan ][sample];
		// Increment index ???
		channelstepremainder[ chan ] += channelstep[ chan ];
		// MSB is next sample???
		channels[ chan ] += channelstepremainder[ chan ] >> 16;
		// Limit to LSB???
		channelstepremainder[ chan ] &= 65536-1;

		// Check whether we are done.
		if (channels[ chan ] >= channelsend[ chan ])
		    channels[ chan ] = 0;
	    }
	}

	if (dl || dr)
	    audible = true;

	// Clamp to range. Left hardware channel.
	if (dl > 0x7fff)
	    *leftout = 0x7fff;
	else if (dl < -0x8000)
	    *leftout = -0x8000;
	else
	    *leftout = dl;

	// Same for right hardware channel.
	if (dr > 0x7fff)
	    *rightout = 0x7fff;
	else if (dr < -0x8000)
	    *rightout = -0x8000;
	else
	    *rightout = dr;

	// Increment current pointers in the buffer.
	leftout += step;
	rightout += step;
    }

    mixed_buffers++;
    if (audible)
	audible_buffers++;
}


// The sound thread's side: a copy of the buffer just mixed, if a reader is there.
static void I_PipePush (const short* samples)
{
    LONG	head = pipe_head;

    if (!pipe_connected)
	return;
    if (head - pipe_tail >= PIPE_RING)
    {
	pipe_dropped++;
	return;
    }
    memcpy (pipe_ring[head % PIPE_RING], samples, sizeof(pipe_ring[0]));
    InterlockedExchange (&pipe_head, head + 1);
    SetEvent (pipe_event);
}

// Waits for a reader, streams to it from the moment it came, and waits for the next one.
static DWORD WINAPI I_PipeThread (LPVOID unused)
{
    DWORD	written;

    while (!out_quit)
    {
	if (!ConnectNamedPipe (pipe_handle, NULL) && GetLastError () != ERROR_PIPE_CONNECTED)
	{
	    // ERROR_NO_DATA: a reader came and went already; the pipe takes no other until disconnected.
	    DisconnectNamedPipe (pipe_handle);
	    Sleep (10);
	    continue;
	}
	InterlockedExchange (&pipe_tail, pipe_head);
	InterlockedExchange (&pipe_connected, 1);
	while (!out_quit)
	{
	    if (pipe_tail == pipe_head)
	    {
		WaitForSingleObject (pipe_event, 100);
		continue;
	    }
	    if (!WriteFile (pipe_handle, pipe_ring[pipe_tail % PIPE_RING],
			    sizeof(pipe_ring[0]), &written, NULL))
		break;
	    InterlockedIncrement (&pipe_tail);
	}
	InterlockedExchange (&pipe_connected, 0);
	DisconnectNamedPipe (pipe_handle);
    }
    return 0;
}

static void I_StartPipe (void)
{
    char	name[256];
    int		p = M_CheckParm ("-soundpipe");

    if (!p || p + 1 >= myargc)
	return;
    snprintf (name, sizeof(name), "\\\\.\\pipe\\%s", myargv[p+1]);
    pipe_handle = CreateNamedPipeA (name, PIPE_ACCESS_OUTBOUND, PIPE_TYPE_BYTE | PIPE_WAIT,
				    1, 1 << 16, 0, 0, NULL);
    if (pipe_handle == INVALID_HANDLE_VALUE)
    {
	fprintf (stderr, "I_InitSound: can't make %s (%lu)\n", name, GetLastError ());
	return;
    }
    pipe_event = CreateEvent (NULL, FALSE, FALSE, NULL);
    pipe_thread = CreateThread (NULL, 0, I_PipeThread, NULL, 0, NULL);
    fprintf (stderr, "I_InitSound: the mix also goes to %s (s16le, %d Hz, stereo)\n", name, SAMPLERATE);
}

static void I_StopPipe (void)
{
    if (pipe_handle == INVALID_HANDLE_VALUE)
	return;
    // out_quit is set: wake the thread from a wait for a reader or a blocked write.
    SetEvent (pipe_event);
    CancelSynchronousIo (pipe_thread);
    if (WaitForSingleObject (pipe_thread, 1000) != WAIT_OBJECT_0)
	TerminateThread (pipe_thread, 0);
    CloseHandle (pipe_thread);
    CloseHandle (pipe_event);
    CloseHandle (pipe_handle);
    pipe_handle = INVALID_HANDLE_VALUE;
    if (pipe_dropped)
	printf ("I_ShutdownSound: the sound pipe dropped %d buffers\n", pipe_dropped);
}

// Refills every buffer the device has handed back, oldest first.
static DWORD WINAPI I_SoundThread (LPVOID unused)
{
    WAVEHDR*	header;

    while (!out_quit)
    {
	WaitForSingleObject (out_event, INFINITE);

	for (;;)
	{
	    header = &out_headers[out_next];
	    if (!(header->dwFlags & WHDR_DONE) || out_quit)
		break;
	    header->dwFlags &= ~WHDR_DONE;

	    EnterCriticalSection (&sound_lock);
	    I_MixSound (out_samples[out_next], OUT_FRAMES);
	    LeaveCriticalSection (&sound_lock);

	    if (pipe_handle != INVALID_HANDLE_VALUE)
		I_PipePush (out_samples[out_next]);
	    waveOutWrite (out_device, header, sizeof(*header));
	    out_next = (out_next + 1) % OUT_BUFFERS;
	}
    }
    return 0;
}


// The game loop calls these every frame; the audio thread does the work now.
void I_UpdateSound( void )
{
}

void
I_SubmitSound(void)
{
}



void
I_UpdateSoundParams
( int	handle,
  int	vol,
  int	sep,
  int	pitch)
{
    int		slot;

    if (!sound_ready)
	return;

    EnterCriticalSection (&sound_lock);
    slot = findchannel (handle);
    if (slot >= 0)
    {
	setchannelvolume (slot, vol, sep);
	channelstep[slot] = steptable[pitch];
    }
    LeaveCriticalSection (&sound_lock);
}




void I_ShutdownSound(void)
{
    int		i;

    if (!sound_ready)
	return;
    sound_ready = false;

    InterlockedExchange (&out_quit, 1);
    SetEvent (out_event);
    WaitForSingleObject (out_thread, INFINITE);
    CloseHandle (out_thread);
    I_StopPipe ();

    waveOutReset (out_device);
    for (i=0 ; i<OUT_BUFFERS ; i++)
	waveOutUnprepareHeader (out_device, &out_headers[i], sizeof(out_headers[i]));
    waveOutClose (out_device);
    CloseHandle (out_event);
    DeleteCriticalSection (&sound_lock);

    printf ("I_ShutdownSound: mixed %d buffers, %d with sound\n",
	    mixed_buffers, audible_buffers);
}




void
I_InitSound()
{
    WAVEFORMATEX	format;
    MMRESULT		rc;
    int			i;

    // Initialize external data (all sounds) at start, keep static.
    // Loaded even without a device: s_sound complains of every sound with no data.
    fprintf( stderr, "I_InitSound: ");

    for (i=1 ; i<NUMSFX ; i++)
    {
	// Alias? Example is the chaingun sound linked to pistol.
	if (!S_sfx[i].link)
	{
	    // Load data from WAD file.
	    S_sfx[i].data = getsfx( S_sfx[i].name, &lengths[i] );
	}
	else
	{
	    // Previously loaded already?
	    S_sfx[i].data = S_sfx[i].link->data;
	    lengths[i] = lengths[S_sfx[i].link - S_sfx];
	}
    }

    fprintf( stderr, " pre-cached all sound data\n");

    if (M_CheckParm ("-nosound"))
    {
	fprintf (stderr, "I_InitSound: -nosound, no sound effects\n");
	return;
    }

    memset (&format, 0, sizeof(format));
    format.wFormatTag = WAVE_FORMAT_PCM;
    format.nChannels = 2;
    format.nSamplesPerSec = SAMPLERATE;
    format.wBitsPerSample = 16;
    format.nBlockAlign = format.nChannels * format.wBitsPerSample / 8;
    format.nAvgBytesPerSec = format.nSamplesPerSec * format.nBlockAlign;

    out_event = CreateEvent (NULL, FALSE, FALSE, NULL);
    rc = waveOutOpen (&out_device, WAVE_MAPPER, &format,
		      (DWORD_PTR) out_event, 0, CALLBACK_EVENT);
    if (rc != MMSYSERR_NOERROR)
    {
	fprintf (stderr, "I_InitSound: no audio device (waveOutOpen %u), no sound effects\n", rc);
	CloseHandle (out_event);
	return;
    }

    // The thread fills all buffers first: they start out as done.
    for (i=0 ; i<OUT_BUFFERS ; i++)
    {
	memset (&out_headers[i], 0, sizeof(out_headers[i]));
	out_headers[i].lpData = (LPSTR) out_samples[i];
	out_headers[i].dwBufferLength = sizeof(out_samples[i]);
	waveOutPrepareHeader (out_device, &out_headers[i], sizeof(out_headers[i]));
	out_headers[i].dwFlags |= WHDR_DONE;
    }

    InitializeCriticalSection (&sound_lock);
    out_quit = 0;
    out_next = 0;
    I_StartPipe ();
    out_thread = CreateThread (NULL, 0, I_SoundThread, NULL, 0, NULL);
    SetThreadPriority (out_thread, THREAD_PRIORITY_ABOVE_NORMAL);
    sound_ready = true;
    SetEvent (out_event);

    fprintf(stderr, "I_InitSound: %d Hz stereo, %d buffers of %d frames\n",
	    SAMPLERATE, OUT_BUFFERS, OUT_FRAMES);
}




//
// MUSIC API.
// Still no music done.
// Remains. Dummies.
//
void I_InitMusic(void)		{ }
void I_ShutdownMusic(void)	{ }

static int	looping=0;
static int	musicdies=-1;

void I_PlaySong(int handle, int looping)
{
  // UNUSED.
  handle = looping = 0;
  musicdies = gametic + TICRATE*30;
}

void I_PauseSong (int handle)
{
  // UNUSED.
  handle = 0;
}

void I_ResumeSong (int handle)
{
  // UNUSED.
  handle = 0;
}

void I_StopSong(int handle)
{
  // UNUSED.
  handle = 0;

  looping = 0;
  musicdies = 0;
}

void I_UnRegisterSong(int handle)
{
  // UNUSED.
  handle = 0;
}

int I_RegisterSong(void* data)
{
  // UNUSED.
  data = NULL;

  return 1;
}

// Is the song playing?
int I_QrySongPlaying(int handle)
{
  // UNUSED.
  handle = 0;
  return looping || musicdies > gametic;
}
