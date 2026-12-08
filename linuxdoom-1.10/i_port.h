// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// POSIX file and string calls the game code uses, on Windows and on Unix.

#ifndef __I_PORT__
#define __I_PORT__

#include <stdint.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <io.h>
#include <direct.h>
#include <malloc.h>

#ifndef R_OK
#define R_OK		4
#endif
#define strcasecmp	_stricmp
#define strncasecmp	_strnicmp
#define mkdir(path, mode)	_mkdir(path)
#else
#include <unistd.h>
#include <strings.h>
#include <alloca.h>
#ifndef O_BINARY
#define O_BINARY	0
#endif
#endif

#endif
