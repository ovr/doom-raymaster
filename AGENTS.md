# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, etc.) in this repository. `CLAUDE.md` imports this file. Read `AGENTS_LOCAL.md` in the repository root as well: it holds local, machine-specific instructions and is not committed (git-ignored).

id Software's DOOM source (`linuxdoom-1.10`, released in 1997, GPL), on its way to modern Windows. As released it built and ran only on Linux with X11 (`README.TXT`); it now builds as a 64-bit Windows program and no longer for Linux. Add the build, the tests and the architecture to this file as they land.

The project is often open in a separate git worktree. What git does not track is then missing there and lives in the main checkout: `AGENTS_LOCAL.md` and `research/`. `git worktree list` names the main checkout first: read `AGENTS_LOCAL.md` from there and write `research/` there.

Keep this file current: a change of what it describes changes its text in the same commit.

## Shell

- Run commands in Bash (Git Bash) by default. Use PowerShell only where Bash can't do the job: Windows cmdlets and the repository's own `.ps1` tools.
- Git Bash rewrites arguments that look like paths: a `<ref>:<path>` such as `origin/master:README.TXT` needs `MSYS_NO_PATHCONV=1`.

## Layout

- `linuxdoom-1.10/`: the game (C). The `i_*.c` files are the platform layer, now Win32 (see Architecture). `d_harness.c` is the test harness (see Test harness).
- `CMakeLists.txt`: the Windows build. `linuxdoom-1.10/Makefile` is the old X11 one and no longer builds.
- `sndserv/`: the Linux sound server the X11 game talked to; unused on Windows.
- `ipx/`, `sersrc/`: the DOS IPX and serial/modem network drivers.
- `third_party/`: git submodules for the Vulkan renderer and the tools: volk (Vulkan loader, tag `vulkan-sdk-1.4.363.0`), VulkanMemoryAllocator (v3.5.0), stb (`stb_image_write.h` for PNG). After cloning run `git submodule update --init`; a new worktree needs it too.

## Build and run

- Build (Visual Studio 2022 Build Tools, x64; no other dependencies):
  `cmake -S . -B build -G "Visual Studio 17 2022" -A x64`, then `cmake --build build --config Release`, giving `build/Release/doom.exe`. Write the build output to a log file and grep it afterwards; never pipe it into `head`.
- The game data is not in the repository. Pass the IWAD by path with `-iwad <file>`: on this machine DOOM 3 BFG Edition on Steam has `DOOM.WAD` (The Ultimate DOOM) and `DOOM2.WAD` in `C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads\`. Its WADs carry a PWAD header, so the game mode is read from the maps a WAD holds, not from its name or header.
- Run from a directory of its own (`build/run`): `default.cfg` and the savegames `doomsav<N>.dsg` go to the current directory, as on DOS.
- Command line, besides id's (`-warp`, `-skill`, `-timedemo`, `-playdemo`, `-record`, `-devparm`, ...):
  - `-iwad <file>`: the IWAD to play.
  - `-nosound`: no audio device (sound effects still load).
  - `-nomouse`: the mouse stays with the desktop; `-noactivate`: the window opens without taking the focus. Use both for runs beside other work.
  - `-fullscreen`: start borderless fullscreen; Alt+Enter toggles it.
  - The test harness options: see Test harness.
- Benchmark: `doom.exe -iwad <DOOM.WAD> -timedemo demo1 -nosound -nomouse -noactivate` prints `timed <gametics> in <realtics>` (realtics are 1/35 s and include the opening screen melt) and exits through `I_Error`.
- Screenshots: F1 with `-devparm` (id's key) writes `DOOM<nn>.png` to the current directory, the frame as `-captureat` writes it.

## Test harness

Rendering work is judged on frames that repeat byte for byte (`d_harness.c`). Example: `doom.exe -iwad <DOOM.WAD> -playdemo demo1 -fixedfps 35 -capture A -captureat tic:100,tic:1000 -captureexit -statehash A.txt -nosound -nomouse -noactivate`.

- `-fixedfps <N>`: a virtual clock. Each presented frame moves it on by 1/N s and `I_Sleep(ms)` by ms instead of sleeping, so a run goes as fast as the machine draws and repeats byte for byte. Input from the window is dropped; closing the window still quits. The game still draws at most one frame per tic (the melt too), so for now N above 35 gives the frames of 35; only the fraction of `I_GetTimeFixed` differs.
- `-capture <dir>`: the folder for captures, created with its parents (default: the current directory).
- `-captureat <list>`: comma-separated `tic:<N>` (the first presented frame with `gametic >= N`) and `frame:<N>` (the N-th presented frame since start, 0-based, melt frames included). Written as `<dir>/t<N>.png` and `<dir>/f<N>.png` with N in 5 digits: the 320x200 `screens[0]` as presented (menus included) through the palette with gamma.
- `-captureexit`: quit (`I_Quit`) once the last listed capture is written.
- `-statehash <file>`: a line `<gametic> <crc32, 8 hex digits>` for every tic run in a level (LF line ends). The CRC-32 is zlib's, over 4-byte little-endian values in this order: per mobj in thinker order type, x, y, z, angle, momx, momy, momz, health, state index (`state - states`), flags; per player in game health, armorpoints, `ammo[]`, readyweapon; then `prndindex`. The hash does not depend on the clock: a demo gives the same lines at any `-fixedfps` and on the real clock (where `-captureexit` may stop a tic later).
- `-camera <x> <y> <angle> [<z> [<pitch>]]`: on every level load the console player is put there, without telefrag and with no momentum. Map units, the angle in degrees (0 = east, counter-clockwise), z the feet (default: the floor there; higher falls). The pitch is kept in `harness_camerapitch` for freelook; nothing reads it yet.
- `-notarget`: monsters neither see nor hear the console player (`CF_NOTARGET`, checked in `P_LookForPlayers` and `A_Look`). Without it nothing changes, demos included.
- `-screenblocks <3..11>`: the view size for this run; `default.cfg` keeps its own.

## Architecture

- The game is id's single-threaded loop (`D_DoomLoop`): 35 tics a second, one frame drawn after the tics are run. While the next tic is not due, `TryRunTics` sleeps 1 ms (`I_Sleep`, with `timeBeginPeriod(1)`).
- `i_video.c`: a Win32 window. Each frame the 8-bit `screens[0]` goes through the palette (gamma applied) into a 32-bit DIB that `StretchDIBits` scales to the window at 4:3, as on a CRT. Keys come from `WM_KEYDOWN`/`WM_SYSKEYDOWN` (`,` and `.` by key position under any layout), the mouse from raw input while the window has focus (the cursor is clipped and hidden); losing the focus releases every held key.
- `i_sound.c`: id's mixer (8 channels, 11025 Hz, 16-bit stereo) runs in an audio thread that refills a queue of 4 waveOut buffers of 256 frames (about 93 ms); one lock guards the channels the game thread starts, moves and stops. There is no music yet: the music API is still id's dummy.
- `i_system.c`: the time, the 32 MB zone, quit and errors. `I_GetTimeFixed` gives the time in tics as 16.16 in 64 bits (the fraction is for interpolation), from `QueryPerformanceCounter` or, under `-fixedfps`, from the virtual clock; `I_GetTime` is its whole part. The virtual clock moves only in `I_Sleep` and `D_EndFrame`, so code that waits for time must sleep, not spin on `I_GetTime` (the screen melt loop sleeps 1 ms). `i_net.c`: id's UDP code on Winsock. `i_port.h`: the POSIX file and string calls under their Windows names.
- `D_EndFrame` (d_main.c) runs after every `I_FinishUpdate` in `D_Display`, normal frames and each melt frame: it takes the captures that are due and moves the virtual clock on. A new presenter keeps this call after each presented frame. Captures go through `I_CaptureFrame` (i_video.c, `screens[0]` through `win_palette`) and `I_WritePNG` (i_png.c, stb_image_write). The harness hooks the game in `D_PostEvent` (input dropped), after `P_SetupLevel` in `G_DoLoadLevel` (camera, notarget) and at the end of `G_Ticker` (state hash).
- 64-bit: id's code assumed 4-byte pointers in several places (texture tables, `maptexture_t`, the sector line lists, aligned colormaps, the config's string defaults, the `sprnames` terminator, the savegame buffer); they are fixed. Keep `sizeof` in new allocations, and remember that WAD structures must keep their on-disk layout.

## Code conventions

- **Comments: at most 3 lines, compact and to the point.** A comment says what the code can't: why, a constraint, a trap. Don't repeat the code or state the obvious. Exceptions: diagrams and architecture documentation.
- Don't copy id's comment style into new or rewritten code: no banner blocks over functions, no `$Id:$`/`$Log:$`/`rcsid` lines.
- Files are LF in the repository and CRLF in the working tree (`core.autocrlf true`). Don't leave a file with mixed line endings: edit with an editor tool, not `sed -i` or heredoc appends.
