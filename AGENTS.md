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
- `rt/`: the Vulkan renderer (C++20, built with `DOOM_RT`). The game reaches it only through `linuxdoom-1.10/rt_api.h`, plain fixed-width C types: the C++ never includes the game's headers (`boolean` is an enum in C). `rt/shaders/`: HLSL compiled to SPIR-V at build time; `shared.h` is included by both the HLSL and the C++ (bindless slots, push constant blocks). `rt/data/`: the renderer's data tables (see Tools and test scenes).
- `CMakeLists.txt`: the Windows build (`rt/CMakeLists.txt` for the renderer). `linuxdoom-1.10/Makefile` is the old X11 one and no longer builds.
- `sndserv/`: the Linux sound server the X11 game talked to; unused on Windows.
- `ipx/`, `sersrc/`: the DOS IPX and serial/modem network drivers.
- `tools/`: the WAD tools and the test scenes (see Tools and test scenes).
- `third_party/`: git submodules for the Vulkan renderer and the tools: volk (Vulkan loader, tag `vulkan-sdk-1.4.363.0`), VulkanMemoryAllocator (v3.5.0), stb (`stb_image_write.h` for PNG), and NVIDIA NRD v4.18.0 with the MathLib (v11) and ShaderMake it pins, for the denoiser (`DOOM_NRD`, see Licence). After cloning run `git submodule update --init`; a new worktree needs it too. `third_party/CMakeLists.txt` builds NRD.

## Build and run

- Build (Visual Studio 2022 Build Tools, x64; the Vulkan SDK and the submodules for `DOOM_RT`):
  `cmake -S . -B build -G "Visual Studio 17 2022" -A x64`, then `cmake --build build --config Release`, giving `build/Release/doom.exe`. Write the build output to a log file and grep it afterwards; never pipe it into `head`.
- `DOOM_RT` (on by default) builds the Vulkan renderer. It takes the headers and `Bin/dxc.exe` from the Vulkan SDK (`VULKAN_SDK`, here `C:\VulkanSDK\1.4.363.0`, cached as `VULKAN_SDK_DIR`); volk loads `vulkan-1.dll` at run time, nothing links `vulkan-1.lib`. `-DDOOM_RT=OFF` builds the game as before, GDI only.
- `DOOM_NRD` (on when `third_party/NRD` is checked out; needs CMake 3.30, NRD's minimum) links NVIDIA NRD into the renderer and defines `DOOM_NRD` for it. NRD is a static library with only its SPIR-V embedded, compiled by ShaderMake with the SDK's dxc: all of NRD's shaders, as NRD can't build a subset (159 in about 7 s; a clean build of everything takes about 30 s). Configure stays offline: NRD's FetchContent is pointed at the submodules and ShaderMake's compiler search is off. Quad intrinsics are off (only REBLUR uses them, and on Vulkan they need `VK_KHR_compute_shader_derivatives`). `NRD.hlsli` and the generated `NRDConfig.hlsli` are copied to `build/third_party/nrd_hlsl` for our shaders. `-DDOOM_NRD=OFF` builds without NRD.
- A shader is one line in `rt/CMakeLists.txt`: `rt_shader(<name> <cs|vs|ps> [dxc arguments])` compiles `rt/shaders/<name>.hlsl` with dxc (`-spirv`, Vulkan 1.3, scalar layout, SM 6.6, `-O3`) into `build/rt_shaders/<name>.h`, the byte array `g_<name>` embedded in the exe. The C++ includes that header and passes `RT_SPIRV(<name>)` to `CreateComputePipeline` or `CreateGraphicsPipeline`. Editing any `.hlsli` or `.h` in `rt/shaders/` rebuilds every shader.
- The game data is not in the repository. Pass the IWAD by path with `-iwad <file>`: on this machine DOOM 3 BFG Edition on Steam has `DOOM.WAD` (The Ultimate DOOM) and `DOOM2.WAD` in `C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads\`. Its WADs carry a PWAD header, so the game mode is read from the maps a WAD holds, not from its name or header.
- Run from a directory of its own (`build/run`): `default.cfg` and the savegames `doomsav<N>.dsg` go to the current directory, as on DOS.
- Command line, besides id's (`-warp`, `-skill`, `-timedemo`, `-playdemo`, `-record`, `-devparm`, ...):
  - `-iwad <file>`: the IWAD to play.
  - `-nosound`: no audio device (sound effects still load).
  - `-nomouse`: the mouse stays with the desktop; `-noactivate`: the window opens without taking the focus. Use both for runs beside other work.
  - `-fullscreen`: start borderless fullscreen; Alt+Enter toggles it.
  - `-renderer sw|swsplit|rt`: `sw` (the default) blits with GDI; `rt` presents with Vulkan, and falls back to GDI with the reason printed when Vulkan can't start. `swsplit` proves the 2D/3D split on the CPU: the software 3D view draws into a screen of its own and is composed with `screens[0]` by `screenmask` (see Architecture); its frames must equal `sw`'s byte for byte.
  - `-novsync`: with `rt`, MAILBOX or IMMEDIATE (this AMD driver offers IMMEDIATE) instead of FIFO. `-timedemo` implies it.
  - `-rtdebug`: with `rt`, the Khronos validation layer with synchronization validation. Every message is printed; `RT_Shutdown: N validation messages` counts the layer's, not the loader's (this machine has a duplicate AMD layer manifest the loader warns about).
  - `-rtcheck`: with `rt`, at frame 100 the GPU's 320x200 palette image is compared with the same lookup on the CPU (`RT check: 64000/64000 pixels match`) and the presented frame is written to `rtcheck.png`.
  - `-rtnrdtest`: with `rt` in a `DOOM_NRD` build, the NRD smoke test runs instead of the game's picture and then quits: exit 0 with `RT NRD test: PASS`, `I_Error` on a failure. ReLAX denoises a synthetic floor with ±80 % white noise: 64 frames at 1920x1080, 64 at 3840x2160, then 8 at 1920x1080 with the history kept, in one NRD instance. Frames 1, 8, 32 and 64 are compared with the clean pattern (it passes if the mean stays within 2 % and the noise is 10x lower by frame 32), with PNGs `nrdtest-<phase>-<w>x<h>-f<NN>-denoised|noisy.png` in the current directory, and the GPU time of NRD's dispatches is printed per size. About 10 s.
  - `-nonrd`: with `rt`, no denoiser, as in a build without NRD.
  - The test harness options: see Test harness.
- Benchmark: `doom.exe -iwad <DOOM.WAD> -timedemo demo1 -nosound -nomouse -noactivate` prints `timed <gametics> in <realtics>` (realtics are 1/35 s and include the opening screen melt) and exits through `I_Error`. Add `-renderer rt` for the Vulkan path; it shares the GPU with whatever else runs, so check that nothing else renders while measuring.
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
- `-hud 0`: no HU messages ("Picked up ...") drawn; the game state is the same. `-hud 1` is the default.
- `-script <file>`: input played back, one command per line, `#` starts a comment. A line is `start <command>`, `tic <N> <command>` (the first frame with `gametic >= N`) or `frame <N> <command>` (the first frame with N or more frames presented before it); due commands run in file order at the start of the frame, before its tics, so a key is in the next ticcmd built. Errors are reported at load with the line number. Commands:
  - `key down|up <name>`: a key event, posted even under `-fixedfps` (window input is still dropped). Names: `escape`, `enter`, `tab`, `space`, `backspace`, `pause`, `minus`, `equals`, `up`, `down`, `left`, `right`, `ctrl`, `shift`, `alt`, `f1`..`f12`, or one character (`a`, `1`, `,`).
  - `use`: the use key down until one ticcmd has been built with it.
  - `camera <x> <y> <angle> [<z> [<pitch>]]`: puts the console player there now, as `-camera` does.
  - `capture <name>`: writes this frame to `<capture dir>/<name>.png`.
  - `quit`: quits after this frame is presented and captured.

  Pause works only outside a demo (a demo's ticcmds replace the pause button), so a pause test warps: `-warp 1 1 -skill 3 -fixedfps 35 -script pause.txt`.

## Tools and test scenes

Python 3 (`tools/wad` needs only the standard library, but for `lights.py`; `lights.py` and `analyze.py` need numpy and Pillow, `analyze.py` also ffmpeg for `--video`).

- `tools/wad/wad.py`: reads and writes WADs and the vanilla map lumps; also a CLI (`lumps`, `maps`, `textures`, `flats`, `demos`, `show`).
- `tools/wad/make_lab.py build/lab/lab.wad`: "the lab", a DOOM2 PWAD (MAP01, vanilla specials only) with one room per lighting case around a hub: a white room with a light panel, a sky courtyard, a dark torch hall, a door, lift and crusher, deep water, the light specials 1 2 3 8 12 13, grates, a scrolling wall and nukage. The BSP comes from guillotine cuts of the layout; `--rooms` lists the rooms and viewpoints, `--start ROOM` moves the player start, `--scenes` prints the lab lines of `scenes.txt`.
- `tools/wad/check_map.py <wad> <map>...`: walks random points of every sector down the BSP (id's `R_PointOnSide` in fixed point) and checks the sector found, the node, seg and subsector ranges, the BLOCKMAP and the REJECT size.
- `rt/data/lights.txt`: the emitters of the path tracer, `wall|flat|sprite <name> [frames] <strength> <mask>` per line (`*` ends a prefix; masks `all`, `lum>=N`, `idx=a-b,...` over PLAYPAL); its header gives the format, the precedence and the strength scale. Sprites are listed by name: FF_FULLBRIGHT also marks keys, powerups and attack frames. Nothing reads it yet.
- `tools/wad/lights.py check|sheet [--out-dir build/lights]`, on DOOM.WAD and DOOM2.WAD (`--iwad` for others): `check` exits 1 on a bad line or mask, a name or frame in no IWAD, a repeated entry or one that rules nothing; it prints per entry the share of texels in the mask and strength x their mean linear luminance, then the names outside the table that look like lights. `sheet` draws every name as is and with only its mask lit, per kind, and the look-alikes.
- `tools/scenes/scenes.txt`: one scene per line, `name | doom|doom2 | game args | captures` (`{lab}` is the lab WAD): the IWAD demos, retail viewpoints (light panels and flats, nukage, lava, sky, a dark area) and one viewpoint per lab room. Viewpoints use `-camera`, `-notarget` and `-screenblocks 11`.
- `tools/scenes/run-scenes.ps1 -Exe build\Release\doom.exe -Out build\scenes [-Renderer sw,rt] [-Scenes lab-*] [-FixedFps 35]`: runs each scene under `-fixedfps` with `-captureexit` in `<Out>\<renderer>\<scene>` (captures, `statehash.txt`, `log.txt`), builds the lab when it is missing, writes `<Out>\summary.txt` and exits 1 if a run failed, timed out or lost a capture. A software run of a scene takes about 0.1 s, a demo up to 1 s.
- `tools/scenes/analyze.py`, on scene folders or run folders (`<Out>\<renderer>`):
  - `sheet`: a contact sheet, 320x200 frames doubled; `--only t00070` takes one frame per scene.
  - `pair A B --labels sw,rt [--video]`: A and B side by side per frame, and an MP4 of the pairs at 35 fps.
  - `compare A B [--gate ssim>=0.98 ...] [--json]`: per frame the share of equal pixels, PSNR, SSIM and the linear-luminance ratio B/A; exits 1 if a gate fails or a frame is missing.
  - `flicker <scene>`: the mean luma change from frame to frame and a heat map of where it happens.
- Two software runs give equal frames (`compare --gate match>=100`). A wall texture shorter than its wall draws memory past its columns (id's tutti-frutti), which changes from run to run: keep such walls out of scenes.

## Architecture

- The game is id's single-threaded loop (`D_DoomLoop`): 35 tics a second, one frame drawn after the tics are run. While the next tic is not due, `TryRunTics` sleeps 1 ms (`I_Sleep`, with `timeBeginPeriod(1)`).
- `i_video.c`: a Win32 window. Each frame the 8-bit `screens[0]` goes through the palette (gamma applied, `win_palette`, kept in both modes) into a 32-bit DIB that `StretchDIBits` scales to the window at 4:3, as on a CRT. With `-renderer rt` the frame goes to `RT_PresentScreen` instead; `WM_SIZE` calls `RT_Resize` and `WM_PAINT` presents again while the game loop waits in a move or a resize. Keys come from `WM_KEYDOWN`/`WM_SYSKEYDOWN` (`,` and `.` by key position under any layout), the mouse from raw input while the window has focus (the cursor is clipped and hidden); losing the focus releases every held key.
- `i_sound.c`: id's mixer (8 channels, 11025 Hz, 16-bit stereo) runs in an audio thread that refills a queue of 4 waveOut buffers of 256 frames (about 93 ms); one lock guards the channels the game thread starts, moves and stops. There is no music yet: the music API is still id's dummy.
- `i_system.c`: the time, the 32 MB zone, quit and errors. `I_GetTimeFixed` gives the time in tics as 16.16 in 64 bits (the fraction is for interpolation), from `QueryPerformanceCounter` or, under `-fixedfps`, from the virtual clock; `I_GetTime` is its whole part. The virtual clock moves only in `I_Sleep` and `D_EndFrame`, so code that waits for time must sleep, not spin on `I_GetTime` (the screen melt loop sleeps 1 ms). `i_net.c`: id's UDP code on Winsock. `i_port.h`: the POSIX file and string calls under their Windows names.
- `D_EndFrame` (d_main.c) runs after every `I_FinishUpdate` in `D_Display`, normal frames and each melt frame: it takes the captures that are due and moves the virtual clock on. A new presenter keeps this call after each presented frame. Captures go through `I_CaptureFrame` (i_video.c, the composed screen through `win_palette`) and `I_WritePNG` (i_png.c, stb_image_write). The harness hooks the game in `D_PostEvent` (input dropped), at the start of each `D_DoomLoop` frame (script), after `P_SetupLevel` in `G_DoLoadLevel` (camera, notarget) and at the end of `G_Ticker` (state hash).
- 2D over the 3D view (`v_video.c`, `d_main.c`): `screenmask[320*200]` is 1 where the presented pixel is `screens[0]`'s. Every 2D write to screen 0 sets it: `V_DrawPatch`/`V_DrawPatchFlipped`/`V_DrawPatchDirect` per written pixel, `V_CopyRect` and `V_DrawBlock` per rectangle, `R_VideoErase`, the `-devparm` dots. `D_Display` sets `d_view3d = gamestate == GS_LEVEL && !automapactive && gametic` just before the 3D view, and the melt frames clear it. In a split mode (`d_splitview`) `V_SplitView` then sets the mask to 0 over the view window and 1 elsewhere, so what HU, the pause picture and the menu draw afterwards sets it again. A compositor shows the 3D view where `d_view3d && !screenmask`, `screens[0]` elsewhere; it reads `d_view3d`, it never recomputes it. `swsplit` does this on the CPU (`V_ComposedScreen`, used by the GDI blit, captures and `I_ReadScreen`, so the melt starts from the composed frame), the software 3D view drawing into `viewscreen` through `ylookup`, and fills `screens[0]` under the view with red so that a wrong mask shows in captures.
- `rt/` (the Vulkan presenter, `-renderer rt`): one Vulkan 1.3 device, a discrete GPU first, made once with everything the ray-traced steps need (ray query, acceleration structures, buffer device address, descriptor indexing, scalar layout, synchronization2, dynamic rendering, 64-bit integers). Two frames in flight. A frame uploads `screens[0]` and the palette through a host-visible ring (one slice per frame in flight); `palette_cs` turns them into a 320x200 RGBA8 image, and `present_vs`/`present_ps` draw it into the swapchain image at 4:3 with black bars, in sharp bilinear: nearest up to the whole scale, bilinear only at texel edges, because 200 rows to 1440 is 7.2x. The swapchain is B8G8R8A8_UNORM (the palette is display-referred), rebuilt on resize and on OUT_OF_DATE/SUBOPTIMAL, and skipped while minimised. `RT_ReadLastFrame` runs the present pass again into an offscreen image and reads it back. Passes still to come record between the palette pass and present (`rt_main.cpp`) and may give present another image to draw, as `-rtnrdtest` does.
- `rt/` resources: every pipeline shares one layout. Set 0 is bindless: immutable samplers, storage images of any format, sampled images, partially bound and update-after-bind. A 128-byte push constant block for all stages carries buffer device addresses and slot numbers; buffers have no descriptors, shaders read them with `vk::RawBufferLoad`. Synchronization validation does not see shader accesses through set 0's arrays: barriers around them get no check from `-rtdebug`.
- `rt/rt_nrd.h` (the denoiser, `DOOM_NRD`; without it inline stubs say no): `NrdInit(maxW, maxH)` makes one ReLAX diffuse instance with its textures at the largest size; `NrdDenoise(cmd, frame, inputs, settings)` records it into the frame's command buffer for any smaller size; `NrdGpuMs(frame)`, `NrdShutdown()`. The header spells out what the path tracer writes: formats, packing, matrices, motion vectors, the sign of viewZ. NRD's SPIR-V has its registers shifted (s 0, b 2, u 3, t 20), so its 15 pipelines can't use the bindless layout: each has set 0 for its textures, made from NRD's ranges and allocated per dispatch from a pool per frame in flight, and a shared set 1 with NRD's two samplers (ours, immutable) and its constants (a dynamic uniform buffer in a host-visible ring). Global synchronization2 barriers go before, between and after the dispatches, which synchronization validation does check here. NRD's pixel radii are tuned for 1080p and are scaled with the height. Its textures take 344 MB at 3840x2160.
- 64-bit: id's code assumed 4-byte pointers in several places (texture tables, `maptexture_t`, the sector line lists, aligned colormaps, the config's string defaults, the `sprnames` terminator, the savegame buffer); they are fixed. Keep `sizeof` in new allocations, and remember that WAD structures must keep their on-disk layout.

## Code conventions

- **Comments: at most 3 lines, compact and to the point.** A comment says what the code can't: why, a constraint, a trap. Don't repeat the code or state the obvious. Exceptions: diagrams and architecture documentation.
- Don't copy id's comment style into new or rewritten code: no banner blocks over functions, no `$Id:$`/`$Log:$`/`rcsid` lines.
- Files are LF in the repository and CRLF in the working tree (`core.autocrlf true`). Don't leave a file with mixed line endings: edit with an editor tool, not `sed -i` or heredoc appends.

## Licence

NVIDIA NRD is under the NVIDIA RTX SDKs License, not the GPL (MathLib and ShaderMake, which only build it, are MIT). A `DOOM_NRD` build links NRD into `doom.exe`, which then can't be passed on as GPL software; CMake says so when it configures. `-DDOOM_NRD=OFF` builds without NRD and stays GPL-clean: no denoiser, and `-rtnrdtest` fails saying it needs `DOOM_NRD`. Keep NRD's code behind `DOOM_NRD` in `rt/` (`rt_nrd.h` has the stubs), never in the game's C code.
