# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# 3.25: FindVulkan's dxc component (rt).
cmake_minimum_required(VERSION 3.25)
project(doom C CXX)

# The game is id's C; new game code may be C++20 (.cpp), with the game's headers in extern "C".
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT WIN32 AND NOT APPLE AND NOT EMSCRIPTEN)
	message(FATAL_ERROR "This build is for Windows, macOS and the web (Emscripten); linuxdoom-1.10/Makefile was the X11 one")
endif()

# The web build (emcmake): WebAssembly with threads, so the page must be cross-origin isolated.
# Every object and SDL take -pthread; rt is there only on WebGPU (DOOM_RT_WGPU).
set(DOOM_RT_DEFAULT ON)
if(EMSCRIPTEN)
	set(DOOM_RT_DEFAULT OFF)
	add_compile_options(-pthread)
	add_link_options(-pthread)
endif()
option(DOOM_WEB_NODE "The web build for node instead of a browser: the host's files, for the test harness" OFF)

# rt draws the game; without it the game runs only with -nodraw (the harness under node).
option(DOOM_RT "The rt renderer (Vulkan, Metal with DOOM_RT_METAL or WebGPU with DOOM_RT_WGPU)" ${DOOM_RT_DEFAULT})
# rt on Metal 4: a Mac's Vulkan drivers have no ray queries, so with OFF rt can't start there.
option(DOOM_RT_METAL "rt on Metal 4 instead of Vulkan (macOS 26)" ${APPLE})
# rt on WebGPU, traced in software: the page's backend, and on Windows with Dawn for the harness.
set(DOOM_RT_WGPU_DEFAULT OFF)
if(EMSCRIPTEN AND NOT DOOM_WEB_NODE)
	set(DOOM_RT_WGPU_DEFAULT ON)
endif()
option(DOOM_RT_WGPU "rt on WebGPU instead of Vulkan (Dawn natively, the browser's on the web)" ${DOOM_RT_WGPU_DEFAULT})
if(DOOM_RT_WGPU)
	set(DOOM_RT ON)
	set(DOOM_RT_METAL OFF)
elseif(EMSCRIPTEN)
	set(DOOM_RT OFF)
	if(NOT DOOM_WEB_NODE)
		message(FATAL_ERROR "The page draws with WebGPU alone: DOOM_RT_WGPU must be ON")
	endif()
endif()
if(NOT DOOM_RT)
	message(STATUS "Without DOOM_RT the game draws nothing and runs only with -nodraw")
endif()
option(DOOM_SYSTEM_SDL "An installed SDL3 (find_package) instead of third_party/SDL" OFF)

# NVIDIA NRD is not GPL (AGENTS.md, Licence): on by default only when its submodule is there. Not on
# macOS: it denoises the path tracer, which needs ray queries a Mac's Vulkan does not have.
set(DOOM_NRD_DEFAULT OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/NRD/CMakeLists.txt AND NOT APPLE)
	set(DOOM_NRD_DEFAULT ON)
endif()
option(DOOM_NRD "NVIDIA NRD denoiser in the Vulkan renderer (NVIDIA RTX SDKs License, not GPL)" ${DOOM_NRD_DEFAULT})
if(DOOM_RT_WGPU)
	set(DOOM_NRD OFF)
endif()

set(GAME_DIR ${CMAKE_CURRENT_SOURCE_DIR}/linuxdoom-1.10)

add_executable(doom
	${GAME_DIR}/i_main.c
	${GAME_DIR}/doomdef.c
	${GAME_DIR}/doomstat.c
	${GAME_DIR}/dstrings.c
	${GAME_DIR}/i_system.c
	${GAME_DIR}/i_sound.c
	${GAME_DIR}/i_video.c
	${GAME_DIR}/i_net.c
	${GAME_DIR}/i_png.c
	${GAME_DIR}/tables.c
	${GAME_DIR}/f_finale.c
	${GAME_DIR}/f_wipe.c
	${GAME_DIR}/d_main.c
	${GAME_DIR}/d_harness.c
	${GAME_DIR}/d_replay.c
	${GAME_DIR}/rt_game.c
	${GAME_DIR}/rt_sprites.c
	${GAME_DIR}/d_net.c
	${GAME_DIR}/d_items.c
	${GAME_DIR}/g_game.c
	${GAME_DIR}/m_menu.c
	${GAME_DIR}/m_misc.c
	${GAME_DIR}/m_argv.c
	${GAME_DIR}/m_bbox.c
	${GAME_DIR}/m_fixed.c
	${GAME_DIR}/m_swap.c
	${GAME_DIR}/m_cheat.c
	${GAME_DIR}/m_random.c
	${GAME_DIR}/am_map.c
	${GAME_DIR}/p_ceilng.c
	${GAME_DIR}/p_doors.c
	${GAME_DIR}/p_enemy.c
	${GAME_DIR}/p_floor.c
	${GAME_DIR}/p_inter.c
	${GAME_DIR}/p_lights.c
	${GAME_DIR}/p_map.c
	${GAME_DIR}/p_maputl.c
	${GAME_DIR}/p_plats.c
	${GAME_DIR}/p_pspr.c
	${GAME_DIR}/p_setup.c
	${GAME_DIR}/p_sight.c
	${GAME_DIR}/p_spec.c
	${GAME_DIR}/p_switch.c
	${GAME_DIR}/p_mobj.c
	${GAME_DIR}/p_telept.c
	${GAME_DIR}/p_tick.c
	${GAME_DIR}/p_saveg.c
	${GAME_DIR}/p_user.c
	${GAME_DIR}/r_bsp.c
	${GAME_DIR}/r_data.c
	${GAME_DIR}/r_draw.c
	${GAME_DIR}/r_main.c
	${GAME_DIR}/r_sky.c
	${GAME_DIR}/r_things.c
	${GAME_DIR}/r_interp.c
	${GAME_DIR}/w_wad.c
	${GAME_DIR}/wi_stuff.c
	${GAME_DIR}/v_video.c
	${GAME_DIR}/st_lib.c
	${GAME_DIR}/st_stuff.c
	${GAME_DIR}/hu_stuff.c
	${GAME_DIR}/hu_lib.c
	${GAME_DIR}/s_sound.c
	${GAME_DIR}/z_zone.c
	${GAME_DIR}/info.c
	${GAME_DIR}/sounds.c
)

target_include_directories(doom PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb)

if(WIN32)
	target_compile_definitions(doom PRIVATE
		_CRT_SECURE_NO_WARNINGS
		_CRT_NONSTDC_NO_WARNINGS
		_WINSOCK_DEPRECATED_NO_WARNINGS
	)
endif()

# info.c fills the state table's action union with handlers of every
# signature: hundreds of warnings of one harmless kind would bury the rest.
if(MSVC)
	target_compile_options(doom PRIVATE /W3 /MP)
	set_source_files_properties(${GAME_DIR}/info.c PROPERTIES COMPILE_OPTIONS /wd4113)
else()
	set_source_files_properties(${GAME_DIR}/info.c PROPERTIES COMPILE_OPTIONS
		-Wno-incompatible-function-pointer-types)
endif()

# SDL3: the window, input, sound and timing. Static from the submodule, so a build needs nothing
# installed; DOOM_SYSTEM_SDL takes an installed one (Homebrew's, say).
if(DOOM_SYSTEM_SDL)
	find_package(SDL3 REQUIRED CONFIG)
else()
	set(SDL_SHARED OFF CACHE BOOL "" FORCE)
	set(SDL_STATIC ON CACHE BOOL "" FORCE)
	set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
	set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
	add_subdirectory(third_party/SDL EXCLUDE_FROM_ALL)
endif()

# A console program: the startup log and errors go to the terminal.
target_link_libraries(doom PRIVATE SDL3::SDL3)
if(WIN32)
	target_link_libraries(doom PRIVATE ws2_32)
endif()

# JSPI: id's loop blocks, and its sleeps hand the thread back to the browser. The memory is fixed:
# growing it with threads slows every access from JavaScript. A pool, as the main thread can't
# wait for a new thread to start.
if(EMSCRIPTEN)
	target_link_options(doom PRIVATE -sJSPI=1 -sEXIT_RUNTIME=1 -sINITIAL_MEMORY=512MB -sSTACK_SIZE=1MB)
	if(DOOM_WEB_NODE)
		target_link_options(doom PRIVATE -sENVIRONMENT=node,worker -sNODERAWFS=1 -sPTHREAD_POOL_SIZE=4)
	else()
		# The page (web/) starts it: boot.js writes the IWAD, mounts /save in IndexedDB, then runs main,
		# and saves the config (M_SaveDefaults) when the tab is hidden: a closed tab never quits.
		target_link_options(doom PRIVATE -sENVIRONMENT=web,worker -sFORCE_FILESYSTEM=1 -lidbfs.js
			-sEXPORTED_RUNTIME_METHODS=FS,IDBFS,addRunDependency,removeRunDependency
			-sEXPORTED_FUNCTIONS=_main,_M_SaveDefaults,_I_WebResize
			-sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency)
		# site/: the files a server needs and nothing else. The page is also copied beside doom.js.
		set(site ${CMAKE_CURRENT_BINARY_DIR}/site)
		foreach(file index.html boot.js)
			configure_file(${CMAKE_CURRENT_SOURCE_DIR}/web/${file} ${CMAKE_CURRENT_BINARY_DIR}/${file} COPYONLY)
			configure_file(${CMAKE_CURRENT_SOURCE_DIR}/web/${file} ${site}/${file} COPYONLY)
		endforeach()
		add_custom_command(TARGET doom POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE_DIR:doom>/doom.js $<TARGET_FILE_DIR:doom>/doom.wasm ${site}
			VERBATIM)
	endif()
endif()

if(DOOM_RT)
	add_subdirectory(rt)
	target_compile_definitions(doom PRIVATE DOOM_RT)
	target_link_libraries(doom PRIVATE doom_rt)
endif()

# Dawn's DLL beside the exe, and the two it loads from the exe's folder only: the shader compiler
# of its Direct3D backend and the Vulkan loader.
if(DOOM_RT_WGPU AND WIN32)
	add_custom_command(TARGET doom POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:dawn::webgpu_dawn> $<TARGET_FILE_DIR:doom>
		VERBATIM)
	foreach(dll d3dcompiler_47.dll vulkan-1.dll)
		if(EXISTS $ENV{SystemRoot}/System32/${dll})
			file(TO_CMAKE_PATH $ENV{SystemRoot}/System32/${dll} system_dll)
			add_custom_command(TARGET doom POST_BUILD
				COMMAND ${CMAKE_COMMAND} -E copy_if_different ${system_dll} $<TARGET_FILE_DIR:doom>
				VERBATIM)
		endif()
	endforeach()
endif()
