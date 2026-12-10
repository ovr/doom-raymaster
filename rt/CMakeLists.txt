# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# Only the headers and dxc come from the SDK: volk loads vulkan-1.dll at run time.
set(VULKAN_SDK_DIR "$ENV{VULKAN_SDK}" CACHE PATH "Vulkan SDK (headers, dxc, validation layers)")
if(NOT EXISTS "${VULKAN_SDK_DIR}/Include/vulkan/vulkan_core.h")
	message(FATAL_ERROR "DOOM_RT needs the Vulkan SDK: set VULKAN_SDK, or configure with -DDOOM_RT=OFF")
endif()
find_program(DXC_EXECUTABLE dxc PATHS "${VULKAN_SDK_DIR}/Bin" NO_DEFAULT_PATH REQUIRED)

set(THIRD_PARTY ${PROJECT_SOURCE_DIR}/third_party)
set(RT_SHADER_OUT ${CMAKE_BINARY_DIR}/rt_shaders)

add_library(doom_rt STATIC
	rt_local.h
	rt_level.h
	rt_level.cpp
	rt_world.h
	rt_world.cpp
	rt_things.h
	rt_things.cpp
	rt_view.h
	rt_view.cpp
	rt_light.h
	rt_light.cpp
	rt_voxel.h
	rt_voxel.cpp
	rt_voxel_gpu.cpp
	rt_accel.h
	rt_accel.cpp
	rt_path.h
	rt_path.cpp
	rt_stats.h
	rt_stats.cpp
	rt_diag.h
	rt_diag.cpp
	rt_device.cpp
	rt_swapchain.cpp
	rt_main.cpp
	rt_third_party.cpp
	shaders/shared.h
	${PROJECT_SOURCE_DIR}/linuxdoom-1.10/rt_api.h
	${THIRD_PARTY}/volk/volk.c
)

target_compile_features(doom_rt PRIVATE cxx_std_20)
target_include_directories(doom_rt PRIVATE
	${VULKAN_SDK_DIR}/Include
	${THIRD_PARTY}/volk
	${THIRD_PARTY}/VulkanMemoryAllocator/include
	${THIRD_PARTY}/stb
	${RT_SHADER_OUT}
)
target_compile_definitions(doom_rt PRIVATE
	VK_NO_PROTOTYPES
	VK_USE_PLATFORM_WIN32_KHR
	WIN32_LEAN_AND_MEAN
	NOMINMAX
	_CRT_SECURE_NO_WARNINGS
)
if(MSVC)
	target_compile_options(doom_rt PRIVATE /W3 /MP)
endif()

file(GLOB RT_SHADER_INCLUDES CONFIGURE_DEPENDS
	${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.hlsli
	${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h
)

# rt_shader(<name> <cs|vs|ps> [dxc arguments]): shaders/<name>.hlsl becomes the SPIR-V array
# g_<name> in rt_shaders/<name>.h, which the C++ includes. Any .hlsli or .h edit rebuilds every shader.
function(rt_shader name stage)
	set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${name}.hlsl)
	set(out ${RT_SHADER_OUT}/${name}.h)
	add_custom_command(
		OUTPUT ${out}
		COMMAND ${CMAKE_COMMAND} -E make_directory ${RT_SHADER_OUT}
		COMMAND ${DXC_EXECUTABLE} -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout
			-O3 -T ${stage}_6_6 -E main -Fh ${out} -Vn g_${name} ${ARGN} ${src}
		DEPENDS ${src} ${RT_SHADER_INCLUDES}
		COMMENT "dxc ${name}.hlsl"
		VERBATIM
	)
	# Listed for the IDE only: Visual Studio would compile an .hlsl source with fxc.
	set_source_files_properties(${src} PROPERTIES HEADER_FILE_ONLY ON)
	target_sources(doom_rt PRIVATE ${src} ${out})
endfunction()

rt_shader(palette_cs cs)
rt_shader(present_vs vs)
rt_shader(present_ps ps)
rt_shader(heights_cs cs)
rt_shader(trace_cs cs)
rt_shader(shade_cs cs)
rt_shader(things_cs cs)
rt_shader(view_cs cs)
rt_shader(composite_cs cs)
rt_shader(pt_gbuffer_cs cs)
rt_shader(pt_light_cs cs)
rt_shader(pt_accum_cs cs)
rt_shader(pt_resolve_cs cs)
rt_shader(pt_ao_cs cs)
rt_shader(fault_cs cs)

# rt/data/lights.txt built in as the string g_lights_txt; -rtlights reads another.
set(RT_LIGHTS_TXT ${CMAKE_CURRENT_SOURCE_DIR}/data/lights.txt)
add_custom_command(
	OUTPUT ${RT_SHADER_OUT}/lights_txt.h
	COMMAND ${CMAKE_COMMAND} -DIN=${RT_LIGHTS_TXT} -DOUT=${RT_SHADER_OUT}/lights_txt.h -DNAME=g_lights_txt
		-P ${CMAKE_CURRENT_SOURCE_DIR}/embed_text.cmake
	DEPENDS ${RT_LIGHTS_TXT} ${CMAKE_CURRENT_SOURCE_DIR}/embed_text.cmake
	COMMENT "lights.txt"
	VERBATIM
)
target_sources(doom_rt PRIVATE ${RT_SHADER_OUT}/lights_txt.h data/lights.txt)
set_source_files_properties(data/lights.txt PROPERTIES HEADER_FILE_ONLY ON)

# rt/data/voxels.txt: how sprite frames without a pack's model become voxels (g_voxels_txt).
set(RT_VOXELS_TXT ${CMAKE_CURRENT_SOURCE_DIR}/data/voxels.txt)
add_custom_command(
	OUTPUT ${RT_SHADER_OUT}/voxels_txt.h
	COMMAND ${CMAKE_COMMAND} -DIN=${RT_VOXELS_TXT} -DOUT=${RT_SHADER_OUT}/voxels_txt.h -DNAME=g_voxels_txt
		-P ${CMAKE_CURRENT_SOURCE_DIR}/embed_text.cmake
	DEPENDS ${RT_VOXELS_TXT} ${CMAKE_CURRENT_SOURCE_DIR}/embed_text.cmake
	COMMENT "voxels.txt"
	VERBATIM
)
target_sources(doom_rt PRIVATE ${RT_SHADER_OUT}/voxels_txt.h data/voxels.txt)
set_source_files_properties(data/voxels.txt PROPERTIES HEADER_FILE_ONLY ON)

# The denoiser (rt_nrd.h): without it the rt_nrd.h stubs say no and the build stays GPL-clean.
target_sources(doom_rt PRIVATE rt_nrd.h)
if(DOOM_NRD)
	add_subdirectory(${THIRD_PARTY} ${CMAKE_BINARY_DIR}/third_party)
	message(STATUS "DOOM_NRD ON: doom.exe links NVIDIA NRD (NVIDIA RTX SDKs License) and can't be passed on as GPL software; -DDOOM_NRD=OFF builds without it")
	target_sources(doom_rt PRIVATE rt_nrd.cpp rt_nrd_test.cpp)
	target_link_libraries(doom_rt PRIVATE NRD)
	target_compile_definitions(doom_rt PRIVATE DOOM_NRD)
	list(APPEND RT_SHADER_INCLUDES ${NRD_HLSL_DIR}/NRD.hlsli ${NRD_HLSL_DIR}/NRDConfig.hlsli)
	rt_shader(nrd_test_cs cs -I ${NRD_HLSL_DIR})
	rt_shader(pt_nrd_cs cs -I ${NRD_HLSL_DIR})
else()
	message(STATUS "DOOM_NRD OFF: no denoiser, doom.exe stays GPL")
endif()
