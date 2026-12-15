# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# Only the headers and dxc come from the SDK (VULKAN_SDK: on a Mac its macOS folder): SDL loads the
# Vulkan loader at run time, nothing links it. Metal takes the headers too (the layer speaks
# Vulkan's vocabulary) and the SDK's spirv-cross, which turns the SPIR-V into MSL.
if(EMSCRIPTEN)
	# The toolchain searches its sysroot only: the host's SDK by its path, for the headers (the
	# layer's vocabulary) and dxc.
	find_path(Vulkan_INCLUDE_DIRS vulkan/vulkan_core.h HINTS ENV VULKAN_SDK PATH_SUFFIXES Include include
		NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
	find_program(Vulkan_dxc_EXECUTABLE dxc HINTS ENV VULKAN_SDK PATH_SUFFIXES Bin bin
		NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
	if(NOT Vulkan_INCLUDE_DIRS OR NOT Vulkan_dxc_EXECUTABLE)
		message(FATAL_ERROR "DOOM_RT needs the Vulkan SDK's headers and dxc: set VULKAN_SDK")
	endif()
else()
	find_package(Vulkan COMPONENTS dxc)
	if(NOT Vulkan_FOUND OR NOT Vulkan_dxc_EXECUTABLE)
		message(FATAL_ERROR "DOOM_RT needs the Vulkan SDK with dxc: set VULKAN_SDK, or configure with -DDOOM_RT=OFF")
	endif()
endif()
set(DXC_EXECUTABLE ${Vulkan_dxc_EXECUTABLE})
if(DOOM_RT_WGPU)
	# Tint turns the SPIR-V into WGSL. Dawn's releases ship it (bin/tint); its install does not.
	file(GLOB tint_dirs C:/dawn/*/bin $ENV{DAWN_DIR}/bin)
	find_program(RT_TINT tint HINTS ${tint_dirs} NO_CMAKE_FIND_ROOT_PATH
		DOC "Tint, Dawn's shader compiler: SPIR-V to WGSL for DOOM_RT_WGPU")
	if(NOT RT_TINT)
		message(FATAL_ERROR "DOOM_RT_WGPU needs tint (a Dawn release's bin/tint): set RT_TINT")
	endif()
endif()
if(DOOM_RT_METAL)
	get_filename_component(dxc_dir ${DXC_EXECUTABLE} DIRECTORY)
	find_program(SPIRV_CROSS_EXECUTABLE spirv-cross HINTS ${dxc_dir} NO_DEFAULT_PATH)
	if(NOT SPIRV_CROSS_EXECUTABLE)
		message(FATAL_ERROR "DOOM_RT_METAL needs spirv-cross beside the SDK's dxc, or configure with -DDOOM_RT_METAL=OFF")
	endif()
endif()

set(THIRD_PARTY ${PROJECT_SOURCE_DIR}/third_party)
set(RT_SHADER_OUT ${CMAKE_BINARY_DIR}/rt_shaders)

add_library(doom_rt STATIC
	rt_local.h
	rt_diag.h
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
	rt_soft.cpp
	rt_path.h
	rt_path.cpp
	rt_stats.h
	rt_stats.cpp
	rt_main.cpp
	shaders/shared.h
	shaders/trace.h
	${PROJECT_SOURCE_DIR}/linuxdoom-1.10/rt_api.h
)
target_compile_features(doom_rt PRIVATE cxx_std_20)
target_include_directories(doom_rt PRIVATE ${Vulkan_INCLUDE_DIRS} ${THIRD_PARTY}/stb ${RT_SHADER_OUT})

if(DOOM_RT_WGPU)
	target_sources(doom_rt PRIVATE rt_wgpu.h rt_wgpu.cpp rt_frame_wgpu.cpp rt_diag_wgpu.cpp)
	target_compile_definitions(doom_rt PRIVATE RT_WGPU)
	if(EMSCRIPTEN)
		# emdawnwebgpu: webgpu.h over the browser's WebGPU. Emscripten's own port by default; a
		# Dawn release's emdawnwebgpu.port.py takes its place for that release's webgpu.h.
		set(RT_EMDAWNWEBGPU emdawnwebgpu CACHE STRING "The emdawnwebgpu port: Emscripten's, or a path to emdawnwebgpu.port.py")
		target_compile_options(doom_rt PRIVATE --use-port=${RT_EMDAWNWEBGPU})
		target_link_options(doom_rt INTERFACE --use-port=${RT_EMDAWNWEBGPU})
	else()
		# Dawn (cmake --install of its build, or a release): -DCMAKE_PREFIX_PATH=<its folder>.
		find_package(Threads REQUIRED)
		find_package(Dawn REQUIRED GLOBAL)	# the root copies its DLL beside the exe
		target_link_libraries(doom_rt PRIVATE dawn::webgpu_dawn)
	endif()
elseif(DOOM_RT_METAL)
	# metal-cpp: Apple's C++ headers for Metal (Apache 2.0), vendored as Apple ships them.
	target_sources(doom_rt PRIVATE rt_mtl.h rt_metal.cpp rt_frame_mtl.cpp rt_diag_mtl.cpp)
	target_include_directories(doom_rt PRIVATE ${THIRD_PARTY}/metal-cpp)
	target_compile_definitions(doom_rt PRIVATE RT_METAL)
	# The MSL comes in by #embed (rt_shader), a C23 feature clang takes in C++ too.
	target_compile_options(doom_rt PRIVATE -Wno-c23-extensions)
	target_link_libraries(doom_rt PRIVATE "-framework Foundation" "-framework Metal" "-framework QuartzCore")
else()
	target_sources(doom_rt PRIVATE rt_vk.h rt_device.cpp rt_swapchain.cpp rt_gpu_vk.cpp rt_frame_vk.cpp rt_diag.cpp
		rt_third_party.cpp ${THIRD_PARTY}/volk/volk.c)
	target_include_directories(doom_rt PRIVATE ${THIRD_PARTY}/volk ${THIRD_PARTY}/VulkanMemoryAllocator/include)
	target_compile_definitions(doom_rt PRIVATE VK_NO_PROTOTYPES)
endif()
if(WIN32)
	target_compile_definitions(doom_rt PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
# dlopen searches no rpath for a bare name: the SDK's loader by its path, if SDL finds none.
# Its drivers and layers too: the SDK installed with copy_only registers none.
if(APPLE AND Vulkan_LIBRARY AND NOT DOOM_RT_METAL)
	get_filename_component(RT_VULKAN_LOADER ${Vulkan_LIBRARY} REALPATH)
	get_filename_component(RT_VULKAN_SHARE ${RT_VULKAN_LOADER}/../../share/vulkan ABSOLUTE)
	target_compile_definitions(doom_rt PRIVATE RT_VULKAN_LOADER="${RT_VULKAN_LOADER}"
		RT_VULKAN_SHARE="${RT_VULKAN_SHARE}")
endif()
# The window's surface and the loader come through SDL3.
target_link_libraries(doom_rt PRIVATE SDL3::SDL3)
if(MSVC)
	target_compile_options(doom_rt PRIVATE /W3 /MP)
endif()

file(GLOB RT_SHADER_INCLUDES CONFIGURE_DEPENDS
	${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.hlsli
	${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h
)

# rt_shader(<name> <cs|vs|ps> [dxc arguments]): shaders/<name>.hlsl becomes the array g_<name> in
# rt_shaders/<name>.h, which the C++ includes: SPIR-V, or the MSL or WGSL the backend compiles when
# the renderer starts. Any .hlsli or .h edit rebuilds every shader.
set(RT_WGSL_SHADERS palette_cs present_vs present_ps view_cs composite_cs
	pt_gbuffer_cs pt_light_cs pt_accum_cs pt_filter_cs pt_resolve_cs pt_ao_cs fault_cs)
set(RT_WGSL_CHECKED view_cs pt_gbuffer_cs pt_light_cs pt_accum_cs pt_filter_cs pt_resolve_cs pt_ao_cs fault_cs)
function(rt_shader name stage)
	set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${name}.hlsl)
	set(out ${RT_SHADER_OUT}/${name}.h)
	# WebGPU: dxc with RT_WGPU, then Tint (wgsl_embed.cmake), RT_WGSL_SHADERS only: the others are an
	# empty array, their pipelines never made. RT_WGSL_CHECKED add after the first's NUL a minified
	# WGSL with the shader checks (RT_WGPU_CHECKS), which -rtchecks makes instead.
	if(DOOM_RT_WGPU AND NOT name IN_LIST RT_WGSL_SHADERS)
		file(CONFIGURE OUTPUT ${out} CONTENT "// ${name}.hlsl is not built for WebGPU yet (rt_shader).\nstatic const unsigned char g_${name}[] = { 0 };\n")
		return()
	endif()
	if(DOOM_RT_WGPU)
		set(spv ${RT_SHADER_OUT}/${name}.spv)
		set(wgsl ${RT_SHADER_OUT}/${name}.wgsl)
		set(checked)
		set(in2)
		if(name IN_LIST RT_WGSL_CHECKED)
			set(checked
				COMMAND ${DXC_EXECUTABLE} -spirv -fspv-target-env=vulkan1.1 -fvk-use-scalar-layout
					-O3 -T ${stage}_6_6 -E main -D RT_WGPU=1 -D RT_WGPU_CHECKS=1
					-Fo ${RT_SHADER_OUT}/${name}.checks.spv ${ARGN} ${src}
				COMMAND ${RT_TINT} ${RT_SHADER_OUT}/${name}.checks.spv --format wgsl --minify true
					-o ${RT_SHADER_OUT}/${name}.checks.wgsl)
			set(in2 -DIN2=${RT_SHADER_OUT}/${name}.checks.wgsl)
		endif()
		add_custom_command(
			OUTPUT ${out}
			COMMAND ${CMAKE_COMMAND} -E make_directory ${RT_SHADER_OUT}
			COMMAND ${DXC_EXECUTABLE} -spirv -fspv-target-env=vulkan1.1 -fvk-use-scalar-layout
				-O3 -T ${stage}_6_6 -E main -D RT_WGPU=1 -Fo ${spv} ${ARGN} ${src}
			COMMAND ${RT_TINT} ${spv} --format wgsl -o ${wgsl}
			${checked}
			COMMAND ${CMAKE_COMMAND} -DIN=${wgsl} ${in2} -DOUT=${out} -DNAME=g_${name}
				-P ${CMAKE_CURRENT_SOURCE_DIR}/wgsl_embed.cmake
			DEPENDS ${src} ${RT_SHADER_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/wgsl_embed.cmake
			COMMENT "dxc, tint ${name}.hlsl"
			VERBATIM
		)
		set_source_files_properties(${src} PROPERTIES HEADER_FILE_ONLY ON)
		target_sources(doom_rt PRIVATE ${src} ${out})
		return()
	endif()
	# Metal: dxc with RT_METAL, then spirv-cross. Every shader keeps all of set 0 (-fspv-preserve-bindings,
	# forced active), so each argument buffer is the same struct; the first line names the group size.
	if(DOOM_RT_METAL)
		set(spv ${RT_SHADER_OUT}/${name}.spv)
		set(msl ${RT_SHADER_OUT}/${name}.metal)
		add_custom_command(
			OUTPUT ${msl}
			COMMAND ${CMAKE_COMMAND} -E make_directory ${RT_SHADER_OUT}
			COMMAND ${DXC_EXECUTABLE} -spirv -fspv-target-env=vulkan1.3 -fvk-use-scalar-layout
				-fspv-preserve-bindings -O3 -T ${stage}_6_6 -E main -D RT_METAL=1 -Fo ${spv} ${ARGN} ${src}
			COMMAND ${SPIRV_CROSS_EXECUTABLE} ${spv} --msl --msl-version 30100 --msl-argument-buffers
				--msl-argument-buffer-tier 2 --msl-decoration-binding --msl-force-active-argument-buffer-resources
				--output ${msl}.tmp
			COMMAND ${SPIRV_CROSS_EXECUTABLE} ${spv} --reflect --output ${spv}.json
			COMMAND ${CMAKE_COMMAND} -DJSON=${spv}.json -DMSL=${msl}.tmp -DOUT=${msl}
				-P ${CMAKE_CURRENT_SOURCE_DIR}/msl_threads.cmake
			DEPENDS ${src} ${RT_SHADER_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/msl_threads.cmake
			COMMENT "dxc, spirv-cross ${name}.hlsl"
			VERBATIM
		)
		file(CONFIGURE OUTPUT ${out} CONTENT "// MSL of ${name}.hlsl (rt_shader).\nstatic const unsigned char g_${name}[] = {\n#embed \"${name}.metal\"\n, 0 };\n")
		set_source_files_properties(${src} ${msl} PROPERTIES HEADER_FILE_ONLY ON)
		target_sources(doom_rt PRIVATE ${src} ${msl})
		return()
	endif()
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
rt_shader(view_cs cs)
rt_shader(composite_cs cs)
rt_shader(pt_gbuffer_cs cs)
rt_shader(pt_light_cs cs)
rt_shader(pt_accum_cs cs)
rt_shader(pt_filter_cs cs)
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
