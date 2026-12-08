# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# NVIDIA NRD for the Vulkan renderer: a static library with its SPIR-V embedded, compiled by
# ShaderMake with the Vulkan SDK's dxc. MathLib and ShaderMake come from their submodules and
# nothing is downloaded: NRD's FetchContent is pointed at them, ShaderMake's compiler search is off.
block()
	set(FETCHCONTENT_SOURCE_DIR_MATHLIB "${CMAKE_CURRENT_SOURCE_DIR}/MathLib")
	set(FETCHCONTENT_SOURCE_DIR_SHADERMAKE "${CMAKE_CURRENT_SOURCE_DIR}/ShaderMake")
	set(FETCHCONTENT_FULLY_DISCONNECTED ON)
	set(SHADERMAKE_FIND_COMPILERS OFF)
	set(SHADERMAKE_DXC_VK_PATH "${DXC_EXECUTABLE}")

	set(NRD_STATIC_LIBRARY ON)
	set(NRD_EMBEDS_SPIRV_SHADERS ON)
	set(NRD_EMBEDS_DXIL_SHADERS OFF)
	set(NRD_EMBEDS_DXBC_SHADERS OFF)
	# Only REBLUR reads quads, and on Vulkan they would need VK_KHR_compute_shader_derivatives.
	set(NRD_SUPPORTS_QUAD_INTRINSICS OFF)
	set(NRD_NORMAL_ENCODING 2)	# R10G10B10A2_UNORM, octahedral: rt_nrd.h promises it
	set(NRD_ROUGHNESS_ENCODING 1)	# linear
	set(NRD_SHADERS_PATH "${CMAKE_CURRENT_BINARY_DIR}/NRD/Shaders")
	set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib")

	add_subdirectory(NRD "${CMAKE_CURRENT_BINARY_DIR}/NRD" SYSTEM)
endblock()

# Our shaders pack NRD's inputs with NRD.hlsli, which includes the NRDConfig.hlsli NRD's configure
# wrote into its source tree (git-ignored there).
set(NRD_HLSL_DIR "${CMAKE_CURRENT_BINARY_DIR}/nrd_hlsl")
foreach(file NRD.hlsli NRDConfig.hlsli)
	configure_file(NRD/Shaders/${file} ${NRD_HLSL_DIR}/${file} COPYONLY)
endforeach()
set(NRD_HLSL_DIR "${NRD_HLSL_DIR}" PARENT_SCOPE)
