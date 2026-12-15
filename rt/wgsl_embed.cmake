# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# cmake -DIN=<Tint's WGSL> [-DIN2=<a second WGSL>] -DOUT=<header> -DNAME=<array> -P wgsl_embed.cmake:
# the WGSL as a NUL-terminated unsigned char array, IN2's after it with its own NUL (the shader
# checks' WGSL, rt_shader). dxc marks no storage image write-only, so Tint declares it read_write,
# which WebGPU has for three formats only: ours are only written, so write it is. Minified WGSL
# has no space after the format's comma.
function(wgsl_write_only file)
	file(READ ${file} wgsl)
	string(REGEX REPLACE "(texture_storage_2d<[a-z0-9]+, ?)read_write>" "\\1write>" wgsl "${wgsl}")
	if(wgsl MATCHES "texture_storage_2d<[^>]*read_write>")
		message(FATAL_ERROR "wgsl_embed.cmake: ${file} keeps a read_write storage texture")
	endif()
	file(WRITE ${file} "${wgsl}")
	file(READ ${file} hex HEX)
	string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
	set(bytes "${bytes}0x00," PARENT_SCOPE)
endfunction()

wgsl_write_only(${IN})
set(all "${bytes}")
if(IN2)
	wgsl_write_only(${IN2})
	string(APPEND all "${bytes}")
endif()
string(REGEX REPLACE "((0x..,){16})" "\\1\n" all "${all}")
string(REGEX REPLACE ",$" "" all "${all}")
file(WRITE ${OUT} "// WGSL of ${NAME} (rt_shader, wgsl_embed.cmake).\nstatic const unsigned char ${NAME}[] = {\n${all} };\n")
