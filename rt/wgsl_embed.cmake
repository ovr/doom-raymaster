# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# cmake -DIN=<Tint's WGSL> -DOUT=<header> -DNAME=<array> -P wgsl_embed.cmake: the WGSL as a
# NUL-terminated unsigned char array. dxc marks no storage image write-only, so Tint declares it
# read_write, which WebGPU has for three formats only: ours are only written, so write it is.
file(READ ${IN} wgsl)
string(REGEX REPLACE "(texture_storage_2d<[a-z0-9]+, )read_write>" "\\1write>" wgsl "${wgsl}")
file(WRITE ${IN} "${wgsl}")
file(READ ${IN} hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "((0x..,){16})" "\\1\n" bytes "${bytes}")
file(WRITE ${OUT} "// WGSL of ${NAME} (rt_shader, wgsl_embed.cmake).\nstatic const unsigned char ${NAME}[] = {\n${bytes}0x00 };\n")
