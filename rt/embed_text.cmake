# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# cmake -DIN=<text file> -DOUT=<header> -DNAME=<array> -P embed_text.cmake: the file as a
# NUL-terminated char array, byte for byte (CRLF stays, the reader takes both).
file(READ ${IN} hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "((0x..,){16})" "\\1\n" bytes "${bytes}")
file(WRITE ${OUT} "// Made from ${IN} by embed_text.cmake.\nstatic const char ${NAME}[] = {\n${bytes}0x00 };\n")
