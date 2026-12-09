# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.

# cmake -DJSON=<spirv-cross --reflect> -DMSL=<spirv-cross --msl> -DOUT=<file> -P msl_threads.cmake:
# the MSL with a first line "// threads X Y Z", the compute shader's group size (MSL has none).
file(READ ${JSON} json)
set(threads "0 0 0")
string(JSON stage ERROR_VARIABLE err GET "${json}" entryPoints 0 mode)
if(stage STREQUAL "comp")
	string(JSON x GET "${json}" entryPoints 0 workgroup_size 0)
	string(JSON y GET "${json}" entryPoints 0 workgroup_size 1)
	string(JSON z GET "${json}" entryPoints 0 workgroup_size 2)
	set(threads "${x} ${y} ${z}")
endif()
file(READ ${MSL} msl)
file(WRITE ${OUT} "// threads ${threads}\n${msl}")
