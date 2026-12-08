// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// -rtfault: breaks the GPU on purpose, so the crash tools can be seen to name the pass, the
// buffer and the line (rt_diag.cpp). One group of 64 threads.

#include "check.hlsli"

#define RT_FILE RT_FILE_FAULT_CS

[[vk::push_constant]] FaultPush pc;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	uint sum = 0;
	if (pc.mode == RT_FAULT_OOB)
	{
		// From the buffer's end on, a page apart: where the guard was, freed just before.
		sum = vk::RawBufferLoad<uint>(pc.address + (uint64_t)id.x * 4096u);
	}
	else if (pc.mode == RT_FAULT_ADDR)
		sum = vk::RawBufferLoad<uint>(pc.address + id.x * 4u);
	else if (pc.mode == RT_FAULT_HANG)
	{
		// The bound comes from memory the GPU writes itself, so the compiler can't end the loop.
		uint i = 0;
		while (vk::RawBufferLoad<uint>(pc.result) != 0xdeadbeefu)
		{
			i++;
			vk::RawBufferStore<uint>(pc.result + 4u, i);
		}
		sum = i;
	}
	else if (pc.mode == RT_FAULT_CHECK)
	{
		if (RT_CHECK(pc.index < pc.count, RT_ERR_FAULT, pc.index, pc.count))
			sum = vk::RawBufferLoad<uint>(pc.address + pc.index * 4u);
	}
	vk::RawBufferStore<uint>(pc.result + 8u + id.x * 4u, sum);
}

#undef RT_FILE
