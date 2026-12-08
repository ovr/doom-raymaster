// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// DOOM_NRD only: the G-buffer's normals in NRD's packing, for ReLAX (rt_nrd.h). A diffuse world:
// roughness 1, material 0.

#include "path.hlsli"
#include "NRD.hlsli"

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	LoadPath();
	const int2 p = int2(id.xy);
	if (p.x >= (int)P.width || p.y >= (int)P.height)
		return;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	g_images[pc.image][p] = NRD_FrontEnd_PackNormalAndRoughness(s.normal, 1.0, 0.0);
}
