// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// DOOM_NRD only: the relief's normals in NRD's packing, for ReLAX (rt_nrd.h): it lights by them,
// so its edge stops follow them. A diffuse world: roughness 1, material 0. At half size (PT_F_HALF) the viewZ and motion of each 2x2's top left too.

#include "path.hlsli"
#include "NRD.hlsli"

#define RT_FILE RT_FILE_PT_NRD_CS

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const bool halfSize = (P.flags & PT_F_HALF) != 0;
	const int2 o = int2(id.xy);
	if (halfSize ? o.x >= (int)(P.width + 1) / 2 || o.y >= (int)(P.height + 1) / 2
		: o.x >= (int)P.width || o.y >= (int)P.height)
		return;
	const int2 p = halfSize ? o * 2 : o;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	float height;
	g_images[pc.image][o] = NRD_FrontEnd_PackNormalAndRoughness(LoadShading(p, s, height), 1.0, 0.0);
	if (halfSize)
	{
		g_images[P.halfViewZImage][o] = g_images[P.viewZImage][p];
		g_images[P.halfMotionImage][o] = g_images[P.motionImage][p];
	}
}

#undef RT_FILE
