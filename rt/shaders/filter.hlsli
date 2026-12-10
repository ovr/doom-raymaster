// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// What the accumulation and the filter over it share (pt_accum_cs, pt_filter_cs): how alike two
// pixels' surfaces are, which is what keeps light from crossing an edge.

#ifndef RT_FILTER_HLSLI
#define RT_FILTER_HLSLI

#include "path.hlsli"

// A pixel's surface as its neighbours are weighed against it.
struct Guide
{
	Surface s;
	float along;		// its ray's direction along the normal
	float2 step;		// what a pixel right and a pixel down add to that
	float tolerance;	// map units off its plane at which a neighbour weighs 1/e
};

Guide MakeGuide(int2 p, Surface s)
{
	Guide g;
	g.s = s;
	g.along = dot(ViewRay(d.camera, float2(p) + 0.5).Direction, s.normal);
	g.step = float2(dot(d.camera.right, s.normal) / d.camera.focal.x, -dot(d.camera.up, s.normal) / d.camera.focal.y);
	// Two pixels' width at its depth; a voxel thing's faces turn under its smoothed normals.
	g.tolerance = (1.0 + 2.0 * s.viewZ / d.camera.focal.x) * ((s.flags & PT_G_VOXEL) != 0 ? 4.0 : 1.0);
	return g;
}

// PT_F_HALF: a texel of the light's images is a 2x2 of pixels and stands for its top left one.
int LightStep()
{
	return (P.flags & PT_F_HALF) != 0 ? 2 : 1;
}

int2 LightSize()
{
	const int k = LightStep();
	return (int2(P.width, P.height) + k - 1) / k;
}

bool TakesLight(Surface s)
{
	return (s.flags & PT_G_HIT) != 0 && (s.flags & PT_G_SKY) == 0;
}

// 1 for the same thing on the same plane, facing the same way; 0 across things. The plane, not
// the depth: a floor seen at a grazing angle steps a lot of depth a row and is still one surface.
float Alike(Guide g, Surface t, int2 offset)
{
	if (!TakesLight(t) || t.thing != g.s.thing)
		return 0.0;
	const float off = abs(t.viewZ * (g.along + dot(g.step, float2(offset))) - g.s.viewZ * g.along);
	const float facing = saturate(dot(g.s.normal, t.normal));
	const float f2 = facing * facing, f8 = f2 * f2 * f2 * f2;
	return f8 * f8 * f8 * f8 * exp(-off / g.tolerance);
}

#endif
