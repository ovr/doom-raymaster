// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The modern camera's ray through a pixel. Whatever traces from the eye in the modern view takes
// its rays here; the classic view's come from ClassicRay (classic.hlsli).

#ifndef RT_VIEW_HLSLI
#define RT_VIEW_HLSLI

#include "view.h"

// pixel: the position in render pixels (a pixel's centre is + 0.5).
RayDesc ViewRay(ViewCamera c, float2 pixel)
{
	const float2 d = (pixel + c.jitter - c.center) / c.focal;
	RayDesc ray;
	ray.Origin = c.origin;
	ray.Direction = c.forward + d.x * c.right - d.y * c.up;
	ray.TMin = 0.0;
	ray.TMax = 1.0e7;
	return ray;
}

#endif
