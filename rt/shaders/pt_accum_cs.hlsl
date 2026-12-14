// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The denoiser without NRD, in time: the path's light averaged over the frames before, found by
// the motion vectors. For pt_filter_cs (PT_F_FILTER) it keeps the luminance's mean and variance
// and shortens a history whose light changed; without it a 3x3 blur helps a young history.
// o is a texel of the light's images, p the pixel it stands for (filter.hlsli's LightStep).

#include "filter.hlsli"

#define RT_FILE RT_FILE_PT_ACCUM_CS

bool SameSurface(Surface a, Surface b)
{
	return (b.flags & PT_G_HIT) != 0 && (b.flags & PT_G_SKY) == 0 && a.thing == b.thing
		&& abs(a.viewZ - b.viewZ) < 0.05 * a.viewZ + 2.0 && dot(a.normal, b.normal) > 0.9;
}

void Plain(int2 o)
{
	const int k = LightStep();
	const int2 p = o * k, size = LightSize();
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	const float4 now = ImageLoad(P.lightImage, o);
	if ((s.flags & PT_G_HIT) == 0 || (s.flags & PT_G_SKY) != 0)
	{
		ImageStore(P.accumImage, o, float4(0, 0, 0, 0));
		return;
	}

	float frames = 0;
	float3 history = 0;
	if ((P.flags & PT_F_HISTORY) != 0)
	{
		const float2 motion = ImageLoad(P.motionImage, p).xy;
		const int2 q = int2(floor(((float2(p) + 0.5 * k) + motion * float2(P.width, P.height)) / k));
		if (all(q >= 0) && all(q < size))
		{
			Surface before = LoadSurfaceAt(P.prevGbuffer, q * k);
			// viewZ moves with the camera: compare where the point is now.
			if (SameSurface(s, before) || (before.thing == s.thing && abs(before.viewZ - s.viewZ) < 0.1 * s.viewZ + 8.0
				&& dot(before.normal, s.normal) > 0.9))
			{
				const float4 h = ImageLoad(P.historyImage, q);
				history = h.rgb;
				frames = h.a;
			}
		}
	}

	// Young history: the light of the neighbours on the same surface helps.
	float3 light = now.rgb;
	if (frames < 4.0)
	{
		float3 sum = now.rgb;
		float weight = 1.0;
		for (int y = -1; y <= 1; y++)
			for (int x = -1; x <= 1; x++)
			{
				const int2 q = o + int2(x, y) * 2;
				if ((x == 0 && y == 0) || any(q < 0) || any(q >= size))
					continue;
				if (!SameSurface(s, LoadSurfaceAt(P.gbuffer, q * k)))
					continue;
				sum += ImageLoad(P.lightImage, q).rgb;
				weight += 1.0;
			}
		light = sum / weight;
	}

	frames = min(frames + 1.0, (float)P.maxHistory);
	const float3 result = lerp(history, light, 1.0 / frames);
	ImageStore(P.accumImage, o, float4(result, frames));
}

// Whether the frame before's pixel q showed the point x of s. The world by x's plane, through
// the camera before; a thing moves and turns with its card, so only roughly by its depth.
bool Before(Surface s, float3 x, Surface b, int2 q)
{
	if (!TakesLight(b) || b.thing != s.thing || dot(b.normal, s.normal) < 0.9)
		return false;
	if (s.thing != 0)
		return abs(b.viewZ - s.viewZ) < 0.1 * s.viewZ + 8.0;
	const RayDesc ray = ViewRay(d.previous, float2(q) + 0.5);
	return abs(dot(ray.Origin + b.viewZ * ray.Direction - x, s.normal)) < 0.02 * s.viewZ + 4.0;
}

// 0 to 1: how sure it is that the light at o changed. The raw light of 9 texels on its surface
// against the history's at the same places: their means differ by that mean's noise at most
// while the light stands, and by more when a lamp went out.
float Changed(int2 o, Surface s, int2 before, float variance, float frames)
{
	const int k = LightStep();
	const Guide g = MakeGuide(o * k, s);
	const int2 size = LightSize();
	float now = 0, squares = 0, then = 0, n = 0;
	for (int y = -1; y <= 1; y++)
		for (int x = -1; x <= 1; x++)
		{
			const int2 off = int2(x, y) * 5;
			const int2 q = o + off, b = before + off;
			if (any(q < 0) || any(q >= size) || any(b < 0) || any(b >= size))
				continue;
			if (Alike(g, LoadSurfaceAt(P.gbuffer, q * k), off * k) < 0.5)
				continue;
			const float4 h = ImageLoad(P.historyImage, b);
			if (h.a < 0.5)
				continue;
			const float l = Luminance(ImageLoad(P.lightImage, q).rgb);
			now += l;
			squares += l * l;
			then += Luminance(h.rgb);
			n += 1.0;
		}
	if (n < 5.0)
		return 0.0;
	now /= n;
	then /= n;
	// A frame where every ray missed a small lamp has no spread of its own: the history's counts too.
	const float spread = max(max(squares / n - now * now, 0.0), variance) * (1.0 + 1.0 / frames) / n;
	const float sigmas = abs(now - then) / (sqrt(spread) + 0.02 * max(now, then) + 1.0e-4);
	return saturate((sigmas - P.antilag) / P.antilag);
}

void Filtered(int2 o)
{
	const int k = LightStep();
	const int2 p = o * k;
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	if (!TakesLight(s))
	{
		ImageStore(P.accumImage, o, float4(0, 0, 0, 0));
		ImageStore(P.momentsImage, o, float4(0, 0, 0, 0));
		return;
	}
	const float3 now = ImageLoad(P.lightImage, o).rgb;
	const float luminance = Luminance(now);
	const int2 size = LightSize();

	float3 history = 0;
	float2 moments = 0;	// the raw light's mean luminance and its variance
	float frames = 0;
	if ((P.flags & PT_F_HISTORY) != 0)
	{
		// Bilinear, over the taps that showed this surface: the nearest alone crawls under a slow turn.
		const float3 x = SurfacePosition(p, s.viewZ);
		const float2 at = (float2(p) + ImageLoad(P.motionImage, p).xy * float2(P.width, P.height)) / k;
		const int2 base = int2(floor(at));
		const float2 f = at - floor(at);
		float weight = 0;
		for (int i = 0; i < 4; i++)
		{
			const int2 off = int2(i & 1, i >> 1);
			const int2 q = base + off;
			const float w = (off.x != 0 ? f.x : 1.0 - f.x) * (off.y != 0 ? f.y : 1.0 - f.y);
			if (w < 1.0e-3 || any(q < 0) || any(q >= size) || !Before(s, x, LoadSurfaceAt(P.prevGbuffer, q * k), q * k))
				continue;
			const float4 h = ImageLoad(P.historyImage, q);
			if (h.a < 0.5)
				continue;
			history += w * h.rgb;
			frames += w * h.a;
			moments += w * ImageLoad(P.prevMoments, q).xy;
			weight += w;
		}
		if (weight > 1.0e-3)
		{
			history /= weight;
			moments /= weight;
			frames /= weight;
			if (P.antilag > 0.0)
				frames *= 1.0 - Changed(o, s, int2(floor(at + 0.5)), moments.y, frames);
		}
		if (weight <= 1.0e-3 || frames < 0.5)
		{
			history = 0;
			moments = 0;
			frames = 0;
		}
	}

	const float before = frames;
	frames = min(frames + 1.0, (float)P.maxHistory);
	const float a = 1.0 / frames;
	const float off = luminance - moments.x;
	// The variance of the frames averaged, each new one weighing a: exact while a is 1 / frames.
	const float variance = before < 0.5 ? 0.0 : (1.0 - a) * (moments.y + a * off * off);
	ImageStore(P.accumImage, o, float4(lerp(history, now, a), frames));
	ImageStore(P.momentsImage, o, float4(before < 0.5 ? luminance : moments.x + a * off, variance, 0, 0));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const int2 o = int2(id.xy);
	if (any(o >= LightSize()))
		return;
	if ((P.flags & PT_F_FILTER) != 0)
		Filtered(o);
	else
		Plain(o);
}

#undef RT_FILE
