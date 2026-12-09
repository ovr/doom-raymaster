// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The lit view: albedo x (k_f F x occlusion x cavity + path light) or a seen lamp, through PBR Neutral's
// shoulder to display space; then id's sky, weapon, fuzz and flashes. P.show swaps in one part of
// it (RT_SHOW_*); in the split view the pixels left of the divider keep view_cs's lighting.

#include "path.hlsli"

#define RT_FILE RT_FILE_PT_RESOLVE_CS

// PT_F_HALF: the light of the four half size texels around p, each standing for its 2x2's top left
// pixel, by distance and by how alike their surfaces are; the likest of nine where none is alike
// (a sprite's edge thinner than two pixels).
float3 HalfLight(uint image, int2 p, Surface s)
{
	const int2 half = int2((P.width + 1) / 2, (P.height + 1) / 2);
	const int2 q0 = p >> 1;
	const float2 f = float2(p & 1) * 0.5;
	float3 sum = 0;
	float weight = 0, best = 1.0e30;
	int2 bestQ = q0;
	const float3 xs = SurfacePosition(p, s.viewZ);
	for (int y = -1; y <= 1; y++)
		for (int x = -1; x <= 1; x++)
		{
			const int2 q = clamp(q0 + int2(x, y), int2(0, 0), half - 1);
			const Surface t = LoadSurfaceAt(P.gbuffer, q * 2);
			if ((t.flags & PT_G_HIT) == 0 || (t.flags & PT_G_SKY) != 0)
				continue;
			// Off p's plane, not apart in depth: a floor far away steps a lot of depth a row.
			const float dz = abs(dot(SurfacePosition(q * 2, t.viewZ) - xs, s.normal)) / (0.01 * s.viewZ + 2.0);
			const float dn = 1.0 - dot(t.normal, s.normal);
			const float unlike = dz + 8.0 * dn + (t.thing != s.thing ? 4.0 : 0.0);
			if (unlike < best)
			{
				best = unlike;
				bestQ = q;
			}
			if (x < 0 || y < 0)
				continue;
			const float bilinear = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
			const float w = bilinear * max(1.0 - unlike, 0.0);
			sum += g_images[image][q].rgb * w;
			weight += w;
		}
	return weight > 1.0e-3 ? sum / weight : g_images[image][bestQ].rgb;
}

float3 PathLight(int2 p, Surface s)
{
	if ((P.flags & PT_F_REF) != 0)
		return g_images[P.refImage][p].rgb / (float)max(P.samples, 1u);
	const uint image = (P.flags & PT_F_RAW) != 0 || P.show == PT_SHOW_RAW ? P.lightImage : P.denoisedImage;
	if ((P.flags & PT_F_HALF) != 0)
		return HalfLight(image, p, s);
	return g_images[image][p].rgb;
}

// The occlusion on the pixel's surface: pt_ao's half size texels around it, 4x4 by a tent,
// those at another depth (a thing before a wall) left out.
float FillOcclusion(int2 p, Surface s)
{
	const int2 half = int2((P.width + 1) / 2, (P.height + 1) / 2);
	const float2 at = (float2(p) + 0.5) * 0.5 - 0.5;
	const int2 base = int2(floor(at)) - 1;
	const float2 f = at - floor(at);
	float sum = 0, weight = 0;
	for (int y = 0; y < 4; y++)
		for (int x = 0; x < 4; x++)
		{
			const int2 q = clamp(base + int2(x, y), int2(0, 0), half - 1);
			const float4 a = g_images[P.aoImage][q];
			const float2 dist = abs(float2(x, y) - 1.0 - f);
			const float w = max(1.5 - dist.x, 0.0) * max(1.5 - dist.y, 0.0)
				* (abs(a.z - s.viewZ) < 0.05 * s.viewZ + 2.0 ? 1.0 : 0.0);
			sum += a.x * w;
			weight += w;
		}
	return weight > 0.0 ? sum / weight : 1.0;
}

// Google's Turbo colour map, polynomial fit; display-referred.
float3 Turbo(float x)
{
	const float4 r4 = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
	const float4 g4 = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
	const float4 b4 = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
	const float2 r2 = float2(-152.94239396, 59.28637943);
	const float2 g2 = float2(4.27729857, 2.82956604);
	const float2 b2 = float2(-89.90310912, 27.34824973);
	x = saturate(x);
	const float4 v4 = float4(1.0, x, x * x, x * x * x);
	const float2 v2 = v4.zw * v4.z;
	return saturate(float3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2)));
}

float3 Display(float3 linearColor)
{
	return pow(saturate(Tonemap(linearColor * P.exposure)), 1.0 / 2.2);
}

// The pixel's colour before the overlay, in display space; sky tells whether it is id's sky.
float3 Lit(int2 p, out bool sky)
{
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	sky = (s.flags & PT_G_SKY) != 0;
	if ((s.flags & PT_G_HIT) == 0)
		return 0;
	if (sky)
		return P.show == PT_SHOW_NORMALS || P.show == PT_SHOW_RELIEF ? float3(0, 0, 0) : Color(s.texel);

	const float3 albedo = Linear(s.texel);
	const float grey = pow(Luminance(albedo), 1.0 / 2.2);
	float height;
	const float3 ns = LoadShading(p, s, height);
	if (P.show == PT_SHOW_ALBEDO)
		return pow(albedo, 1.0 / 2.2);
	if (P.show == PT_SHOW_NORMALS)
		return ns * 0.5 + 0.5;
	if (P.show == PT_SHOW_RELIEF)
	{
		const float3 l = normalize(d.camera.up - 0.6 * d.camera.right - 0.5 * d.camera.forward);
		return (height * (0.2 + 0.8 * saturate(dot(ns, l)))).xxx;
	}
	if (P.show == PT_SHOW_PICKS)
	{
		// The share of light picks that face the pixel within PT_PICK_NEAR: blue none, red all.
		return lerp(grey.xxx, Turbo(PathLight(p, s).r), 0.8);
	}
	const float occlusion = P.ao > 0.0 ? lerp(1.0, FillOcclusion(p, s), P.ao) : 1.0;
	if (P.show == PT_SHOW_AO)
		return occlusion.xxx;
	if (P.show == PT_SHOW_SHADOW)
		return saturate(PathLight(p, s)) * (0.4 + 0.6 * grey);

	float level = FillFactor(s.lightnum, s.viewZ, s.normal);
	if (v.fixedcolormap > 0 && v.fixedcolormap < 32)
		level = pow((32.0 - (float)v.fixedcolormap) / 32.0, 2.2);
	const bool fill = P.show != PT_SHOW_PATH && P.show != PT_SHOW_DIRECT && P.show != PT_SHOW_BOUNCE;
	// The fill has no direction, so only the cavities show the relief in it: a small occlusion.
	const float cavity = lerp(1.0, height, PT_RELIEF_CAVITY);
	float3 lighting = fill ? (P.fill * level * occlusion * cavity).xxx : float3(0, 0, 0);
	// The bounce alone is faint: shown four times as bright.
	if (P.show != PT_SHOW_FILL)
		lighting += max(PathLight(p, s), 0.0) * (P.show == PT_SHOW_BOUNCE ? 4.0 : 1.0);
	if ((s.flags & PT_G_FULLBRIGHT) != 0)
		lighting = max(lighting, 1.0);
	if (EntryEmits(s.entry, s.texel) && P.show != PT_SHOW_FILL && P.show != PT_SHOW_BOUNCE)
	{
		// A lamp shows its texture at its sector's level, a little over it: light added on top
		// of the light it receives turned light panels into white blobs.
		const float emitLevel = (s.flags & PT_G_FULLBRIGHT) != 0 ? 1.0 : LevelFactor(s.lightnum);
		lighting = (P.emitSeen * emitLevel).xxx;
	}
	return Display(albedo * lighting);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	CheckThread(id.xy);
	LoadPath();
	const int2 p = d.rect.xy + int2(id.xy);
	if (p.x >= d.rect.z || p.y >= d.rect.w || p.x < P.splitX)
		return;
	if (p.x < P.splitX + P.dividerWidth)
	{
		g_images[P.dstImage][p] = float4(0.92, 0.92, 0.88, 1.0);
		return;
	}

	bool sky;
	float3 color = Lit(p, sky);
	const uint overlay = RT_LOAD(uint, PixelAddress(P.overlay, p, 4u));
	bool weapon = false;
	if ((overlay & PT_O_WEAPON) != 0)
	{
		color = Color(overlay & 0xffu);
		weapon = true;
	}
	else if ((overlay & PT_O_FUZZ) != 0)
	{
		// The pixel a 200-space row away, darkened as colormap 6 darkens it.
		const int offset = (int)((overlay >> 16) & 0xffu) - 1;
		const int2 q = clamp(p + int2(0, (int)round((float)offset * (float)d.area.w / 200.0)), d.rect.xy, d.rect.zw - 1);
		bool skyThere;
		color = Lit(q, skyThere) * (26.0 / 32.0);
		sky = false;
	}
	// The views of data (albedo and after) show it as it is, without the flashes.
	const bool data = P.show >= PT_SHOW_ALBEDO;
	if ((P.flags & PT_F_INVERSE) != 0 && !sky && !weapon && !data)
		color = 1.0 - dot(color, float3(0.299, 0.587, 0.114));
	if (!data)
		color = saturate(color * P.tintScale + P.tintOffset);
	g_images[P.dstImage][p] = float4(color, 1.0);
}

#undef RT_FILE
