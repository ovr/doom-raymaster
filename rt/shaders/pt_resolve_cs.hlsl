// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The lit view: L = albedo x (k_f F(level, distance) + path light) + emission, at a fixed exposure through
// PBR Neutral, back to the palette's display space; the sky as id draws it; then the weapon,
// the fuzz, invulnerability's inverted grey and the palette flash as a tint.

#include "path.hlsli"

float3 PathLight(int2 p)
{
	if ((P.flags & PT_F_REF) != 0)
		return g_images[P.refImage][p].rgb / (float)max(P.samples, 1u);
	if ((P.flags & PT_F_RAW) != 0)
		return g_images[P.lightImage][p].rgb;
	return g_images[P.denoisedImage][p].rgb;
}

// The pixel's colour before the overlay, in display space; sky tells whether it is id's sky.
float3 Lit(int2 p, out bool sky)
{
	const Surface s = LoadSurfaceAt(P.gbuffer, p);
	sky = (s.flags & PT_G_SKY) != 0;
	if ((s.flags & PT_G_HIT) == 0)
		return 0;
	if (sky)
		return Color(s.texel);

	const float3 albedo = Linear(s.texel);
	float level = FillFactor(s.lightnum, s.viewZ, s.normal);
	if (v.fixedcolormap > 0 && v.fixedcolormap < 32)
		level = pow((32.0 - (float)v.fixedcolormap) / 32.0, 2.2);
	float lighting = P.fill * level + max(PathLight(p), 0.0);
	if ((s.flags & PT_G_FULLBRIGHT) != 0)
		lighting = max(lighting, 1.0);
	if (EntryEmits(s.entry, s.texel))
	{
		// A lamp shows its texture at its sector's level, a little over it: light added on top
		// of the light it receives turned light panels into white blobs.
		const float emitLevel = (s.flags & PT_G_FULLBRIGHT) != 0 ? 1.0 : LevelFactor(s.lightnum);
		lighting = P.emitSeen * emitLevel;
	}
	const float3 color = albedo * lighting;
	return pow(saturate(Tonemap(color * P.exposure)), 1.0 / 2.2);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	LoadPath();
	const int2 p = d.rect.xy + int2(id.xy);
	if (p.x >= d.rect.z || p.y >= d.rect.w)
		return;

	bool sky;
	float3 color = Lit(p, sky);
	const uint overlay = vk::RawBufferLoad<uint>(PixelAddress(P.overlay, p, 4u));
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
	if ((P.flags & PT_F_INVERSE) != 0 && !sky && !weapon)
		color = 1.0 - dot(color, float3(0.299, 0.587, 0.114));
	color = saturate(color * P.tintScale + P.tintOffset);
	g_images[P.dstImage][p] = float4(color, 1.0);
}
