// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Relief (rt_relief.h): DOOM has no height maps, so a texel's height is its colour's luma; dark
// mortar and grooves sink, bright faces stand. relief.txt scales the depth per name.

#include "rt_relief.h"

#include "relief_txt.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace rt {

namespace {

// Luma spans narrower than this are not stretched to full depth: a plain texture keeps a
// faint relief rather than its noise made deep.
constexpr float kMinSpan = 0.15f;
constexpr float kLow = 0.02f, kHigh = 0.98f;	// the percentiles that span the depth
// Then a plateau: the brighter part of the span is the flat top, so faces stay put and only the
// dark mortar and grooves slope down; the faces' own noise made them swim like liquid.
constexpr float kBottom = 0.1f, kTop = 0.6f;
constexpr int kMeanRadius = 4;		// two box passes: about 17 texels across
constexpr float kMeanShare = 0.85f;
constexpr int kBlurs = 2;		// a third changed nothing the eye sees

struct Rule
{
	bool flat = false;
	std::string name;	// without the *
	bool prefix = false;
	float scale = 1.0f;
};

const char *reliefFile = nullptr;

std::string Upper(std::string s)
{
	for (char &c : s)
		c = (char)toupper((unsigned char)c);
	return s;
}

std::vector<Rule> Parse(const std::string &text, const char *source)
{
	std::vector<Rule> rules;
	size_t pos = 0;
	int line = 0;
	while (pos < text.size())
	{
		size_t next = text.find('\n', pos);
		if (next == std::string::npos)
			next = text.size();
		std::string s = text.substr(pos, next - pos);
		pos = next + 1;
		line++;
		const size_t hash = s.find('#');
		if (hash != std::string::npos)
			s.resize(hash);
		char kind[16], name[16];
		float scale = 0;
		char extra = 0;
		const int n = sscanf(s.c_str(), "%15s %15s %f %c", kind, name, &scale, &extra);
		if (n <= 0)
			continue;
		const std::string k = Upper(kind);
		if (n != 3 || (k != "WALL" && k != "FLAT") || scale < 0)
		{
			printf("RT relief: %s:%d: not 'wall|flat <name>[*] <scale>': %s\n", source, line, s.c_str());
			continue;
		}
		Rule r;
		r.flat = k == "FLAT";
		r.name = Upper(name);
		if (!r.name.empty() && r.name.back() == '*')
		{
			r.prefix = true;
			r.name.pop_back();
		}
		r.scale = scale;
		rules.push_back(r);
	}
	return rules;
}

// An exact name before a prefix, a longer prefix first; 1 when nothing rules the name.
float ScaleOf(const std::vector<Rule> &rules, bool flat, const char *lump)
{
	const std::string name = Upper(std::string(lump, strnlen(lump, 8)));
	int best = -1;
	size_t bestScore = 0;
	for (size_t i = 0; i < rules.size(); i++)
	{
		const Rule &r = rules[i];
		if (r.flat != flat || (r.prefix ? name.compare(0, r.name.size(), r.name) != 0 : name != r.name))
			continue;
		const size_t score = (r.prefix ? 0 : 1000) + r.name.size() + 1;
		if (score > bestScore)
		{
			bestScore = score;
			best = (int)i;
		}
	}
	return best >= 0 ? rules[best].scale : 1.0f;
}

// A 3x3 binomial blur that wraps as the texture tiles.
void Blur(const std::vector<float> &in, uint32_t w, uint32_t h, std::vector<float> &out)
{
	out.resize(in.size());
	for (uint32_t y = 0; y < h; y++)
		for (uint32_t x = 0; x < w; x++)
		{
			float sum = 0;
			for (int dy = -1; dy <= 1; dy++)
				for (int dx = -1; dx <= 1; dx++)
				{
					const uint32_t sx = (x + w + dx) % w, sy = (y + h + dy) % h;
					sum += in[(size_t)sy * w + sx] * (float)((2 - abs(dx)) * (2 - abs(dy)));
				}
			out[(size_t)y * w + x] = sum / 16.0f;
		}
}

// The mean over a box 2r+1 wide, along x then y, wrapping.
void BoxMean(const std::vector<float> &in, uint32_t w, uint32_t h, int r, std::vector<float> &out)
{
	const int W = (int)w, H = (int)h;
	std::vector<float> row(in.size());
	out.resize(in.size());
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			float sum = 0;
			for (int d = -r; d <= r; d++)
				sum += in[(size_t)y * W + ((x + d) % W + W) % W];
			row[(size_t)y * W + x] = sum / (float)(2 * r + 1);
		}
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			float sum = 0;
			for (int d = -r; d <= r; d++)
				sum += row[(size_t)(((y + d) % H + H) % H) * W + x];
			out[(size_t)y * W + x] = sum / (float)(2 * r + 1);
		}
}

// Luma of the palette indices blurred twice (slopes a texel steep streaked the nearest texels
// along them) less most of its mean over 17 texels: artists painted light and shade over whole
// tiles, which made them mounds. Then the span between the percentiles stretched over the depth
// from the top down, then the plateau.
void Heights(const uint8_t *indices, uint32_t w, uint32_t h, const float luma[256], ReliefImage &out)
{
	std::vector<float> l((size_t)w * h), b, mean;
	for (size_t i = 0; i < l.size(); i++)
		l[i] = luma[indices[i]];
	for (int i = 0; i < kBlurs; i++)
	{
		Blur(l, w, h, b);
		l.swap(b);
	}
	BoxMean(l, w, h, kMeanRadius, b);
	BoxMean(b, w, h, kMeanRadius, mean);
	for (size_t i = 0; i < l.size(); i++)
		b[i] = l[i] - kMeanShare * mean[i];
	std::vector<float> sorted = b;
	std::sort(sorted.begin(), sorted.end());
	const float lo = sorted[(size_t)(kLow * (sorted.size() - 1))];
	const float hi = sorted[(size_t)(kHigh * (sorted.size() - 1))];
	const float span = std::max(hi - lo, kMinSpan);
	out.width = w;
	out.height = h;
	out.heights.resize(b.size());
	for (size_t i = 0; i < b.size(); i++)
	{
		const float s = std::clamp((1.0f - (hi - b[i]) / span - kBottom) / (kTop - kBottom), 0.0f, 1.0f);
		out.heights[i] = (uint8_t)std::lround(s * s * (3.0f - 2.0f * s) * 255.0f);
	}
}

}

void ReliefSetFile(const char *file)
{
	reliefFile = file;
}

void ReliefBuild(const rt_resources_t &r, std::vector<ReliefImage> &images, std::vector<float> &scales)
{
	std::string text;
	const char *source = "relief.txt";
	if (reliefFile)
	{
		FILE *f = fopen(reliefFile, "rb");
		if (f)
		{
			char buf[4096];
			size_t n;
			while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
				text.append(buf, n);
			fclose(f);
			source = reliefFile;
		}
		else
			printf("RT relief: can't read %s; the built-in table instead\n", reliefFile);
	}
	if (text.empty())
		text = g_relief_txt;
	const std::vector<Rule> rules = Parse(text, source);

	float luma[256] = {};
	for (int i = 0; r.playpal && i < 256; i++)
		luma[i] = (0.2126f * r.playpal[i * 3] + 0.7152f * r.playpal[i * 3 + 1] + 0.0722f * r.playpal[i * 3 + 2]) / 255.0f;

	images.assign((size_t)r.numtextures + r.numflats, ReliefImage());
	scales.assign(images.size(), 0.0f);
	uint32_t flat = 0;
	for (int32_t i = 0; i < r.numtextures; i++)
	{
		const rt_texture_t &t = r.textures[i];
		Heights(t.columns, (uint32_t)t.widthmask + 1, 128, luma, images[i]);
		scales[i] = r.texturenames ? ScaleOf(rules, false, r.texturenames[i]) : 1.0f;
		flat += scales[i] == 0;
	}
	for (int32_t i = 0; i < r.numflats; i++)
	{
		const size_t m = (size_t)r.numtextures + i;
		Heights(r.flats + (size_t)i * 4096, 64, 64, luma, images[m]);
		scales[m] = r.flatnames ? ScaleOf(rules, true, r.flatnames[i]) : 1.0f;
		flat += scales[m] == 0;
	}
	printf("RT relief: %zu rules, %u of %zu textures and flats stay flat\n", rules.size(), flat, images.size());
	fflush(stdout);
}

}
