// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The emitters (rt_light.h): lights.txt, the entries of textures, flats and sprite frames, and the
// frame's light list with its alias table.

#include "rt_light.h"
#include "rt_world.h"

#include "lights_txt.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace rt {

namespace {

constexpr float kPi = 3.14159265358979f;
// Light per unit of strength. 3 suited the 0.75 fill; with 0.4 it lit walls by E1M1's light
// panels 1.4x classic, which the user found too bright (a seen emitter is scaled apart, emitSeen).
constexpr float kDefaultEmit = 2.0f;
constexpr float kDefaultSky = 2.0f;
// The sky's share of the alias table: big skies would leave lamps few picks indoors.
constexpr float kSkyPick = 0.35f;
constexpr double kWallPiece = 64, kWallPieceTall = 128, kFlatCell = 64;
constexpr uint32_t kMaxLights = 65536;
constexpr int32_t kDontPegTop = 8, kDontPegBottom = 16;

enum Kind { kWall, kFlat, kSprite };

struct Rule
{
	int kind = kWall;
	std::string name;	// without the *
	bool prefix = false;
	std::string frames;	// sprites: the letters it covers; empty: all
	float strength = 0;
	std::string mask;
	int line = 0;
	bool used = false;
};

struct Entry
{
	float strength = 0;
	uint32_t mask[8] = {};
};

struct Rgb
{
	double r = 0, g = 0, b = 0;
	double Lum() const { return 0.2126 * r + 0.7152 * g + 0.0722 * b; }
};

struct SpriteEmit
{
	uint32_t entry = 0;
	Rgb sum;		// linear colour summed over the emitting texels of rotation 0
	float centreZ = 0;	// above the thing's z
	float radius = 0;
};

struct Seg
{
	double x1, y1, x2, y2, length;
	int32_t front, back, sidedef, flags, offset;
};

struct Tri
{
	float x[3], y[3];
	float area;
};

struct Tiles
{
	int32_t sector;
	uint32_t first, count;
};

struct Lights
{
	bool created = false;
	float emit = kDefaultEmit, sky = kDefaultSky;
	std::vector<Rule> rules;
	std::vector<Entry> entries;	// [0]: emits nothing

	bool resources = false;
	int32_t numtextures = 0, numflats = 0;
	std::vector<uint32_t> materialEntry;	// textures, then flats
	std::vector<Rgb> materialEmit;		// mean emitted linear colour per texel, at strength 1
	std::vector<Rgb> materialMean;		// mean linear colour, for the sky
	std::vector<int32_t> widthmask, heightfixed;
	uint8_t playpal[768] = {};		// palette 0 as in the WAD, for lum>= masks
	double linear[256][3] = {};
	Buffer entryBuffer, materialBuffer, frameBuffer;

	bool sprites = false;
	std::vector<SpriteEmit> frames;

	std::vector<Seg> segs;
	std::vector<Tri> tris;
	std::vector<Tiles> tiles;

	std::vector<GpuLight> list;
	std::vector<double> power;
	uint64_t frameCount = 0, lightSum = 0;
	uint32_t lightMax = 0;
};

Lights L;

std::string Upper(std::string s)
{
	for (char &c : s)
		c = (char)toupper((unsigned char)c);
	return s;
}

std::string Name(const char *name, size_t n)
{
	std::string s(name, strnlen(name, n));
	return Upper(s);
}

bool ParseNumber(const std::string &s, float &out)
{
	char *end = nullptr;
	out = strtof(s.c_str(), &end);
	return end && *end == 0 && !s.empty();
}

void Parse(const std::string &text, const char *source)
{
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
		std::vector<std::string> words;
		size_t i = 0;
		while (i < s.size())
		{
			while (i < s.size() && isspace((unsigned char)s[i]))
				i++;
			size_t j = i;
			while (j < s.size() && !isspace((unsigned char)s[j]))
				j++;
			if (j > i)
				words.push_back(s.substr(i, j - i));
			i = j;
		}
		if (words.empty())
			continue;

		Rule r;
		r.line = line;
		const std::string kind = Upper(words[0]);
		r.kind = kind == "WALL" ? kWall : kind == "FLAT" ? kFlat : kind == "SPRITE" ? kSprite : -1;
		size_t w = 2;
		float strength = 0;
		if (r.kind == kSprite && words.size() == 5)
			r.frames = Upper(words[w++]);
		if (r.kind < 0 || words.size() != w + 2 || !ParseNumber(words[w], strength) || strength < 0)
		{
			printf("RT lights: %s:%d: not a light: %s\n", source, line, s.c_str());
			continue;
		}
		r.name = Upper(words[1]);
		if (!r.name.empty() && r.name.back() == '*')
		{
			r.prefix = true;
			r.name.pop_back();
		}
		r.strength = strength;
		r.mask = words[w + 1];
		L.rules.push_back(r);
	}
}

// The rule for a name: an exact name before a prefix, a longer prefix first, frame letters
// before none.
int Match(int kind, const std::string &name, char frame)
{
	int best = -1, bestScore = -1;
	for (size_t i = 0; i < L.rules.size(); i++)
	{
		const Rule &r = L.rules[i];
		if (r.kind != kind)
			continue;
		if (r.prefix ? name.compare(0, r.name.size(), r.name) != 0 : name != r.name)
			continue;
		const bool framed = !r.frames.empty();
		if (framed && (frame == 0 || r.frames.find(frame) == std::string::npos))
			continue;
		const int score = (r.prefix ? 0 : 100000) + (int)r.name.size() * 2 + (framed ? 1 : 0);
		if (score > bestScore)
		{
			bestScore = score;
			best = (int)i;
		}
	}
	return best;
}

// A rule's entry, made the first time a name takes it; 0 for strength 0 or a bad mask.
std::vector<int> ruleEntry;

uint32_t EntryOf(int rule, const uint8_t *playpal)
{
	if (rule < 0)
		return 0;
	Rule &r = L.rules[rule];
	r.used = true;
	if (ruleEntry[rule] >= 0)
		return (uint32_t)ruleEntry[rule];
	ruleEntry[rule] = 0;
	if (r.strength <= 0)
		return 0;
	Entry e;
	e.strength = r.strength;
	const std::string m = r.mask;
	if (m == "all")
		memset(e.mask, 0xff, sizeof(e.mask));
	else if (m.compare(0, 5, "lum>=") == 0)
	{
		const int n = atoi(m.c_str() + 5);
		for (int i = 0; i < 256; i++)
			if (0.299 * playpal[i * 3] + 0.587 * playpal[i * 3 + 1] + 0.114 * playpal[i * 3 + 2] >= n)
				e.mask[i >> 5] |= 1u << (i & 31);
	}
	else if (m.compare(0, 4, "idx=") == 0)
	{
		const char *p = m.c_str() + 4;
		while (*p)
		{
			char *end = nullptr;
			long a = strtol(p, &end, 10), b = a;
			if (end == p)
				break;
			p = end;
			if (*p == '-')
			{
				b = strtol(p + 1, &end, 10);
				p = end;
			}
			for (long i = std::max(a, 0L); i <= std::min(b, 255L); i++)
				e.mask[i >> 5] |= 1u << (i & 31);
			if (*p == ',')
				p++;
			else if (*p)
				break;
		}
	}
	else
	{
		printf("RT lights: line %d: unknown mask %s\n", r.line, m.c_str());
		return 0;
	}
	L.entries.push_back(e);
	ruleEntry[rule] = (int)L.entries.size() - 1;
	return (uint32_t)ruleEntry[rule];
}

bool Emits(uint32_t entry, uint8_t index)
{
	return entry && (L.entries[entry].mask[index >> 5] >> (index & 31) & 1u);
}

// Mean emitted and plain linear colour of some texels.
void MeanColours(const uint8_t *texels, size_t count, size_t stride, uint32_t entry, Rgb &emit, Rgb &mean)
{
	emit = mean = Rgb();
	for (size_t i = 0; i < count; i++)
	{
		const uint8_t idx = texels[i * stride];
		const double *c = L.linear[idx];
		mean.r += c[0];
		mean.g += c[1];
		mean.b += c[2];
		if (Emits(entry, idx))
		{
			emit.r += c[0];
			emit.g += c[1];
			emit.b += c[2];
		}
	}
	const double k = count ? 1.0 / count : 0.0;
	for (Rgb *c : { &emit, &mean })
	{
		c->r *= k;
		c->g *= k;
		c->b *= k;
	}
}

bool UploadTable(Buffer &b, const void *data, size_t bytes)
{
	DestroyBuffer(b);
	if (!CreateBuffer(b, std::max<size_t>(bytes, 16), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Upload))
		return false;
	memcpy(b.mapped, data, bytes);
	vmaFlushAllocation(ctx.allocator, b.allocation, 0, VK_WHOLE_SIZE);
	return true;
}

using Poly2 = std::vector<std::pair<double, double>>;

// Sutherland-Hodgman against one axis-aligned half-plane: keep coord >= v (above) or <= v.
Poly2 Clip(const Poly2 &in, int axis, double v, bool above)
{
	Poly2 out;
	const size_t n = in.size();
	for (size_t i = 0; i < n; i++)
	{
		const auto &a = in[i], &b = in[(i + 1) % n];
		const double ca = axis ? a.second : a.first, cb = axis ? b.second : b.first;
		const bool ina = above ? ca >= v : ca <= v, inb = above ? cb >= v : cb <= v;
		if (ina)
			out.push_back(a);
		if (ina != inb)
		{
			const double t = (v - ca) / (cb - ca);
			out.push_back({ a.first + t * (b.first - a.first), a.second + t * (b.second - a.second) });
		}
	}
	return out;
}

void AddTiles(const Poly2 &poly)
{
	double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
	for (const auto &p : poly)
	{
		x0 = std::min(x0, p.first);
		x1 = std::max(x1, p.first);
		y0 = std::min(y0, p.second);
		y1 = std::max(y1, p.second);
	}
	for (double cx = std::floor(x0 / kFlatCell) * kFlatCell; cx < x1; cx += kFlatCell)
	{
		const Poly2 column = Clip(Clip(poly, 0, cx, true), 0, cx + kFlatCell, false);
		if (column.size() < 3)
			continue;
		for (double cy = std::floor(y0 / kFlatCell) * kFlatCell; cy < y1; cy += kFlatCell)
		{
			const Poly2 cell = Clip(Clip(column, 1, cy, true), 1, cy + kFlatCell, false);
			for (size_t i = 1; i + 1 < cell.size(); i++)
			{
				Tri t;
				const std::pair<double, double> *p[3] = { &cell[0], &cell[i], &cell[i + 1] };
				for (int k = 0; k < 3; k++)
				{
					t.x[k] = (float)p[k]->first;
					t.y[k] = (float)p[k]->second;
				}
				t.area = (float)std::abs(((p[1]->first - p[0]->first) * (p[2]->second - p[0]->second)
					- (p[1]->second - p[0]->second) * (p[2]->first - p[0]->first)) / 2);
				if (t.area > 0.25f)
					L.tris.push_back(t);
			}
		}
	}
}

double Lum(float r, float g, float b)
{
	return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

void Add(const GpuLight &light, double power)
{
	if (power <= 0 || L.list.size() >= kMaxLights)
		return;
	L.list.push_back(light);
	L.power.push_back(power);
}

// Vose's alias table over the lights' power.
void BuildAlias()
{
	const size_t n = L.list.size();
	double total = 0;
	for (double p : L.power)
		total += p;
	std::vector<double> scaled(n);
	std::vector<uint32_t> small, large;
	for (size_t i = 0; i < n; i++)
	{
		L.list[i].pdf = (float)(L.power[i] / total);
		scaled[i] = L.power[i] / total * n;
		(scaled[i] < 1 ? small : large).push_back((uint32_t)i);
	}
	while (!small.empty() && !large.empty())
	{
		const uint32_t s = small.back(), l = large.back();
		small.pop_back();
		L.list[s].prob = (float)scaled[s];
		L.list[s].alias = l;
		scaled[l] -= 1 - scaled[s];
		if (scaled[l] < 1)
		{
			large.pop_back();
			small.push_back(l);
		}
	}
	for (uint32_t i : large)
	{
		L.list[i].prob = 1;
		L.list[i].alias = i;
	}
	for (uint32_t i : small)
	{
		L.list[i].prob = 1;
		L.list[i].alias = i;
	}
}

}

bool LightsCreate(const char *lightsfile, const LightScales &scales)
{
	L = Lights();
	L.emit = scales.emit > 0 ? scales.emit : kDefaultEmit;
	L.sky = scales.sky > 0 ? scales.sky : kDefaultSky;
	std::string text;
	if (lightsfile)
	{
		FILE *f = fopen(lightsfile, "rb");
		if (!f)
		{
			printf("RT lights: can't read %s; the built-in table instead\n", lightsfile);
			lightsfile = nullptr;
		}
		else
		{
			char buf[4096];
			size_t n;
			while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
				text.append(buf, n);
			fclose(f);
		}
	}
	if (!lightsfile)
		text = g_lights_txt;
	Parse(text, lightsfile ? lightsfile : "lights.txt");
	L.entries.assign(1, Entry());
	ruleEntry.assign(L.rules.size(), -1);
	L.created = true;
	return true;
}

void LightsDestroy()
{
	for (Buffer *b : { &L.entryBuffer, &L.materialBuffer, &L.frameBuffer })
		DestroyBuffer(*b);
	L = Lights();
	ruleEntry.clear();
}

void LightsLoadResources(const rt_resources_t &r)
{
	if (!L.created || L.resources || !r.playpal || !r.texturenames || !r.flatnames)
		return;
	memcpy(L.playpal, r.playpal, sizeof(L.playpal));
	for (int i = 0; i < 256; i++)
		for (int c = 0; c < 3; c++)
			L.linear[i][c] = std::pow(r.playpal[i * 3 + c] / 255.0, 2.2);

	L.numtextures = r.numtextures;
	L.numflats = r.numflats;
	const size_t materials = (size_t)r.numtextures + r.numflats;
	L.materialEntry.assign(materials, 0);
	L.materialEmit.assign(materials, Rgb());
	L.materialMean.assign(materials, Rgb());
	L.widthmask.resize(r.numtextures);
	L.heightfixed.resize(r.numtextures);
	uint32_t lit = 0;
	for (int32_t i = 0; i < r.numtextures; i++)
	{
		const rt_texture_t &t = r.textures[i];
		L.widthmask[i] = t.widthmask;
		L.heightfixed[i] = t.heightfixed;
		const uint32_t e = EntryOf(Match(kWall, Name(r.texturenames[i], 8), 0), r.playpal);
		L.materialEntry[i] = e;
		lit += e != 0;
		MeanColours(t.columns, (size_t)(t.widthmask + 1) * 128, 1, e, L.materialEmit[i], L.materialMean[i]);
	}
	for (int32_t i = 0; i < r.numflats; i++)
	{
		const size_t m = (size_t)r.numtextures + i;
		const uint32_t e = EntryOf(Match(kFlat, Name(r.flatnames[i], 8), 0), r.playpal);
		L.materialEntry[m] = e;
		lit += e != 0;
		MeanColours(r.flats + (size_t)i * 4096, 4096, 1, e, L.materialEmit[m], L.materialMean[m]);
	}
	std::vector<GpuLightEntry> entries(L.entries.size());
	for (size_t i = 0; i < entries.size(); i++)
	{
		entries[i].strength = L.entries[i].strength;
		memcpy(entries[i].mask, L.entries[i].mask, sizeof(entries[i].mask));
	}
	if (!UploadTable(L.materialBuffer, L.materialEntry.data(), L.materialEntry.size() * 4)
		|| !UploadTable(L.entryBuffer, entries.data(), entries.size() * sizeof(GpuLightEntry)))
		return;
	L.resources = true;
	printf("RT lights: %zu rules, %u of %zu textures and flats emit\n", L.rules.size(), lit, materials);
	fflush(stdout);
}

void LightsLoadSprites(const rt_sprites_t &s)
{
	if (!L.resources || L.sprites || !s.spritenames || !s.firstframe)
		return;
	const uint8_t *playpal = L.playpal;
	L.frames.assign(s.numframes, SpriteEmit());
	uint32_t lit = 0;
	for (int32_t sp = 0; sp < s.numsprites; sp++)
	{
		const int32_t first = s.firstframe[sp];
		const int32_t last = sp + 1 < s.numsprites ? s.firstframe[sp + 1] : s.numframes;
		const std::string name = Name(s.spritenames[sp], 4);
		for (int32_t f = first; f < last && f < s.numframes; f++)
		{
			SpriteEmit &out = L.frames[f];
			out.entry = EntryOf(Match(kSprite, name, (char)('A' + (f - first))), playpal);
			const int32_t lump = s.frames[f].lump[0];
			if (!out.entry || lump < 0 || lump >= s.numlumps)
			{
				out.entry = 0;
				continue;
			}
			const rt_sprite_lump_t &l = s.lumps[lump];
			double count = 0, rows = 0;
			for (int32_t y = 0; y < l.height; y++)
				for (int32_t x = 0; x < l.width; x++)
				{
					const uint8_t *p = &l.pixels[((size_t)y * l.width + x) * 2];
					if (!p[1] || !Emits(out.entry, p[0]))
						continue;
					out.sum.r += L.linear[p[0]][0];
					out.sum.g += L.linear[p[0]][1];
					out.sum.b += L.linear[p[0]][2];
					count++;
					rows += y + 0.5;
				}
			if (count == 0)
			{
				out.entry = 0;
				continue;
			}
			out.centreZ = (float)(l.topoffset - rows / count);
			out.radius = (float)std::clamp(std::sqrt(count / kPi), 2.0, 24.0);
			lit++;
		}
	}
	std::vector<uint32_t> frameEntry(s.numframes);
	for (int32_t f = 0; f < s.numframes; f++)
		frameEntry[f] = L.frames[f].entry;
	if (!UploadTable(L.frameBuffer, frameEntry.data(), frameEntry.size() * 4))
		return;
	// Entries made for sprites join the table the GPU reads.
	std::vector<GpuLightEntry> entries(L.entries.size());
	for (size_t i = 0; i < entries.size(); i++)
	{
		entries[i].strength = L.entries[i].strength;
		memcpy(entries[i].mask, L.entries[i].mask, sizeof(entries[i].mask));
	}
	if (!UploadTable(L.entryBuffer, entries.data(), entries.size() * sizeof(GpuLightEntry)))
		return;
	L.sprites = true;
	uint32_t unused = 0;
	for (const Rule &r : L.rules)
		unused += !r.used;
	printf("RT lights: %u sprite frames emit; %u rules match nothing in this IWAD\n", lit, unused);
	fflush(stdout);
}

void LightsLoadLevel(const rt_level_t &level, const LevelGeometry &g)
{
	L.segs.clear();
	L.tris.clear();
	L.tiles.clear();
	for (int32_t i = 0; i < level.numsegs; i++)
	{
		const rt_seg_t &s = level.segs[i];
		const rt_vertex_t &a = level.vertexes[s.v1], &b = level.vertexes[s.v2];
		Seg seg;
		seg.x1 = a.x / 65536.0;
		seg.y1 = a.y / 65536.0;
		seg.x2 = b.x / 65536.0;
		seg.y2 = b.y / 65536.0;
		seg.length = std::hypot(seg.x2 - seg.x1, seg.y2 - seg.y1);
		seg.front = s.frontsector;
		seg.back = s.backsector;
		seg.sidedef = s.sidedef;
		seg.flags = level.lines[s.line].flags;
		seg.offset = s.offset;
		if (seg.length > 0.01 && s.sidedef >= 0)
			L.segs.push_back(seg);
	}
	for (const Polygon &p : g.polygons)
	{
		Poly2 poly;
		for (uint32_t i : p.points)
			poly.push_back({ g.px[i], g.py[i] });
		Tiles t = { p.sector, (uint32_t)L.tris.size(), 0 };
		if (poly.size() >= 3)
			AddTiles(poly);
		t.count = (uint32_t)L.tris.size() - t.first;
		if (t.count)
			L.tiles.push_back(t);
	}
}

float LightsEmitScale()
{
	return L.emit;
}

float LightsLevelFactor(const rt_view_t &view, int lightnum)
{
	const int c = view.zlight[std::clamp(lightnum, 0, 15)][PT_FILL_ZLIGHT];
	return std::pow(std::max(32 - c, 0) / 32.0f, 2.2f);
}

bool LightsUpload(UploadRing &upload, const LightsFrame &f, LightsOutput &out)
{
	out = LightsOutput();
	if (!L.resources || !f.view || !f.sectors || !f.sides || !f.translation)
		return false;
	const rt_view_t &v = *f.view;
	L.list.clear();
	L.power.clear();
	auto material = [&](int32_t texture) { return (uint32_t)f.translation[texture]; };
	auto F = [&](const rt_sector_state_t &s) { return LightsLevelFactor(v, s.lightlevel >> 4); };

	// Walls: R_StoreWallRange's tiers and pegging, as view_cs reads their texels.
	for (const Seg &seg : L.segs)
	{
		const rt_sector_state_t &front = f.sectors[seg.front];
		const rt_side_state_t &side = f.sides[seg.sidedef];
		struct Tier { int32_t texture, bottom, top, peg; };
		Tier tiers[2];
		int n = 0;
		if (seg.back < 0)
		{
			const int32_t t = side.midtexture;
			if (t > 0 && t < L.numtextures)
				tiers[n++] = { t, front.floorheight, front.ceilingheight,
					(seg.flags & kDontPegBottom) ? front.floorheight + L.heightfixed[t] : front.ceilingheight };
		}
		else
		{
			const rt_sector_state_t &back = f.sectors[seg.back];
			const bool bothSky = front.ceilingpic == v.skyflatnum && back.ceilingpic == v.skyflatnum;
			const int32_t worldtop = bothSky ? back.ceilingheight : front.ceilingheight;
			int32_t t = side.bottomtexture;
			const int32_t lowerTop = std::max(std::min(back.floorheight, front.ceilingheight), front.floorheight);
			if (t > 0 && t < L.numtextures && lowerTop > front.floorheight)
				tiers[n++] = { t, front.floorheight, lowerTop,
					(seg.flags & kDontPegBottom) ? worldtop : back.floorheight };
			t = side.toptexture;
			const int32_t upperBottom = std::min(std::max(back.ceilingheight, front.floorheight), front.ceilingheight);
			if (!bothSky && t > 0 && t < L.numtextures && front.ceilingheight > upperBottom)
				tiers[n++] = { t, upperBottom, front.ceilingheight,
					(seg.flags & kDontPegTop) ? worldtop : back.ceilingheight + L.heightfixed[t] };
		}
		for (int k = 0; k < n; k++)
		{
			const Tier &tier = tiers[k];
			const uint32_t m = material(tier.texture);
			if (m >= (uint32_t)L.numtextures || !L.materialEntry[m])
				continue;
			const GpuTexture tex = WorldTexture((int32_t)m);
			const uint32_t entry = L.materialEntry[m];
			const float scale = L.entries[entry].strength * F(front) * L.emit;
			const double meanLum = L.materialEmit[m].Lum();
			const double bottom = tier.bottom / 65536.0, height = (tier.top - tier.bottom) / 65536.0;
			if (scale <= 0 || meanLum <= 0 || height <= 0)
				continue;
			const int nu = std::max(1, (int)std::ceil(seg.length / kWallPiece));
			const int nv = std::max(1, (int)std::ceil(height / kWallPieceTall));
			const double du = seg.length / nu, dv = height / nv;
			const double dx = (seg.x2 - seg.x1) / seg.length, dy = (seg.y2 - seg.y1) / seg.length;
			const double u0 = (seg.offset + side.textureoffset) / 65536.0;
			for (int i = 0; i < nu; i++)
				for (int j = 0; j < nv; j++)
				{
					GpuLight l = {};
					l.p0 = { (float)(seg.x1 + dx * du * i), (float)(seg.y1 + dy * du * i), (float)(bottom + dv * j) };
					l.e1 = { (float)(dx * du), (float)(dy * du), 0 };
					l.e2 = { 0, 0, (float)dv };
					l.color = { scale, 0, 0 };
					l.kind = PT_LIGHT_WALL;
					l.slot = tex.columnsSlot;
					l.entry = entry;
					l.widthmask = tex.widthmask;
					l.u0 = (float)(u0 + du * i);
					l.vtop = (float)((tier.peg + side.rowoffset) / 65536.0);
					Add(l, kPi * du * dv * scale * meanLum);
				}
		}
	}

	// Floors and ceilings, and the sky's ceilings as windows of sky light.
	double skyLum = 0;
	if (v.skytexture >= 0 && v.skytexture < L.numtextures)
	{
		skyLum = L.materialMean[v.skytexture].Lum();
		const GpuTexture sky = WorldTexture(v.skytexture);
		out.skySlot = sky.columnsSlot;
		out.skyWidthmask = sky.widthmask;
	}
	for (const Tiles &t : L.tiles)
	{
		const rt_sector_state_t &s = f.sectors[t.sector];
		if (s.ceilingheight <= s.floorheight)
			continue;
		for (int ceiling = 0; ceiling < 2; ceiling++)
		{
			const int32_t pic = ceiling ? s.ceilingpic : s.floorpic;
			const float z = (float)((ceiling ? s.ceilingheight : s.floorheight) / 65536.0);
			uint32_t kind, entry = 0, slot = 0;
			float scale;
			double lum;
			if (pic == v.skyflatnum)
			{
				if (!ceiling || skyLum <= 0)
					continue;
				kind = PT_LIGHT_SKY;
				scale = L.sky;
				lum = skyLum * kSkyPick;
				out.sky = true;
			}
			else
			{
				if (pic < 0 || pic >= L.numflats)
					continue;
				const uint32_t flat = (uint32_t)f.translation[L.numtextures + pic];
				if (flat >= (uint32_t)L.numflats)
					continue;
				const uint32_t m = (uint32_t)L.numtextures + flat;
				entry = L.materialEntry[m];
				if (!entry)
					continue;
				kind = ceiling ? PT_LIGHT_CEILING : PT_LIGHT_FLOOR;
				slot = WorldFlatTexture((int32_t)flat);
				scale = L.entries[entry].strength * F(s) * L.emit;
				lum = L.materialEmit[m].Lum();
			}
			if (scale <= 0 || lum <= 0)
				continue;
			for (uint32_t i = 0; i < t.count; i++)
			{
				const Tri &tri = L.tris[t.first + i];
				GpuLight l = {};
				l.p0 = { tri.x[0], tri.y[0], z };
				l.e1 = { tri.x[1] - tri.x[0], tri.y[1] - tri.y[0], 0 };
				l.e2 = { tri.x[2] - tri.x[0], tri.y[2] - tri.y[0], 0 };
				l.color = { scale, 0, 0 };
				l.kind = kind;
				l.slot = slot;
				l.entry = entry;
				l.widthmask = 63;
				Add(l, kPi * tri.area * scale * lum);
			}
		}
	}

	// Sprites: a sphere at the emitting texels, as bright in all as the card is face on.
	for (uint32_t i = 0; i < f.numthings && L.sprites; i++)
	{
		const rt_thing_t &t = f.things[i];
		if (t.frame < 0 || (size_t)t.frame >= L.frames.size() || !L.frames[t.frame].entry)
			continue;
		const SpriteEmit &e = L.frames[t.frame];
		const float level = (t.flags & RT_THING_FULLBRIGHT) ? 1.0f : F(f.sectors[t.sector]);
		const float k = L.entries[e.entry].strength * level * L.emit / (kPi * e.radius * e.radius);
		GpuLight l = {};
		l.p0 = { (float)(t.x / 65536.0), (float)(t.y / 65536.0), (float)(t.z / 65536.0 + e.centreZ) };
		l.e1 = { e.radius, 0, 0 };
		l.color = { (float)(e.sum.r * k), (float)(e.sum.g * k), (float)(e.sum.b * k) };
		l.kind = PT_LIGHT_SPHERE;
		l.slot = i;
		l.entry = e.entry;
		Add(l, 4 * kPi * kPi * e.radius * e.radius * Lum(l.color.x, l.color.y, l.color.z));
	}

	out.entries = L.entryBuffer.address;
	out.materialEntry = L.materialBuffer.address;
	out.frameEntry = L.frameBuffer.address;
	L.frameCount++;
	L.lightSum += L.list.size();
	L.lightMax = std::max(L.lightMax, (uint32_t)L.list.size());
	if (L.list.empty())
		return true;
	BuildAlias();
	out.lights = upload.Push(L.list.data(), L.list.size() * sizeof(GpuLight));
	if (!out.lights)
		return false;
	out.count = (uint32_t)L.list.size();
	return true;
}

void LightsReport()
{
	if (L.frameCount)
		printf("RT lights: %.0f lights a frame on average, %u at most\n",
			(double)L.lightSum / L.frameCount, L.lightMax);
}

}
