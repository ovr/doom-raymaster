// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Voxel models (rt_voxel.h).
//
// KVX (SLAB6): mip 0 is numbytes, the sizes, the pivot in 8.8, xoffset[sx+1], xyoffset[sx][sy+1]
// and the slabs {ztop, zleng, vis, colours}; the palette, 6 bits a channel, is the file's last
// 768 bytes. z points down and only surface voxels are stored, vis naming their open sides.
// VOXELDEF binds sprites to them: SPRT or SPRTF = "name" { Option [= value] ... }.
//
// The generator fills a dense grid from the frame's patches and keeps the cells next to an empty
// one. A sprite's column runs to the viewer's right: for the front view (rotation 1, the viewer on
// the mobj's +x) that is +y, and the rows run down from topoffset above the mobj's z.

#include "rt_voxel.h"

// Compiled here, its only user: the zlib of .pk3 voxel packs. stb_image_write's lives in i_png.c.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"
#include "voxels_txt.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <thread>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace rt {

namespace {

constexpr double kPi = 3.14159265358979;
constexpr int kMaxGrid = 512;
// carve: a cell is in where its 3x3x3 neighbourhood lies inside kCarveVotes of the 8 views on
// average; hand-drawn views don't line up, and a hard 7 of 8 left pits, crumbs and no thin legs.
constexpr float kCarveVotes = 6.0f;

enum Method { kNone, kCard, kLathe, kCarve, kExtrude, kBox, kHull, kMethods };
const char *const kMethodNames[kMethods] = { "none", "card", "lathe", "carve", "extrude", "box", "hull" };

struct Rule
{
	std::string sprite, frames;
	int method = kNone;
	int line = 0;
	bool used = false;
};

struct Binding
{
	int model = -1;
	bool framed = false;	// SPRTF: one frame, before SPRT
};

struct State
{
	std::string pack, dump;
	bool generate = true;
	uint8_t playpal[768] = {};
	bool palette = false;
	std::vector<Rule> rules;
	std::vector<VoxelModel> models;
	std::vector<int32_t> frameModel;
};
State V;

std::string Upper(std::string s)
{
	for (char &c : s)
		c = (char)toupper((unsigned char)c);
	return s;
}

std::string Lower(std::string s)
{
	for (char &c : s)
		c = (char)tolower((unsigned char)c);
	return s;
}

std::vector<std::string> Words(const std::string &s)
{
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
	return words;
}

void ParseTable(const std::string &text)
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
		const std::vector<std::string> w = Words(s);
		if (w.empty())
			continue;
		Rule r;
		r.line = line;
		r.sprite = Upper(w[0]);
		const std::string method = Lower(w.back());
		if (w.size() == 3)
			r.frames = Upper(w[1]);
		for (int m = kCard; m < kMethods; m++)
			if (method == kMethodNames[m])
				r.method = m;
		if (r.sprite.size() != 4 || r.method == kNone || w.size() > 3 || w.size() < 2)
		{
			printf("RT voxels: voxels.txt:%d: not a rule: %s\n", line, s.c_str());
			continue;
		}
		V.rules.push_back(r);
	}
}

// A rule naming the frame before one for the whole sprite; without one, rotating frames are
// carved and the others extruded.
int MethodOf(const std::string &sprite, char frame, bool rotates)
{
	Rule *best = nullptr;
	for (Rule &r : V.rules)
	{
		if (r.sprite != sprite || (!r.frames.empty() && r.frames.find(frame) == std::string::npos))
			continue;
		if (!best || (!r.frames.empty() && best->frames.empty()))
			best = &r;
	}
	if (best)
	{
		best->used = true;
		return best->method;
	}
	return rotates ? kCarve : kExtrude;
}

// -1 empty, else a PLAYPAL index.
struct Grid
{
	int sx = 0, sy = 0, sz = 0;
	std::vector<int16_t> cell;

	void Size(int x, int y, int z)
	{
		sx = x;
		sy = y;
		sz = z;
		cell.assign((size_t)x * y * z, -1);
	}
	int16_t &At(int x, int y, int z) { return cell[((size_t)z * sy + y) * sx + x]; }
	int16_t Get(int x, int y, int z) const
	{
		if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz)
			return -1;
		return cell[((size_t)z * sy + y) * sx + x];
	}
};

void Surface(const Grid &g, VoxelModel &m)
{
	m.sx = g.sx;
	m.sy = g.sy;
	m.sz = g.sz;
	m.voxels.clear();
	for (int z = 0; z < g.sz; z++)
		for (int y = 0; y < g.sy; y++)
			for (int x = 0; x < g.sx; x++)
			{
				const int16_t c = g.Get(x, y, z);
				if (c < 0)
					continue;
				uint8_t f = 0;
				f |= g.Get(x + 1, y, z) < 0 ? VoxelModel::kPosX : 0;
				f |= g.Get(x - 1, y, z) < 0 ? VoxelModel::kNegX : 0;
				f |= g.Get(x, y + 1, z) < 0 ? VoxelModel::kPosY : 0;
				f |= g.Get(x, y - 1, z) < 0 ? VoxelModel::kNegY : 0;
				f |= g.Get(x, y, z + 1) < 0 ? VoxelModel::kPosZ : 0;
				f |= g.Get(x, y, z - 1) < 0 ? VoxelModel::kNegZ : 0;
				if (f)
					m.voxels.push_back({ (uint16_t)x, (uint16_t)y, (uint16_t)z, (uint8_t)c, f });
			}
}

bool Texel(const rt_sprite_lump_t &l, int c, int row, uint8_t &index)
{
	if (c < 0 || row < 0 || c >= l.width || row >= l.height)
		return false;
	const uint8_t *p = &l.pixels[((size_t)row * l.width + c) * 2];
	index = p[0];
	return p[1] != 0;
}

// The texel a view shows at u to its right of the mobj and z above it.
bool ViewTexel(const rt_sprite_lump_t &l, bool flip, double u, double z, uint8_t &index)
{
	int c = (int)std::floor(u + l.leftoffset);
	if (flip)
		c = l.width - 1 - c;
	return Texel(l, c, (int)std::floor(l.topoffset - z), index);
}

bool Usable(const rt_sprite_lump_t &l)
{
	return l.pixels && l.width > 0 && l.height > 0 && l.width <= kMaxGrid && l.height <= kMaxGrid;
}

// Turned round the sprite's origin column: a point at radius r is in where the row covers r to
// either side; it takes the colour the front view shows over it.
bool Lathe(const rt_sprite_lump_t &l, VoxelModel &m)
{
	const int r = std::max(l.leftoffset, l.width - l.leftoffset);
	if (!Usable(l) || r <= 0 || r > kMaxGrid / 2)
		return false;
	Grid g;
	g.Size(2 * r, 2 * r, l.height);
	m.px = m.py = (float)r;
	m.pz = (float)(l.height - l.topoffset);
	for (int k = 0; k < l.height; k++)
	{
		const double z = k - m.pz + 0.5;
		for (int j = 0; j < 2 * r; j++)
			for (int i = 0; i < 2 * r; i++)
			{
				const double x = i - r + 0.5, y = j - r + 0.5, rho = std::hypot(x, y);
				uint8_t right, left, front;
				const bool inRight = ViewTexel(l, false, rho, z, right);
				const bool inLeft = ViewTexel(l, false, -rho, z, left);
				if (!inRight && !inLeft)
					continue;
				if (!ViewTexel(l, false, y, z, front))
					front = inRight ? right : left;
				g.At(i, j, k) = front;
			}
	}
	Surface(g, m);
	m.source = "lathe";
	return !m.voxels.empty();
}

// The silhouette given a rounded thickness: the distance to its edge, up to a quarter of the
// sprite's smaller side. box: a flat depth of 0.6 of its width instead, for kits and ammo boxes,
// which a rounded slab turned into thin plates on the floor.
bool Extrude(const rt_sprite_lump_t &l, VoxelModel &m, bool box = false)
{
	if (!Usable(l))
		return false;
	const int w = l.width, h = l.height;
	std::vector<float> d((size_t)w * h);
	uint8_t index;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
			d[(size_t)y * w + x] = Texel(l, x, y, index) ? 1e9f : 0;
	auto at = [&](int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? 0.0f : d[(size_t)y * w + x]; };
	const float diag = 1.41421356f;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			float &v = d[(size_t)y * w + x];
			v = std::min({ v, at(x - 1, y) + 1, at(x, y - 1) + 1, at(x - 1, y - 1) + diag, at(x + 1, y - 1) + diag });
		}
	for (int y = h - 1; y >= 0; y--)
		for (int x = w - 1; x >= 0; x--)
		{
			float &v = d[(size_t)y * w + x];
			v = std::min({ v, at(x + 1, y) + 1, at(x, y + 1) + 1, at(x + 1, y + 1) + diag, at(x - 1, y + 1) + diag });
		}
	const int t = box ? std::clamp((int)std::lround(w * 0.3), 2, 24)
		: std::clamp((int)std::lround(std::min(w, h) / 4.0), 2, 12);
	Grid g;
	g.Size(2 * t + 1, w, h);
	m.px = t + 0.5f;
	m.py = (float)l.leftoffset;
	m.pz = (float)(h - l.topoffset);
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			if (!Texel(l, x, y, index))
				continue;
			const double dd = std::min<double>(d[(size_t)y * w + x], t);
			const double half = box ? t + 1.0 : std::max(std::sqrt(dd * (2 * t - dd)), 0.5);
			for (int i = 0; i <= 2 * t; i++)
				if (std::abs(i - t) + 0.5 <= half + 1e-6 || i == t)
					g.At(i, x, h - 1 - y) = index;
		}
	Surface(g, m);
	m.source = box ? "box" : "extrude";
	return !m.voxels.empty();
}

// Each cell's sum over its 3x3x3 neighbourhood, outside the grid 0; x, then y, then z.
void Sum27(std::vector<uint8_t> &v, int sx, int sy, int sz)
{
	const size_t slice = (size_t)sx * sy;
	std::vector<uint8_t> t(v.size());
	for (size_t row = 0; row < (size_t)sy * sz; row++)
	{
		const uint8_t *a = &v[row * sx];
		uint8_t *o = &t[row * sx];
		for (int x = 0; x < sx; x++)
			o[x] = (uint8_t)(a[x] + (x > 0 ? a[x - 1] : 0) + (x + 1 < sx ? a[x + 1] : 0));
	}
	for (int z = 0; z < sz; z++)
		for (int y = 0; y < sy; y++)
		{
			const size_t at = z * slice + (size_t)y * sx;
			for (int x = 0; x < sx; x++)
				v[at + x] = (uint8_t)(t[at + x] + (y > 0 ? t[at + x - sx] : 0) + (y + 1 < sy ? t[at + x + sx] : 0));
		}
	for (int z = 0; z < sz; z++)	// 27 x 8 votes fit a byte
	{
		const uint8_t *a = &v[z * slice];
		uint8_t *o = &t[z * slice];
		for (size_t i = 0; i < slice; i++)
			o[i] = (uint8_t)(a[i] + (z > 0 ? a[i - slice] : 0) + (z + 1 < sz ? a[i + slice] : 0));
	}
	v.swap(t);
}

// Pieces under a 50th of the largest go: crumbs the carving left apart from the body.
void DropCrumbs(Grid &g)
{
	std::vector<int32_t> part(g.cell.size(), -1);
	std::vector<size_t> sizes, stack;
	ptrdiff_t around[26];
	for (int n = 0, d = 0; d < 27; d++)
		if (d != 13)
			around[n++] = ((ptrdiff_t)(d / 9 - 1) * g.sy + (d / 3 % 3 - 1)) * g.sx + (d % 3 - 1);
	for (size_t start = 0; start < g.cell.size(); start++)
	{
		if (g.cell[start] < 0 || part[start] >= 0)
			continue;
		const int32_t id = (int32_t)sizes.size();
		size_t count = 0;
		part[start] = id;
		stack.push_back(start);
		while (!stack.empty())
		{
			const size_t c = stack.back();
			stack.pop_back();
			count++;
			const int x = (int)(c % g.sx), y = (int)(c / g.sx % g.sy), z = (int)(c / ((size_t)g.sx * g.sy));
			if (x > 0 && y > 0 && z > 0 && x + 1 < g.sx && y + 1 < g.sy && z + 1 < g.sz)
			{
				for (const ptrdiff_t d : around)
				{
					const size_t q = c + d;
					if (g.cell[q] >= 0 && part[q] < 0)
					{
						part[q] = id;
						stack.push_back(q);
					}
				}
				continue;
			}
			for (int dz = -1; dz <= 1; dz++)
				for (int dy = -1; dy <= 1; dy++)
					for (int dx = -1; dx <= 1; dx++)
					{
						if (g.Get(x + dx, y + dy, z + dz) < 0)
							continue;
						const size_t q = ((size_t)(z + dz) * g.sy + (y + dy)) * g.sx + (x + dx);
						if (part[q] < 0)
						{
							part[q] = id;
							stack.push_back(q);
						}
					}
		}
		sizes.push_back(count);
	}
	const size_t largest = sizes.empty() ? 0 : *std::max_element(sizes.begin(), sizes.end());
	for (size_t c = 0; c < g.cell.size(); c++)
		if (part[c] >= 0 && sizes[part[c]] * 50 < largest)
			g.cell[c] = -1;
}

// The 8 rotations' silhouettes intersected (see kCarveVotes); each surface voxel takes
// the colour of the view that sees it most head-on.
bool Carve(const rt_sprites_t &s, const rt_sprite_frame_t &f, VoxelModel &m, bool outline = true)
{
	const rt_sprite_lump_t *views[8];
	double ex[8], ey[8];
	int r = 0, top = INT32_MIN, bottom = INT32_MAX;
	for (int v = 0; v < 8; v++)
	{
		if (f.lump[v] < 0 || f.lump[v] >= s.numlumps || !Usable(s.lumps[f.lump[v]]))
			return false;
		const rt_sprite_lump_t &l = s.lumps[f.lump[v]];
		views[v] = &l;
		ex[v] = std::cos(v * kPi / 4);
		ey[v] = std::sin(v * kPi / 4);
		r = std::max({ r, l.leftoffset, l.width - l.leftoffset });
		top = std::max(top, l.topoffset);
		bottom = std::min(bottom, l.topoffset - l.height);
	}
	if (r <= 0 || r > kMaxGrid / 2 || top - bottom <= 0 || top - bottom > kMaxGrid)
		return false;
	Grid g;
	g.Size(2 * r, 2 * r, top - bottom);
	m.px = m.py = (float)r;
	m.pz = (float)-bottom;
	uint8_t index;
	// A cell's column in a view depends on its x and y only, its row on its z only (ViewTexel).
	const size_t slice = (size_t)g.sx * g.sy;
	std::vector<int16_t> cols(8 * slice);
	for (int v = 0; v < 8; v++)
		for (int j = 0; j < g.sy; j++)
			for (int i = 0; i < g.sx; i++)
			{
				const rt_sprite_lump_t &l = *views[v];
				const double x = i - r + 0.5, y = j - r + 0.5;
				int c = (int)std::floor(-x * ey[v] + y * ex[v] + l.leftoffset);
				if (f.flip[v])
					c = l.width - 1 - c;
				cols[v * slice + (size_t)j * g.sx + i] = (int16_t)(c < 0 || c >= l.width ? -1 : c);
			}
	std::vector<uint8_t> votes(g.cell.size(), 0);
	for (int k = 0; k < g.sz; k++)
	{
		const uint8_t *line[8];
		for (int v = 0; v < 8; v++)
		{
			const rt_sprite_lump_t &l = *views[v];
			const int row = (int)std::floor(l.topoffset - (k - m.pz + 0.5));
			line[v] = row < 0 || row >= l.height ? nullptr : &l.pixels[(size_t)row * l.width * 2];
		}
		for (size_t ij = 0; ij < slice; ij++)
		{
			int in = 0;
			for (int v = 0; v < 8; v++)
			{
				const int c = cols[v * slice + ij];
				in += line[v] && c >= 0 && line[v][c * 2 + 1] != 0;
			}
			votes[k * slice + ij] = (uint8_t)in;
		}
	}
	Sum27(votes, g.sx, g.sy, g.sz);
	for (size_t i = 0; i < votes.size(); i++)
		if (votes[i] >= 27 * kCarveVotes)
			g.cell[i] = 0;
	DropCrumbs(g);

	// The front view is the model's outline: cells outside it go, and a texel the carving left
	// bare (thin legs the views disagree on) gets cells at a depth its neighbours agree on.
	if (outline)
	{
		const rt_sprite_lump_t &l = *views[0];
		const size_t texels = (size_t)l.width * l.height;
		std::vector<float> at(texels, 0.0f), want(texels, 0.0f), half(texels, 0.0f);
		std::vector<int32_t> count(texels, 0), score(texels, INT32_MIN), placed(texels, 0);
		std::vector<uint8_t> beside(g.cell.size(), 0);	// within 2 texels of what a side view shows
		for (int k = 0; k < g.sz; k++)
		{
			const int row = (int)std::floor(l.topoffset - (k - m.pz + 0.5));
			const uint8_t *px = row < 0 || row >= l.height ? nullptr : &l.pixels[(size_t)row * l.width * 2];
			const uint8_t *side[2];	// the views at right angles say best how deep a part lies
			for (int n = 0; n < 2; n++)
			{
				const rt_sprite_lump_t &p = *views[2 + 4 * n];
				const int prow = (int)std::floor(p.topoffset - (k - m.pz + 0.5));
				side[n] = prow < 0 || prow >= p.height ? nullptr : &p.pixels[(size_t)prow * p.width * 2];
			}
			for (size_t ij = 0; ij < slice; ij++)
			{
				const int c = cols[ij];
				const size_t cell = k * slice + ij;
				if (!px || c < 0 || !px[c * 2 + 1])
				{
					g.cell[cell] = -1;
					continue;
				}
				const size_t t = (size_t)row * l.width + c;
				const float d = (float)(ij % g.sx) - r + 0.5f;
				int sc = votes[cell] * 64 - std::min(63, (int)std::fabs(d));
				for (int n = 0; n < 2; n++)
				{
					const int pc = cols[(size_t)(2 + 4 * n) * slice + ij];
					if (!side[n] || pc < 0)
						continue;
					sc += side[n][pc * 2 + 1] ? 1 << 20 : 0;
					const int w = views[2 + 4 * n]->width;
					for (int o = std::max(pc - 2, 0); o <= std::min(pc + 2, w - 1); o++)
						beside[cell] |= side[n][o * 2 + 1];
				}
				// The side views bound the depth: the votes of the six others can't put an arm behind.
				if (!beside[cell])
					g.cell[cell] = -1;
				if (g.cell[cell] >= 0)
				{
					at[t] += d;
					count[t]++;
				}
				if (sc > score[t])
				{
					score[t] = sc;
					want[t] = d;
				}
			}
			if (!px)
				continue;
			float *h = &half[(size_t)row * l.width];
			for (int c = 0, run = 0; c < l.width; c++)
				h[c] = (float)(run = px[c * 2 + 1] ? run + 1 : 0);
			for (int c = l.width - 1, run = 0; c >= 0; c--)
				h[c] = std::clamp(std::min(h[c], (float)(run = px[c * 2 + 1] ? run + 1 : 0)) - 0.5f, 1.0f, 6.0f);
		}
		// A ray the carving left thinner than the part is wide is rags: it is laid again, where they were.
		for (size_t t = 0; t < texels; t++)
		{
			if (count[t] && count[t] < half[t])
			{
				want[t] = at[t] / count[t];
				count[t] = 0;
			}
			at[t] = count[t] ? at[t] / count[t] : want[t];
		}
		// Bare texels lean on their neighbours' depth, so a limb hangs on the body it grows from.
		for (int pass = 0; pass < 24; pass++)
			for (int row = 0; row < l.height; row++)
				for (int c = 0; c < l.width; c++)
				{
					const size_t t = (size_t)row * l.width + c;
					if (count[t] || score[t] == INT32_MIN)
						continue;
					float sum = 0.0f;
					int n = 0;
					for (int d = 0; d < 4; d++)
					{
						const int c2 = c + (d == 0) - (d == 1), r2 = row + (d == 2) - (d == 3);
						if (c2 < 0 || r2 < 0 || c2 >= l.width || r2 >= l.height || score[(size_t)r2 * l.width + c2] == INT32_MIN)
							continue;
						sum += at[(size_t)r2 * l.width + c2];
						n++;
					}
					if (n)
						at[t] = 0.15f * want[t] + 0.85f * sum / n;
				}
		for (int k = 0; k < g.sz; k++)
		{
			const int row = (int)std::floor(l.topoffset - (k - m.pz + 0.5));
			if (row < 0 || row >= l.height)
				continue;
			for (size_t ij = 0; ij < slice; ij++)
			{
				const int c = cols[ij];
				if (c < 0)
					continue;
				const size_t t = (size_t)row * l.width + c;
				if (score[t] == INT32_MIN || count[t])
					continue;
				const bool in = std::fabs((float)(ij % g.sx) - r + 0.5f - at[t]) <= half[t];
				g.cell[k * slice + ij] = in && beside[k * slice + ij] ? 0 : -1;
				placed[t] += in && beside[k * slice + ij];
			}
		}
		for (int k = 0; k < g.sz; k++)	// a texel the side views leave no room for still shows
		{
			const int row = (int)std::floor(l.topoffset - (k - m.pz + 0.5));
			if (row < 0 || row >= l.height)
				continue;
			for (size_t ij = 0; ij < slice; ij++)
			{
				const int c = cols[ij];
				const size_t t = c < 0 ? 0 : (size_t)row * l.width + c;
				if (c >= 0 && score[t] != INT32_MIN && !count[t] && !placed[t]
					&& std::fabs((float)(ij % g.sx) - r + 0.5f - at[t]) <= half[t])
					g.cell[k * slice + ij] = 0;
			}
		}
	}
	if (outline)
		DropCrumbs(g);	// what the front view shows apart from the body would hang in the air
	Surface(g, m);
	if (m.voxels.empty())
		return false;

	// Per view, the voxel nearest the viewer at each texel offers its colour.
	const size_t n = m.voxels.size();
	std::vector<float> best(n, -2.0f);
	std::vector<uint8_t> seen(n, 0);
	for (int v = 0; v < 8; v++)
	{
		const rt_sprite_lump_t &l = *views[v];
		std::vector<float> depth((size_t)l.width * l.height, -1e9f);
		std::vector<int32_t> nearest((size_t)l.width * l.height, -1);
		for (size_t i = 0; i < n; i++)
		{
			const VoxelModel::Voxel &vx = m.voxels[i];
			const double x = vx.x - m.px + 0.5, y = vx.y - m.py + 0.5, z = vx.z - m.pz + 0.5;
			int c = (int)std::floor(-x * ey[v] + y * ex[v] + l.leftoffset);
			if (f.flip[v])
				c = l.width - 1 - c;
			const int row = (int)std::floor(l.topoffset - z);
			if (c < 0 || row < 0 || c >= l.width || row >= l.height)
				continue;
			const float dz = (float)(x * ex[v] + y * ey[v]);
			const size_t p = (size_t)row * l.width + c;
			if (dz > depth[p])
			{
				depth[p] = dz;
				nearest[p] = (int32_t)i;
			}
		}
		for (int row = 0; row < l.height; row++)
			for (int c = 0; c < l.width; c++)
			{
				const int32_t i = nearest[(size_t)row * l.width + c];
				if (i < 0 || !Texel(l, c, row, index))
					continue;
				const uint8_t fc = m.voxels[i].faces;
				const double nx = ((fc & VoxelModel::kPosX) ? 1 : 0) - ((fc & VoxelModel::kNegX) ? 1 : 0);
				const double ny = ((fc & VoxelModel::kPosY) ? 1 : 0) - ((fc & VoxelModel::kNegY) ? 1 : 0);
				const double len = std::hypot(nx, ny);
				// What the front shows is the front sprite's, so a face stays a face; then the back's.
				const float facing = (len > 0 ? (float)((nx * ex[v] + ny * ey[v]) / len) : -1.0f) + (v == 0 ? 4.0f : v == 4 ? 2.0f : 0.0f);
				if (facing > best[i])
				{
					best[i] = facing;
					m.voxels[i].color = index;
					seen[i] = 1;
				}
			}
	}

	// Voxels no view reached take a neighbour's colour.
	std::unordered_map<uint64_t, uint32_t> where;
	auto key = [](int x, int y, int z) { return ((uint64_t)(uint16_t)x << 32) | ((uint64_t)(uint16_t)y << 16) | (uint16_t)z; };
	for (size_t i = 0; i < n; i++)
		where[key(m.voxels[i].x, m.voxels[i].y, m.voxels[i].z)] = (uint32_t)i;
	for (int pass = 0; pass < 16; pass++)
	{
		bool changed = false;
		for (size_t i = 0; i < n; i++)
		{
			if (seen[i])
				continue;
			const VoxelModel::Voxel &vx = m.voxels[i];
			for (int dz = -1; dz <= 1 && !seen[i]; dz++)
				for (int dy = -1; dy <= 1 && !seen[i]; dy++)
					for (int dx = -1; dx <= 1 && !seen[i]; dx++)
					{
						const auto it = where.find(key(vx.x + dx, vx.y + dy, vx.z + dz));
						if (it != where.end() && seen[it->second] == 1)
						{
							m.voxels[i].color = m.voxels[it->second].color;
							seen[i] = 2;
						}
					}
			changed |= seen[i] == 2;
		}
		for (uint8_t &s8 : seen)
			s8 = s8 ? 1 : 0;
		if (!changed)
			break;
	}
	m.source = outline ? "carve" : "hull";
	return true;
}

// The files of a pack: a folder, a zip (.pk3) or a WAD; names lower case with '/'.
struct Pack
{
	enum Kind { kFolder, kZip, kWad };
	struct Entry
	{
		std::string name;
		size_t offset = 0, size = 0, packed = 0;
		int method = 0;
	};
	Kind kind = kFolder;
	std::string path;
	std::vector<uint8_t> bytes;
	std::vector<Entry> entries;

	static uint16_t U16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
	static uint32_t U32(const uint8_t *p) { return (uint32_t)(p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24); }

	bool ReadFile(const std::string &file, std::vector<uint8_t> &out) const
	{
		FILE *f = fopen(file.c_str(), "rb");
		if (!f)
			return false;
		fseek(f, 0, SEEK_END);
		const long size = ftell(f);
		fseek(f, 0, SEEK_SET);
		out.resize(size > 0 ? (size_t)size : 0);
		const bool ok = size >= 0 && fread(out.data(), 1, out.size(), f) == out.size();
		fclose(f);
		return ok;
	}

	bool OpenZip()
	{
		if (bytes.size() < 22)
			return false;
		size_t eocd = std::string::npos;
		for (size_t i = bytes.size() - 22, stop = bytes.size() > 65557 ? bytes.size() - 65557 : 0;; i--)
		{
			if (U32(&bytes[i]) == 0x06054b50)
			{
				eocd = i;
				break;
			}
			if (i == stop)
				break;
		}
		if (eocd == std::string::npos)
			return false;
		const uint32_t count = U16(&bytes[eocd + 10]);
		size_t p = U32(&bytes[eocd + 16]);
		for (uint32_t k = 0; k < count; k++)
		{
			if (p + 46 > bytes.size() || U32(&bytes[p]) != 0x02014b50)
				return false;
			const uint32_t nlen = U16(&bytes[p + 28]), elen = U16(&bytes[p + 30]), clen = U16(&bytes[p + 32]);
			if (p + 46 + nlen > bytes.size())
				return false;
			Entry e;
			e.method = U16(&bytes[p + 10]);
			e.packed = U32(&bytes[p + 20]);
			e.size = U32(&bytes[p + 24]);
			e.offset = U32(&bytes[p + 42]);
			e.name = Lower(std::string((const char *)&bytes[p + 46], nlen));
			if (!e.name.empty() && e.name.back() != '/')
				entries.push_back(e);
			p += 46 + nlen + elen + clen;
		}
		return true;
	}

	bool OpenWad()
	{
		if (bytes.size() < 12 || (memcmp(bytes.data(), "IWAD", 4) && memcmp(bytes.data(), "PWAD", 4)))
			return false;
		const uint32_t count = U32(&bytes[4]), dir = U32(&bytes[8]);
		if ((size_t)dir + (size_t)count * 16 > bytes.size())
			return false;
		bool voxels = false;
		for (uint32_t k = 0; k < count; k++)
		{
			const uint8_t *d = &bytes[dir + k * 16];
			const std::string name = Lower(std::string((const char *)d + 8, strnlen((const char *)d + 8, 8)));
			if (name == "vx_start" || name == "vx_end")
			{
				voxels = name == "vx_start";
				continue;
			}
			Entry e;
			e.offset = U32(d);
			e.size = e.packed = U32(d + 4);
			e.name = (voxels ? "voxels/" : "") + name;
			if (e.offset + e.size <= bytes.size())
				entries.push_back(e);
		}
		return true;
	}

	bool Open(const std::string &where)
	{
		path = where;
		namespace fs = std::filesystem;
		std::error_code ec;
		if (fs::is_directory(where, ec))
		{
			kind = kFolder;
			// increment(ec), not ++: that throws on a folder it can't read, and so does a name
			// outside the code page.
			fs::recursive_directory_iterator it(where, fs::directory_options::skip_permission_denied, ec), end;
			for (; !ec && it != end; it.increment(ec))
				try
				{
					std::error_code skip;
					if (!it->is_regular_file(skip))
						continue;
					Entry e;
					e.name = Lower(fs::relative(it->path(), where, skip).generic_string());
					entries.push_back(e);
				}
				catch (const std::exception &)
				{
				}
			return true;
		}
		if (!ReadFile(where, bytes))
			return false;
		if (bytes.size() >= 4 && U32(bytes.data()) == 0x04034b50)
		{
			kind = kZip;
			return OpenZip();
		}
		kind = kWad;
		return OpenWad();
	}

	bool Read(const Entry &e, std::vector<uint8_t> &out) const
	{
		if (kind == kFolder)
			return ReadFile((std::filesystem::path(path) / e.name).string(), out);
		if (kind == kWad)
		{
			out.assign(bytes.begin() + e.offset, bytes.begin() + e.offset + e.size);
			return true;
		}
		if (e.offset + 30 > bytes.size() || U32(&bytes[e.offset]) != 0x04034b50)
			return false;
		const size_t data = e.offset + 30 + U16(&bytes[e.offset + 26]) + U16(&bytes[e.offset + 28]);
		if (data + e.packed > bytes.size())
			return false;
		out.resize(e.size);
		if (e.method == 0 && e.packed == e.size)
		{
			memcpy(out.data(), &bytes[data], e.size);
			return true;
		}
		return e.method == 8 && stbi_zlib_decode_noheader_buffer((char *)out.data(), (int)e.size,
			(const char *)&bytes[data], (int)e.packed) == (int)e.size;
	}

	// GZDoom's voxel lump names: a file in voxels/ by its name without the extension.
	const Entry *Voxel(const std::string &name) const
	{
		const std::string want = Lower(name);
		for (const Entry &e : entries)
		{
			if (e.name == want)
				return &e;
			if (e.name.compare(0, 7, "voxels/") != 0)
				continue;
			std::string base = e.name.substr(e.name.rfind('/') + 1);
			base = base.substr(0, base.find('.'));
			if (base == want)
				return &e;
		}
		return nullptr;
	}
};

// KVX keeps 6 bits a channel: an entry of PLAYPAL that rounds to the colour comes first, so a
// pack made with DOOM's palette keeps its indices.
uint8_t Nearest(const uint8_t *playpal, const uint8_t *c6)
{
	const int r = (c6[0] << 2) | (c6[0] >> 4), g = (c6[1] << 2) | (c6[1] >> 4), b = (c6[2] << 2) | (c6[2] >> 4);
	int best = 0, bestD = INT32_MAX;
	for (int i = 0; i < 256; i++)
	{
		const uint8_t *p = &playpal[i * 3];
		const int dr = p[0] - r, dg = p[1] - g, db = p[2] - b;
		const bool exact = p[0] >> 2 == c6[0] && p[1] >> 2 == c6[1] && p[2] >> 2 == c6[2];
		const int d = (exact ? 0 : 1 << 24) + dr * dr * 3 + dg * dg * 4 + db * db * 2;
		if (d < bestD)
		{
			bestD = d;
			best = i;
		}
	}
	return (uint8_t)best;
}

bool LoadKvx(const std::vector<uint8_t> &d, bool overridePalette, VoxelModel &m, std::string &why)
{
	auto i32 = [&](size_t o) { int32_t v; memcpy(&v, &d[o], 4); return v; };
	if (d.size() < 28 + 768)
		return why = "too short", false;
	const int32_t numbytes = i32(0), sx = i32(4), sy = i32(8), sz = i32(12);
	if (numbytes < 24 || (size_t)numbytes + 4 > d.size() - 768 || sx <= 0 || sy <= 0 || sz <= 0
		|| sx > kMaxGrid || sy > kMaxGrid || sz > 256)
		return why = "bad header", false;
	const size_t xoff = 28, xyoff = xoff + (size_t)(sx + 1) * 4, slabs = xyoff + (size_t)sx * (sy + 1) * 2;
	const size_t end = 4 + (size_t)numbytes;
	if (slabs > end)
		return why = "bad offsets", false;
	uint8_t lut[256];
	const uint8_t *pal = &d[d.size() - 768];
	for (int i = 0; i < 256; i++)
		lut[i] = overridePalette || !V.palette ? (uint8_t)i : Nearest(V.playpal, &pal[i * 3]);
	const int32_t base = i32(xoff);
	m.voxels.clear();
	for (int32_t x = 0; x < sx; x++)
	{
		const int64_t column = (int64_t)i32(xoff + (size_t)x * 4) - base;
		for (int32_t y = 0; y < sy; y++)
		{
			const uint8_t *xy = &d[xyoff + ((size_t)x * (sy + 1) + y) * 2];
			size_t p = slabs + (size_t)(column + Pack::U16(xy));
			const size_t stop = slabs + (size_t)(column + Pack::U16(xy + 2));
			if (column < 0 || stop > end || p > stop)
				return why = "bad slab offsets", false;
			while (p + 3 <= stop)
			{
				const int ztop = d[p], zleng = d[p + 1], vis = d[p + 2];
				if (p + 3 + zleng > stop || ztop + zleng > sz)
					return why = "bad slab", false;
				// x keeps its sense; y and z flip (KVX's z points down)
				uint8_t sides = 0;
				sides |= (vis & 1) ? VoxelModel::kNegX : 0;
				sides |= (vis & 2) ? VoxelModel::kPosX : 0;
				sides |= (vis & 4) ? VoxelModel::kPosY : 0;
				sides |= (vis & 8) ? VoxelModel::kNegY : 0;
				for (int k = 0; k < zleng; k++)
				{
					uint8_t f = sides;
					f |= (k == 0 && (vis & 16)) ? VoxelModel::kPosZ : 0;
					f |= (k == zleng - 1 && (vis & 32)) ? VoxelModel::kNegZ : 0;
					m.voxels.push_back({ (uint16_t)x, (uint16_t)(sy - 1 - y), (uint16_t)(sz - 1 - (ztop + k)),
						lut[d[p + 3 + k]], f });
				}
				p += 3 + zleng;
			}
		}
	}
	m.sx = sx;
	m.sy = sy;
	m.sz = sz;
	m.px = i32(16) / 256.0f;
	m.py = sy - i32(20) / 256.0f;
	m.pz = sz - i32(24) / 256.0f;
	return !m.voxels.empty() || (why = "no voxels", false);
}

struct Token
{
	std::string text;
	bool string = false;
	int line = 0;
};

std::vector<Token> Tokens(const std::string &t)
{
	std::vector<Token> out;
	size_t p = 0;
	int line = 1;
	while (p < t.size())
	{
		const char c = t[p];
		if (c == '\n')
			line++;
		if (isspace((unsigned char)c))
		{
			p++;
			continue;
		}
		if (c == '/' && p + 1 < t.size() && t[p + 1] == '/')
		{
			while (p < t.size() && t[p] != '\n')
				p++;
			continue;
		}
		if (c == '/' && p + 1 < t.size() && t[p + 1] == '*')
		{
			const size_t e = t.find("*/", p + 2);
			for (size_t i = p; i < std::min(e, t.size()); i++)
				line += t[i] == '\n';
			p = e == std::string::npos ? t.size() : e + 2;
			continue;
		}
		Token k;
		k.line = line;
		if (c == '"')
		{
			const size_t e = t.find('"', p + 1);
			k.text = t.substr(p + 1, (e == std::string::npos ? t.size() : e) - p - 1);
			k.string = true;
			p = e == std::string::npos ? t.size() : e + 1;
		}
		else if (strchr("=,{}", c))
		{
			k.text = std::string(1, c);
			p++;
		}
		else
		{
			const size_t s = p;
			while (p < t.size() && !isspace((unsigned char)t[p]) && !strchr("=,{}\"", t[p]))
				p++;
			k.text = t.substr(s, p - s);
		}
		out.push_back(k);
	}
	return out;
}

struct Def
{
	std::vector<std::string> sprites;	// SPRT or SPRTF
	std::string voxel;
	float scale = 1, angle = 90, xoff = 0, yoff = 0, zoff = 0;
	bool overridePalette = false;
	int line = 0;
};

void ParseVoxeldef(const std::string &text, const std::string &source, std::vector<Def> &defs)
{
	const std::vector<Token> t = Tokens(text);
	size_t i = 0;
	auto bad = [&](const char *what) {
		printf("RT voxels: %s:%d: %s\n", source.c_str(), i < t.size() ? t[i].line : 0, what);
	};
	while (i < t.size())
	{
		Def d;
		d.line = t[i].line;
		while (i < t.size() && !t[i].string)
		{
			d.sprites.push_back(Upper(t[i++].text));
			if (i < t.size() && t[i].text == ",")
				i++;
			else
				break;
		}
		if (i + 1 >= t.size() || t[i].text != "=" || !t[i + 1].string)
		{
			bad("expected SPRT[F] = \"voxel\"");
			if (i < t.size())
				i++;
			continue;
		}
		d.voxel = t[i + 1].text;
		i += 2;
		if (i < t.size() && t[i].text == "{")
		{
			i++;
			while (i < t.size() && t[i].text != "}")
			{
				const std::string opt = Lower(t[i++].text);
				std::string value;
				if (i + 1 < t.size() && t[i].text == "=")
				{
					value = t[i + 1].text;
					i += 2;
				}
				const float v = value.empty() ? 0 : strtof(value.c_str(), nullptr);
				if (opt == "scale")
					d.scale = v;
				else if (opt == "angleoffset")
					d.angle = v;
				else if (opt == "xoffset")
					d.xoff = v;
				else if (opt == "yoffset")
					d.yoff = v;
				else if (opt == "zoffset")
					d.zoff = v;
				else if (opt == "overridepalette")
					d.overridePalette = true;
			}
			i += i < t.size();
		}
		defs.push_back(d);
	}
}

bool SpriteName(const std::string &s)
{
	return s.size() == 4 || s.size() == 5;
}

// Binds the pack's models to sprite names: VOXELDEF's, then voxels/<SPRT[F]>.* by name.
void LoadPack(std::unordered_map<std::string, Binding> &bound, int &loaded, int &failed)
{
	Pack pack;
	if (!pack.Open(V.pack))
	{
		printf("RT voxels: can't open %s\n", V.pack.c_str());
		return;
	}
	std::vector<Def> defs;
	for (const Pack::Entry &e : pack.entries)
	{
		const std::string base = e.name.substr(0, e.name.find('.'));
		if (base != "voxeldef")
			continue;
		std::vector<uint8_t> text;
		if (pack.Read(e, text))
			ParseVoxeldef(std::string(text.begin(), text.end()), e.name, defs);
	}
	std::map<std::string, Def> byFile;	// voxel files no definition names, bound by their name
	for (const Pack::Entry &e : pack.entries)
	{
		if (e.name.compare(0, 7, "voxels/") != 0)
			continue;
		std::string base = Upper(e.name.substr(e.name.rfind('/') + 1));
		base = base.substr(0, base.find('.'));
		while (base.size() > 5 && isdigit((unsigned char)base.back()))
			base.pop_back();
		if (!SpriteName(base))
			continue;
		Def d;
		d.sprites.push_back(base);
		d.voxel = e.name;
		byFile[base] = d;
	}
	for (const Def &d : defs)
		for (const std::string &s : d.sprites)
			byFile.erase(s);
	for (auto &it : byFile)
		defs.push_back(it.second);

	std::map<std::string, int> cache;	// voxel and options -> model
	for (const Def &d : defs)
	{
		const Pack::Entry *e = pack.Voxel(d.voxel);
		if (!e)
		{
			printf("RT voxels: %s: no voxel \"%s\"\n", V.pack.c_str(), d.voxel.c_str());
			failed++;
			continue;
		}
		char key[512];
		snprintf(key, sizeof(key), "%s|%g|%g|%g|%g|%g|%d", e->name.c_str(), d.scale, d.angle, d.xoff, d.yoff, d.zoff,
			d.overridePalette);
		int model;
		const auto c = cache.find(key);
		if (c != cache.end())
			model = c->second;
		else
		{
			std::vector<uint8_t> bytes;
			VoxelModel m;
			std::string why = "can't read";
			if (!pack.Read(*e, bytes) || !LoadKvx(bytes, d.overridePalette, m, why))
			{
				printf("RT voxels: %s: %s: %s\n", V.pack.c_str(), e->name.c_str(), why.c_str());
				failed++;
				cache[key] = -1;
				continue;
			}
			m.scale = d.scale > 0 ? d.scale : 1;
			m.angle = d.angle - 90;
			m.px -= d.xoff;
			m.py += d.yoff;
			m.pz -= d.zoff;
			m.source = "pack:" + e->name;
			model = (int)V.models.size();
			V.models.push_back(std::move(m));
			cache[key] = model;
			loaded++;
		}
		if (model < 0)
			continue;
		for (const std::string &s : d.sprites)
			if (SpriteName(s))
				bound[s] = { model, s.size() == 5 };
	}
}

bool WriteVox(const VoxelModel &m, const std::string &file)
{
	if (m.sx > 256 || m.sy > 256 || m.sz > 256)
		return false;
	FILE *f = fopen(file.c_str(), "wb");
	if (!f)
		return false;
	auto u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
	const uint32_t n = (uint32_t)m.voxels.size();
	const uint32_t size = 12 + 12, xyzi = 12 + 4 + n * 4, rgba = 12 + 1024;
	fwrite("VOX ", 1, 4, f);
	u32(150);
	fwrite("MAIN", 1, 4, f);
	u32(0);
	u32(size + xyzi + rgba);
	fwrite("SIZE", 1, 4, f);
	u32(12);
	u32(0);
	u32(m.sx);
	u32(m.sy);
	u32(m.sz);
	fwrite("XYZI", 1, 4, f);
	u32(4 + n * 4);
	u32(0);
	u32(n);
	for (const VoxelModel::Voxel &v : m.voxels)
	{
		// .vox colour i is the palette's entry i-1; PLAYPAL 255 has no slot and takes 254's
		const uint8_t b[4] = { (uint8_t)v.x, (uint8_t)v.y, (uint8_t)v.z, (uint8_t)(std::min<int>(v.color, 254) + 1) };
		fwrite(b, 1, 4, f);
	}
	fwrite("RGBA", 1, 4, f);
	u32(1024);
	u32(0);
	for (int i = 0; i < 256; i++)
	{
		const uint8_t b[4] = { V.playpal[i * 3], V.playpal[i * 3 + 1], V.playpal[i * 3 + 2], 255 };
		fwrite(b, 1, 4, f);
	}
	return fclose(f) == 0;
}

std::string FrameName(const rt_sprites_t &s, int32_t frame)
{
	int32_t sp = 0;
	while (sp + 1 < s.numsprites && s.firstframe[sp + 1] <= frame)
		sp++;
	return std::string(s.spritenames[sp], strnlen(s.spritenames[sp], 4)) + (char)('A' + (frame - s.firstframe[sp]));
}

}

void VoxelSetOptions(const rt_voxel_options_t &o)
{
	V.pack = o.pack ? o.pack : "";
	V.dump = o.dump ? o.dump : "";
	V.generate = o.generate != 0;
}

void VoxelLoadResources(const rt_resources_t &r)
{
	if (r.playpal && r.numpalettes > 0)
	{
		memcpy(V.playpal, r.playpal, 768);
		V.palette = true;
	}
}

void VoxelLoadSprites(const rt_sprites_t &s)
{
	if (!s.spritenames || !s.firstframe || !V.models.empty())
		return;
	const auto start = std::chrono::steady_clock::now();
	V.rules.clear();
	ParseTable(g_voxels_txt);

	std::unordered_map<std::string, Binding> bound;
	int loaded = 0, failed = 0;
	if (!V.pack.empty())
		LoadPack(bound, loaded, failed);

	struct Job
	{
		int32_t frame;
		int method;
	};
	std::vector<Job> jobs;
	V.frameModel.assign(s.numframes, -1);
	int count[kMethods] = {}, fromPack = 0;
	for (int32_t sp = 0; sp < s.numsprites; sp++)
	{
		const int32_t first = s.firstframe[sp];
		const int32_t last = sp + 1 < s.numsprites ? s.firstframe[sp + 1] : s.numframes;
		const std::string name = Upper(std::string(s.spritenames[sp], strnlen(s.spritenames[sp], 4)));
		for (int32_t f = first; f < last && f < s.numframes; f++)
		{
			const char letter = (char)('A' + (f - first));
			const auto framed = bound.find(name + letter);
			const auto all = bound.find(name);
			if (framed != bound.end() || all != bound.end())
			{
				V.frameModel[f] = (framed != bound.end() ? framed : all)->second.model;
				fromPack++;
				continue;
			}
			const int method = MethodOf(name, letter, s.frames[f].rotate != 0);
			if (method == kCard || !V.generate)
			{
				count[kCard]++;
				continue;
			}
			jobs.push_back({ f, method });
		}
	}

	std::vector<VoxelModel> made(jobs.size());
	std::vector<uint8_t> ok(jobs.size(), 0);
	std::atomic<size_t> next{ 0 };
	auto work = [&]() {
		for (size_t j; (j = next++) < jobs.size();)
		{
			const rt_sprite_frame_t &f = s.frames[jobs[j].frame];
			const int lump = f.lump[0];
			if (lump < 0 || lump >= s.numlumps)
				continue;
			switch (jobs[j].method)
			{
			case kLathe: ok[j] = Lathe(s.lumps[lump], made[j]); break;
			case kExtrude: ok[j] = Extrude(s.lumps[lump], made[j]); break;
			case kBox: ok[j] = Extrude(s.lumps[lump], made[j], true); break;
			case kCarve:	// a rotation missing or too large: the front view extruded
			case kHull:
				ok[j] = (f.rotate && Carve(s, f, made[j], jobs[j].method == kCarve)) || Extrude(s.lumps[lump], made[j]);
				break;
			}
		}
	};
	VoxelRunThreads(work, jobs.size());
	std::string failedNames;
	for (size_t j = 0; j < jobs.size(); j++)
	{
		if (!ok[j])
		{
			count[kCard]++;
			failedNames += " " + FrameName(s, jobs[j].frame);
			continue;
		}
		count[made[j].source == "extrude" ? kExtrude : jobs[j].method == kHull ? kCarve : jobs[j].method]++;
		V.frameModel[jobs[j].frame] = (int32_t)V.models.size();
		V.models.push_back(std::move(made[j]));
	}

	size_t voxels = 0;
	for (const VoxelModel &m : V.models)
		voxels += m.voxels.size();
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	printf("RT voxels: %d frames: %d from the pack (%d models, %d failed), %d lathed, %d carved, %d extruded, "
		"%d boxed, %d cards; %zu surface voxels, %.0f ms\n", s.numframes, fromPack, loaded, failed, count[kLathe],
		count[kCarve], count[kExtrude], count[kBox], count[kCard], voxels, ms);
	if (!failedNames.empty())
		printf("RT voxels: no model could be made of%s\n", failedNames.c_str());
	// A sprite this IWAD has no frames of is fine (DOOM II's in DOOM.WAD); an unknown name is not.
	for (const Rule &r : V.rules)
	{
		bool known = false;
		for (int32_t sp = 0; sp < s.numsprites && !known; sp++)
			known = Upper(std::string(s.spritenames[sp], strnlen(s.spritenames[sp], 4))) == r.sprite;
		if (!known)
			printf("RT voxels: voxels.txt:%d: no sprite %s\n", r.line, r.sprite.c_str());
	}

	if (!V.dump.empty())
	{
		std::error_code ec;
		std::filesystem::create_directories(V.dump, ec);
		int written = 0;
		for (int32_t sp = 0; sp < s.numsprites; sp++)
		{
			const int32_t first = s.firstframe[sp];
			const int32_t last = sp + 1 < s.numsprites ? s.firstframe[sp + 1] : s.numframes;
			const std::string name = Upper(std::string(s.spritenames[sp], strnlen(s.spritenames[sp], 4)));
			for (int32_t f = first; f < last && f < s.numframes; f++)
				if (V.frameModel[f] >= 0)
				{
					const VoxelModel &m = V.models[V.frameModel[f]];
					std::string letter(1, (char)('A' + (f - first)));
					if (letter[0] > 'Z')
						letter = "_" + std::to_string(letter[0] - 'A');
					written += WriteVox(m, (std::filesystem::path(V.dump) / (name + letter + "-" +
						m.source.substr(0, m.source.find(':')) + ".vox")).string());
				}
		}
		printf("RT voxels: %d models written to %s (none over 256 a side)\n", written, V.dump.c_str());
	}
	fflush(stdout);
}

int32_t VoxelModelIndex(int32_t frame)
{
	return frame >= 0 && frame < (int32_t)V.frameModel.size() ? V.frameModel[frame] : -1;
}

int32_t VoxelModelCount()
{
	return (int32_t)V.models.size();
}

int32_t VoxelFrameCount()
{
	return (int32_t)V.frameModel.size();
}

const VoxelModel &VoxelModelAt(int32_t model)
{
	return V.models[model];
}

// Exact for the grid's whole numbers, which is all a vertex holds.
static uint16_t Half(float f)
{
	uint32_t x;
	memcpy(&x, &f, 4);
	const uint32_t sign = (x >> 16) & 0x8000;
	const int exp = (int)((x >> 23) & 0xff) - 127 + 15;
	if ((x & 0x7fffffff) == 0 || exp <= 0)
		return (uint16_t)sign;
	if (exp >= 31)
		return (uint16_t)(sign | 0x7c00);
	return (uint16_t)(sign | (uint32_t)exp << 10 | ((x >> 13) & 0x3ff));
}

void VoxelRunThreads(const std::function<void()> &work, size_t jobs)
{
	unsigned n = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
#ifdef __EMSCRIPTEN__
	// The pool's idle workers, as the main thread can't wait for a new one to start; 4 at most: each
	// holds its work, and 16 took 476 MB of the fixed 512 where 4 take 326.
	n = std::min({ n, 4u, 1u + (unsigned)EM_ASM_INT({ return typeof PThread !== 'undefined' ? PThread.unusedWorkers.length : 0; }) });
#endif
	std::vector<std::thread> threads;
	for (size_t i = 1; i < std::min<size_t>(n, jobs); i++)
		threads.emplace_back(work);
	work();
	for (std::thread &t : threads)
		t.join();
}

// The solid is what the surface shell encloses: cells a flood from outside does not reach.
void VoxelMeshModel(const VoxelModel &m, VoxelMesh &mesh, bool grid)
{
	const int size[3] = { m.sx, m.sy, m.sz };
	const int px = m.sx + 2, py = m.sy + 2, pz = m.sz + 2;
	enum : uint8_t { kUnknown, kSurface, kOutside };
	std::vector<uint8_t> cell((size_t)px * py * pz, kUnknown);
	auto padded = [&](int x, int y, int z) { return ((size_t)z * py + y) * px + x; };
	for (const VoxelModel::Voxel &v : m.voxels)
		cell[padded(v.x + 1, v.y + 1, v.z + 1)] = kSurface;
	std::vector<size_t> stack = { 0 };
	cell[0] = kOutside;
	while (!stack.empty())
	{
		const size_t i = stack.back();
		stack.pop_back();
		const int x = (int)(i % px), y = (int)(i / px % py), z = (int)(i / ((size_t)px * py));
		const int n[6][3] = { { x + 1, y, z }, { x - 1, y, z }, { x, y + 1, z }, { x, y - 1, z }, { x, y, z + 1 }, { x, y, z - 1 } };
		for (const auto &c : n)
			if (c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < px && c[1] < py && c[2] < pz)
			{
				const size_t j = padded(c[0], c[1], c[2]);
				if (cell[j] == kUnknown)
				{
					cell[j] = kOutside;
					stack.push_back(j);
				}
			}
	}
	auto solid = [&](const int c[3]) { return cell[padded(c[0] + 1, c[1] + 1, c[2] + 1)] != kOutside; };

	mesh.vertices.clear();
	mesh.solid.clear();
	if (grid)
	{
		mesh.solid.resize((size_t)m.sx * m.sy * m.sz);
		size_t i = 0;
		for (int z = 0; z < m.sz; z++)
			for (int y = 0; y < m.sy; y++)
				for (int x = 0; x < m.sx; x++)
					mesh.solid[i++] = cell[padded(x + 1, y + 1, z + 1)] != kOutside;
	}
	std::vector<uint8_t> mask;
	for (int d = 0; d < 6; d++)
	{
		mesh.quads[d] = 0;
		if (grid)
			continue;
		const int a = d / 2, u = (a + 1) % 3, v = (a + 2) % 3, sign = d % 2 ? -1 : 1;
		const int su = size[u], sv = size[v];
		mask.resize((size_t)su * sv);
		mesh.quads[d] = 0;
		for (int k = 0; k < size[a]; k++)
		{
			for (int j = 0; j < sv; j++)
				for (int i = 0; i < su; i++)
				{
					int c[3], o[3];
					c[a] = k;
					c[u] = i;
					c[v] = j;
					o[a] = k + sign;
					o[u] = i;
					o[v] = j;
					mask[(size_t)j * su + i] = solid(c) && !solid(o);
				}
			const float plane = (float)(sign > 0 ? k + 1 : k);
			for (int j = 0; j < sv; j++)
				for (int i = 0; i < su; i++)
				{
					if (!mask[(size_t)j * su + i])
						continue;
					int w = 1, h = 1;
					while (i + w < su && mask[(size_t)j * su + i + w])
						w++;
					for (bool grow = true; grow && j + h < sv; h += grow)
						for (int t = 0; t < w && grow; t++)
							grow = mask[(size_t)(j + h) * su + i + t] != 0;
					for (int jj = j; jj < j + h; jj++)
						memset(&mask[(size_t)jj * su + i], 0, w);
					const int corner[4][2] = { { i, j }, { i + w, j }, { i + w, j + h }, { i, j + h } };
					for (int q = 0; q < 4; q++)
					{
						const int *cu = corner[sign > 0 ? q : 3 - q];
						float p[3];
						p[a] = plane;
						p[u] = (float)cu[0];
						p[v] = (float)cu[1];
						mesh.vertices.insert(mesh.vertices.end(), { Half(p[0]), Half(p[1]), Half(p[2]), 0 });
					}
					mesh.quads[d]++;
				}
		}
	}

	// Each surface voxel's colour; every other cell a neighbour's, for hits on a quad's edge.
	const size_t cells = (size_t)m.sx * m.sy * m.sz;
	std::vector<int16_t> colour(cells, -1);
	auto index = [&](int x, int y, int z) { return ((size_t)z * m.sy + y) * m.sx + x; };
	for (const VoxelModel::Voxel &v : m.voxels)
		colour[index(v.x, v.y, v.z)] = v.color;
	std::vector<uint8_t> dense(cells * 2, 0);
	std::vector<uint8_t> shell(cells, 0);
	for (int z = 0; z < m.sz; z++)
		for (int y = 0; y < m.sy; y++)
			for (int x = 0; x < m.sx; x++)
			{
				int16_t c = colour[index(x, y, z)];
				for (int dz = -1; dz <= 1 && c < 0; dz++)
					for (int dy = -1; dy <= 1 && c < 0; dy++)
						for (int dx = -1; dx <= 1 && c < 0; dx++)
						{
							const int nx = x + dx, ny = y + dy, nz = z + dz;
							if (nx >= 0 && ny >= 0 && nz >= 0 && nx < m.sx && ny < m.sy && nz < m.sz)
								c = colour[index(nx, ny, nz)];
						}
				dense[index(x, y, z)] = (uint8_t)std::max<int16_t>(c, 0);
				shell[index(x, y, z)] = c >= 0;
			}

	// A second byte a cell: a surface voxel's smoothed normal, away from the solid in its 5x5x5
	// neighbourhood, octahedral in 4 + 4 bits; 0 for none. Faces alone shade in cubes.
	for (const VoxelModel::Voxel &v : m.voxels)
	{
		int sum[3] = { 0, 0, 0 };
		for (int dz = -2; dz <= 2; dz++)
			for (int dy = -2; dy <= 2; dy++)
				for (int dx = -2; dx <= 2; dx++)
				{
					const int x = v.x + dx, y = v.y + dy, z = v.z + dz;
					if (x < 0 || y < 0 || z < 0 || x >= m.sx || y >= m.sy || z >= m.sz || cell[padded(x + 1, y + 1, z + 1)] == kOutside)
						continue;
					sum[0] -= dx;
					sum[1] -= dy;
					sum[2] -= dz;
				}
		const float l1 = (float)(std::abs(sum[0]) + std::abs(sum[1]) + std::abs(sum[2]));
		if (l1 == 0)
			continue;
		float ox = sum[0] / l1, oy = sum[1] / l1;
		if (sum[2] < 0)
		{
			const float tx = (1.0f - std::fabs(oy)) * (ox >= 0 ? 1.0f : -1.0f);
			oy = (1.0f - std::fabs(ox)) * (oy >= 0 ? 1.0f : -1.0f);
			ox = tx;
		}
		const int qx = (int)std::lround((ox * 0.5f + 0.5f) * 15.0f), qy = (int)std::lround((oy * 0.5f + 0.5f) * 15.0f);
		dense[cells + index(v.x, v.y, v.z)] = (uint8_t)std::max(qx | qy << 4, 1);
	}

	// Only the bricks at the surface are kept: a model is mostly air and inside.
	const int bx = (m.sx + 3) / 4, by = (m.sy + 3) / 4, bz = (m.sz + 3) / 4;
	const size_t bricks = (size_t)bx * by * bz;
	mesh.volume.assign(bricks * 4, 0);
	for (size_t b = 0; b < bricks; b++)
	{
		const int x0 = (int)(b % bx) * 4, y0 = (int)(b / bx % by) * 4, z0 = (int)(b / bx / by) * 4;
		uint8_t block[128] = {};
		bool any = false;
		for (int i = 0; i < 64; i++)
		{
			const int x = x0 + (i & 3), y = y0 + (i >> 2 & 3), z = z0 + (i >> 4);
			if (x >= m.sx || y >= m.sy || z >= m.sz || !shell[index(x, y, z)])
				continue;
			block[i] = dense[index(x, y, z)];
			block[64 + i] = dense[cells + index(x, y, z)];
			any = true;
		}
		if (!any)
			continue;
		const uint32_t at = (uint32_t)mesh.volume.size();
		memcpy(&mesh.volume[b * 4], &at, 4);
		mesh.volume.insert(mesh.volume.end(), block, block + 128);
	}
}

const VoxelModel *VoxelModelOf(int32_t frame)
{
	if (frame < 0 || frame >= (int32_t)V.frameModel.size() || V.frameModel[frame] < 0)
		return nullptr;
	return &V.models[V.frameModel[frame]];
}

void VoxelShutdown()
{
	V.models.clear();
	V.frameModel.clear();
	V.rules.clear();
}

}

using namespace rt;

void RT_SetVoxelOptions(const rt_voxel_options_t *options)
{
	if (options)
		VoxelSetOptions(*options);
}
