// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Level geometry (rt_level.h) and the -rtcoverage check of its floor polygons.

#include "rt_level.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_map>

namespace rt {

namespace {

constexpr double kFrac = 1.0 / 65536.0;
constexpr double kWeld = 256.0;			// welding grid: 1/256 of a unit
constexpr double kOnEdge = 1.0 / 128.0;		// a point this close to an edge lies on it
constexpr double kCell = 64.0;			// spatial grid for the edge queries

struct P2
{
	double x, y;
};

using Poly = std::vector<P2>;

double Cross(P2 d, P2 p)
{
	return d.x * p.y - d.y * p.x;
}

// The part of the polygon right of o->o+d (R_PointOnSide's front), the line included.
void ClipRight(const Poly &in, P2 o, P2 d, Poly &out)
{
	out.clear();
	const size_t n = in.size();
	for (size_t i = 0; i < n; i++)
	{
		const P2 a = in[i], b = in[(i + 1) % n];
		const double sa = Cross(d, { a.x - o.x, a.y - o.y });
		const double sb = Cross(d, { b.x - o.x, b.y - o.y });
		if (sa <= 0)
			out.push_back(a);
		if ((sa < 0 && sb > 0) || (sa > 0 && sb < 0))
		{
			const double t = sa / (sa - sb);
			out.push_back({ a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t });
		}
	}
}

class Builder
{
public:
	Builder(const rt_level_t &level, LevelGeometry &g) : level(level), g(g) {}

	void Run()
	{
		Bounds();
		leaves.assign(level.numsubsectors, Poly());
		const Poly box = { { g.minx - 64, g.miny - 64 }, { g.maxx + 64, g.miny - 64 },
			{ g.maxx + 64, g.maxy + 64 }, { g.minx - 64, g.maxy + 64 } };
		if (level.numnodes)
			Descend(level.numnodes - 1, box);
		else if (level.numsubsectors)
			Leaf(0, box);

		for (int32_t s = 0; s < level.numsubsectors; s++)
			WeldLeaf(s);
		WallEnds();
		BuildGrid();
		for (Polygon &p : g.polygons)
			InsertIntoPolygon(p);
		Emit();
	}

private:
	const rt_level_t &level;
	LevelGeometry &g;
	std::vector<Poly> leaves;
	std::unordered_map<uint64_t, uint32_t> weld;
	std::vector<std::pair<uint32_t, uint32_t>> segEnds;
	std::unordered_map<uint64_t, std::vector<uint32_t>> grid;

	P2 Vertex(int32_t i) const
	{
		return { level.vertexes[i].x * kFrac, level.vertexes[i].y * kFrac };
	}

	void Bounds()
	{
		g.minx = g.miny = 1e30;
		g.maxx = g.maxy = -1e30;
		for (int32_t i = 0; i < level.numvertexes; i++)
		{
			const P2 v = Vertex(i);
			g.minx = std::min(g.minx, v.x);
			g.miny = std::min(g.miny, v.y);
			g.maxx = std::max(g.maxx, v.x);
			g.maxy = std::max(g.maxy, v.y);
		}
		if (g.minx > g.maxx)
			g.minx = g.miny = g.maxx = g.maxy = 0;
	}

	void Descend(int32_t node, const Poly &poly)
	{
		if (node & RT_NODE_SUBSECTOR)
		{
			Leaf(node & ~RT_NODE_SUBSECTOR, poly);
			return;
		}
		if (node < 0 || node >= level.numnodes)
			return;
		const rt_node_t &n = level.nodes[node];
		const P2 o = { n.x * kFrac, n.y * kFrac }, d = { n.dx * kFrac, n.dy * kFrac };
		Poly front, back;
		ClipRight(poly, o, d, front);
		ClipRight(poly, o, { -d.x, -d.y }, back);
		Descend(n.children[0], front);
		Descend(n.children[1], back);
	}

	// The playable part of a leaf lies in front of all its segs' lines.
	void Leaf(int32_t s, const Poly &poly)
	{
		if (s < 0 || s >= level.numsubsectors)
			return;
		const rt_subsector_t &ss = level.subsectors[s];
		Poly cur = poly, next;
		for (int32_t i = 0; i < ss.numsegs && cur.size() >= 3; i++)
		{
			const rt_seg_t &seg = level.segs[ss.firstseg + i];
			const rt_line_t &line = level.lines[seg.line];
			P2 a = Vertex(line.v1), b = Vertex(line.v2);
			if (seg.side)
				std::swap(a, b);
			if (a.x == b.x && a.y == b.y)
				continue;
			ClipRight(cur, a, { b.x - a.x, b.y - a.y }, next);
			std::swap(cur, next);
		}
		leaves[s] = cur;
	}

	uint32_t Weld(P2 p)
	{
		const int64_t kx = std::llround(p.x * kWeld), ky = std::llround(p.y * kWeld);
		const uint64_t key = ((uint64_t)(uint32_t)(int32_t)kx << 32) | (uint32_t)(int32_t)ky;
		const auto it = weld.find(key);
		if (it != weld.end())
			return it->second;
		const uint32_t id = (uint32_t)g.px.size();
		g.px.push_back(kx / kWeld);
		g.py.push_back(ky / kWeld);
		weld.emplace(key, id);
		return id;
	}

	double Area(const std::vector<uint32_t> &pts) const
	{
		double a = 0;
		for (size_t i = 0; i < pts.size(); i++)
		{
			const uint32_t p = pts[i], q = pts[(i + 1) % pts.size()];
			a += g.px[p] * g.py[q] - g.px[q] * g.py[p];
		}
		return a / 2;
	}

	void WeldLeaf(int32_t s)
	{
		Polygon p;
		p.subsector = s;
		p.sector = level.subsectors[s].sector;
		for (const P2 &v : leaves[s])
		{
			const uint32_t id = Weld(v);
			if (p.points.empty() || p.points.back() != id)
				p.points.push_back(id);
		}
		while (p.points.size() > 1 && p.points.front() == p.points.back())
			p.points.pop_back();
		if (p.points.size() < 3 || Area(p.points) < 1.0 / 65536)
		{
			g.emptySubsectors++;
			return;
		}
		g.polygons.push_back(std::move(p));
	}

	// Wall ends: the seg's vertices put back on the linedef's line, which the floors follow.
	void WallEnds()
	{
		segEnds.resize(level.numsegs);
		for (int32_t i = 0; i < level.numsegs; i++)
		{
			const rt_seg_t &seg = level.segs[i];
			const rt_line_t &line = level.lines[seg.line];
			const P2 a = Vertex(line.v1), b = Vertex(line.v2);
			const P2 d = { b.x - a.x, b.y - a.y };
			const double len2 = d.x * d.x + d.y * d.y;
			auto onLine = [&](P2 v) -> P2 {
				if (len2 == 0)
					return v;
				const double t = ((v.x - a.x) * d.x + (v.y - a.y) * d.y) / len2;
				return { a.x + d.x * t, a.y + d.y * t };
			};
			segEnds[i] = { Weld(onLine(Vertex(seg.v1))), Weld(onLine(Vertex(seg.v2))) };
		}
	}

	static uint64_t CellKey(int64_t cx, int64_t cy)
	{
		return ((uint64_t)(uint32_t)(int32_t)cx << 32) | (uint32_t)(int32_t)cy;
	}

	void BuildGrid()
	{
		for (uint32_t i = 0; i < g.px.size(); i++)
			grid[CellKey((int64_t)std::floor(g.px[i] / kCell), (int64_t)std::floor(g.py[i] / kCell))].push_back(i);
	}

	// Points strictly inside the edge a->b, in order from a.
	void PointsOnEdge(uint32_t a, uint32_t b, std::vector<uint32_t> &out)
	{
		out.clear();
		const P2 pa = { g.px[a], g.py[a] }, pb = { g.px[b], g.py[b] };
		const P2 d = { pb.x - pa.x, pb.y - pa.y };
		const double len = std::sqrt(d.x * d.x + d.y * d.y);
		if (len < kOnEdge)
			return;

		// The cells along the edge and their neighbours.
		std::vector<uint64_t> cells;
		const int steps = (int)(len / (kCell / 2)) + 1;
		for (int i = 0; i <= steps; i++)
		{
			const double t = (double)i / steps;
			const int64_t cx = (int64_t)std::floor((pa.x + d.x * t) / kCell);
			const int64_t cy = (int64_t)std::floor((pa.y + d.y * t) / kCell);
			for (int64_t y = cy - 1; y <= cy + 1; y++)
				for (int64_t x = cx - 1; x <= cx + 1; x++)
					cells.push_back(CellKey(x, y));
		}
		std::sort(cells.begin(), cells.end());
		cells.erase(std::unique(cells.begin(), cells.end()), cells.end());

		std::vector<std::pair<double, uint32_t>> found;
		for (uint64_t key : cells)
		{
			const auto it = grid.find(key);
			if (it == grid.end())
				continue;
			for (uint32_t c : it->second)
			{
				if (c == a || c == b)
					continue;
				const P2 pc = { g.px[c] - pa.x, g.py[c] - pa.y };
				const double along = (pc.x * d.x + pc.y * d.y) / len;
				if (along <= kOnEdge || along >= len - kOnEdge)
					continue;
				if (std::fabs(Cross(d, pc)) / len < kOnEdge)
					found.push_back({ along, c });
			}
		}
		std::sort(found.begin(), found.end());
		for (const auto &f : found)
			out.push_back(f.second);
	}

	void InsertIntoPolygon(Polygon &p)
	{
		std::vector<uint32_t> result, on;
		const size_t n = p.points.size();
		for (size_t i = 0; i < n; i++)
		{
			const uint32_t a = p.points[i], b = p.points[(i + 1) % n];
			result.push_back(a);
			PointsOnEdge(a, b, on);
			result.insert(result.end(), on.begin(), on.end());
			g.insertedPoints += (uint32_t)on.size();
		}
		p.points = std::move(result);
	}

	uint32_t AddVertex(uint32_t point, uint32_t op, uint32_t a, uint32_t b, uint32_t c)
	{
		g.xy.push_back((float)g.px[point]);
		g.xy.push_back((float)g.py[point]);
		g.rules.push_back({ op, a, b, c });
		return (uint32_t)g.rules.size() - 1;
	}

	void AddTriangle(uint32_t a, uint32_t b, uint32_t c, uint32_t surface)
	{
		const bool masked = g.surfaces[surface].kind == RT_SURF_MASKED;
		std::vector<uint32_t> &indices = masked ? g.maskedIndices : g.indices;
		indices.insert(indices.end(), { a, b, c });
		(masked ? g.maskedTriSurface : g.triSurface).push_back(surface);
	}

	// A fan from a corner that turns, so collinear inserted points give no slivers at its apex.
	void EmitPolygon(const Polygon &p, uint32_t kind)
	{
		const size_t n = p.points.size();
		size_t apex = 0;
		for (size_t i = 0; i < n; i++)
		{
			const uint32_t a = p.points[(i + n - 1) % n], b = p.points[i], c = p.points[(i + 1) % n];
			const P2 ab = { g.px[b] - g.px[a], g.py[b] - g.py[a] };
			const P2 bc = { g.px[c] - g.px[b], g.py[c] - g.py[b] };
			if (Cross(ab, bc) > 1e-6)
			{
				apex = i;
				break;
			}
		}
		const uint32_t surface = (uint32_t)g.surfaces.size();
		g.surfaces.push_back({ kind, (uint32_t)p.subsector, (uint32_t)p.sector, 0 });
		const uint32_t op = kind == RT_SURF_FLOOR ? RT_RULE_FLOOR : RT_RULE_CEILING;
		std::vector<uint32_t> v(n);
		for (size_t i = 0; i < n; i++)
			v[i] = AddVertex(p.points[(apex + i) % n], op, p.sector, 0, 0);
		// Floors face up, ceilings down.
		for (size_t i = 1; i + 1 < n; i++)
			if (kind == RT_SURF_FLOOR)
				AddTriangle(v[0], v[i], v[i + 1], surface);
			else
				AddTriangle(v[0], v[i + 1], v[i], surface);
	}

	void EmitStrip(const std::vector<uint32_t> &columns, uint32_t kind, uint32_t seg,
		uint32_t front, uint32_t back, uint32_t side, uint32_t bottomOp, uint32_t topOp)
	{
		const uint32_t surface = (uint32_t)g.surfaces.size();
		g.surfaces.push_back({ kind, seg, front, back });
		uint32_t prevBottom = 0, prevTop = 0;
		for (size_t i = 0; i < columns.size(); i++)
		{
			const uint32_t bottom = AddVertex(columns[i], bottomOp, front, back, side);
			const uint32_t top = AddVertex(columns[i], topOp, front, back, side);
			if (i)
			{
				AddTriangle(prevBottom, bottom, top, surface);
				AddTriangle(prevBottom, top, prevTop, surface);
			}
			prevBottom = bottom;
			prevTop = top;
		}
	}

	void Emit()
	{
		for (const Polygon &p : g.polygons)
		{
			EmitPolygon(p, RT_SURF_FLOOR);
			EmitPolygon(p, RT_SURF_CEILING);
		}

		std::vector<uint32_t> columns, on;
		g.segs.resize(level.numsegs);
		for (int32_t i = 0; i < level.numsegs; i++)
		{
			const rt_seg_t &seg = level.segs[i];
			const rt_vertex_t &v1 = level.vertexes[seg.v1], &v2 = level.vertexes[seg.v2];
			g.segs[i] = { v1.x, v1.y, v2.x, v2.y, seg.angle, seg.offset, (uint32_t)seg.sidedef,
				(uint32_t)level.lines[seg.line].flags };

			const auto [a, b] = segEnds[i];
			if (a == b)
				continue;
			columns.assign(1, a);
			PointsOnEdge(a, b, on);
			columns.insert(columns.end(), on.begin(), on.end());
			columns.push_back(b);
			g.insertedPoints += (uint32_t)on.size();

			const uint32_t front = (uint32_t)seg.frontsector, side = (uint32_t)seg.sidedef;
			if (seg.backsector < 0)
			{
				EmitStrip(columns, RT_SURF_MID, i, front, 0, side, RT_RULE_FLOOR, RT_RULE_MID_TOP);
				continue;
			}
			const uint32_t back = (uint32_t)seg.backsector;
			EmitStrip(columns, RT_SURF_LOWER, i, front, back, side, RT_RULE_FLOOR, RT_RULE_LOWER_TOP);
			EmitStrip(columns, RT_SURF_UPPER, i, front, back, side, RT_RULE_UPPER_BOTTOM, RT_RULE_UPPER_TOP);
			if (level.midtextures && level.midtextures[side] != 0)
				EmitStrip(columns, RT_SURF_MASKED, i, front, back, side, RT_RULE_MASKED_BOTTOM, RT_RULE_MASKED_TOP);
		}
	}
};

}

void BuildLevelGeometry(const rt_level_t &level, LevelGeometry &geometry)
{
	geometry = LevelGeometry();
	Builder(level, geometry).Run();
}

}

using namespace rt;

namespace {

// 1 inside, -1 outside, 0 within the margin of an edge. Crossings, not half-planes: welding
// leaves the polygons convex only to within a grid step.
int Classify(const LevelGeometry &g, const Polygon &p, double x, double y, double margin)
{
	bool inside = false;
	const size_t n = p.points.size();
	for (size_t i = 0; i < n; i++)
	{
		const double ax = g.px[p.points[i]], ay = g.py[p.points[i]];
		const double bx = g.px[p.points[(i + 1) % n]], by = g.py[p.points[(i + 1) % n]];
		const double dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
		const double t = len2 > 0 ? std::clamp(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0) : 0;
		const double ex = ax + dx * t - x, ey = ay + dy * t - y;
		if (ex * ex + ey * ey <= margin * margin)
			return 0;
		if ((ay > y) != (by > y) && x < ax + (y - ay) * dx / dy)
			inside = !inside;
	}
	return inside ? 1 : -1;
}

// R_PointOnSide floors both products, so it can put a point up to 1/|d| in front of a short
// partition behind it: such points are judged by rounding, not by the polygons.
bool NearPartition(const rt_level_t &level, int32_t x, int32_t y)
{
	if (!level.numnodes)
		return false;
	int32_t node = level.numnodes - 1;
	while (!(node & RT_NODE_SUBSECTOR) && node < level.numnodes)
	{
		const rt_node_t &n = level.nodes[node];
		int side;
		if (!n.dx)
			side = x <= n.x ? n.dy > 0 : n.dy < 0;
		else if (!n.dy)
			side = y <= n.y ? n.dx < 0 : n.dx > 0;
		else
		{
			const int32_t dx = (int32_t)((uint32_t)x - (uint32_t)n.x), dy = (int32_t)((uint32_t)y - (uint32_t)n.y);
			const int64_t cross = (int64_t)(n.dy >> 16) * dx - (int64_t)dy * (n.dx >> 16);
			if (cross > -2 * 65536 && cross < 2 * 65536)
				return true;
			if ((n.dy ^ n.dx ^ dx ^ dy) & 0x80000000)
				side = ((n.dy ^ dx) & 0x80000000) ? 1 : 0;
			else
			{
				const int32_t left = (int32_t)(((int64_t)(n.dy >> 16) * dx) >> 16);
				const int32_t right = (int32_t)(((int64_t)dy * (n.dx >> 16)) >> 16);
				side = right < left ? 0 : 1;
			}
		}
		node = n.children[side];
	}
	return false;
}

}

int RT_CheckCoverage(const rt_level_t *level, int samples, int32_t (*locate)(int32_t x, int32_t y))
{
	const auto start = std::chrono::steady_clock::now();
	LevelGeometry g;
	BuildLevelGeometry(*level, g);

	// Polygons by the grid cells their boxes touch.
	constexpr double cell = 64;
	const int cols = (int)std::ceil((g.maxx - g.minx) / cell) + 1;
	const int rows = (int)std::ceil((g.maxy - g.miny) / cell) + 1;
	std::vector<std::vector<uint32_t>> cells((size_t)cols * rows);
	for (uint32_t i = 0; i < g.polygons.size(); i++)
	{
		double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
		for (uint32_t p : g.polygons[i].points)
		{
			x0 = std::min(x0, g.px[p]);
			y0 = std::min(y0, g.py[p]);
			x1 = std::max(x1, g.px[p]);
			y1 = std::max(y1, g.py[p]);
		}
		const int cx0 = std::max(0, (int)std::floor((x0 - g.minx) / cell));
		const int cy0 = std::max(0, (int)std::floor((y0 - g.miny) / cell));
		const int cx1 = std::min(cols - 1, (int)std::floor((x1 - g.minx) / cell));
		const int cy1 = std::min(rows - 1, (int)std::floor((y1 - g.miny) / cell));
		for (int cy = cy0; cy <= cy1; cy++)
			for (int cx = cx0; cx <= cx1; cx++)
				cells[(size_t)cy * cols + cx].push_back(i);
	}

	// Fixed-point points over the vertexes' box; a point is inside the playable area when it
	// lies in front of every seg line of the subsector the BSP puts it in.
	std::mt19937 rng(12345);
	const int32_t fx0 = (int32_t)(g.minx * 65536), fx1 = (int32_t)(g.maxx * 65536);
	const int32_t fy0 = (int32_t)(g.miny * 65536), fy1 = (int32_t)(g.maxy * 65536);
	std::uniform_int_distribution<int32_t> rx(fx0, fx1), ry(fy0, fy1);
	constexpr double margin = 1.0 / 64;

	uint32_t inside = 0, ok = 0, none = 0, several = 0, wrongSector = 0, voidPoints = 0, voidCovered = 0, nearEdge = 0;
	for (int i = 0; i < samples; i++)
	{
		const int32_t fx = rx(rng), fy = ry(rng);
		const int32_t s = locate(fx, fy);
		const rt_subsector_t &ss = level->subsectors[s];
		bool playable = true;
		for (int32_t k = 0; k < ss.numsegs && playable; k++)
		{
			const rt_seg_t &seg = level->segs[ss.firstseg + k];
			const rt_line_t &line = level->lines[seg.line];
			rt_vertex_t a = level->vertexes[line.v1], b = level->vertexes[line.v2];
			if (seg.side)
				std::swap(a, b);
			// Whole units times fixed point: exact in 64 bits.
			const int64_t dx = (b.x - a.x) >> 16, dy = (b.y - a.y) >> 16;
			const int64_t cross = dx * ((int64_t)fy - a.y) - dy * ((int64_t)fx - a.x);
			playable = cross <= 0;
		}

		const double x = fx / 65536.0, y = fy / 65536.0;
		const int cx = std::clamp((int)std::floor((x - g.minx) / cell), 0, cols - 1);
		const int cy = std::clamp((int)std::floor((y - g.miny) / cell), 0, rows - 1);
		int count = 0;
		bool near = false, sameSector = false;
		for (uint32_t pi : cells[(size_t)cy * cols + cx])
		{
			const int c = Classify(g, g.polygons[pi], x, y, margin);
			near |= c == 0;
			if (c > 0)
			{
				count++;
				sameSector = g.polygons[pi].sector == ss.sector;
			}
		}
		if (near || NearPartition(*level, fx, fy))
		{
			nearEdge++;
			continue;
		}
		if (playable)
		{
			inside++;
			if (count == 0)
				none++;
			else if (count > 1)
				several++;
			else if (!sameSector)
				wrongSector++;
			else
				ok++;
		}
		else
		{
			voidPoints++;
			voidCovered += count > 0;
		}
	}

	const bool pass = none == 0 && several == 0 && wrongSector == 0 && voidCovered == 0;
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	printf("RT coverage %-6s %s: %d points, %u inside: %u in one polygon of their sector, %u in none, "
		"%u in several, %u in another sector; %u in the void, %u of them covered; %u within 1/64 of an edge or in the rounding band of a partition "
		"(%zu polygons, %u empty subsectors, %u points inserted, %.0f ms)\n",
		level->name, pass ? "ok" : "FAILED", samples, inside, ok, none, several, wrongSector,
		voidPoints, voidCovered, nearEdge, g.polygons.size(), g.emptySubsectors, g.insertedPoints, ms);
	fflush(stdout);
	return pass;
}
