#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Check that a map's BSP puts every point of a sector into a subsector of that sector.

  check_map.py <wad> <map> [--points N] [--seed S] [--margin M]

Random points inside each sector (even-odd over the lines that have the sector on one side only,
at least --margin units from them) walk the nodes as R_PointInSubsector does, with r_main.c's
R_PointOnSide in fixed point (child 0 is the right, front side). The subsector's sector is that of
its first seg, as P_GroupLines takes it. Also checks the structure: node children in range, every
subsector with segs of one sector, REJECT long enough, every line in the blockmap block of its
midpoint. Exit code 1 on any mismatch or structural error.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wad as W  # noqa: E402


def i32(v):
    return (v + 0x80000000) % 0x100000000 - 0x80000000


def fixed_mul(a, b):
    return i32((a * b) >> 16)


def point_on_side(x, y, node):
    nx, ny, ndx, ndy = node.x << 16, node.y << 16, node.dx << 16, node.dy << 16
    if ndx == 0:
        return int(ndy > 0) if x <= nx else int(ndy < 0)
    if ndy == 0:
        return int(ndx < 0) if y <= ny else int(ndx > 0)
    dx, dy = i32(x - nx), i32(y - ny)
    if (ndy < 0) ^ (ndx < 0) ^ (dx < 0) ^ (dy < 0):
        return 1 if (ndy < 0) ^ (dx < 0) else 0
    left = fixed_mul(ndy >> 16, dx)
    right = fixed_mul(dy, ndx >> 16)
    return 0 if right < left else 1


def point_in_subsector(m, x, y):
    if not m.nodes:
        return 0
    n = len(m.nodes) - 1
    while not n & W.NF_SUBSECTOR:
        n = m.nodes[n].children[point_on_side(x, y, m.nodes[n])]
    return n & ~W.NF_SUBSECTOR


def seg_sector(m, seg):
    return m.line_sector(m.linedefs[seg.linedef], seg.side)


def sector_borders(m):
    """sector -> its border lines as ((x1, y1), (x2, y2)): lines with the sector on exactly one side."""
    borders = {}
    for line in m.linedefs:
        a, b = m.line_sector(line, 0), m.line_sector(line, 1)
        if a == b:
            continue
        ends = ((m.vertexes[line.v1].x, m.vertexes[line.v1].y), (m.vertexes[line.v2].x, m.vertexes[line.v2].y))
        for s in (a, b):
            if s is not None:
                borders.setdefault(s, []).append(ends)
    return borders


def inside(lines, px, py):
    result = False
    for (x1, y1), (x2, y2) in lines:
        if (y1 > py) != (y2 > py) and px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


def distance_to_lines(lines, px, py):
    best = float("inf")
    for (x1, y1), (x2, y2) in lines:
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        t = 0 if length2 == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length2))
        best = min(best, ((px - x1 - t * dx) ** 2 + (py - y1 - t * dy) ** 2) ** 0.5)
    return best


def structure(m):
    """Structural problems of the map, as text lines."""
    problems = []
    for k, node in enumerate(m.nodes):
        for child in node.children:
            limit = len(m.subsectors) if child & W.NF_SUBSECTOR else len(m.nodes)
            if (child & ~W.NF_SUBSECTOR) >= limit:
                problems.append(f"node {k}: child {child:#x} out of range")
    mixed = 0
    for k, ss in enumerate(m.subsectors):
        if ss.numsegs <= 0 or ss.firstseg + ss.numsegs > len(m.segs):
            problems.append(f"subsector {k}: segs {ss.firstseg}+{ss.numsegs} out of range")
            continue
        if len({seg_sector(m, m.segs[ss.firstseg + i]) for i in range(ss.numsegs)}) > 1:
            mixed += 1
    if mixed:
        problems.append(f"{mixed} subsectors with segs of more than one sector")
    need = (len(m.sectors) ** 2 + 7) // 8
    if len(m.reject) < need:
        problems.append(f"REJECT has {len(m.reject)} bytes, {need} needed")
    ox, oy, width, height, blocks = W.parse_blockmap(m.blockmap)
    for k, line in enumerate(m.linedefs):
        a, b = m.vertexes[line.v1], m.vertexes[line.v2]
        bx, by = ((a.x + b.x) // 2 - ox) // 128, ((a.y + b.y) // 2 - oy) // 128
        if not (0 <= bx < width and 0 <= by < height) or k not in blocks[by * width + bx]:
            problems.append(f"line {k} missing from the blockmap block of its midpoint")
    return problems


def check(m, points, margin, rng):
    """(points tested, sectors sampled, sectors too small, mismatches)"""
    borders = sector_borders(m)
    sectors_of_subsector = [seg_sector(m, m.segs[ss.firstseg]) for ss in m.subsectors]
    tested, sampled, small, mismatches = 0, 0, [], []
    for s in range(len(m.sectors)):
        lines = borders.get(s, [])
        if not lines:
            small.append(s)
            continue
        xs = [p[0] for line in lines for p in line]
        ys = [p[1] for line in lines for p in line]
        found = 0
        for _ in range(points * 200):
            if found == points:
                break
            px, py = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
            if not inside(lines, px, py) or distance_to_lines(lines, px, py) < margin:
                continue
            found += 1
            got = sectors_of_subsector[point_in_subsector(m, round(px * 65536), round(py * 65536))]
            if got != s:
                mismatches.append((s, got, round(px, 2), round(py, 2)))
        tested += found
        if found:
            sampled += 1
        else:
            small.append(s)
    return tested, sampled, small, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wad")
    parser.add_argument("map", nargs="+", help="map names, e.g. E1M1 MAP15")
    parser.add_argument("--points", type=int, default=20, help="points per sector (20)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--margin", type=float, default=2.0, help="keep points this far from the sector's lines (2)")
    args = parser.parse_args()
    wad = W.Wad.read(args.wad)
    failed = False
    for name in args.map:
        m = wad.read_map(name.upper())
        problems = structure(m)
        tested, sampled, small, mismatches = check(m, args.points, args.margin, random.Random(args.seed))
        print(f"{name.upper()}: {len(m.sectors)} sectors ({sampled} sampled, {len(small)} without points), "
              f"{tested} points, {len(mismatches)} mismatches; {len(m.subsectors)} subsectors, "
              f"{len(m.nodes)} nodes; {len(problems)} structural problems")
        for p in problems[:10]:
            print(f"  {p}")
        if small:
            print(f"  without points: sectors {' '.join(map(str, small[:20]))}{' ...' if len(small) > 20 else ''}")
        for s, got, px, py in mismatches[:10]:
            print(f"  ({px}, {py}) in sector {s} walks to a subsector of sector {got}")
        failed |= bool(problems or mismatches)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
