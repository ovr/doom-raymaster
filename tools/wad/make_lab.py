#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Build "the lab": a DOOM2 PWAD whose MAP01 holds one test room per lighting situation, and the zoo:
rows of every kind of thing to judge how things are drawn.

The rooms hang off a hub (the player start) by short corridors. The layout is painted from
axis-aligned rectangles; recursive guillotine cuts split it into cells of one sector each, so the
cuts are the BSP: NODES from the cut lines, one subsector per cell, SEGS from the line pieces on
each cell's border. A node whose child is void (solid) is replaced by its other child.

  make_lab.py <out.wad>                  the lab
  make_lab.py <out.wad> --start ROOM     the player starts at that room's viewpoint instead
  make_lab.py --scenes                   the lab lines of tools/scenes/scenes.txt
  make_lab.py --rooms                    the rooms, their rectangles and viewpoints

Texture and flat names are checked against --iwad (default: DOOM2.WAD of the Steam BFG Edition).
"""

import argparse
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wad as W  # noqa: E402

DEFAULT_IWAD = r"C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads\DOOM2.WAD"

SECTORS = {}


def sector(key, floor, ceil, fpic, cpic, light, wall, special=0, tag=0, inner=False, riser=None, drop=None,
           own_lower=None, wall_flags=0):
    """riser and drop: the lower and upper texture a neighbour's sidedef shows of this sector's step;
    own_lower overrides the lower texture of this sector's own sidedefs."""
    SECTORS[key] = dict(floor=floor, ceil=ceil, fpic=fpic, cpic=cpic, light=light, wall=wall, special=special,
                        tag=tag, inner=inner, riser=riser, drop=drop, own_lower=own_lower, wall_flags=wall_flags)


# "inner" sectors take the back side of their lines: doors, lifts and pools are entered from outside
sector("hub", 0, 160, "FLOOR4_8", "CEIL3_5", 176, "STARTAN3")
sector("corridor", 0, 128, "FLOOR0_6", "CEIL3_5", 160, "STARTAN3")
sector("white", 0, 128, "FLAT19", "FLAT19", 224, "GRAY1")
sector("white_panel", 32, 96, "FLAT19", "FLAT19", 224, "GRAY1", inner=True)
sector("court", 0, 144, "GRASS1", "F_SKY1", 208, "STONE2")
sector("court_wall", 40, 144, "FLAT1", "F_SKY1", 208, "BRICK7", inner=True, riser="BRICK7")
sector("c_mech", 0, 128, "FLOOR0_6", "CEIL3_5", 160, "STARTAN3")
sector("door", 0, 0, "FLAT20", "FLAT20", 160, "DOORTRAK", inner=True, drop="BIGDOOR2", wall_flags=W.ML_DONTPEGBOTTOM)
sector("mech", 0, 192, "MFLR8_1", "CEIL3_5", 160, "STARG3")
sector("ledge", 96, 192, "MFLR8_1", "CEIL3_5", 160, "STARG3", riser="SUPPORT3")
sector("lift", 96, 192, "FLAT20", "CEIL3_5", 160, "STARG3", tag=2, inner=True, riser="PLAT1")
sector("crusher", 0, 128, "MFLR8_1", "CEIL5_2", 160, "STARG3", tag=3, inner=True, drop="METAL")
sector("lights", 0, 128, "FLOOR0_6", "FLAT19", 128, "GRAY5")
LIGHT_SPECIALS = (1, 2, 3, 8, 12, 13)
for _special in LIGHT_SPECIALS:
    sector(f"light{_special}", 0, 128, "FLOOR0_6", "FLAT19", 255, "GRAY5", special=_special, inner=True)
sector("water", 0, 160, "FLAT5_4", "CEIL5_1", 144, "STONE2")
sector("deep", -24, 160, "FWATER1", "CEIL5_1", 144, "STONE2", inner=True, own_lower="-")
sector("torches", 0, 128, "FLAT5", "CEIL5_1", 64, "BIGBRIK1")
sector("grates", 0, 160, "FLAT1", "CEIL3_5", 176, "STARTAN3")
sector("cage1", 0, 160, "FLAT20", "CEIL3_5", 176, "STARTAN3", inner=True)
sector("cage2", 0, 160, "FLAT20", "CEIL3_5", 176, "STARTAN3", inner=True)
sector("nukeroom", 0, 160, "FLOOR0_6", "CEIL3_5", 160, "BROWN1")
sector("nukage", -16, 160, "NUKAGE1", "CEIL3_5", 160, "BROWN1", inner=True, own_lower="NUKEDGE1")
sector("zoo", 0, 256, "FLAT19", "F_SKY1", 208, "GRAY1")
sector("zoo_dark", 0, 160, "FLAT19", "CEIL5_1", 96, "GRAY1", inner=True)


@dataclass
class Room:
    name: str
    rect: tuple
    view: tuple     # x, y, angle in degrees (0 east, counter-clockwise)[, feet z, pitch up positive]
    what: str
    captures: str = "tic:35,tic:70"


# The zoo: a sky hall north of the courtyard with rows of things facing south, centred on x = ZOO_X. Each
# row's camera stands its distance south of it, with the row before at its back. An island to orbit in
# the east, a dark bay with a torch and a lamp in the west. (name, spacing, camera distance, pitch, doomednums)
ZOO_X = 192
ZOO_ROWS = [
    ("props", 56, 448, -6, (2028, 85, 86, 35, 34, 46, 44, 45, 57, 2035, 70, 48, 30, 32, 36, 37, 41, 42, 43, 47)),
    ("health", 40, 224, -12, (2012, 2011, 2014, 2015, 2018, 2019, 8, 5, 6, 13, 40, 39, 38)),
    ("ammo", 48, 224, -12, (2007, 2048, 2008, 2049, 2010, 2046, 2047, 17)),
    ("power", 56, 352, -10, (2013, 83, 2022, 2023, 2024, 2025, 2026, 2045, 2005, 2001, 82, 2002, 2003, 2004, 2006)),
    ("dead", 72, 320, -12, (15, 18, 19, 20, 21, 22, 10, 12, 24)),
    ("gore", 72, 320, -8, (25, 26, 27, 28, 29, 79, 80, 81)),
    ("monsters", 96, 448, -6, (3004, 9, 65, 84, 3001, 3002, 58, 3006, 3005, 71, 66)),
    # knight, baron, arch-vile, mancubus, arachnotron, cyberdemon, spider: x offsets by their radii
    ("big", ((-512, 69), (-416, 3003), (-320, 64), (-192, 67), (-16, 68), (152, 16), (400, 7)), 512, 0, None),
]


def zoo_layout():
    """The rows' y and things' x, the cameras, and the hall that holds them."""
    rows, y = [], 1088
    for name, spacing, distance, pitch, types in ZOO_ROWS:
        y += distance + 64
        if types is None:
            placed = [(ZOO_X + dx, t) for dx, t in spacing]
        else:
            placed = [(ZOO_X + spacing * (i - (len(types) - 1) / 2), t) for i, t in enumerate(types)]
        rows.append((name, y, [(round(x), t) for x, t in placed], (ZOO_X, y - distance, 90, 0, pitch)))
    return rows, (-512, 1088, 1536, y + 192)


ZOO_LAYOUT, ZOO_HALL = zoo_layout()
ZOO_ISLAND = (1216, 1600)
ZOO_ORBIT_RADIUS = 160
ZOO_BAY = (-896, 1408, -640, 1792)


def zoo_rooms():
    rooms = [Room(f"zoo-{name}", ZOO_HALL, view, f"the zoo's row of {name}") for name, _, _, view in ZOO_LAYOUT]
    rooms.append(Room("zoo-island", ZOO_HALL, (ZOO_ISLAND[0], ZOO_ISLAND[1] - ZOO_ORBIT_RADIUS, 90, 0, -10),
                      "the island the orbit scripts circle: barrel, imp, column lamp, medikit, soulsphere"))
    rooms.append(Room("zoo-dark", ZOO_BAY, (-720, 1456, 110), "dark bay: a torch and a lamp light a barrel and an "
                      "imp against the north wall"))
    return rooms


ROOMS = [
    Room("hub", (-256, -256, 256, 256), (0, -160, 90), "the hub with the player start, candelabra and column lamp"),
    Room("white", (-352, 384, -32, 832), (-192, 432, 90), "white room, one LITE3 light panel in the north wall"),
    Room("courtyard", (32, 384, 704, 960), (96, 448, 45), "open sky, a low wall and a pillar"),
    Room("mech", (384, 32, 832, 352), (416, 64, 45), "door (DR) in its corridor, a lift (SR 62) and a crusher (WR 73)"),
    Room("lights", (384, -704, 1024, -32), (704, -288, 270), "six alcoves with sector specials 1 2 3 8 12 13",
         ",".join(f"tic:{t}" for t in range(35, 71, 5))),
    Room("water", (32, -960, 352, -384), (192, -424, 270), "deep water: a pool without lower textures"),
    Room("torches", (-288, -1152, -32, -384), (-160, -416, 270), "dark hall of red, blue and green torches"),
    Room("grates", (-1088, -352, -384, -32), (-432, -176, 180), "two cages of MIDGRATE and MIDBARS1"),
    Room("nukage", (-1024, 32, -384, 704), (-448, 352, 180), "scrolling west wall (48) and a NUKAGE1 pool"),
] + zoo_rooms()


def paint_layout():
    """(x0, y0, x1, y1, sector) rectangles, later ones over earlier ones; None is solid."""
    p = []

    def paint(x0, y0, x1, y1, key):
        p.append((x0, y0, x1, y1, key))

    paint(-256, -256, 256, 256, "hub")
    paint(-224, 256, -96, 384, "corridor")
    paint(-352, 384, -32, 832, "white")
    paint(-224, 832, -160, 840, "white_panel")
    paint(96, 256, 224, 384, "corridor")
    paint(32, 384, 704, 960, "court")
    paint(160, 640, 480, 672, "court_wall")
    paint(544, 768, 608, 832, None)
    paint(256, 96, 384, 224, "c_mech")
    paint(320, 96, 336, 224, "door")
    paint(384, 32, 832, 352, "mech")
    paint(704, 32, 832, 352, "ledge")
    paint(640, 160, 704, 224, "lift")
    paint(432, 224, 560, 352, "crusher")
    paint(256, -224, 384, -96, "corridor")
    paint(384, -576, 1024, -32, "lights")
    for i, special in enumerate(LIGHT_SPECIALS):
        paint(400 + 104 * i, -704, 488 + 104 * i, -576, f"light{special}")
    paint(96, -384, 224, -256, "corridor")
    paint(32, -960, 352, -384, "water")
    paint(96, -832, 288, -576, "deep")
    paint(-224, -384, -96, -256, "corridor")
    paint(-288, -1152, -32, -384, "torches")
    paint(-384, -224, -256, -96, "corridor")
    paint(-1088, -352, -384, -32, "grates")
    paint(-928, -192, -800, -64, "cage1")
    paint(-704, -320, -576, -192, "cage2")
    paint(-384, 96, -256, 224, "corridor")
    paint(-1024, 32, -384, 704, "nukeroom")
    paint(-896, 224, -640, 480, "nukage")
    paint(320, 960, 448, 1088, "corridor")
    paint(*ZOO_HALL, "zoo")
    paint(*ZOO_BAY, "zoo_dark")
    paint(-640, 1568, -512, 1632, "zoo_dark")
    return p


@dataclass
class Rule:
    """Line properties for the lines between sectors a and b (b None: a wall), optionally only within seg."""
    a: str
    b: str
    seg: tuple = None
    special: int = 0
    tag: int = 0
    flags: int = 0
    side_a: dict = None   # sidedef fields of a's side and of b's
    side_b: dict = None


GRATE_FLAGS = W.ML_BLOCKING | W.ML_DONTPEGBOTTOM
RULES = [
    Rule("c_mech", "door", special=1, side_a=dict(xoff=0)),
    Rule("mech", "lift", special=62, tag=2),
    Rule("ledge", "lift", special=88, tag=2),
    Rule("mech", "crusher", seg=(432, 224, 560, 224), special=73, tag=3),
    Rule("water", "deep", side_a=dict(lower="-")),
    Rule("grates", "cage1", flags=GRATE_FLAGS, side_a=dict(mid="MIDGRATE"), side_b=dict(mid="MIDGRATE")),
    Rule("grates", "cage2", flags=GRATE_FLAGS, side_a=dict(mid="MIDBARS1"), side_b=dict(mid="MIDBARS1")),
    Rule("white_panel", None, seg=(-224, 840, -160, 840), side_a=dict(mid="LITE3")),
    # 128 tall: a shorter texture on a taller wall reads past its columns (tutti-frutti), which varies run to run
    Rule("nukeroom", None, seg=(-1024, 32, -1024, 704), special=48, side_a=dict(mid="MARBFACE")),
]

SKILLS = 7          # easy, medium and hard
DEAF = 8
THINGS = [
    (0, -160, 90, 1, SKILLS),                                         # player 1 start
    (-64, 96, 90, 35, SKILLS), (64, 96, 90, 2028, SKILLS),            # candelabra, column lamp
    (200, -200, 0, 2035, SKILLS), (224, -168, 0, 2035, SKILLS), (-208, 200, 0, 2035, SKILLS),
    (-96, 704, 90, 3001, SKILLS | DEAF),                              # imp facing away, white room
    (624, 512, 0, 3001, SKILLS | DEAF), (256, 832, 0, 2028, SKILLS),  # courtyard
    (-640, -256, 180, 3001, SKILLS | DEAF), (-864, -128, 0, 2035, SKILLS),   # in the cages
    (192, -736, 0, 2035, SKILLS),                                     # sunk in the deep water
    (-264, -512, 0, 46, SKILLS), (-56, -512, 0, 57, SKILLS),          # red torches, tall and short
    (-264, -672, 0, 44, SKILLS), (-56, -672, 0, 55, SKILLS),          # blue
    (-264, -832, 0, 45, SKILLS), (-56, -832, 0, 56, SKILLS),          # green
    (-264, -992, 0, 57, SKILLS), (-56, -992, 0, 46, SKILLS),
    (-160, -752, 0, 2035, SKILLS), (-128, -1072, 0, 2035, SKILLS), (-200, -1104, 0, 2035, SKILLS),
    (768, 96, 0, 2035, SKILLS),                                       # on the ledge
]


def zoo_things():
    things = [(x, y, 270, t, SKILLS | DEAF) for _, y, placed, _ in ZOO_LAYOUT for x, t in placed]
    cx, cy = ZOO_ISLAND
    things += [(cx - 40, cy, 0, 2035, SKILLS), (cx + 40, cy + 16, 270, 3001, SKILLS | DEAF),
               (cx, cy + 64, 0, 2028, SKILLS), (cx + 8, cy - 56, 0, 2012, SKILLS), (cx - 48, cy - 64, 0, 2013, SKILLS)]
    things += [(-830, 1530, 0, 46, SKILLS), (-864, 1440, 0, 2028, SKILLS),     # the bay's torch and lamp
               (-690, 1630, 0, 2035, SKILLS), (-760, 1650, 270, 3001, SKILLS | DEAF)]
    return things


THINGS += zoo_things()


@dataclass
class Leaf:
    x0: int
    y0: int
    x1: int
    y1: int
    key: str
    index: int = -1


@dataclass
class Cut:
    axis: str    # "x": the vertical line x = at; "y": the horizontal line y = at
    at: int
    rect: tuple
    lo: object   # west or south
    hi: object   # east or north


def guillotine(paints):
    xs = sorted({p[0] for p in paints} | {p[2] for p in paints})
    ys = sorted({p[1] for p in paints} | {p[3] for p in paints})
    xi, yi = {x: i for i, x in enumerate(xs)}, {y: j for j, y in enumerate(ys)}
    grid = [[None] * (len(ys) - 1) for _ in range(len(xs) - 1)]
    for x0, y0, x1, y1, key in paints:
        for i in range(xi[x0], xi[x1]):
            for j in range(yi[y0], yi[y1]):
                grid[i][j] = key
    leaves = []

    def score(pairs, coords, at, lo, hi):
        # the share of the cut's open length that is a border, then the border's length, then balance
        border = opened = 0
        for k, (a, b) in pairs:
            length = coords[k + 1] - coords[k]
            border += length if a != b else 0
            opened += length if a is not None or b is not None else 0
        return (border / opened, border, -abs((lo + hi) / 2 - at)) if border else None

    def split(i0, i1, j0, j1):
        labels = {grid[i][j] for i in range(i0, i1) for j in range(j0, j1)}
        rect = (xs[i0], ys[j0], xs[i1], ys[j1])
        if len(labels) == 1:
            leaf = Leaf(*rect, labels.pop())
            leaves.append(leaf)
            return leaf
        cuts = [(score([(j, (grid[i - 1][j], grid[i][j])) for j in range(j0, j1)], ys, xs[i], xs[i0], xs[i1]), "x", i)
                for i in range(i0 + 1, i1)]
        cuts += [(score([(i, (grid[i][j - 1], grid[i][j])) for i in range(i0, i1)], xs, ys[j], ys[j0], ys[j1]), "y", j)
                 for j in range(j0 + 1, j1)]
        _, axis, k = max(c for c in cuts if c[0])
        if axis == "x":
            return Cut("x", xs[k], rect, split(i0, k, j0, j1), split(k, i1, j0, j1))
        return Cut("y", ys[k], rect, split(i0, i1, j0, k), split(i0, i1, k, j1))

    root = split(0, len(xs) - 1, 0, len(ys) - 1)
    return root, leaves, (xs[0], ys[0], xs[-1], ys[-1])


def collapse(t):
    """Drop void leaves: a node with one void child becomes its other child."""
    if isinstance(t, Leaf):
        return None if t.key is None else t
    t.lo, t.hi = collapse(t.lo), collapse(t.hi)
    if t.lo is None or t.hi is None:
        return t.lo or t.hi
    return t


def border_pieces(leaves, bounds):
    """(axis, at, t0, t1, lo leaf or None, hi leaf or None) for every shared edge and the map's outline."""
    by_x0, by_y0 = defaultdict(list), defaultdict(list)
    for leaf in leaves:
        by_x0[leaf.x0].append(leaf)
        by_y0[leaf.y0].append(leaf)
    pieces = []
    for a in leaves:
        for b in by_x0[a.x1]:
            if b.y0 < a.y1 and b.y1 > a.y0:
                pieces.append(("x", a.x1, max(a.y0, b.y0), min(a.y1, b.y1), a, b))
        for b in by_y0[a.y1]:
            if b.x0 < a.x1 and b.x1 > a.x0:
                pieces.append(("y", a.y1, max(a.x0, b.x0), min(a.x1, b.x1), a, b))
        if a.x0 == bounds[0]:
            pieces.append(("x", a.x0, a.y0, a.y1, None, a))
        if a.x1 == bounds[2]:
            pieces.append(("x", a.x1, a.y0, a.y1, a, None))
        if a.y0 == bounds[1]:
            pieces.append(("y", a.y0, a.x0, a.x1, None, a))
        if a.y1 == bounds[3]:
            pieces.append(("y", a.y1, a.x0, a.x1, a, None))
    return pieces


def key_of(leaf):
    return leaf.key if leaf is not None else None


def rule_on_line(rule, axis, at, t0, t1):
    if rule.seg is None:
        return True
    x0, y0, x1, y1 = rule.seg
    if axis == "x":
        return x0 == x1 == at and min(y0, y1) <= t0 and t1 <= max(y0, y1)
    return y0 == y1 == at and min(x0, x1) <= t0 and t1 <= max(x0, x1)


def rules_for(lo_key, hi_key, axis, at, t0, t1):
    """The rules of a line, each with the side ("lo" or "hi") its rule.a names."""
    out = []
    for rule in RULES:
        for side, a, b in (("lo", lo_key, hi_key), ("hi", hi_key, lo_key)):
            if rule.a == a and rule.b == b and rule_on_line(rule, axis, at, t0, t1):
                out.append((rule, side))
    return out


def build_map(things):
    root, leaves, bounds = guillotine(paint_layout())
    pieces = border_pieces(leaves, bounds)

    # a piece is a line unless both sides are the same sector; a cell left without any line gets one
    kept = [p for p in pieces if key_of(p[4]) != key_of(p[5])]
    touched = {id(leaf) for p in kept for leaf in p[4:6] if leaf is not None}
    for leaf in leaves:
        if leaf.key is not None and id(leaf) not in touched:
            same = [p for p in pieces if leaf in p[4:6] and key_of(p[4]) == key_of(p[5])]
            p = max(same, key=lambda q: q[3] - q[2])
            kept.append(p)
            touched |= {id(p[4]), id(p[5])}

    # merge collinear pieces with the same sectors into linedefs; rule segments end a line
    splits = defaultdict(set)
    for rule in RULES:
        if rule.seg:
            x0, y0, x1, y1 = rule.seg
            if x0 == x1:
                splits[("x", x0)] |= {y0, y1}
            else:
                splits[("y", y0)] |= {x0, x1}
    lines = []
    by_line = defaultdict(list)
    for p in kept:
        by_line[(p[0], p[1])].append(p)
    for (axis, at), group in sorted(by_line.items()):
        group.sort(key=lambda p: p[2])
        for p in group:
            last = lines[-1] if lines else None
            if (last and last["axis"] == axis and last["at"] == at and last["t1"] == p[2]
                    and (last["lo"], last["hi"]) == (key_of(p[4]), key_of(p[5])) and p[2] not in splits[(axis, at)]):
                last["t1"] = p[3]
                last["pieces"].append(p)
            else:
                lines.append(dict(axis=axis, at=at, t0=p[2], t1=p[3], lo=key_of(p[4]), hi=key_of(p[5]), pieces=[p]))

    vertex_index = {}

    def vertex(x, y):
        return vertex_index.setdefault((x, y), len(vertex_index))

    linedefs, sidedefs, sector_ids = [], [], {key: n for n, key in enumerate(SECTORS)}
    for n, line in enumerate(lines):
        lo, hi, axis, at, t0, t1 = line["lo"], line["hi"], line["axis"], line["at"], line["t0"], line["t1"]
        rules = rules_for(lo, hi, axis, at, t0, t1)
        if lo is None:
            front = "hi"
        elif hi is None:
            front = "lo"
        elif SECTORS[lo]["inner"] != SECTORS[hi]["inner"]:
            front = "hi" if SECTORS[lo]["inner"] else "lo"
        else:
            front = "lo"
        line["front"] = front
        # the front sector is on the right of v1 -> v2
        if axis == "x":
            ends = ((at, t0), (at, t1)) if front == "hi" else ((at, t1), (at, t0))
        else:
            ends = ((t0, at), (t1, at)) if front == "lo" else ((t1, at), (t0, at))
        line["v1"], line["v2"] = ends
        two_sided = lo is not None and hi is not None
        special = tag = 0
        flags = W.ML_TWOSIDED if two_sided else W.ML_BLOCKING | SECTORS[lo or hi]["wall_flags"]
        side_keys = [lo if front == "lo" else hi] + ([hi if front == "lo" else lo] if two_sided else [])
        sides = []
        for s, key in enumerate(side_keys):
            sec = SECTORS[key]
            start, end = (ends[0], ends[1]) if s == 0 else (ends[1], ends[0])
            direction = (end[0] - start[0]) + (end[1] - start[1])
            along = start[0] if start[1] == end[1] else start[1]
            # world-aligned: u is the coordinate along the wall, so pieces of one wall join seamlessly
            fields = dict(xoff=along if direction > 0 else -along, yoff=0, upper="-", lower="-", mid=sec["wall"])
            if two_sided:
                other = SECTORS[side_keys[1 - s]]
                fields.update(mid="-", upper=other["drop"] or sec["wall"],
                              lower=sec["own_lower"] or other["riser"] or sec["wall"])
            sides.append(fields)
        for rule, a_side in rules:
            special, tag, flags = rule.special or special, rule.tag or tag, flags | rule.flags
            for fields, owner in ((rule.side_a, a_side), (rule.side_b, "hi" if a_side == "lo" else "lo")):
                if fields:
                    sides[0 if owner == front else 1].update(fields)
        side_numbers = []
        for s, key in enumerate(side_keys):
            f = sides[s]
            side_numbers.append(len(sidedefs))
            sidedefs.append(W.Sidedef(f["xoff"], f["yoff"], f["upper"], f["lower"], f["mid"], sector_ids[key]))
        linedefs.append(W.Linedef(vertex(*ends[0]), vertex(*ends[1]), flags, special, tag, side_numbers[0],
                                  side_numbers[1] if two_sided else W.NO_SIDE))

    # segs: each cell's share of each line on its border, with the cell on the seg's right
    line_of_piece = {}
    for n, line in enumerate(lines):
        for p in line["pieces"]:
            line_of_piece[id(p)] = n
    cell_segs = defaultdict(dict)   # leaf id -> line number -> [t0, t1, which side of the line the leaf is]
    for p in kept:
        n = line_of_piece[id(p)]
        for which, leaf in (("lo", p[4]), ("hi", p[5])):
            if leaf is None:
                continue
            span = cell_segs[id(leaf)].setdefault(n, [p[2], p[3], which])
            span[0], span[1] = min(span[0], p[2]), max(span[1], p[3])

    tree = collapse(root)
    segs, subsectors, nodes = [], [], []
    angles = {("x", "lo"): -16384, ("x", "hi"): 16384, ("y", "lo"): 0, ("y", "hi"): -32768}

    def emit_leaf(leaf):
        first = len(segs)
        cx, cy = (leaf.x0 + leaf.x1) / 2, (leaf.y0 + leaf.y1) / 2
        out = []
        for n, (t0, t1, which) in cell_segs[id(leaf)].items():
            line = lines[n]
            axis, at = line["axis"], line["at"]
            if axis == "x":
                a, b = ((at, t1), (at, t0)) if which == "lo" else ((at, t0), (at, t1))
            else:
                a, b = ((t0, at), (t1, at)) if which == "lo" else ((t1, at), (t0, at))
            side = 0 if which == line["front"] else 1
            start = line["v1"] if side == 0 else line["v2"]
            offset = abs(a[0] - start[0]) + abs(a[1] - start[1])
            order = math.atan2((a[1] + b[1]) / 2 - cy, (a[0] + b[0]) / 2 - cx)
            out.append((-order, W.Seg(vertex(*a), vertex(*b), angles[(axis, which)], n, side, offset)))
        segs.extend(s for _, s in sorted(out, key=lambda o: o[0]))
        subsectors.append(W.Subsector(len(segs) - first, first))
        return W.NF_SUBSECTOR | (len(subsectors) - 1), (leaf.y1, leaf.y0, leaf.x0, leaf.x1)

    def emit(t):
        if isinstance(t, Leaf):
            return emit_leaf(t)
        lo_ref, lo_box = emit(t.lo)
        hi_ref, hi_box = emit(t.hi)
        x0, y0, x1, y1 = t.rect
        if t.axis == "x":   # pointing north: the east (hi) side is the front
            node = W.Node(t.at, y0, 0, y1 - y0, (hi_box, lo_box), (hi_ref, lo_ref))
        else:               # pointing east: the south (lo) side is the front
            node = W.Node(x0, t.at, x1 - x0, 0, (lo_box, hi_box), (lo_ref, hi_ref))
        nodes.append(node)
        box = (max(lo_box[0], hi_box[0]), min(lo_box[1], hi_box[1]), min(lo_box[2], hi_box[2]),
               max(lo_box[3], hi_box[3]))
        return len(nodes) - 1, box

    emit(tree)
    vertexes = [W.Vertex(x, y) for (x, y), _ in sorted(vertex_index.items(), key=lambda kv: kv[1])]
    sectors = [W.Sector(s["floor"], s["ceil"], s["fpic"], s["cpic"], s["light"], s["special"], s["tag"])
               for s in SECTORS.values()]
    reject = bytes((len(sectors) ** 2 + 7) // 8)
    blockmap = W.build_blockmap(vertexes, linedefs)
    things = [W.Thing(*t) for t in things]
    return W.Map(things, linedefs, sidedefs, vertexes, segs, subsectors, nodes, sectors, reject, blockmap)


def used_names():
    textures = {s[k] for s in SECTORS.values() for k in ("wall", "riser", "drop", "own_lower") if s[k]}
    textures |= {v for r in RULES for f in (r.side_a, r.side_b) if f for k, v in f.items() if k in ("upper", "lower", "mid")}
    flats = {s[k] for s in SECTORS.values() for k in ("fpic", "cpic")}
    return textures - {"-"}, flats


def scene_lines():
    return [f"lab-{r.name:<13}| doom2 | -file {{lab}} -warp 1 -camera {' '.join(str(v) for v in r.view)} "
            f"-notarget -skill 3 -screenblocks 11 | {r.captures}" for r in ROOMS]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?", help="the PWAD to write")
    parser.add_argument("--start", choices=[r.name for r in ROOMS], help="put the player start at this room's view")
    parser.add_argument("--iwad", default=DEFAULT_IWAD, help="check texture and flat names against this IWAD")
    parser.add_argument("--scenes", action="store_true", help="print the lab lines for scenes.txt")
    parser.add_argument("--rooms", action="store_true", help="print the rooms")
    args = parser.parse_args()
    if args.scenes:
        print("\n".join(scene_lines()))
        return 0
    if args.rooms:
        for r in ROOMS:
            print(f"{r.name:10} rect {r.rect}  view {r.view}  {r.what}")
        return 0
    if not args.out:
        parser.error("give the output WAD")
    if args.iwad and os.path.exists(args.iwad):
        iwad = W.Wad.read(args.iwad)
        textures, flats = used_names()
        missing = sorted((textures - set(iwad.texture_names())) | (flats - set(iwad.flat_names())))
        if missing:
            print(f"not in {args.iwad}: {' '.join(missing)}", file=sys.stderr)
            return 1
    things = list(THINGS)
    if args.start:
        x, y, angle = next(r.view for r in ROOMS if r.name == args.start)[:3]
        things[0] = (x, y, angle, 1, SKILLS)
    m = build_map(things)
    out = W.Wad("PWAD")
    out.add_map("MAP01", m)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.write(args.out)
    print(f"{args.out}: MAP01 with {len(m.sectors)} sectors, {len(m.linedefs)} lines, {len(m.segs)} segs, "
          f"{len(m.subsectors)} subsectors, {len(m.nodes)} nodes, {len(m.things)} things")
    return 0


if __name__ == "__main__":
    sys.exit(main())
