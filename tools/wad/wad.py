#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Read and write WAD files and the lumps of vanilla DOOM maps (standard library only).

  wad.py lumps <wad>                     the directory: index, name, size
  wad.py maps <wad>                      map names with their counts of things, lines, sectors, ...
  wad.py textures <wad> | flats <wad>    the wall texture and flat names
  wad.py has <wad> NAME...               which names are wall textures, flats or neither (exit 1 if any is neither)
  wad.py demos <wad>                     the demo lumps: version, skill, episode, map and length in tics
  wad.py show <wad> NAME <out.png>       a wall texture or flat through PLAYPAL (needs PIL)
"""

import struct
import sys
from dataclasses import dataclass, astuple

MAP_LUMPS = ("THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SEGS", "SSECTORS", "NODES", "SECTORS",
             "REJECT", "BLOCKMAP")
NF_SUBSECTOR = 0x8000
NO_SIDE = -1

ML_BLOCKING, ML_BLOCKMONSTERS, ML_TWOSIDED, ML_DONTPEGTOP, ML_DONTPEGBOTTOM = 1, 2, 4, 8, 16
BOXTOP, BOXBOTTOM, BOXLEFT, BOXRIGHT = 0, 1, 2, 3


def name8(text):
    return text.upper().encode("ascii")[:8].ljust(8, b"\0")


def unname(raw):
    return raw.split(b"\0", 1)[0].decode("ascii", "replace").upper()


@dataclass
class Thing:
    x: int
    y: int
    angle: int
    type: int
    flags: int
    FMT = "<hhhhh"


@dataclass
class Linedef:
    v1: int
    v2: int
    flags: int
    special: int
    tag: int
    front: int
    back: int = NO_SIDE
    FMT = "<hhhhhhh"


@dataclass
class Sidedef:
    xoff: int
    yoff: int
    upper: str
    lower: str
    mid: str
    sector: int
    FMT = "<hh8s8s8sh"


@dataclass
class Vertex:
    x: int
    y: int
    FMT = "<hh"


@dataclass
class Seg:
    v1: int
    v2: int
    angle: int
    linedef: int
    side: int
    offset: int
    FMT = "<hhhhhh"


@dataclass
class Subsector:
    numsegs: int
    firstseg: int
    FMT = "<hh"


@dataclass
class Node:
    x: int
    y: int
    dx: int
    dy: int
    bbox: tuple       # (right child box, left child box), each (top, bottom, left, right)
    children: tuple   # (right/front, left/back); NF_SUBSECTOR | n for a subsector
    FMT = "<hhhh8hHH"


@dataclass
class Sector:
    floor: int
    ceil: int
    floorpic: str
    ceilpic: str
    light: int
    special: int
    tag: int
    FMT = "<hh8s8shhh"


def unpack_records(cls, data):
    size = struct.calcsize(cls.FMT)
    out = []
    for fields in struct.iter_unpack(cls.FMT, data[:len(data) - len(data) % size]):
        fields = [unname(f) if isinstance(f, bytes) else f for f in fields]
        if cls is Node:
            out.append(Node(*fields[:4], (tuple(fields[4:8]), tuple(fields[8:12])), tuple(fields[12:14])))
        else:
            out.append(cls(*fields))
    return out


def pack_records(records):
    out = bytearray()
    for r in records:
        if isinstance(r, Node):
            fields = (r.x, r.y, r.dx, r.dy, *r.bbox[0], *r.bbox[1], *r.children)
        else:
            fields = tuple(name8(f) if isinstance(f, str) else f for f in astuple(r))
        out += struct.pack(r.FMT, *fields)
    return bytes(out)


@dataclass
class Map:
    things: list
    linedefs: list
    sidedefs: list
    vertexes: list
    segs: list
    subsectors: list
    nodes: list
    sectors: list
    reject: bytes
    blockmap: bytes

    def lumps(self):
        return [pack_records(self.things), pack_records(self.linedefs), pack_records(self.sidedefs),
                pack_records(self.vertexes), pack_records(self.segs), pack_records(self.subsectors),
                pack_records(self.nodes), pack_records(self.sectors), self.reject, self.blockmap]

    def line_sector(self, line, side):
        sidenum = line.front if side == 0 else line.back
        return self.sidedefs[sidenum].sector if 0 <= sidenum < len(self.sidedefs) else None


class Wad:
    def __init__(self, kind="PWAD", lumps=None):
        self.kind = kind
        self.lumps = lumps or []   # [name, bytes]

    @classmethod
    def read(cls, path):
        with open(path, "rb") as f:
            data = f.read()
        kind, count, offset = struct.unpack_from("<4sii", data, 0)
        lumps = []
        for i in range(count):
            pos, size, raw = struct.unpack_from("<ii8s", data, offset + 16 * i)
            lumps.append([unname(raw), data[pos:pos + size]])
        return cls(kind.decode("ascii"), lumps)

    def write(self, path):
        body = bytearray()
        directory = bytearray()
        for name, data in self.lumps:
            directory += struct.pack("<ii8s", 12 + len(body), len(data), name8(name))
            body += data
        with open(path, "wb") as f:
            f.write(struct.pack("<4sii", self.kind.encode("ascii"), len(self.lumps), 12 + len(body)))
            f.write(body)
            f.write(directory)

    def find(self, name, start=0):
        """Index of the last lump of that name (as W_GetNumForName finds it), or -1."""
        name = name.upper()
        for i in range(len(self.lumps) - 1, start - 1, -1):
            if self.lumps[i][0] == name:
                return i
        return -1

    def get(self, name):
        i = self.find(name)
        return self.lumps[i][1] if i >= 0 else None

    def map_names(self):
        return [self.lumps[i][0] for i in range(len(self.lumps) - 1)
                if self.lumps[i + 1][0] == "THINGS" and self.lumps[i][0] not in MAP_LUMPS]

    def read_map(self, name):
        i = self.find(name)
        if i < 0:
            raise KeyError(f"no map {name}")
        data = {self.lumps[j][0]: self.lumps[j][1] for j in range(i + 1, min(i + 11, len(self.lumps)))}
        return Map(unpack_records(Thing, data["THINGS"]), unpack_records(Linedef, data["LINEDEFS"]),
                   unpack_records(Sidedef, data["SIDEDEFS"]), unpack_records(Vertex, data["VERTEXES"]),
                   unpack_records(Seg, data["SEGS"]), unpack_records(Subsector, data["SSECTORS"]),
                   unpack_records(Node, data["NODES"]), unpack_records(Sector, data["SECTORS"]),
                   data.get("REJECT", b""), data.get("BLOCKMAP", b""))

    def add_map(self, name, m):
        self.lumps.append([name.upper(), b""])
        self.lumps += [[n, d] for n, d in zip(MAP_LUMPS, m.lumps())]

    def texture_names(self):
        """Wall textures of TEXTURE1 and TEXTURE2: name -> (width, height)."""
        out = {}
        for lump in ("TEXTURE1", "TEXTURE2"):
            data = self.get(lump)
            if not data:
                continue
            count = struct.unpack_from("<i", data, 0)[0]
            for k in range(count):
                pos = struct.unpack_from("<i", data, 4 + 4 * k)[0]
                raw, _, width, height = struct.unpack_from("<8sihh", data, pos)
                out[unname(raw)] = (width, height)
        return out

    def flat_names(self):
        """Lumps between F_START and F_END (or FF_START/FF_END), sub-markers left out."""
        out, inside = [], False
        for name, data in self.lumps:
            if name in ("F_START", "FF_START"):
                inside = True
            elif name in ("F_END", "FF_END"):
                inside = False
            elif inside and len(data) == 4096:
                out.append(name)
        return out


def demo_info(data):
    """version, skill, episode, map and the length in tics of a vanilla demo lump (single player or not)."""
    version, skill, episode, mapnum = data[0], data[1], data[2], data[3]
    if version >= 104:
        players = sum(data[9:13])
        pos = 13
    else:   # 1.2 and older: skill episode map p1..p4
        version, skill, episode, mapnum = 0, data[0], data[1], data[2]
        players = sum(data[3:7])
        pos = 7
    # the 0x80 marker counts only at the start of a player's 4-byte command
    commands = 0
    while pos < len(data) and data[pos] != 0x80:
        pos += 4
        commands += 1
    return {"version": version, "skill": skill, "episode": episode, "map": mapnum, "players": players,
            "tics": commands // max(players, 1)}


# Blockmap: 128-unit blocks, each list "0, lines..., -1" as vanilla node builders write it.
def build_blockmap(vertexes, linedefs):
    xs = [v.x for v in vertexes]
    ys = [v.y for v in vertexes]
    ox, oy = min(xs) - 8, min(ys) - 8
    width = (max(xs) - ox) // 128 + 1
    height = (max(ys) - oy) // 128 + 1
    blocks = [[] for _ in range(width * height)]
    for n, line in enumerate(linedefs):
        a, b = vertexes[line.v1], vertexes[line.v2]
        bx0, bx1 = (min(a.x, b.x) - ox) // 128, (max(a.x, b.x) - ox) // 128
        by0, by1 = (min(a.y, b.y) - oy) // 128, (max(a.y, b.y) - oy) // 128
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                x0, y0 = ox + bx * 128, oy + by * 128
                if segment_touches_box(a.x, a.y, b.x, b.y, x0, y0, x0 + 128, y0 + 128):
                    blocks[by * width + bx].append(n)
    header = 4 + width * height
    offsets, body = [], []
    for lines in blocks:
        offsets.append(header + len(body))
        body += [0] + lines + [-1]
    words = [ox, oy, width, height] + offsets + body
    if max(offsets) > 0x7fff:
        raise ValueError("blockmap too big for vanilla offsets")
    return struct.pack(f"<{len(words)}h", *[w if w < 0x8000 else w - 0x10000 for w in words])


def segment_touches_box(x0, y0, x1, y1, bx0, by0, bx1, by1):
    """Liang-Barsky clip of the segment against the closed box: lines on a block edge go to both blocks."""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for p, q in ((-dx, x0 - bx0), (dx, bx1 - x0), (-dy, y0 - by0), (dy, by1 - y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def parse_blockmap(data):
    words = struct.unpack(f"<{len(data) // 2}h", data)
    ox, oy, width, height = words[:4]
    blocks = []
    for k in range(width * height):
        pos = words[4 + k] & 0xffff
        lines = []
        pos += 1   # the leading 0 of every list
        while pos < len(words) and words[pos] != -1:
            lines.append(words[pos] & 0xffff)
            pos += 1
        blocks.append(lines)
    return ox, oy, width, height, blocks


def playpal(wad):
    pal = wad.get("PLAYPAL")
    return [tuple(pal[3 * i:3 * i + 3]) for i in range(256)]


def compose_texture(wad, name):
    """A wall texture as rows of palette indices (None where no patch covers it)."""
    data = None
    for lump in ("TEXTURE1", "TEXTURE2"):
        tex = wad.get(lump)
        if not tex:
            continue
        for k in range(struct.unpack_from("<i", tex, 0)[0]):
            pos = struct.unpack_from("<i", tex, 4 + 4 * k)[0]
            if unname(tex[pos:pos + 8]) == name.upper():
                data = (tex, pos)
    if data is None:
        return None
    tex, pos = data
    _, _, width, height, _, count = struct.unpack_from("<8sihhih", tex, pos)
    pnames_raw = wad.get("PNAMES")
    pnames = [unname(pnames_raw[4 + 8 * i:12 + 8 * i]) for i in range(struct.unpack_from("<i", pnames_raw, 0)[0])]
    rows = [[None] * width for _ in range(height)]
    for p in range(count):
        ox, oy, patch_index = struct.unpack_from("<hhh", tex, pos + 22 + 10 * p)
        patch = wad.get(pnames[patch_index])
        pw, ph = struct.unpack_from("<hh", patch, 0)
        for col in range(pw):
            x = ox + col
            cpos = struct.unpack_from("<i", patch, 8 + 4 * col)[0]
            while patch[cpos] != 0xff:
                top, length = patch[cpos], patch[cpos + 1]
                for k in range(length):
                    y = oy + top + k
                    if 0 <= x < width and 0 <= y < height:
                        rows[y][x] = patch[cpos + 3 + k]
                cpos += length + 4
    return rows


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd, wad = argv[0], Wad.read(argv[1])
    if cmd == "lumps":
        for i, (name, data) in enumerate(wad.lumps):
            print(f"{i:5} {name:8} {len(data)}")
    elif cmd == "maps":
        for name in wad.map_names():
            m = wad.read_map(name)
            print(f"{name:6} things {len(m.things):4} lines {len(m.linedefs):5} sides {len(m.sidedefs):5} "
                  f"vertexes {len(m.vertexes):5} segs {len(m.segs):5} subsectors {len(m.subsectors):4} "
                  f"nodes {len(m.nodes):4} sectors {len(m.sectors):4}")
    elif cmd == "textures":
        for name, (w, h) in sorted(wad.texture_names().items()):
            print(f"{name:8} {w}x{h}")
    elif cmd == "flats":
        print("\n".join(sorted(wad.flat_names())))
    elif cmd == "has":
        textures, flats = wad.texture_names(), set(wad.flat_names())
        missing = 0
        for name in argv[2:]:
            kind = "texture" if name.upper() in textures else "flat" if name.upper() in flats else "MISSING"
            missing += kind == "MISSING"
            print(f"{name:8} {kind}")
        return 1 if missing else 0
    elif cmd == "demos":
        for name, data in wad.lumps:
            if name.startswith("DEMO") and data:
                info = demo_info(data)
                print(f"{name:6} " + " ".join(f"{k} {v}" for k, v in info.items()))
    elif cmd == "show":
        from PIL import Image
        pal, name = playpal(wad), argv[2].upper()
        rows = compose_texture(wad, name)
        if rows is None:
            flat = wad.get(name)
            rows = [list(flat[64 * y:64 * y + 64]) for y in range(64)]
        image = Image.new("RGB", (len(rows[0]), len(rows)))
        image.putdata([pal[c] if c is not None else (0, 255, 255) for row in rows for c in row])
        image.save(argv[3])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
