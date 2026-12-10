#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Check the emitter table rt/data/lights.txt against the IWADs and draw review sheets (numpy, Pillow).

  lights.py check [--iwad WAD]... [--table FILE] [--voxels FILE] [--share 0.2]
      every entry must name a wall texture, flat or sprite (with its frames) of one of the IWADs: exit 1
      if one does not. Per entry the names it wins, the coverage (opaque texels inside the mask) and
      "out", the mean emitted linear luminance per opaque texel at full sector light (strength x mask x
      colour). Then the textures, flats and sprites outside the table that look like lights: a share
      of at least --share of their texels very bright (luma >= 200) or bright and saturated. The
      sky and the player's weapon sprites are not counted. The voxel table rt/data/voxels.txt is
      checked too: every rule must be a known method naming a sprite (and frames) of one of the IWADs,
      none repeated, none that rules nothing; it prints the frames per method, defaults included.
  lights.py sheet --out-dir DIR [--iwad WAD]... [--table FILE] [--share 0.2]
      walls-N.png, flats-N.png, sprites-N.png: every name an entry wins, as is and with the mask (texels
      outside it dark grey); candidates-N.png: the look-alikes the table leaves out.
"""

import argparse
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wad as W  # noqa: E402

WADS = r"C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads"
DEFAULT_IWADS = [os.path.join(WADS, "DOOM.WAD"), os.path.join(WADS, "DOOM2.WAD")]
DEFAULT_TABLE = Path(__file__).resolve().parents[2] / "rt" / "data" / "lights.txt"
DEFAULT_VOXELS = DEFAULT_TABLE.with_name("voxels.txt")
VOXEL_METHODS = ("lathe", "carve", "hull", "extrude", "box", "card")
KINDS = ("wall", "flat", "sprite")
# The player's weapons are drawn over the view, not in the world; the sky is a light of its own.
HUD = {"PUNG", "PISG", "PISF", "SHTG", "SHTF", "SHT2", "CHGG", "CHGF", "MISG", "MISF", "SAWG", "PLSG",
       "PLSF", "BFGG", "BFGF"}

BG = (40, 40, 44)
EMPTY = (0, 72, 72)      # texels no patch covers
SHEET_W, SHEET_H, GAP = 1800, 2000, 10


def font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ()) + ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


@dataclass
class Pic:
    idx: np.ndarray      # palette indices, (h, w) uint8
    alpha: np.ndarray    # opaque texels, (h, w) bool


def decode_patch(data):
    w, h = struct.unpack_from("<hh", data, 0)
    idx, alpha = np.zeros((h, w), np.uint8), np.zeros((h, w), bool)
    for x in range(w):
        pos = struct.unpack_from("<i", data, 8 + 4 * x)[0]
        while data[pos] != 0xff:
            top, length = data[pos], data[pos + 1]
            end = min(h, top + length)
            if end > top:
                idx[top:end, x] = np.frombuffer(data, np.uint8, end - top, pos + 3)
                alpha[top:end, x] = True
            pos += length + 4
    return Pic(idx, alpha)


class Iwad:
    def __init__(self, path):
        self.path, self.tag = path, Path(path).stem.upper()
        self.wad = W.Wad.read(path)
        self.lumps = {name: data for name, data in self.wad.lumps}   # the last lump of a name wins
        pnames_raw = self.lumps["PNAMES"]
        pnames = [W.unname(pnames_raw[4 + 8 * i:12 + 8 * i]) for i in range(struct.unpack_from("<i", pnames_raw)[0])]
        self.textures = {}   # name -> (width, height, [(x, y, patch lump)])
        for lump in ("TEXTURE1", "TEXTURE2"):
            tex = self.lumps.get(lump)
            for k in range(struct.unpack_from("<i", tex)[0] if tex else 0):
                pos = struct.unpack_from("<i", tex, 4 + 4 * k)[0]
                raw, _, width, height, _, count = struct.unpack_from("<8sihhih", tex, pos)
                patches = [struct.unpack_from("<hhh", tex, pos + 22 + 10 * p) for p in range(count)]
                self.textures[W.unname(raw)] = (width, height, [(x, y, pnames[n]) for x, y, n, in patches])
        self.flats = set(self.wad.flat_names())
        self.sprites = {}    # sprite -> frame letter -> [lump names], rotation 0/1 first
        inside = False
        for name, data in self.wad.lumps:
            if name in ("S_START", "SS_START"):
                inside = True
            elif name in ("S_END", "SS_END"):
                inside = False
            elif inside and len(name) >= 6 and data:
                for frame, rot in ((name[4], name[5]), (name[6:7], name[7:8])):
                    if frame:
                        lumps = self.sprites.setdefault(name[:4], {}).setdefault(frame, [])
                        lumps.insert(0, name) if rot in "01" else lumps.append(name)
        self.cache = {}

    def patch(self, lump):
        if lump not in self.cache:
            self.cache[lump] = decode_patch(self.lumps[lump])
        return self.cache[lump]

    def wall(self, name):
        key = ("wall", name)
        if key not in self.cache:
            width, height, patches = self.textures[name]
            idx, alpha = np.zeros((height, width), np.uint8), np.zeros((height, width), bool)
            for x, y, lump in patches:
                p = self.patch(lump)
                ph, pw = p.idx.shape
                x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + pw, width), min(y + ph, height)
                if x1 <= x0 or y1 <= y0:
                    continue
                src = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
                a = p.alpha[src]
                idx[y0:y1, x0:x1][a] = p.idx[src][a]
                alpha[y0:y1, x0:x1] |= a
            self.cache[key] = Pic(idx, alpha)
        return self.cache[key]

    def flat(self, name):
        data = self.lumps[name]
        return Pic(np.frombuffer(data[:4096], np.uint8).reshape(64, 64).copy(), np.ones((64, 64), bool))

    def names(self, kind):
        return self.textures if kind == "wall" else self.flats if kind == "flat" else self.sprites


class Assets:
    """The IWADs together: a name is drawn from the first IWAD that has it."""

    def __init__(self, paths):
        self.iwads = [Iwad(p) for p in paths]
        pal = self.iwads[0].lumps["PLAYPAL"][:768]
        self.pal = np.frombuffer(pal, np.uint8).reshape(256, 3)
        c = self.pal.astype(np.float64)
        self.luma = 0.299 * c[:, 0] + 0.587 * c[:, 1] + 0.114 * c[:, 2]
        lin = np.where(c / 255 <= 0.04045, c / 255 / 12.92, ((c / 255 + 0.055) / 1.055) ** 2.4)
        self.lin_lum = lin @ np.array([0.2126, 0.7152, 0.0722])
        sat = c.max(axis=1) - c.min(axis=1)
        self.glow = (self.luma >= 200) | ((c.max(axis=1) >= 200) & (sat >= 120))

    def all_names(self, kind):
        out = {}
        for w in self.iwads:
            for name in w.names(kind):
                out.setdefault(name, []).append(w.tag)
        return out

    def owner(self, kind, name):
        return next(w for w in self.iwads if name in w.names(kind))

    def frames(self, sprite):
        letters = set()
        for w in self.iwads:
            letters |= set(w.sprites.get(sprite, {}))
        return "".join(sorted(letters))

    def pics(self, kind, name, frames=None):
        """The pictures of a name: a wall or flat, or one per sprite frame (its first rotation)."""
        w = self.owner(kind, name)
        if kind == "wall":
            return [w.wall(name)]
        if kind == "flat":
            return [w.flat(name)]
        return [w.patch(w.sprites[name][f][0]) for f in (frames or self.frames(name)) if f in w.sprites[name]]

    def all_pics(self, kind, name, frames=None):
        """For coverage: every rotation of the sprite frames."""
        if kind != "sprite":
            return self.pics(kind, name)
        w = self.owner(kind, name)
        return [w.patch(lump) for f in (frames or self.frames(name)) for lump in w.sprites[name].get(f, [])]


@dataclass
class Entry:
    line: int
    kind: str
    pattern: str
    frames: str
    strength: float
    mask: str
    lut: np.ndarray = field(repr=False)

    @property
    def prefix(self):
        return self.pattern.endswith("*")

    def matches(self, name):
        return name.startswith(self.pattern[:-1]) if self.prefix else name == self.pattern

    def rank(self):
        return (not self.prefix, len(self.pattern), bool(self.frames))

    def label(self):
        return f"{self.pattern}" + (f" {self.frames}" if self.frames else "")


def parse_mask(text, luma):
    if text == "all":
        return np.ones(256, bool)
    if text.startswith("lum>="):
        return luma >= int(text[5:])
    if text.startswith("idx="):
        lut = np.zeros(256, bool)
        for part in text[4:].split(","):
            a, _, b = part.partition("-")
            lo, hi = int(a), int(b or a)
            if not 0 <= lo <= hi <= 255:
                raise ValueError(f"bad index range {part}")
            lut[lo:hi + 1] = True
        return lut
    raise ValueError(f"bad mask {text}")


def parse_table(path, luma):
    entries, errors = [], []
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        words = raw.split("#", 1)[0].split()
        if not words:
            continue
        try:
            if words[0] not in KINDS:
                raise ValueError(f"unknown kind {words[0]}")
            if words[0] == "sprite" and len(words) == 5:
                frames, rest = words[2].upper(), words[3:]
            elif len(words) == 4:
                frames, rest = "", words[2:]
            else:
                raise ValueError("expected <kind> <name> [frames] <strength> <mask>")
            entries.append(Entry(n, words[0], words[1].upper(), frames, float(rest[0]), rest[1],
                                 parse_mask(rest[1], luma)))
        except ValueError as e:
            errors.append(f"{path}:{n}: {e}")
    return entries, errors


def resolve(entries, kind, name, frame=None):
    """The entry that rules a name (and sprite frame): exact before prefix, longer prefix first, frames first."""
    best = None
    for e in entries:
        if e.kind == kind and e.matches(name) and (not e.frames or (frame and frame in e.frames)):
            if best is None or e.rank() > best.rank():
                best = e
    return best


def wins(assets, entries):
    """entry -> [(name, frames)] it rules; for sprites the frames it wins."""
    out = {id(e): [] for e in entries}
    for kind in KINDS:
        for name in sorted(assets.all_names(kind)):
            if kind != "sprite":
                e = resolve(entries, kind, name)
                if e:
                    out[id(e)].append((name, ""))
                continue
            per = {}
            for f in assets.frames(name):
                e = resolve(entries, kind, name, f)
                if e:
                    per.setdefault(id(e), "")
                    per[id(e)] += f
            for key, frames in per.items():
                out[key].append((name, frames))
    return out


def stats(assets, pics, lut):
    opaque = sum(int(p.alpha.sum()) for p in pics)
    inside = sum(int((lut[p.idx] & p.alpha).sum()) for p in pics)
    lum = sum(float((assets.lin_lum[p.idx] * (lut[p.idx] & p.alpha)).sum()) for p in pics)
    glow = sum(int((assets.glow[p.idx] & p.alpha).sum()) for p in pics)
    return opaque, inside, lum, glow


def candidates(assets, entries, share):
    """Names no entry rules (strength 0 counts as ruled) whose glowing share reaches the threshold."""
    out = []
    for kind in KINDS:
        for name, tags in sorted(assets.all_names(kind).items()):
            if kind == "sprite":
                frames = "".join(f for f in assets.frames(name) if not resolve(entries, kind, name, f))
                if not frames or name in HUD:
                    continue
                pics = assets.all_pics(kind, name, frames)
            else:
                if resolve(entries, kind, name) or name == "F_SKY1" or (kind == "wall" and name.startswith("SKY")):
                    continue
                frames, pics = "", assets.pics(kind, name)
            opaque, _, _, glow = stats(assets, pics, np.zeros(256, bool))
            if opaque and glow / opaque >= share:
                out.append((kind, name, frames, glow / opaque, tags))
    return out


def check(assets, entries, errors, share, voxels):
    names = {k: assets.all_names(k) for k in KINDS}
    seen, unknown = {}, set()
    for e in entries:
        key = (e.kind, e.pattern, e.frames)
        if key in seen:
            errors.append(f"line {e.line}: {e.kind} {e.label()} repeats line {seen[key]}")
        seen[key] = e.line
        found = [n for n in names[e.kind] if e.matches(n)]
        if not found:
            errors.append(f"line {e.line}: {e.kind} {e.pattern} is in no IWAD")
            unknown.add(id(e))
        elif e.frames:
            for n in found:
                missing = set(e.frames) - set(assets.frames(n))
                if missing:
                    errors.append(f"line {e.line}: sprite {n} has no frame {''.join(sorted(missing))}")
    won = wins(assets, entries)
    print(f"{'line':>4} {'kind':6} {'entry':12} {'strength':>8} {'mask':22} {'cover':>6} {'out':>6}  names")
    for e in entries:
        got = won[id(e)]
        if not got and id(e) not in unknown:
            errors.append(f"line {e.line}: {e.kind} {e.label()} rules nothing: more specific entries win")
        pics = [p for name, frames in got for p in assets.all_pics(e.kind, name, frames)]
        opaque, inside, lum, _ = stats(assets, pics, e.lut)
        cover = inside / opaque if opaque else 0
        out = e.strength * lum / opaque if opaque else 0
        shown = " ".join(n + (f"[{f}]" if e.kind == "sprite" and f != assets.frames(n) else "") for n, f in got)
        print(f"{e.line:4} {e.kind:6} {e.label():12} {e.strength:8.2f} {e.mask:22} {100 * cover:5.1f}% {out:6.3f}  {shown}")
    left = candidates(assets, entries, share)
    print(f"\n{len(left)} names outside the table look like lights (glowing share >= {share:.0%}):")
    for kind, name, frames, s, tags in sorted(left, key=lambda c: (c[0], -c[3])):
        print(f"  {kind:6} {name:8} {frames:10} {100 * s:5.1f}%  {' '.join(tags)}")
    errors += check_voxels(assets, voxels)
    for err in errors:
        print("error:", err)
    counts = {k: sum(1 for e in entries if e.kind == k) for k in KINDS}
    print(f"\n{len(entries)} entries ({', '.join(f'{v} {k}' for k, v in counts.items())}), {len(errors)} errors")
    return 1 if errors else 0


def check_voxels(assets, path):
    """rt/data/voxels.txt as rt_voxel.cpp reads it: a rule with frames before one without."""
    errors, rules, seen = [], [], {}
    for n, raw in enumerate(Path(path).read_text().splitlines(), 1):
        words = raw.split("#", 1)[0].split()
        if not words:
            continue
        if len(words) not in (2, 3) or len(words[0]) != 4 or words[-1].lower() not in VOXEL_METHODS:
            errors.append(f"voxels.txt:{n}: not a rule: {raw.strip()}")
            continue
        sprite, frames, method = words[0].upper(), (words[1].upper() if len(words) == 3 else ""), words[-1].lower()
        label, have = " ".join(words[:-1]).upper(), assets.frames(sprite)
        if (sprite, frames) in seen:
            errors.append(f"voxels.txt:{n}: {label} repeats line {seen[(sprite, frames)]}")
        elif not have:
            errors.append(f"voxels.txt:{n}: sprite {sprite} is in no IWAD")
        elif set(frames) - set(have):
            errors.append(f"voxels.txt:{n}: sprite {sprite} has no frame {''.join(sorted(set(frames) - set(have)))}")
        else:
            rules.append((n, sprite, frames, method))
        seen.setdefault((sprite, frames), n)
    used, count = set(), {m: 0 for m in VOXEL_METHODS}
    for sprite in sorted(set().union(*(w.sprites for w in assets.iwads))):
        w = assets.owner("sprite", sprite)
        for f in assets.frames(sprite):
            mine = [r for r in rules if r[1] == sprite and (not r[2] or f in r[2])]
            best = min(mine, key=lambda r: (not r[2], r[0])) if mine else None
            if best:
                used.add(best[0])
                count[best[3]] += 1
            else:
                rotations = w.sprites[sprite].get(f, [])
                count["carve" if len(rotations) > 1 else "extrude"] += 1
    for n, sprite, frames, method in rules:
        if n not in used:
            errors.append(f"voxels.txt:{n}: {sprite} {method} rules nothing: rules with frames win")
    print(f"\nvoxels.txt: {len(rules)} rules; frames of both IWADs by method: "
          + ", ".join(f"{v} {k}" for k, v in count.items()))
    return errors


def rgb(assets, pic, lut=None):
    img = assets.pal[pic.idx].copy()
    if lut is not None:
        off = ~lut[pic.idx]
        img[off] = (img[off].mean(axis=1, keepdims=True) * 0.18).astype(np.uint8)
    img[~pic.alpha] = EMPTY
    return img


def scaled(img, limit, most=2):
    h, w = img.shape[:2]
    s = max(1, min(most, limit // max(h, w)))
    out = Image.fromarray(img).resize((w * s, h * s), Image.NEAREST)
    if max(out.size) > limit:
        k = limit / max(out.size)
        out = out.resize((max(1, int(out.width * k)), max(1, int(out.height * k))), Image.NEAREST)
    return out


def tile(rows, lines, title):
    """rows: lists of PIL images, laid out left to right, rows stacked; text under them."""
    f_title, f_text = font(16, True), font(13)
    width = max(sum(i.width for i in r) + GAP * (len(r) - 1) for r in rows)
    height = sum(max(i.height for i in r) for r in rows) + GAP * (len(rows) - 1)
    out = Image.new("RGB", (max(width, 200) + 2 * GAP, height + 2 * GAP + 22 + 17 * len(lines)), (24, 24, 28))
    d = ImageDraw.Draw(out)
    y = GAP
    for r in rows:
        x = GAP
        for i in r:
            out.paste(i, (x, y))
            x += i.width + GAP
        y += max(i.height for i in r) + GAP
    d.text((GAP, y - 2), title, fill=(255, 255, 255), font=f_title)
    for k, line in enumerate(lines):
        d.text((GAP, y + 20 + 17 * k), line, fill=(200, 200, 200), font=f_text)
    return out


def pages(tiles, heading, out_dir, stem):
    """Shelf-pack the tiles into sheets SHEET_W wide, a new sheet past SHEET_H."""
    sheets, cur, x, y, row_h = [], [], GAP, 40, 0
    for t in tiles:
        if x + t.width > SHEET_W and x > GAP:
            x, y, row_h = GAP, y + row_h + GAP, 0
        if y + t.height > SHEET_H and cur:
            sheets.append((cur, y + row_h))
            cur, x, y, row_h = [], GAP, 40, 0
        cur.append((t, x, y))
        x += t.width + GAP
        row_h = max(row_h, t.height)
    if cur:
        sheets.append((cur, y + row_h))
    paths = []
    for n, (placed, bottom) in enumerate(sheets, 1):
        img = Image.new("RGB", (SHEET_W, bottom + GAP), BG)
        ImageDraw.Draw(img).text((GAP, 8), f"{heading}  ({n}/{len(sheets)})", fill=(255, 255, 255), font=font(20, True))
        for t, x, y in placed:
            img.paste(t, (x, y))
        path = Path(out_dir) / f"{stem}-{n}.png"
        img.save(path)
        paths.append(path)
    return paths


def sheet(assets, entries, out_dir, share):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    won = wins(assets, entries)
    tiles = {k: [] for k in KINDS}
    for e in entries:
        if e.strength <= 0:
            continue
        for name, frames in won[id(e)]:
            tags = " ".join(assets.all_names(e.kind)[name])
            opaque, inside, lum, _ = stats(assets, assets.all_pics(e.kind, name, frames), e.lut)
            lines = [f"{e.strength:g}  {e.mask}" + (f"  (entry {e.label()})" if e.prefix else ""),
                     f"cover {100 * inside / opaque:.0f}%  out {e.strength * lum / opaque:.3f}  {tags}"]
            pics = assets.pics(e.kind, name, frames)
            if e.kind == "sprite":
                limit = 200 if len(pics) > 4 else 256
                rows = [[scaled(rgb(assets, p), limit, 4) for p in pics[:8]],
                        [scaled(rgb(assets, p, e.lut), limit, 4) for p in pics[:8]]]
                title = f"{name} {frames}"
            else:
                limit = 256
                rows = [[scaled(rgb(assets, pics[0]), limit), scaled(rgb(assets, pics[0], e.lut), limit)]]
                title = name
            tiles[e.kind].append(tile(rows, lines, title))
    made = []
    for kind, label in (("wall", "walls"), ("flat", "flats"), ("sprite", "sprites")):
        made += pages(tiles[kind], f"{label}: as is | the mask (other texels dark)", out_dir, label)
    left = candidates(assets, entries, share)
    ctiles = []
    for kind, name, frames, s, tags in sorted(left, key=lambda c: (KINDS.index(c[0]), -c[3])):
        pics = assets.pics(kind, name, frames)[:6]
        ctiles.append(tile([[scaled(rgb(assets, p), 128 if kind == "sprite" else 256) for p in pics]],
                           [f"{kind}  glow {100 * s:.0f}%  {' '.join(tags)}"], f"{name} {frames}"))
    made += pages(ctiles, f"not in the table, glowing share >= {share:.0%}", out_dir, "candidates")
    for p in made:
        print(p)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("check", "sheet"))
    parser.add_argument("--iwad", action="append", help="an IWAD (repeat); default DOOM.WAD and DOOM2.WAD")
    parser.add_argument("--table", default=str(DEFAULT_TABLE))
    parser.add_argument("--voxels", default=str(DEFAULT_VOXELS), help="check: the voxel table")
    parser.add_argument("--share", type=float, default=0.2, help="glowing share that makes a look-alike")
    parser.add_argument("--out-dir", help="sheet: the folder for the PNGs")
    args = parser.parse_args()
    assets = Assets(args.iwad or DEFAULT_IWADS)
    entries, errors = parse_table(args.table, assets.luma)
    if args.cmd == "check":
        return check(assets, entries, errors, args.share, args.voxels)
    if not args.out_dir:
        parser.error("sheet needs --out-dir")
    for err in errors:
        print("error:", err)
    return sheet(assets, entries, args.out_dir, args.share)


if __name__ == "__main__":
    sys.exit(main())
