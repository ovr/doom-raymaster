#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Turntable sheets of voxel models written by -rtvoxdump (MagicaVoxel .vox, x forward, z up).

  sheet.py DIR --out FILE [--match 'BAR1*,TROOA*'] [--views 8] [--elev 20] [--top] [--scale 3]

One row per model: the views round it from the front (the side a sprite's rotation 1 shows),
counter-clockwise, at --elev degrees above, then with --top one from straight above. Orthographic,
lit from over the viewer's left shoulder; the label gives the file and its size.
"""

import argparse
import fnmatch
import glob
import math
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw

BACK = (40, 44, 52)
LABEL_W = 150


def read_vox(path):
    data = open(path, "rb").read()
    if data[:4] != b"VOX ":
        raise ValueError(f"{path}: not a .vox file")
    size = xyzi = None
    palette = np.zeros((256, 3), np.uint8)
    pos = 20  # "VOX ", version, then MAIN's header
    while pos + 12 <= len(data):
        cid, n, children = data[pos:pos + 4], *struct.unpack_from("<ii", data, pos + 4)
        body = data[pos + 12:pos + 12 + n]
        if cid == b"SIZE":
            size = struct.unpack_from("<iii", body)
        elif cid == b"XYZI":
            count = struct.unpack_from("<i", body)[0]
            xyzi = np.frombuffer(body, np.uint8, count * 4, 4).reshape(-1, 4)
        elif cid == b"RGBA":
            rgba = np.frombuffer(body, np.uint8, 1024).reshape(256, 4)
            palette[1:] = rgba[:255, :3]  # colour i is the palette's entry i-1
        pos += 12 + n
    if size is None or xyzi is None:
        raise ValueError(f"{path}: no SIZE or XYZI")
    return size, xyzi[:, :3].astype(np.int32), palette[xyzi[:, 3]]


def normals(size, p):
    grid = np.zeros(size, bool)
    grid[p[:, 0], p[:, 1], p[:, 2]] = True
    pad = np.pad(grid, 1)
    q = p + 1
    n = np.zeros(p.shape, np.float32)
    for axis in range(3):
        for sign in (1, -1):
            o = q.copy()
            o[:, axis] += sign
            empty = ~pad[o[:, 0], o[:, 1], o[:, 2]]
            n[:, axis] += sign * empty
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(length > 0, n / np.maximum(length, 1e-6), 0)


def render(size, p, colour, n, azimuth, elev, scale, cell):
    a, e = math.radians(azimuth), math.radians(elev)
    toward = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    up = np.cross(toward, right)
    if elev >= 89.9:  # straight down: the model's front at the top of the picture
        right, up = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    c = p + 0.5 - np.array(size) / 2.0
    sx = c @ right * scale + cell / 2
    sy = cell / 2 - c @ up * scale
    depth = c @ toward
    light = toward * 0.7 + up * 0.55 - right * 0.45
    light /= np.linalg.norm(light)
    shade = np.where(np.abs(n).sum(1) > 0, 0.3 + 0.7 * np.clip(n @ light, 0, 1), 1.0)
    rgb = np.clip(colour * shade[:, None], 0, 255).astype(np.uint8)
    k = max(1, int(math.ceil(scale * 1.25)))
    xs, ys, ds, idx = [], [], [], []
    for dy in range(k):
        for dx in range(k):
            xs.append(np.floor(sx - k / 2 + dx + 0.5).astype(np.int64))
            ys.append(np.floor(sy - k / 2 + dy + 0.5).astype(np.int64))
            ds.append(depth)
            idx.append(np.arange(len(p)))
    xs, ys, ds, idx = map(np.concatenate, (xs, ys, ds, idx))
    ok = (xs >= 0) & (ys >= 0) & (xs < cell) & (ys < cell)
    xs, ys, ds, idx = xs[ok], ys[ok], ds[ok], idx[ok]
    pix = ys * cell + xs
    order = np.lexsort((-ds, pix))  # per pixel the nearest first
    pix, idx = pix[order], idx[order]
    first = np.ones(len(pix), bool)
    first[1:] = pix[1:] != pix[:-1]
    img = np.empty((cell * cell, 3), np.uint8)
    img[:] = BACK
    img[pix[first]] = rgb[idx[first]]
    return img.reshape(cell, cell, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", default="*", help="comma-separated file name patterns")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--elev", type=float, default=20)
    ap.add_argument("--top", action="store_true")
    ap.add_argument("--scale", type=float, default=3)
    ap.add_argument("--max-cell", type=int, default=480)
    args = ap.parse_args()

    patterns = [m.strip() for m in args.match.split(",") if m.strip()]
    files = sorted(f for f in glob.glob(os.path.join(args.dir, "*.vox"))
                   if any(fnmatch.fnmatch(os.path.basename(f).upper(), m.upper()) for m in patterns))
    if not files:
        sys.exit(f"sheet.py: no .vox in {args.dir} matches {args.match}")
    rows = []
    for f in files:
        size, p, colour = read_vox(f)
        n = normals(size, p)
        radius = math.sqrt(sum(s * s for s in size)) / 2
        scale = min(args.scale, (args.max_cell - 8) / (2 * radius))
        cell = int(2 * radius * scale) + 8
        views = [render(size, p, colour, n, 360.0 * v / args.views, args.elev, scale, cell)
                 for v in range(args.views)]
        if args.top:
            views.append(render(size, p, colour, n, 0, 90, scale, cell))
        row = Image.new("RGB", (LABEL_W + len(views) * (cell + 4), cell + 4), BACK)
        for i, v in enumerate(views):
            row.paste(Image.fromarray(v), (LABEL_W + i * (cell + 4), 2))
        d = ImageDraw.Draw(row)
        d.text((6, 6), os.path.splitext(os.path.basename(f))[0], fill=(230, 230, 230))
        d.text((6, 22), f"{size[0]}x{size[1]}x{size[2]}", fill=(160, 160, 160))
        d.text((6, 38), f"{len(p)} voxels", fill=(160, 160, 160))
        rows.append(row)
    width = max(r.width for r in rows)
    sheet = Image.new("RGB", (width, sum(r.height for r in rows)), BACK)
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print(f"sheet.py: {len(files)} models -> {args.out} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
