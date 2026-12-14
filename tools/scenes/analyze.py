#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Look at and compare the frames of scene runs (tools/scenes/run-scenes.ps1).

A scene folder holds frames t<tic>.png and f<frame>.png (5 digits); a run folder holds scene
folders, e.g. build/scenes. Every DIR, A and B below may be either.

  analyze.py sheet DIR... [--out FILE | --out-dir D --prefix P] [--only t00070] [--columns 3]
      a contact sheet per scene (DIR/<scene>/sheet.png, or D/<P><scene>-sheet.png); --out puts
      every scene into one sheet. Frames of 320 pixels or less are scaled x2, nearest neighbour.
  analyze.py pair A B --out D [--labels id,path] [--video]
      A | B side by side, an 8-pixel gap, labelled: D/<scene>-<frame>-pair.png; --video also
      encodes D/<scene>-pair.mp4 at 35 fps (ffmpeg, libx264 CRF 16)
  analyze.py compare A B [--json FILE] [--gate match>=97 --gate ssim>=0.98 ...]
      per frame of A: exact pixel match %, PSNR, SSIM (luma, 7x7 window), mean linear luminance
      B/A. Exit code 1 when a frame misses a gate or B lacks a frame of A.
  analyze.py flicker DIR [--heat FILE] [--json FILE]
      per scene: the mean absolute luma change between consecutive frames, and a heat map of the
      mean change per pixel (DIR/<scene>/flicker-heat.png by default)
"""

import argparse
import glob
import json
import math
import operator
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAME_RE = re.compile(r"^([tf])(\d+)\.png$")
GAP = 8
LABEL_H = 16


def frames_of(folder):
    """frame file name -> path, ordered by kind (tics first) and number."""
    found = []
    for p in Path(folder).iterdir():
        m = FRAME_RE.match(p.name)
        if m:
            found.append(((m.group(1) == "f", int(m.group(2))), p))
    return {p.name: p for _, p in sorted(found)}


def frame_label(name):
    m = FRAME_RE.match(name)
    return f"{'tic' if m.group(1) == 't' else 'frame'} {int(m.group(2))}"


def scenes_of(path):
    """scene name -> folder: path itself when it holds frames, else its subfolders that do."""
    path = Path(path)
    if not path.is_dir():
        raise SystemExit(f"no folder {path}")
    if frames_of(path):
        return {path.name: path}
    return {d.name: d for d in sorted(path.iterdir()) if d.is_dir() and frames_of(d)}


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def luma(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def linear_luminance(rgb):
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def local_mean(x, window):
    """Mean over every window x window block, valid region only (integral image)."""
    ii = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = ii[window:, window:] - ii[:-window, window:] - ii[window:, :-window] + ii[:-window, :-window]
    return s / (window * window)


def ssim(a, b, window=7):
    """Mean SSIM of two luma images (Wang et al. 2004, uniform window as in scikit-image)."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    unbiased = window * window / (window * window - 1)
    mx, my = local_mean(x, window), local_mean(y, window)
    vx = (local_mean(x * x, window) - mx * mx) * unbiased
    vy = (local_mean(y * y, window) - my * my) * unbiased
    cxy = (local_mean(x * y, window) - mx * my) * unbiased
    return float(np.mean((2 * mx * my + c1) * (2 * cxy + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255 * 255 / mse)


# inferno-like ramp for the heat maps
HEAT_STOPS = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21],
                       [250, 193, 39], [252, 255, 164]], dtype=np.float64)


def heat_colors(values):
    """values in 0..1 -> RGB uint8"""
    t = np.clip(values, 0, 1) * (len(HEAT_STOPS) - 1)
    i = np.minimum(t.astype(np.int64), len(HEAT_STOPS) - 2)
    f = (t - i)[..., None]
    return (HEAT_STOPS[i] * (1 - f) + HEAT_STOPS[i + 1] * f).astype(np.uint8)


def scaled(image, scale=None):
    """DOOM's 320x200 frames x2 with nearest neighbour, so pixels stay pixels."""
    if scale is None:
        scale = 2 if image.width <= 320 else 1
    return image.resize((image.width * scale, image.height * scale), Image.NEAREST) if scale != 1 else image


def font(size):
    # PIL's built-in font has no Cyrillic; the step log's titles are Russian.
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def labelled(image, text):
    out = Image.new("RGB", (image.width, image.height + LABEL_H), (16, 16, 16))
    out.paste(image, (0, LABEL_H))
    ImageDraw.Draw(out).text((4, 1), text, fill=(235, 235, 235), font=font(11))
    return out


def contact_sheet(tiles, title, columns):
    """tiles: [(label, PIL image)] of one size -> sheet image."""
    w, h = tiles[0][1].width, tiles[0][1].height + LABEL_H
    columns = min(columns, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new("RGB", (columns * w + (columns - 1) * GAP, 22 + rows * (h + GAP)), (8, 8, 8))
    ImageDraw.Draw(sheet).text((6, 3), title, fill=(255, 255, 255), font=font(13))
    for k, (text, image) in enumerate(tiles):
        sheet.paste(labelled(image, text), ((k % columns) * (w + GAP), 22 + (k // columns) * (h + GAP)))
    return sheet


def cmd_sheet(args):
    scenes = {}
    for pattern in args.dirs:
        # Windows shells hand wildcards over unexpanded
        for d in sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]:
            scenes.update(scenes_of(d))
    if not scenes:
        raise SystemExit("no frames")
    only = set(args.only.split(",")) if args.only else None
    combined = []
    for scene, folder in scenes.items():
        tiles = [(f"{scene}  {frame_label(name)}", scaled(Image.open(p).convert("RGB")))
                 for name, p in frames_of(folder).items() if not only or Path(name).stem in only]
        if not tiles:
            continue
        if args.out:
            combined += tiles
            continue
        out = Path(args.out_dir) / f"{args.prefix}{scene}-sheet.png" if args.out_dir else folder / "sheet.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(tiles, f"{scene}  ({folder})", args.columns).save(out)
        print(out)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        contact_sheet(combined, args.title or ", ".join(args.dirs), args.columns).save(args.out)
        print(args.out)
    return 0


def matched(a, b):
    """(scene, frame name, path in A, path in B or None) for every frame of A."""
    sa, sb = scenes_of(a), scenes_of(b)
    if len(sa) == 1 and len(sb) == 1:   # two scene folders: compare them whatever their names
        sb = {next(iter(sa)): next(iter(sb.values()))}
    rows = []
    for scene, folder in sa.items():
        fb = frames_of(sb[scene]) if scene in sb else {}
        rows += [(scene, name, p, fb.get(name)) for name, p in frames_of(folder).items()]
    return rows


def encode(frame_paths, out, fps):
    if shutil.which("ffmpeg") is None:
        print("no ffmpeg on PATH", file=sys.stderr)
        return False
    # the concat demuxer reads relative paths against the list's folder: give absolute ones
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        for p in frame_paths:
            listing.write(f"file '{Path(p).resolve().as_posix()}'\nduration {1.0 / fps:.6f}\n")
        listing.write(f"file '{Path(frame_paths[-1]).resolve().as_posix()}'\n")
    try:
        result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing.name,
                                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "16",
                                 "-pix_fmt", "yuv420p", "-r", str(fps), str(out)], check=False)
        return result.returncode == 0
    finally:
        Path(listing.name).unlink(missing_ok=True)


def cmd_pair(args):
    label_a, label_b = (args.labels.split(",") + ["B"])[:2] if args.labels else (Path(args.a).name, Path(args.b).name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_scene = {}
    for scene, name, pa, pb in matched(args.a, args.b):
        if pb is None:
            print(f"{scene}/{name}: missing in B", file=sys.stderr)
            continue
        ia, ib = scaled(Image.open(pa).convert("RGB")), scaled(Image.open(pb).convert("RGB"))
        pair = Image.new("RGB", (ia.width + GAP + ib.width, max(ia.height, ib.height) + LABEL_H), (0, 0, 0))
        pair.paste(labelled(ia, f"{label_a}  {scene}  {frame_label(name)}"), (0, 0))
        pair.paste(labelled(ib, f"{label_b}  {scene}  {frame_label(name)}"), (ia.width + GAP, 0))
        path = out / f"{scene}-{Path(name).stem}-pair.png"
        pair.save(path)
        per_scene.setdefault(scene, []).append(path)
    for scene, paths in per_scene.items():
        print(f"{scene}: {len(paths)} pairs in {out}")
        if args.video:
            video = out / f"{scene}-pair.mp4"
            print(f"{video}: {'ok' if encode(paths, video, args.fps) else 'FAILED'}")
    return 0 if per_scene else 1


GATE_RE = re.compile(r"^(match|psnr|ssim|lum)(>=|<=|>|<)([-+0-9.eE]+|inf)$")
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


def cmd_compare(args):
    gates = []
    for g in args.gate:
        m = GATE_RE.match(g.replace(" ", ""))
        if not m:
            print(f"bad gate {g!r}: use match|psnr|ssim|lum with >= <= > <, e.g. match>=97", file=sys.stderr)
            return 2
        gates.append((m.group(1), m.group(2), float(m.group(3))))
    rows, failures = [], []
    print(f"{'scene':<18} {'frame':<12} {'match %':>8} {'PSNR':>7} {'SSIM':>7} {'lum B/A':>8}")
    for scene, name, pa, pb in matched(args.a, args.b):
        if pb is None:
            failures.append(f"{scene}/{name}: missing in B")
            continue
        a, b = load_rgb(pa), load_rgb(pb)
        if a.shape != b.shape:
            failures.append(f"{scene}/{name}: sizes differ {a.shape} {b.shape}")
            continue
        lum_a, lum_b = linear_luminance(a).mean(), linear_luminance(b).mean()
        row = {"scene": scene, "frame": name, "match": 100.0 * float(np.all(a == b, axis=2).mean()),
               "psnr": psnr(a, b), "ssim": ssim(luma(a), luma(b)),
               "lum": float(lum_b / lum_a) if lum_a > 0 else (1.0 if lum_b == 0 else math.inf)}
        rows.append(row)
        missed = [f"{k}{op}{v:g}" for k, op, v in gates if not OPS[op](row[k], v)]
        if missed:
            failures.append(f"{scene}/{name}: misses {' '.join(missed)}")
        print(f"{scene:<18} {frame_label(name):<12} {row['match']:8.3f} {row['psnr']:7.2f} {row['ssim']:7.4f} "
              f"{row['lum']:8.4f}{'  <- ' + ' '.join(missed) if missed else ''}")
    if rows:
        print(f"{len(rows)} frames: min match {min(r['match'] for r in rows):.3f} %, min PSNR "
              f"{min(r['psnr'] for r in rows):.2f}, min SSIM {min(r['ssim'] for r in rows):.4f}, lum B/A "
              f"{min(r['lum'] for r in rows):.4f}..{max(r['lum'] for r in rows):.4f}")
    for f in failures:
        print(f"FAIL {f}")
    if args.json:
        Path(args.json).write_text(json.dumps({"a": str(args.a), "b": str(args.b), "gates": args.gate, "frames": rows,
                                               "failures": failures}, indent=1, default=str))
    return 1 if failures else 0


def cmd_flicker(args):
    report = {}
    scenes = scenes_of(args.dir)
    for scene, folder in scenes.items():
        paths = list(frames_of(folder).values())
        if len(paths) < 2:
            continue
        previous, diffs, heat = None, [], None
        for p in paths:
            y = luma(load_rgb(p))
            if previous is not None:
                d = np.abs(y - previous)
                diffs.append(float(d.mean()))
                heat = d if heat is None else heat + d
            previous = y
        heat /= len(diffs)
        worst = int(np.argmax(diffs))
        report[scene] = {"frames": len(paths), "meanChange": float(np.mean(diffs)), "maxChange": diffs[worst],
                         "worstPair": [paths[worst].name, paths[worst + 1].name], "changes": diffs}
        print(f"{scene}: {len(paths)} frames, mean luma change {np.mean(diffs):.3f}, max {diffs[worst]:.3f} "
              f"({paths[worst].name} -> {paths[worst + 1].name})")
        # 32 luma levels of mean change is full scale; sqrt lifts the faint ones
        image = scaled(Image.fromarray(heat_colors(np.sqrt(heat / 32.0))))
        out = Path(args.heat) if args.heat and len(scenes) == 1 else folder / "flicker-heat.png"
        labelled(image, f"{scene}  mean |d luma| per pixel over {len(diffs)} steps, 0..32 (sqrt)").save(out)
        report[scene]["heatmap"] = str(out)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 0 if report else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sheet")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", help="one sheet of every scene")
    p.add_argument("--out-dir", help="a sheet per scene into this folder")
    p.add_argument("--prefix", default="", help="file name prefix with --out-dir, e.g. 12-")
    p.add_argument("--only", help="frame names to take, e.g. t00070 or t00035,t00070")
    p.add_argument("--columns", type=int, default=3)
    p.add_argument("--title")
    p = sub.add_parser("pair")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p.add_argument("--labels", help="the two labels, e.g. id,path (default: the folder names)")
    p.add_argument("--video", action="store_true", help="also an mp4 per scene")
    p.add_argument("--fps", type=int, default=35)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json")
    p.add_argument("--gate", action="append", default=[], help="e.g. match>=97, psnr>=30, ssim>=0.98, lum>=0.9")
    p = sub.add_parser("flicker")
    p.add_argument("dir")
    p.add_argument("--heat", help="heat map file (one scene only)")
    p.add_argument("--json")
    args = parser.parse_args()
    return {"sheet": cmd_sheet, "pair": cmd_pair, "compare": cmd_compare, "flicker": cmd_flicker}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
