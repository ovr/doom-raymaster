#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Where rt_relief.cpp's height filter comes from: DeepBump's heights of the IWADs' textures and a
filter of the grey fitted to them (numpy, opencv-python for the network, which it runs through cv2.dnn).

  relief.py ml --model deepbump256.onnx --out DIR [--iwad WAD]...
      DeepBump (github.com/HugoTini/DeepBump, GPL-3.0; its deepbump256.onnx is not in the repository)
      on every wall texture (its columns image, (widthmask+1) x 128) and flat: the grey doubled in
      size, 256 tiles wrapping, the normals integrated on the torus (Frankot-Chellappa) and halved
      back. DIR/<wad>/<wall|flat>_<NAME>.npz holds the palette indices and the height in texels.
  relief.py fit DIR [--iwad WAD]... [--sheet PNG [--show NAME,...]]
      the filter: h = sum over sigma of a G*g + (b d/dx + c d/dy) G*g, g the grey (mean of the
      channels), G a Gaussian, fitted by least squares per texel against DeepBump's height less its
      blur of sigma 8, each texture normalised. Scored on the half it was not fitted on (correlation
      of heights and of slopes, also of the old luma plateau), then fitted on all; prints kWeights.
  relief.py pgm DIR --out DIR2
      DeepBump's heights as -rtreliefdir maps, DIR2/<wad>/<wall|flat>_<NAME>.pgm, to look at the
      network's relief in the game itself.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wad as W  # noqa: E402

WADS = r"C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads"
DEFAULT_IWADS = [os.path.join(WADS, "DOOM.WAD"), os.path.join(WADS, "DOOM2.WAD")]
SIGMAS = [0.5, 1, 2, 4, 8]
HIGHPASS = 8.0          # wider waves are the integration's, not shape
LOW, HIGH = 0.02, 0.98  # the percentiles that span the depth
MIN_SPAN = 0.8          # rt_relief.cpp's kMinSpan, in the filter's units
# Flat in rt/data/relief.txt: left out of the fit.
FLAT_NAMES = ("NUKAGE", "FWATER", "LAVA", "BLOOD", "SLIME", "F_SKY", "SFALL", "BFALL", "FIREBLU",
              "FIRELAV", "FIREMAG", "FIREWAL", "SKY")
TILE, STRIDE, UPSCALE = 256, 64, 2


def tag_of(iwad):
    return os.path.splitext(os.path.basename(iwad))[0].lower()


def images(w):
    """(kind, name) -> palette indices as the game builds them: walls as their columns image."""
    out = {}
    for name in w.texture_names():
        rows = W.compose_texture(w, name)
        a = np.array([[0 if v is None else v for v in r] for r in rows], np.uint8)
        pw = 1
        while pw * 2 <= a.shape[1]:     # id's texturewidthmask + 1
            pw *= 2
        out[("wall", name)] = a[np.arange(128) % a.shape[0]][:, np.arange(pw)]
    for name in w.flat_names():
        out[("flat", name)] = np.frombuffer(w.get(name), np.uint8).reshape(64, 64)
    return out


def freqs(h, w):
    return np.fft.fftfreq(w)[None, :], np.fft.fftfreq(h)[:, None]


def gauss(u, v, s):
    return np.exp(-2 * np.pi ** 2 * s * s * (u * u + v * v))


def highpass(z, s=HIGHPASS):
    u, v = freqs(*z.shape)
    return np.real(np.fft.ifft2(np.fft.fft2(z) * (1 - gauss(u, v, s))))


# --- ml

def normals(net, grey):
    """DeepBump's normals of a tiling grey image: 256 tiles every 64 texels, Hann-weighted, wrapping."""
    h, w = grey.shape
    win = np.outer(np.hanning(TILE + 2)[1:-1], np.hanning(TILE + 2)[1:-1]).astype(np.float32) + 1e-4
    acc = np.zeros((3, h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    span = np.arange(TILE)
    for oy in range(0, max(h, STRIDE), STRIDE):
        for ox in range(0, max(w, STRIDE), STRIDE):
            ry, rx = (oy + span) % h, (ox + span) % w
            net.setInput(grey[np.ix_(ry, rx)][None, None].astype(np.float32))
            np.add.at(acc, (slice(None), ry[:, None], rx[None, :]), net.forward()[0] * win)
            np.add.at(weight, (ry[:, None], rx[None, :]), win)
    n = acc / weight - 0.5
    return n / np.sqrt((n * n).sum(0, keepdims=True))


def integrate(n):
    """Frankot-Chellappa on the torus: the height whose slopes best match the normals (green up)."""
    nz = np.maximum(n[2], 0.2)
    P, Q = np.fft.fft2(-n[0] / nz), np.fft.fft2(n[1] / nz)
    u, v = freqs(*n.shape[1:])
    den = (2 * np.pi) ** 2 * (u * u + v * v)
    den[0, 0] = 1
    Z = -1j * 2 * np.pi * (u * P + v * Q) / den
    Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))


def ml(args):
    import cv2
    net = cv2.dnn.readNetFromONNX(args.model)
    start, count = time.time(), 0
    for iwad in args.iwad or DEFAULT_IWADS:
        w = W.Wad.read(iwad)
        pal = np.array(W.playpal(w), np.float32)
        os.makedirs(os.path.join(args.out, tag_of(iwad)), exist_ok=True)
        for (kind, name), idx in images(w).items():
            path = os.path.join(args.out, tag_of(iwad), f"{kind}_{name}.npz")
            if os.path.exists(path):
                continue
            grey = pal[idx].mean(2) / 255.0
            h, wd = grey.shape
            big = cv2.resize(np.tile(grey, (3, 3)), (3 * wd * UPSCALE, 3 * h * UPSCALE), interpolation=cv2.INTER_CUBIC)
            big = big[h * UPSCALE:2 * h * UPSCALE, wd * UPSCALE:2 * wd * UPSCALE]
            z = integrate(normals(net, big)) / UPSCALE
            z = cv2.resize(z.astype(np.float32), (wd, h), interpolation=cv2.INTER_AREA)
            np.savez_compressed(path, indices=idx, height=z)
            count += 1
    print(f"{count} textures and flats in {time.time() - start:.0f} s")


# --- fit

def load(hdir, iwads):
    data = []
    for iwad in iwads:
        pal = np.array(W.playpal(W.Wad.read(iwad)), np.float64)
        for path in sorted(glob.glob(os.path.join(hdir, tag_of(iwad), "*.npz"))):
            kind, name = os.path.basename(path)[:-4].split("_", 1)
            if name.startswith(FLAT_NAMES):
                continue
            f = np.load(path)
            rgb = pal[f["indices"]]
            data.append(dict(name=f"{tag_of(iwad)} {kind} {name}", rgb=rgb, grey=rgb.mean(2) / 255.0,
                             target=highpass(f["height"].astype(np.float64))))
    return data


def features(grey):
    G = np.fft.fft2(grey - grey.mean())
    u, v = freqs(*grey.shape)
    out = []
    for s in SIGMAS:
        k = G * gauss(u, v, s)
        out += [np.real(np.fft.ifft2(k)), np.real(np.fft.ifft2(k * 2j * np.pi * u)), np.real(np.fft.ifft2(k * 2j * np.pi * v))]
    return np.stack(out, -1)    # the high-pass is in the target; the game applies it after the filter


def solve(data):
    X = np.concatenate([d["feat"].reshape(-1, d["feat"].shape[-1]) / np.sqrt(d["target"].size) for d in data])
    Y = np.concatenate([(d["target"] / (d["target"].std() + 1e-9)).ravel() / np.sqrt(d["target"].size) for d in data])
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-20))


def slopes(z):
    return np.stack([np.roll(z, -1, 1) - np.roll(z, 1, 1), np.roll(z, -1, 0) - np.roll(z, 1, 0)])


def plateau(rgb):
    """The first relief: luma blurred, less most of its local mean, stretched, then a plateau."""
    l = (rgb @ np.array([0.2126, 0.7152, 0.0722])) / 255.0
    for _ in range(2):
        for ax in (0, 1):
            l = (np.roll(l, 1, ax) + 2 * l + np.roll(l, -1, ax)) / 4
    m = l
    for _ in range(2):
        for ax in (0, 1):
            m = sum(np.roll(m, s, ax) for s in range(-4, 5)) / 9
    b = l - 0.85 * m
    lo, hi = np.quantile(b, [LOW, HIGH])
    t = np.clip((1 - (hi - b) / max(hi - lo, 0.15) - 0.1) / 0.5, 0, 1)
    return t * t * (3 - 2 * t)


def fit(args):
    data = load(args.hdir, args.iwad or DEFAULT_IWADS)
    for d in data:
        d["feat"] = features(d["grey"])
    coef = solve(data[0::2])
    rf, rs, pf, ps = [], [], [], []
    for d in data[1::2]:
        p, o = d["feat"] @ coef, plateau(d["rgb"])
        rf.append(corr(p, d["target"]))
        rs.append(corr(slopes(p), slopes(d["target"])))
        pf.append(corr(o, d["target"]))
        ps.append(corr(slopes(o), slopes(d["target"])))
    print(f"{len(data)} textures and flats; on the half left out, correlation with DeepBump:")
    print(f"  fitted filter: heights {np.mean(rf):.3f} (p10 {np.percentile(rf, 10):.3f}), slopes {np.mean(rs):.3f}")
    print(f"  luma plateau:  heights {np.mean(pf):.3f} (p10 {np.percentile(pf, 10):.3f}), slopes {np.mean(ps):.3f}")
    coef = solve(data)
    print("constexpr double kWeights[][3] = {")
    for k in range(len(SIGMAS)):
        print("\t{ " + ", ".join(f"{c:.6f}" for c in coef[3 * k:3 * k + 3]) + " },")
    print("};")
    if args.sheet:
        sheet(args, data, coef)


def stretch(z):
    lo, hi = np.quantile(z, [LOW, HIGH])
    return np.clip(1 - (hi - z) / max(hi - lo, 1e-9), 0, 1)


def lit(z):
    """The height 4 texels deep, lit from the upper left at a graze."""
    z = stretch(z) * 4
    n = np.stack([-(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2, (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 2, np.ones_like(z)])
    n /= np.sqrt((n * n).sum(0))
    light = np.array([-0.6, 0.5, 0.62]) / np.linalg.norm([-0.6, 0.5, 0.62])
    return np.clip(np.tensordot(light, n, 1), 0, 1)


def sheet(args, data, coef):
    """Per texture: the texture, DeepBump's height and it lit, the filter's, the luma plateau's."""
    import cv2
    show = set(args.show.upper().split(",")) if args.show else None
    lines = []
    for d in data:
        if show and d["name"].split()[-1] not in show:
            continue
        p = d["feat"] @ coef
        cells = [d["rgb"] / 255, stretch(d["target"]), lit(d["target"]), stretch(p), lit(p), plateau(d["rgb"]), lit(plateau(d["rgb"]))]
        row = []
        for c in cells:
            c = np.repeat(c[..., None], 3, 2) if c.ndim == 2 else c
            c = np.tile(c, (2, 1, 1)) if c.shape[0] <= 64 else c
            f = min(192 / c.shape[1], 128 / c.shape[0])
            c = cv2.resize(c.astype(np.float32), (int(c.shape[1] * f), int(c.shape[0] * f)), interpolation=cv2.INTER_NEAREST)
            cell = np.zeros((128, 192, 3), np.float32)
            cell[:c.shape[0], :c.shape[1]] = c
            row.append(cell)
        row = (np.concatenate(row, 1) * 255).astype(np.uint8)
        bar = np.zeros((14, row.shape[1], 3), np.uint8)
        cv2.putText(bar, d["name"], (2, 11), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 80), 1)
        lines += [bar, row]
    cv2.imwrite(args.sheet, np.concatenate(lines, 0)[..., ::-1])
    print("sheet", args.sheet, "(texture | DeepBump h, lit | filter h, lit | luma plateau h, lit)")


# --- pgm

def pgm(args):
    for wdir in sorted(glob.glob(os.path.join(args.hdir, "*"))):
        if not os.path.isdir(wdir):
            continue
        os.makedirs(os.path.join(args.out, os.path.basename(wdir)), exist_ok=True)
        maps = sorted(glob.glob(os.path.join(wdir, "*.npz")))
        for path in maps:
            img = np.round(stretch(highpass(np.load(path)["height"].astype(np.float64))) * 255).astype(np.uint8)
            with open(os.path.join(args.out, os.path.basename(wdir), os.path.basename(path)[:-4] + ".pgm"), "wb") as f:
                f.write(b"P5 %d %d 255\n" % (img.shape[1], img.shape[0]) + img.tobytes())
        print(f"{os.path.basename(wdir)}: {len(maps)} maps")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ml")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iwad", action="append")
    p = sub.add_parser("fit")
    p.add_argument("hdir")
    p.add_argument("--iwad", action="append")
    p.add_argument("--sheet", default="")
    p.add_argument("--show", default="")
    p = sub.add_parser("pgm")
    p.add_argument("hdir")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"ml": ml, "fit": fit, "pgm": pgm}[args.cmd](args)


main()
