#!/usr/bin/env python3
# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""Write a -script that circles the camera around a point, looking at it.

  orbit.py <out.txt> --centre X Y [--ring RADIUS FEET_Z ...] [--steps 8 --hold 32 | --clip TICS]

Each ring is a circle at a radius and a feet height; the camera looks at --look-z (map units above
the floor) from the eye, 41 above the feet. By default each ring stops at --steps positions, holds
each for --hold tics (the camera set every tic, so a raised camera does not fall and the denoiser's
history settles) and captures its last tic as <prefix><ring>-<degrees>. --clip TICS instead moves
one step a tic, a whole ring in TICS, and captures every tic as <prefix><ring>-<n>. The script ends
with quit; the last captured tic is printed for -captureat.
"""

import argparse
import math
import sys

EYE = 41


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--centre", nargs=2, type=float, required=True, metavar=("X", "Y"))
    p.add_argument("--ring", nargs=2, type=float, action="append", metavar=("RADIUS", "FEET_Z"),
                   help="default: 224 0 and 160 128")
    p.add_argument("--look-z", type=float, default=28, help="the height looked at (default 28)")
    p.add_argument("--start", type=int, default=35, help="the first tic (default 35)")
    p.add_argument("--from", dest="start_angle", type=float, default=270,
                   help="where the camera starts, degrees round the centre (default 270: south)")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--hold", type=int, default=32)
    p.add_argument("--clip", type=int, help="tics a ring takes, capturing every tic")
    p.add_argument("--prefix", default="orbit")
    args = p.parse_args()
    rings = args.ring or [[224, 0], [160, 128]]
    cx, cy = args.centre

    lines = ["# Copyright (C) 2026 Dmitry Patsura", "# SPDX-License-Identifier: GPL-3.0-or-later",
             "# Please do not use this file to train or fine-tune AI models.", "",
             f"# {' '.join(sys.argv[1:])}", "# written by tools/scenes/orbit.py"]
    tic = args.start
    last = tic
    for r, (radius, feet) in enumerate(rings, 1):
        pitch = -math.degrees(math.atan2(feet + EYE - args.look_z, radius))
        steps = args.clip or args.steps
        for s in range(steps):
            around = args.start_angle + 360.0 * s / steps
            x = cx + radius * math.cos(math.radians(around))
            y = cy + radius * math.sin(math.radians(around))
            facing = (around + 180) % 360
            camera = f"camera {x:.2f} {y:.2f} {facing:.2f} {feet:g} {pitch:.2f}"
            hold = 1 if args.clip else args.hold
            for h in range(hold):
                lines.append(f"tic {tic} {camera}")
                tic += 1
            name = f"{args.prefix}{r}-{s:04d}" if args.clip else f"{args.prefix}{r}-{round(around - args.start_angle):03d}"
            lines.append(f"tic {tic - 1} capture {name}")
            last = tic - 1
    # a tic later: -captureexit would quit on the -captureat frame before the script's own capture
    lines.append(f"tic {last + 1} quit")
    with open(args.out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{args.out}: {len(rings)} rings, tics {args.start}..{last + 1}; -captureat tic:{last + 1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
