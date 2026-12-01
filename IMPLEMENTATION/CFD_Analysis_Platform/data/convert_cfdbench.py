"""Convert one CFDBench case (u.npy, v.npy) into a CSV this app can upload.

CFDBench stores velocity only, on a 64x64 grid, usually with a time axis:
u.npy / v.npy shape = (time_steps, 64, 64) or (64, 64).
It has no coordinates and no pressure, so:
  * x, y are generated on a uniform grid over --width x --height (metres)
  * pressure is ESTIMATED from Bernoulli: p = p_ref - 0.5*rho*|V|^2
    (valid only for inviscid flow; treat it as approximate)

Usage (from the project root):
  py -3.13 data/convert_cfdbench.py path/to/cavity/bc/case0000
  py -3.13 data/convert_cfdbench.py path/to/case0000 --frame 50 --width 1 --height 1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir", type=Path, help="folder containing u.npy and v.npy")
    ap.add_argument("--frame", type=int, default=-1, help="time step to export (default: last)")
    ap.add_argument("--width", type=float, default=1.0, help="domain length in x [m]")
    ap.add_argument("--height", type=float, default=1.0, help="domain length in y [m]")
    ap.add_argument("--rho", type=float, default=1.0, help="density for the pressure estimate")
    ap.add_argument("--out", type=Path, default=None, help="output CSV path")
    args = ap.parse_args()

    u = np.load(args.case_dir / "u.npy")
    v = np.load(args.case_dir / "v.npy")
    print(f"u.npy shape {u.shape}, v.npy shape {v.shape}")

    if u.ndim == 3:
        u, v = u[args.frame], v[args.frame]
        print(f"Using time step {args.frame}")
    elif u.ndim != 2:
        raise SystemExit(f"Unexpected array shape {u.shape}")

    ny, nx = u.shape
    x, y = np.meshgrid(np.linspace(0, args.width, nx), np.linspace(0, args.height, ny))
    pressure = -0.5 * args.rho * (u**2 + v**2)  # gauge pressure estimate, p_ref = 0

    df = pd.DataFrame({"x": x.ravel(), "y": y.ravel(), "u": u.ravel(), "v": v.ravel(),
                       "pressure": pressure.ravel()})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    parts = args.case_dir.parts[-3:]
    out = args.out or Path(__file__).parent / ("cfdbench_" + "_".join(parts) + ".csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} points -> {out}")


if __name__ == "__main__":
    main()
