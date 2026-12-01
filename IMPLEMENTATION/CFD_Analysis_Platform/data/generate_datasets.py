"""Generate test datasets in every format the app accepts.

Run from the project root:  py -3.13 data/generate_datasets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent


def lid_driven_cavity(n=61, re=100.0, nt=4000, dt=0.001, nit=50):
    """2D incompressible Navier-Stokes (projection method) in a unit cavity, lid at y=1 moving at u=1."""
    dx = dy = 1.0 / (n - 1)
    nu = 1.0 / re
    u, v, p = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for _ in range(nt):
        un, vn = u.copy(), v.copy()
        b = np.zeros_like(p)
        b[1:-1, 1:-1] = (1 / dt) * ((un[1:-1, 2:] - un[1:-1, :-2]) / (2 * dx) + (vn[2:, 1:-1] - vn[:-2, 1:-1]) / (2 * dy)) \
            - ((un[1:-1, 2:] - un[1:-1, :-2]) / (2 * dx)) ** 2 \
            - 2 * ((un[2:, 1:-1] - un[:-2, 1:-1]) / (2 * dy) * (vn[1:-1, 2:] - vn[1:-1, :-2]) / (2 * dx)) \
            - ((vn[2:, 1:-1] - vn[:-2, 1:-1]) / (2 * dy)) ** 2
        for _ in range(nit):
            pn = p.copy()
            p[1:-1, 1:-1] = ((pn[1:-1, 2:] + pn[1:-1, :-2]) * dy**2 + (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx**2
                             - b[1:-1, 1:-1] * dx**2 * dy**2) / (2 * (dx**2 + dy**2))
            p[:, -1], p[:, 0], p[0, :], p[-1, :] = p[:, -2], p[:, 1], p[1, :], 0
        u[1:-1, 1:-1] = (un[1:-1, 1:-1]
                         - un[1:-1, 1:-1] * dt / dx * (un[1:-1, 1:-1] - un[1:-1, :-2])
                         - vn[1:-1, 1:-1] * dt / dy * (un[1:-1, 1:-1] - un[:-2, 1:-1])
                         - dt / (2 * dx) * (p[1:-1, 2:] - p[1:-1, :-2])
                         + nu * (dt / dx**2 * (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, :-2])
                                 + dt / dy**2 * (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[:-2, 1:-1])))
        v[1:-1, 1:-1] = (vn[1:-1, 1:-1]
                         - un[1:-1, 1:-1] * dt / dx * (vn[1:-1, 1:-1] - vn[1:-1, :-2])
                         - vn[1:-1, 1:-1] * dt / dy * (vn[1:-1, 1:-1] - vn[:-2, 1:-1])
                         - dt / (2 * dy) * (p[2:, 1:-1] - p[:-2, 1:-1])
                         + nu * (dt / dx**2 * (vn[1:-1, 2:] - 2 * vn[1:-1, 1:-1] + vn[1:-1, :-2])
                                 + dt / dy**2 * (vn[2:, 1:-1] - 2 * vn[1:-1, 1:-1] + vn[:-2, 1:-1])))
        u[0, :], u[:, 0], u[:, -1], u[-1, :] = 0, 0, 0, 1
        v[0, :], v[-1, :], v[:, 0], v[:, -1] = 0, 0, 0, 0
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    return x, y, u, v, p


def main():
    rng = np.random.default_rng(0)

    # 1. Lid-driven cavity, Re = 100 -> Fluent-style CSV export (column names as Fluent writes them)
    x, y, u, v, p = lid_driven_cavity()
    pd.DataFrame({
        "nodenumber": np.arange(1, x.size + 1),
        "x-coordinate": x.ravel(), "y-coordinate": y.ravel(),
        "pressure": p.ravel(), "x-velocity": u.ravel(), "y-velocity": v.ravel(),
    }).to_csv(OUT / "lid_driven_cavity_Re100_fluent.csv", index=False)

    # 2. Developing channel (Poiseuille) flow with pressure drop -> Tecplot ASCII .dat
    h, L, umax, mu = 0.1, 1.0, 2.0, 1.0e-3
    xs, ys = np.meshgrid(np.linspace(0, L, 80), np.linspace(0, h, 25))
    uc = 4 * umax * ys * (h - ys) / h**2 * (1 - np.exp(-xs / (0.05 * L)))
    vc = np.zeros_like(uc)
    dpdx = -8 * mu * umax / h**2
    pc = 101325 + dpdx * xs
    with open(OUT / "channel_flow_tecplot.dat", "w") as f:
        f.write('TITLE = "Channel flow"\nVARIABLES = "X" "Y" "U" "V" "P"\n')
        f.write(f"ZONE I={xs.shape[1]}, J={xs.shape[0]}, F=POINT\n")
        for row in zip(xs.ravel(), ys.ravel(), uc.ravel(), vc.ravel(), pc.ravel()):
            f.write(" ".join(f"{val:.8e}" for val in row) + "\n")

    # 3. Lamb-Oseen vortex in a uniform stream, with sensor-like noise -> Excel
    xv, yv = np.meshgrid(np.linspace(-2, 2, 60), np.linspace(-2, 2, 60))
    r2 = xv**2 + yv**2 + 1e-12
    gamma, rc, rho, uinf = 5.0, 0.4, 1.225, 1.0
    vt = gamma / (2 * np.pi * np.sqrt(r2)) * (1 - np.exp(-r2 / rc**2))
    uv = uinf - vt * yv / np.sqrt(r2)
    vv = vt * xv / np.sqrt(r2)
    pv = 101325 - 0.5 * rho * (uv**2 + vv**2 - uinf**2)
    noise = lambda a: a + rng.normal(0, 0.01 * np.std(a), a.shape)
    pd.DataFrame({
        "X [m]": xv.ravel(), "Y [m]": yv.ravel(),
        "U [m/s]": noise(uv).ravel(), "V [m/s]": noise(vv).ravel(), "Pressure [Pa]": noise(pv).ravel(),
    }).to_excel(OUT / "vortex_in_stream.xlsx", index=False)

    # 4. Same cavity on a coarser mesh -> second case for the Case Comparison tab
    xc, yc, uc2, vc2, pc2 = lid_driven_cavity(n=31, dt=0.002, nt=2000)
    pd.DataFrame({"x": xc.ravel(), "y": yc.ravel(), "u": uc2.ravel(), "v": vc2.ravel(),
                  "pressure": pc2.ravel()}).to_csv(OUT / "lid_driven_cavity_Re100_coarse.csv", index=False)

    for f in sorted(OUT.iterdir()):
        if f.suffix != ".py":
            print(f"{f.name:40s} {f.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
