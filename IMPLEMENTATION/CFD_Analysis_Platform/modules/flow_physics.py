"""Derived fluid-dynamics quantities for 2D CFD point data.

Scattered (x, y, u, v, p) points are interpolated onto a regular grid so that
spatial derivatives (vorticity, divergence) can be computed with central
differences, then optionally mapped back onto the original points.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata


@dataclass
class GridFields:
    """Flow fields sampled on a regular grid. Arrays have shape (ny, nx)."""

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    pressure: np.ndarray
    speed: np.ndarray
    vorticity: np.ndarray
    divergence: np.ndarray

    def field(self, name: str) -> np.ndarray:
        return getattr(self, name)


GRID_FIELD_NAMES = ["speed", "pressure", "vorticity", "divergence", "u", "v"]


def _interpolate(points, values, X, Y):
    """Linear interpolation, with nearest-neighbour fill outside the hull."""
    nearest = griddata(points, values, (X, Y), method="nearest")
    try:
        linear = griddata(points, values, (X, Y), method="linear")
    except Exception:  # degenerate (e.g. collinear) point sets
        return nearest
    return np.where(np.isnan(linear), nearest, linear)


def compute_grid_fields(df: pd.DataFrame, resolution: int = 120) -> GridFields:
    """Interpolate the flow onto a regular grid and compute derivatives."""
    temp = (
        df[["x", "y", "u", "v", "pressure"]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .groupby(["x", "y"], as_index=False)
        .mean()
    )
    if len(temp) < 4:
        raise ValueError("At least 4 distinct points are needed for derived fields.")

    x0, x1 = temp["x"].min(), temp["x"].max()
    y0, y1 = temp["y"].min(), temp["y"].max()
    if x0 == x1 or y0 == y1:
        raise ValueError("Data must span a 2D region (x and y both vary).")

    gx = np.linspace(x0, x1, resolution)
    gy = np.linspace(y0, y1, resolution)
    X, Y = np.meshgrid(gx, gy)
    points = temp[["x", "y"]].to_numpy()

    U = _interpolate(points, temp["u"].to_numpy(), X, Y)
    V = _interpolate(points, temp["v"].to_numpy(), X, Y)
    P = _interpolate(points, temp["pressure"].to_numpy(), X, Y)

    # np.gradient returns (d/d_axis0, d/d_axis1) = (d/dy, d/dx)
    du_dy, du_dx = np.gradient(U, gy, gx)
    dv_dy, dv_dx = np.gradient(V, gy, gx)

    return GridFields(
        x=gx,
        y=gy,
        u=U,
        v=V,
        pressure=P,
        speed=np.sqrt(U**2 + V**2),
        vorticity=dv_dx - du_dy,
        divergence=du_dx + dv_dy,
    )


def sample_grid(fields: GridFields, name: str, x, y) -> np.ndarray:
    """Bilinearly sample a grid field at arbitrary (x, y) locations."""
    interp = RegularGridInterpolator(
        (fields.y, fields.x), fields.field(name), bounds_error=False, fill_value=None
    )
    return interp(np.column_stack((np.asarray(y), np.asarray(x))))


@dataclass
class FlowConditions:
    """Reference conditions used for non-dimensional quantities (SI units)."""

    density: float = 1.225          # kg/m^3 (air at sea level)
    viscosity: float = 1.81e-5      # Pa.s
    ref_length: float = 1.0         # m
    ref_velocity: float | None = None  # m/s; None -> max speed in data
    ref_pressure: float | None = None  # Pa;  None -> mean pressure in data
    sound_speed: float = 343.0      # m/s


def resolve_references(df: pd.DataFrame, cond: FlowConditions) -> tuple[float, float]:
    speed = np.sqrt(df["u"] ** 2 + df["v"] ** 2)
    u_ref = cond.ref_velocity if cond.ref_velocity else float(speed.max())
    p_ref = cond.ref_pressure if cond.ref_pressure is not None else float(df["pressure"].mean())
    return u_ref, p_ref


def flow_parameters(df: pd.DataFrame, cond: FlowConditions) -> dict:
    """Global dimensionless numbers and reference values."""
    u_ref, p_ref = resolve_references(df, cond)
    q_ref = 0.5 * cond.density * u_ref**2
    nu = cond.viscosity / cond.density
    return {
        "ref_velocity": u_ref,
        "ref_pressure": p_ref,
        "dynamic_pressure": q_ref,
        "kinematic_viscosity": nu,
        "reynolds": u_ref * cond.ref_length / nu if nu > 0 else float("nan"),
        "mach": u_ref / cond.sound_speed if cond.sound_speed > 0 else float("nan"),
    }


def add_derived_fields(df: pd.DataFrame, cond: FlowConditions, fields: GridFields | None = None) -> pd.DataFrame:
    """Return a copy of df with Cp, dynamic/total pressure, vorticity and divergence."""
    out = df.copy()
    params = flow_parameters(df, cond)
    speed = np.sqrt(out["u"] ** 2 + out["v"] ** 2)
    out["velocity"] = speed
    out["dynamic_pressure"] = 0.5 * cond.density * speed**2
    out["total_pressure"] = out["pressure"] + out["dynamic_pressure"]
    q = params["dynamic_pressure"]
    out["cp"] = (out["pressure"] - params["ref_pressure"]) / q if q > 0 else np.nan

    if fields is None:
        fields = compute_grid_fields(df)
    out["vorticity"] = sample_grid(fields, "vorticity", out["x"], out["y"])
    out["divergence"] = sample_grid(fields, "divergence", out["x"], out["y"])
    return out


def detect_features(df: pd.DataFrame, stagnation_fraction: float = 0.02) -> dict:
    """Locate stagnation points, reverse flow and pressure extremes."""
    speed = np.sqrt(df["u"] ** 2 + df["v"] ** 2)
    vmax = float(speed.max())
    stagnation = df[speed <= stagnation_fraction * vmax] if vmax > 0 else df.iloc[0:0]
    reverse = df[df["u"] < 0]
    return {
        "stagnation_points": stagnation[["x", "y"]].reset_index(drop=True),
        "reverse_flow_fraction": float(len(reverse) / len(df)) if len(df) else 0.0,
        "reverse_flow_points": reverse[["x", "y"]].reset_index(drop=True),
        "p_max_location": df.loc[df["pressure"].idxmax(), ["x", "y", "pressure"]].to_dict(),
        "p_min_location": df.loc[df["pressure"].idxmin(), ["x", "y", "pressure"]].to_dict(),
        "v_max_location": df.loc[speed.idxmax(), ["x", "y"]].to_dict() | {"velocity": vmax},
    }


def line_probe(fields: GridFields, start, end, n_points: int = 200) -> pd.DataFrame:
    """Sample all grid fields along the straight line start -> end."""
    t = np.linspace(0.0, 1.0, n_points)
    xs = start[0] + t * (end[0] - start[0])
    ys = start[1] + t * (end[1] - start[1])
    length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    data = {"distance": t * length, "x": xs, "y": ys}
    for name in GRID_FIELD_NAMES:
        data[name] = sample_grid(fields, name, xs, ys)
    return pd.DataFrame(data)


def region_stats(df: pd.DataFrame, x_range, y_range, columns=None) -> pd.DataFrame:
    """Summary statistics of the points inside an axis-aligned box."""
    mask = df["x"].between(*x_range) & df["y"].between(*y_range)
    region = df[mask]
    if region.empty:
        raise ValueError("No data points fall inside the selected region.")
    cols = columns or [c for c in df.columns if c not in ("x", "y")]
    stats = region[cols].agg(["count", "mean", "std", "min", "max"]).T
    return stats


def data_quality_report(df: pd.DataFrame) -> dict:
    """Checks that matter for CFD point data, beyond missing values."""
    num = df.select_dtypes(include="number")
    z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
    outliers = int((z.abs() > 4).any(axis=1).sum())
    dup_coords = int(df.duplicated(subset=["x", "y"]).sum()) if {"x", "y"} <= set(df.columns) else 0
    area = (df["x"].max() - df["x"].min()) * (df["y"].max() - df["y"].min())
    return {
        "rows": int(len(df)),
        "missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_coordinates": dup_coords,
        "outlier_rows": outliers,
        "point_density": float(len(df) / area) if area > 0 else float("nan"),
        "x_range": (float(df["x"].min()), float(df["x"].max())),
        "y_range": (float(df["y"].min()), float(df["y"].max())),
    }
