
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["x", "y", "u", "v", "pressure"]


def generate_sample_data():

    x = np.linspace(0, 4, 25)
    y = np.linspace(0, 3, 20)

    xx, yy = np.meshgrid(x, y)

    u = np.sin(np.pi * xx / 4) * np.cos(np.pi * yy / 3)

    v = -0.5 * np.cos(np.pi * xx / 4) * np.sin(np.pi * yy / 3)

    pressure = 2 - 0.3 * xx + 0.2 * yy

    df = pd.DataFrame({
        "x": xx.flatten(),
        "y": yy.flatten(),
        "u": u.flatten(),
        "v": v.flatten(),
        "pressure": pressure.flatten()
    })

    return df


def validate_dataset(df):

    if df.empty:
        return False, "The uploaded dataset is empty."

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    try:
        for col in REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="raise")
    except (ValueError, TypeError):
        return False, "All required columns must contain numeric values."

    if df[REQUIRED_COLUMNS].isnull().any().any():
        return False, "Required columns contain missing values."

    if not np.isfinite(df[REQUIRED_COLUMNS].to_numpy()).all():
        return False, "Dataset contains infinite or invalid numeric values."

    return True, "Dataset uploaded and validated successfully."


# -----------------------------------------------------
# File loading and column mapping
# -----------------------------------------------------

import io
import re

SUPPORTED_EXTENSIONS = ["csv", "xlsx", "xls", "txt", "dat"]

COLUMN_ALIASES = {
    "x": ["x", "x-coordinate", "x_coordinate", "xcoord", "points:0", "coordinatex", "x [m]"],
    "y": ["y", "y-coordinate", "y_coordinate", "ycoord", "points:1", "coordinatey", "y [m]"],
    "u": ["u", "velocity_x", "x-velocity", "ux", "u:0", "velocity:0", "velocityu", "u [m/s]"],
    "v": ["v", "velocity_y", "y-velocity", "uy", "u:1", "velocity:1", "velocityv", "v [m/s]"],
    "pressure": ["pressure", "p", "static-pressure", "static_pressure", "pressure [pa]"],
}


def _normalise(name) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower().strip('"'))


def read_cfd_file(filename: str, content: bytes) -> pd.DataFrame:
    """Read CSV, Excel, or whitespace/comma ASCII exports (Fluent, Tecplot, ParaView)."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext in ("xlsx", "xls"):
        return pd.read_excel(io.BytesIO(content))
    if ext == "csv":
        return pd.read_csv(io.BytesIO(content), sep=None, engine="python")

    # ASCII export: drop Tecplot header lines (TITLE/VARIABLES/ZONE)
    text = content.decode("utf-8", errors="replace")
    lines = text.splitlines()
    header = None
    body = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        upper = stripped.upper()
        if upper.startswith("VARIABLES"):
            header = re.findall(r'"([^"]+)"', stripped) or stripped.split("=", 1)[1].replace(",", " ").split()
            continue
        if upper.startswith(("TITLE", "ZONE", "DT=")):
            continue
        body.append(stripped)
    if header:
        return pd.read_csv(io.StringIO("\n".join(body)), sep=r"[,\s]+", engine="python", names=header)
    return pd.read_csv(io.StringIO("\n".join(body)), sep=r"\s*,\s*|\s+", engine="python")


def guess_column_mapping(columns) -> dict:
    """Best-guess mapping {required_field: source_column or None}."""
    lookup = {_normalise(c): c for c in columns}
    mapping = {}
    for field, aliases in COLUMN_ALIASES.items():
        mapping[field] = next((lookup[a] for a in aliases if a in lookup), None)
    return mapping


def apply_column_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename/select columns, coerce to numeric, drop invalid rows, add velocity."""
    missing = [f for f in REQUIRED_COLUMNS if not mapping.get(f)]
    if missing:
        raise ValueError(f"Please map these fields: {', '.join(missing)}")
    sources = [mapping[f] for f in REQUIRED_COLUMNS]
    if len(set(sources)) != len(sources):
        raise ValueError("Each field must map to a different column.")

    out = pd.DataFrame({f: pd.to_numeric(df[mapping[f]], errors="coerce") for f in REQUIRED_COLUMNS})
    out = out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid numerical CFD data found after mapping.")
    out["velocity"] = np.sqrt(out["u"] ** 2 + out["v"] ** 2)
    return out


def generate_cylinder_flow(n_r: int = 40, n_theta: int = 72, radius: float = 0.5, u_inf: float = 10.0) -> pd.DataFrame:
    """Analytic potential flow around a cylinder: a richer demo case with stagnation points."""
    r = np.linspace(radius, 5 * radius, n_r)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    R, T = np.meshgrid(r, th)
    ur = u_inf * (1 - radius**2 / R**2) * np.cos(T)
    ut = -u_inf * (1 + radius**2 / R**2) * np.sin(T)
    u = ur * np.cos(T) - ut * np.sin(T)
    v = ur * np.sin(T) + ut * np.cos(T)
    rho = 1.225
    p = 101325 + 0.5 * rho * (u_inf**2 - (u**2 + v**2))
    return pd.DataFrame({
        "x": (R * np.cos(T)).ravel(),
        "y": (R * np.sin(T)).ravel(),
        "u": u.ravel(),
        "v": v.ravel(),
        "pressure": p.ravel(),
    })
