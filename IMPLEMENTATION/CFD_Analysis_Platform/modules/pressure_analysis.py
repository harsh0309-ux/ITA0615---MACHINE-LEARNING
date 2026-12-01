"""NumPy-based statistics for the pressure field."""

import numpy as np

from modules.velocity_analysis import field_statistics


def analyze_pressure(df) -> dict:
    p = df["pressure"].to_numpy(dtype=float)
    stats = field_statistics(p)
    stats["range"] = stats["maximum"] - stats["minimum"]
    return stats


def bernoulli_consistency(df, density: float) -> dict:
    """How well p + 0.5*rho*|V|^2 stays constant (inviscid, steady flow check)."""
    speed_sq = df["u"].to_numpy(dtype=float) ** 2 + df["v"].to_numpy(dtype=float) ** 2
    p = df["pressure"].to_numpy(dtype=float)
    dyn = 0.5 * density * speed_sq
    total = p + dyn
    corr = float(np.corrcoef(p, dyn)[0, 1]) if np.std(p) > 0 and np.std(dyn) > 0 else float("nan")
    spread = float(np.std(total) / np.ptp(p)) if np.ptp(p) > 0 else float("nan")
    return {"correlation": corr, "total_pressure_spread": spread}
