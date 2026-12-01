"""NumPy-based statistics for the velocity field."""

import numpy as np


def field_statistics(values) -> dict:
    """Descriptive statistics of a 1D field computed with NumPy."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    p5, p25, p50, p75, p95 = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "count": int(a.size),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "minimum": float(np.min(a)),
        "p5": float(p5),
        "p25": float(p25),
        "median": float(p50),
        "p75": float(p75),
        "p95": float(p95),
        "maximum": float(np.max(a)),
        "rms": float(np.sqrt(np.mean(a**2))),
    }


STAT_LABELS = {
    "count": "Count", "mean": "Mean", "std": "Std. deviation", "minimum": "Minimum",
    "p5": "5th percentile", "p25": "25th percentile", "median": "Median",
    "p75": "75th percentile", "p95": "95th percentile", "maximum": "Maximum", "rms": "RMS",
}


def analyze_velocity(df) -> dict:
    u = df["u"].to_numpy(dtype=float)
    v = df["v"].to_numpy(dtype=float)
    speed = np.hypot(u, v)
    stats = field_statistics(speed)
    angle = np.degrees(np.arctan2(v, u))
    stats.update({
        "u_mean": float(np.mean(u)),
        "v_mean": float(np.mean(v)),
        "mean_direction_deg": float(np.degrees(np.arctan2(np.mean(v), np.mean(u)))),
        "reverse_fraction": float(np.mean(u < 0)),
        "turbulence_intensity": float(np.std(speed) / np.mean(speed)) if np.mean(speed) > 0 else 0.0,
        "angle_std_deg": float(np.std(angle)),
    })
    return stats
