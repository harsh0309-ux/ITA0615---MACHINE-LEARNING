import numpy as np
import pandas as pd
import pytest

from modules import ml_models
from modules.data_utils import (
    apply_column_mapping,
    generate_cylinder_flow,
    generate_sample_data,
    guess_column_mapping,
    read_cfd_file,
)
from modules.flow_physics import (
    FlowConditions,
    add_derived_fields,
    compute_grid_fields,
    detect_features,
    flow_parameters,
    line_probe,
    region_stats,
)


def solid_body_rotation(omega=2.0, n=40):
    """u = -omega*y, v = omega*x: vorticity = 2*omega, divergence = 0."""
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    return pd.DataFrame({"x": x.ravel(), "y": y.ravel(), "u": (-omega * y).ravel(),
                         "v": (omega * x).ravel(), "pressure": np.zeros(n * n)})


def test_vorticity_and_divergence_analytic():
    fields = compute_grid_fields(solid_body_rotation(omega=2.0), resolution=60)
    inner = (slice(5, -5), slice(5, -5))
    assert np.allclose(fields.vorticity[inner], 4.0, atol=1e-6)
    assert np.allclose(fields.divergence[inner], 0.0, atol=1e-6)


def test_flow_parameters_reynolds():
    df = pd.DataFrame({"x": [0, 1], "y": [0, 1], "u": [2.0, 0.0], "v": [0.0, 0.0], "pressure": [0, 0]})
    params = flow_parameters(df, FlowConditions(density=1000, viscosity=1e-3, ref_length=0.1))
    assert params["ref_velocity"] == 2.0
    assert params["reynolds"] == pytest.approx(2.0 * 0.1 / 1e-6)
    assert params["dynamic_pressure"] == pytest.approx(0.5 * 1000 * 4)


def test_cp_cylinder_stagnation_is_one():
    df = generate_cylinder_flow()
    cond = FlowConditions(ref_velocity=10.0, ref_pressure=101325.0)
    derived = add_derived_fields(df, cond)
    # Potential flow: Cp = 1 at stagnation, -3 at the shoulders
    assert derived["cp"].max() == pytest.approx(1.0, abs=1e-6)
    assert derived["cp"].min() == pytest.approx(-3.0, abs=1e-6)


def test_detect_features_cylinder():
    feats = detect_features(generate_cylinder_flow())
    assert len(feats["stagnation_points"]) >= 2
    # Inviscid potential flow never separates: u >= 0 everywhere
    assert feats["reverse_flow_fraction"] == 0.0
    assert detect_features(solid_body_rotation())["reverse_flow_fraction"] > 0


def test_line_probe_and_region():
    df = solid_body_rotation()
    fields = compute_grid_fields(df)
    probe = line_probe(fields, (-0.5, 0.0), (0.5, 0.0), 11)
    assert len(probe) == 11
    assert probe["distance"].iloc[-1] == pytest.approx(1.0)
    assert np.allclose(probe["v"], 2.0 * probe["x"], atol=1e-6)
    stats = region_stats(df, (0, 1), (0, 1), ["u", "v"])
    assert stats.loc["u", "max"] <= 0
    with pytest.raises(ValueError):
        region_stats(df, (5, 6), (5, 6))


def test_column_mapping_aliases():
    raw = pd.DataFrame({"X-Coordinate": [0, 1, 2], "Y-Coordinate": [0, 1, 2], "X-Velocity": [1, 2, "bad"],
                        "Y-Velocity": [0, 0, 0], "Static-Pressure": [1, 1, 1]})
    mapping = guess_column_mapping(raw.columns)
    assert all(mapping.values())
    out = apply_column_mapping(raw, mapping)
    assert len(out) == 2  # non-numeric row dropped
    assert "velocity" in out


def test_mapping_rejects_duplicates():
    raw = pd.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(ValueError):
        apply_column_mapping(raw, {"x": "a", "y": "a", "u": "b", "v": "b", "pressure": "b"})


def test_read_tecplot_ascii():
    text = b'TITLE="t"\nVARIABLES = "x" "y" "u" "v" "pressure"\nZONE I=2\n0 0 1 0 5\n1 1 2 0 6\n'
    df = read_cfd_file("case.dat", text)
    assert list(df.columns) == ["x", "y", "u", "v", "pressure"]
    assert len(df) == 2


def test_compare_models_runs():
    df = generate_sample_data()
    df["velocity"] = np.hypot(df["u"], df["v"])
    res = ml_models.compare_models(df, "pressure", ["Random Forest", "K-Nearest Neighbors"], cv_folds=3)
    assert set(res["leaderboard"]["Model"]) == {"Random Forest", "K-Nearest Neighbors"}
    best = res["models"][res["best"]]["model"]
    # pressure is linear in x, y -> should be learned well
    assert res["leaderboard"]["R²"].max() > 0.95
    bundle = ml_models.load_model(__import__("io").BytesIO(ml_models.export_model(best, "pressure", res["best"])))
    assert bundle["target"] == "pressure"
