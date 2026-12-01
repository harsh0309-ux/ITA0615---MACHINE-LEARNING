# NumPy-Based Analysis and Visualization of CFD Simulation Output
### Velocity and Pressure Fields · Fluid Dynamics

An interactive Streamlit application for post-processing 2D CFD simulation output. NumPy handles the statistics and derivatives, and the app adds flow-physics quantities, scientific visualization, machine-learning prediction and PDF reporting.

**Pages:** Overview · Data Import · Velocity Field · Pressure Field · Flow Analysis · ML Prediction · Report & Export

## Features

| Area | Capabilities |
|---|---|
| **Data import** | CSV, Excel, Fluent / Tecplot / ParaView ASCII (`.txt`, `.dat`); automatic column detection with manual mapping; data quality report |
| **Flow physics** | Vorticity, divergence (continuity check), pressure coefficient Cp, dynamic & total pressure, Reynolds and Mach numbers |
| **Visualization** | Streamlines, velocity/pressure contours, vector fields, 3D surfaces |
| **Feature detection** | Stagnation points, reverse-flow regions, pressure and velocity extremes |
| **Probes** | Line probes (e.g. wake or boundary-layer profiles) and region statistics |
| **Case comparison** | Compare two simulations with a difference map and summary deltas |
| **Machine learning** | Compare Random Forest, Gradient Boosting, KNN, MLP and Gaussian Process models; cross-validation, parity and residual plots, permutation importance, surrogate field prediction, model export/import |
| **Export** | Derived fields as CSV/Excel, probe data, trained models, PDF report |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
streamlit run app.py
```

Try the demo datasets on the **Upload Dataset** page, or upload [data/cylinder_flow_sample.csv](data/cylinder_flow_sample.csv).

## Input format

Point data with one row per node. Column names are detected automatically (e.g. `x-coordinate`, `x-velocity`, `static-pressure` from Fluent) and can be remapped in the UI.

| Field | Meaning |
|---|---|
| `x`, `y` | Coordinates |
| `u`, `v` | Velocity components |
| `pressure` | Static pressure |

Reference conditions (density, viscosity, reference length, velocity and pressure) are set in the sidebar.

## Project structure

```
app.py                      Streamlit UI
modules/
  data_utils.py             File reading, column mapping, demo datasets
  flow_physics.py           Gridding, derivatives, Cp/Re, probes, feature detection
  ml_models.py              Model comparison, diagnostics, surrogate prediction
  visualization.py          Plotly figures
  report_generation.py      PDF report
tests/                      pytest suite (validated against analytic flows)
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The derived-quantity code is checked against analytic solutions: solid-body rotation (ω = 2Ω, ∇·u = 0) and potential flow past a cylinder (Cp = 1 at stagnation, −3 at the shoulders).

## Methodology & limitations

See the in-app **About & Methodology** page. In brief: scattered points are linearly interpolated onto a regular grid, and derivatives use central differences. Only 2D data is supported, and derivative accuracy depends on mesh density.
