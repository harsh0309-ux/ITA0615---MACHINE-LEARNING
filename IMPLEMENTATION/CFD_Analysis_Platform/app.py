"""NumPy-Based Analysis and Visualization of CFD Simulation Output
(Velocity and Pressure Fields) - Streamlit application."""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import ml_models
from modules.data_utils import (
    SUPPORTED_EXTENSIONS,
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
    data_quality_report,
    detect_features,
    flow_parameters,
    line_probe,
    region_stats,
)
from modules.pressure_analysis import analyze_pressure, bernoulli_consistency
from modules.report_generation import generate_pdf_report
from modules.velocity_analysis import STAT_LABELS, analyze_velocity, field_statistics
from modules.visualization import (
    BASE_LAYOUT,
    add_line,
    add_markers,
    bar_chart,
    difference_plot,
    grid_contour,
    parity_plot,
    probe_plot,
    residual_map,
    streamline_plot,
    surface_plot,
    surface_3d,
    arrows_3d,
    stacked_layers_3d,
    points_3d,
    PLAIN_NAMES,
    vector_plot,
)

PROJECT_TITLE = "NumPy-Based Analysis and Visualization of CFD Simulation Output"
PROJECT_SUBTITLE = "Velocity and Pressure Fields · Fluid Dynamics"


# =====================================================
# PAGE CONFIGURATION & THEME
# =====================================================

st.set_page_config(
    page_title="CFD Velocity & Pressure Analysis",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #07111f;
    --surface: #0d1b2e;
    --surface-2: #112540;
    --border: #1e3a5f;
    --accent: #38bdf8;
    --accent-2: #6366f1;
    --text: #e2e8f0;
    --muted: #94a3b8;
}

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }

h1, h2, h3, h4 { color: #f1f5f9 !important; font-weight: 600 !important; letter-spacing: -0.01em; }
p, li, label { color: var(--text); }

/* Page hero */
.hero {
    background: linear-gradient(120deg, #0f2a47 0%, #13203d 55%, #1c1f4a 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 26px 30px;
    margin-bottom: 22px;
}
.hero .eyebrow { color: var(--accent); font-size: 0.75rem; font-weight: 600;
                 letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 6px; }
.hero h1 { font-size: 1.75rem; margin: 0 0 6px 0; padding: 0; }
.hero p { color: var(--muted); margin: 0; font-size: 0.95rem; max-width: 900px; }

/* Section titles */
.section-title { display: flex; align-items: center; gap: 10px; margin: 26px 0 10px 0; }
.section-title .bar { width: 4px; height: 20px; border-radius: 2px;
                      background: linear-gradient(var(--accent), var(--accent-2)); }
.section-title h3 { font-size: 1.1rem; margin: 0; padding: 0; }
.section-caption { color: var(--muted); font-size: 0.86rem; margin: -4px 0 12px 14px; }

/* Info cards */
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
        padding: 16px 18px; height: 100%; }
.card h4 { font-size: 0.95rem; margin: 0 0 6px 0; color: var(--accent) !important; }
.card p { font-size: 0.86rem; color: var(--muted); margin: 0; }
.step { font-size: 0.72rem; color: var(--accent-2); font-weight: 700; letter-spacing: 0.1em; }

/* Metrics */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border);
                           border-radius: 12px; padding: 14px 16px; }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: #f8fafc !important; font-size: 1.45rem !important; font-weight: 600; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: 8px 8px 0 0;
                               padding: 8px 16px; color: var(--muted); }
.stTabs [aria-selected="true"] { background: var(--surface-2); color: #f8fafc !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    background: var(--surface-2); color: #f8fafc; border: 1px solid var(--border);
    border-radius: 8px; font-weight: 500; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    border-color: var(--accent); color: var(--accent); }
.stButton > button[kind="primary"] { background: linear-gradient(90deg, #0284c7, #4f46e5); border: none; }

/* Inputs, tables, expanders */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; }
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
[data-testid="stFileUploader"] section { background: var(--surface); border: 1px dashed var(--border); border-radius: 12px; }
hr { border-color: var(--border); }

/* Sidebar */
[data-testid="stSidebar"] { background: #0a1626; border-right: 1px solid var(--border); }
.brand { padding: 4px 4px 14px 4px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }
.brand .name { font-size: 1.05rem; font-weight: 700; color: #f8fafc; }
.brand .tag { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 9px 12px; border-radius: 8px; width: 100%; margin: 0; cursor: pointer; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #10223a; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: var(--surface-2); box-shadow: inset 3px 0 0 var(--accent); }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
.status { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
          padding: 12px 14px; margin-top: 18px; font-size: 0.8rem; color: var(--muted); }
.status b { color: #f1f5f9; font-weight: 600; }
.status .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
               background: #22c55e; margin-right: 6px; }

.app-footer { text-align: center; color: var(--muted); font-size: 0.78rem;
              border-top: 1px solid var(--border); padding-top: 14px; margin-top: 36px; }
</style>
""", unsafe_allow_html=True)


# =====================================================
# UI HELPERS
# =====================================================

def hero(eyebrow: str, title: str, text: str):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None):
    st.markdown(f'<div class="section-title"><div class="bar"></div><h3>{title}</h3></div>',
                unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def card(title: str, text: str, step: str | None = None):
    step_html = f'<div class="step">{step}</div>' if step else ""
    st.markdown(f'<div class="card">{step_html}<h4>{title}</h4><p>{text}</p></div>',
                unsafe_allow_html=True)


def stats_table(stats: dict, unit: str = "") -> pd.DataFrame:
    rows = [(STAT_LABELS[k], stats[k]) for k in STAT_LABELS if k in stats]
    return pd.DataFrame(rows, columns=["Statistic", f"Value{f' [{unit}]' if unit else ''}"]).set_index("Statistic")


def histogram(values, title, color="#38bdf8", xlabel="Value"):
    fig = go.Figure(go.Histogram(x=values, nbinsx=50, marker_color=color, opacity=0.85))
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title="Count", height=380, bargap=0.03, **BASE_LAYOUT)
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch")


# =====================================================
# CACHED COMPUTATIONS
# =====================================================

@st.cache_data(show_spinner="Interpolating flow fields...")
def cached_grid_fields(data, resolution=120):
    return compute_grid_fields(data, resolution)


@st.cache_data(show_spinner=False)
def cached_derived(data, cond_tuple):
    return add_derived_fields(data, FlowConditions(*cond_tuple), cached_grid_fields(data))


@st.cache_data(show_spinner="Rendering streamlines...")
def cached_streamlines(data, density, background):
    return streamline_plot(cached_grid_fields(data), density=density, background=background)


@st.cache_data(show_spinner=False)
def cached_pdf(data):
    return generate_pdf_report(data)


def load_dataset(raw: pd.DataFrame, name: str):
    st.session_state.cfd_data = apply_column_mapping(raw, guess_column_mapping(raw.columns))
    st.session_state.dataset_name = name
    st.session_state.pop("ml_result", None)


# =====================================================
# SESSION STATE
# =====================================================

if "cfd_data" not in st.session_state:
    load_dataset(generate_sample_data(), "Sample vortex flow")

if "conditions" not in st.session_state:
    st.session_state.conditions = {
        "density": 1.225, "viscosity": 1.81e-5, "ref_length": 1.0,
        "ref_velocity": None, "ref_pressure": None, "sound_speed": 343.0,
    }

df = st.session_state.cfd_data
cond_tuple = tuple(st.session_state.conditions.values())
conditions = FlowConditions(*cond_tuple)


# =====================================================
# SIDEBAR (navigation only)
# =====================================================

PAGES = {
    "Overview": ":material/dashboard:",
    "Data Import": ":material/upload_file:",
    "Velocity Field": ":material/air:",
    "Pressure Field": ":material/speed:",
    "3D View": ":material/view_in_ar:",
    "Flow Analysis": ":material/insights:",
    "ML Prediction": ":material/model_training:",
    "Report & Export": ":material/description:",
}

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="name">🌊 CFD Field Analyzer</div>'
        '<div class="tag">Velocity &amp; Pressure Field Analysis</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
                    label_visibility="collapsed")
    st.markdown(
        f'<div class="status"><span class="dot"></span><b>Active dataset</b><br>'
        f'{st.session_state.dataset_name}<br>{len(df):,} data points</div>',
        unsafe_allow_html=True,
    )


# =====================================================
# 1. OVERVIEW
# =====================================================

if page == "Overview":

    hero("Fluid Dynamics · Project Overview", PROJECT_TITLE,
         "Load the results of a fluid flow simulation and see how fast the fluid moves, where the "
         "pressure is high or low, and where it spins. You get charts, 3D views, simple predictions "
         "and a PDF report.")

    vel = analyze_velocity(df)
    pres = analyze_pressure(df)
    params = flow_parameters(df, conditions)

    c = st.columns(5)
    c[0].metric("Data points", f"{len(df):,}")
    c[1].metric("Mean velocity", f"{vel['mean']:.4g} m/s")
    c[2].metric("Peak velocity", f"{vel['maximum']:.4g} m/s")
    c[3].metric("Pressure range", f"{pres['range']:.4g} Pa")
    c[4].metric("Reynolds number", f"{params['reynolds']:.3e}")

    fields = cached_grid_fields(df)

    section("Flow field at a glance", "Velocity magnitude and static pressure interpolated onto a regular grid.")
    a, b = st.columns(2)
    with a:
        chart(grid_contour(fields.x, fields.y, fields.speed, "speed", title="Velocity magnitude |V|", height=440))
    with b:
        chart(grid_contour(fields.x, fields.y, fields.pressure, "pressure", title="Static pressure p", height=440))

    section("Analysis workflow")
    steps = [
        ("Import", "Load CSV, Excel or Fluent/Tecplot ASCII data and map columns to x, y, u, v, p."),
        ("Analyse", "NumPy computes statistics, gradients, vorticity, Cp and dimensionless numbers."),
        ("Visualise", "Contours, vectors, streamlines, 3D surfaces, probes and feature detection."),
        ("Report", "Machine-learning surrogates, exportable datasets and an automated PDF report."),
    ]
    cols = st.columns(4)
    for i, (col, (title, text)) in enumerate(zip(cols, steps), start=1):
        with col:
            card(title, text, step=f"STEP {i:02d}")

    section("Objectives")
    o1, o2, o3 = st.columns(3)
    with o1:
        card("Numerical analysis", "Vectorised NumPy operations for field statistics, finite-difference "
             "derivatives and flow parameters on large CFD datasets.")
    with o2:
        card("Scientific visualization", "Interactive Plotly figures that reveal velocity structures, "
             "pressure distributions and regions of interest.")
    with o3:
        card("Engineering insight", "Identify stagnation points, reverse flow and pressure extremes, and "
             "validate the data against continuity and Bernoulli's principle.")


# =====================================================
# 2. DATA IMPORT
# =====================================================

elif page == "Data Import":

    hero("Step 01 · Data", "Data Import & Quality",
         "Upload your simulation file and check that the data looks right before you start. "
         "Works with CSV, Excel and text files from Fluent, Tecplot or ParaView.")

    tab_upload, tab_quality, tab_preview = st.tabs(["Upload dataset", "Quality report", "Data preview"])

    with tab_upload:
        uploaded = st.file_uploader("CFD dataset", type=SUPPORTED_EXTENSIONS, label_visibility="collapsed")

        if uploaded is not None:
            try:
                raw = read_cfd_file(uploaded.name, uploaded.getvalue())
            except Exception as error:
                st.error(f"Could not read file: {error}")
                raw = None

            if raw is not None:
                section("Column mapping", f"{len(raw):,} rows × {len(raw.columns)} columns read from "
                        f"{uploaded.name}. Confirm which column holds each quantity.")
                guess = guess_column_mapping(raw.columns)
                options = ["— select —"] + list(raw.columns)
                labels = {"x": "x coordinate", "y": "y coordinate", "u": "u velocity",
                          "v": "v velocity", "pressure": "Pressure"}
                mapping = {}
                for col, field in zip(st.columns(5), labels):
                    idx = options.index(guess[field]) if guess[field] in options else 0
                    choice = col.selectbox(labels[field], options, index=idx, key=f"map_{field}")
                    mapping[field] = None if choice == options[0] else choice
                st.dataframe(raw.head(8), width="stretch")

                if st.button("Load dataset", type="primary"):
                    try:
                        cleaned = apply_column_mapping(raw, mapping)
                        st.session_state.cfd_data = cleaned
                        st.session_state.dataset_name = uploaded.name
                        st.session_state.pop("ml_result", None)
                        st.rerun()
                    except Exception as error:
                        st.error(f"Dataset error: {error}")

        section("Demonstration datasets", "Analytic flows for exploring the platform without your own data.")
        d1, d2 = st.columns(2)
        with d1:
            card("Vortex flow", "Periodic cellular flow on a 25 × 20 grid with a linear pressure field.")
            if st.button("Load vortex flow", width="stretch"):
                load_dataset(generate_sample_data(), "Sample vortex flow")
                st.rerun()
        with d2:
            card("Flow past a cylinder", "Potential flow around a circular cylinder with two stagnation points.")
            if st.button("Load cylinder flow", width="stretch"):
                load_dataset(generate_cylinder_flow(), "Flow past a cylinder")
                st.rerun()

    with tab_quality:
        q = data_quality_report(df)
        c = st.columns(5)
        c[0].metric("Rows", f"{q['rows']:,}")
        c[1].metric("Missing values", q["missing"])
        c[2].metric("Duplicate coordinates", q["duplicate_coordinates"])
        c[3].metric("Outlier rows (|z| > 4)", q["outlier_rows"])
        c[4].metric("Point density", f"{q['point_density']:.3g} /m²")
        section("Domain extent")
        st.dataframe(pd.DataFrame({
            "Minimum": [q["x_range"][0], q["y_range"][0]],
            "Maximum": [q["x_range"][1], q["y_range"][1]],
            "Length": [q["x_range"][1] - q["x_range"][0], q["y_range"][1] - q["y_range"][0]],
        }, index=["x", "y"]), width="stretch")
        section("Statistical summary")
        st.dataframe(df.describe().T, width="stretch")

    with tab_preview:
        st.dataframe(df, width="stretch", height=520)


# =====================================================
# 3. VELOCITY FIELD
# =====================================================

elif page == "Velocity Field":

    hero("Step 02 · Analysis", "Velocity Field Analysis",
         "How fast the fluid moves, which way it goes, and where it spins.")

    vel = analyze_velocity(df)
    fields = cached_grid_fields(df)

    c = st.columns(5)
    c[0].metric("Mean |V|", f"{vel['mean']:.4g} m/s")
    c[1].metric("Maximum |V|", f"{vel['maximum']:.4g} m/s")
    c[2].metric("Std. deviation", f"{vel['std']:.4g} m/s")
    c[3].metric("Mean flow direction", f"{vel['mean_direction_deg']:.1f}°")
    c[4].metric("Reverse flow (u < 0)", f"{vel['reverse_fraction'] * 100:.1f} %")

    t1, t2, t3, t4, t5 = st.tabs(["Magnitude", "Vector field", "Streamlines", "Vorticity", "Statistics"])

    with t1:
        chart(grid_contour(fields.x, fields.y, fields.speed, "speed", title="Velocity magnitude |V| = √(u² + v²)"))
        a, b = st.columns(2)
        with a:
            chart(grid_contour(fields.x, fields.y, fields.u, "u", title="u component", height=400))
        with b:
            chart(grid_contour(fields.x, fields.y, fields.v, "v", title="v component", height=400))

    with t2:
        chart(vector_plot(df))

    with t3:
        s1, s2 = st.columns(2)
        dens = s1.slider("Streamline density", 0.5, 3.0, 1.2, 0.1)
        bg = s2.selectbox("Background field", ["speed", "pressure", "vorticity"],
                          format_func=lambda f: {"speed": "Velocity magnitude", "pressure": "Pressure",
                                                 "vorticity": "Vorticity"}[f])
        try:
            chart(cached_streamlines(df, dens, bg))
        except Exception as error:
            st.warning(f"Streamlines are unavailable for this dataset: {error}")

    with t4:
        chart(grid_contour(fields.x, fields.y, fields.vorticity, "vorticity",
                           title="Vorticity ω = ∂v/∂x − ∂u/∂y", symmetric=True))
        w = fields.vorticity
        c = st.columns(3)
        c[0].metric("Max counter-clockwise ω", f"{np.nanmax(w):.4g} 1/s")
        c[1].metric("Max clockwise ω", f"{np.nanmin(w):.4g} 1/s")
        c[2].metric("RMS vorticity", f"{np.sqrt(np.nanmean(w ** 2)):.4g} 1/s")

    with t5:
        a, b = st.columns([1, 2])
        with a:
            section("Velocity magnitude")
            st.dataframe(stats_table(vel, "m/s").style.format("{:.5g}"), width="stretch")
        with b:
            chart(histogram(np.hypot(df["u"], df["v"]), "Distribution of velocity magnitude", xlabel="|V| [m/s]"))
        section("Velocity components")
        st.dataframe(pd.DataFrame({
            "u [m/s]": field_statistics(df["u"]),
            "v [m/s]": field_statistics(df["v"]),
        }).rename(index=STAT_LABELS).T.style.format("{:.5g}"), width="stretch")


# =====================================================
# 4. PRESSURE FIELD
# =====================================================

elif page == "Pressure Field":

    hero("Step 02 · Analysis", "Pressure Field Analysis",
         "Where the pressure is high or low, and how pressure and speed are linked "
         "(faster fluid usually means lower pressure).")

    with st.expander("Fluid properties & reference conditions", icon=":material/tune:"):
        cur = st.session_state.conditions
        with st.form("conditions"):
            f = st.columns(3)
            rho = f[0].number_input("Density ρ [kg/m³]", value=cur["density"], min_value=1e-6, format="%.4f")
            mu = f[1].number_input("Dynamic viscosity μ [Pa·s]", value=cur["viscosity"], min_value=1e-12, format="%.3e")
            length = f[2].number_input("Reference length L [m]", value=cur["ref_length"], min_value=1e-9, format="%.4f")
            g = st.columns(3)
            u_ref = g[0].number_input("Reference velocity U∞ [m/s] (0 = peak |V|)",
                                      value=float(cur["ref_velocity"] or 0.0), min_value=0.0)
            p_auto = g[1].checkbox("Reference pressure = mean pressure", value=cur["ref_pressure"] is None)
            p_ref = g[1].number_input("Reference pressure p∞ [Pa]", value=float(cur["ref_pressure"] or 0.0))
            a_snd = g[2].number_input("Speed of sound a [m/s]", value=cur["sound_speed"], min_value=1e-6)
            if st.form_submit_button("Apply conditions"):
                st.session_state.conditions = {
                    "density": rho, "viscosity": mu, "ref_length": length,
                    "ref_velocity": u_ref or None, "ref_pressure": None if p_auto else p_ref,
                    "sound_speed": a_snd,
                }
                st.rerun()

    pres = analyze_pressure(df)
    params = flow_parameters(df, conditions)
    derived = cached_derived(df, cond_tuple)
    fields = cached_grid_fields(df)

    c = st.columns(5)
    c[0].metric("Mean pressure", f"{pres['mean']:.5g} Pa")
    c[1].metric("Pressure range", f"{pres['range']:.4g} Pa")
    c[2].metric("Dynamic pressure q∞", f"{params['dynamic_pressure']:.4g} Pa")
    c[3].metric("Cp (min / max)", f"{derived['cp'].min():.2f} / {derived['cp'].max():.2f}")
    c[4].metric("Reynolds / Mach", f"{params['reynolds']:.2e} / {params['mach']:.3f}")

    t1, t2, t3, t4, t5 = st.tabs(["Pressure contour", "Pressure coefficient", "Pressure gradient",
                                  "Velocity–pressure relation", "Statistics"])

    with t1:
        chart(grid_contour(fields.x, fields.y, fields.pressure, "pressure", title="Static pressure p"))

    with t2:
        cp_fig = go.Figure(go.Scatter(
            x=derived["x"], y=derived["y"], mode="markers",
            marker=dict(size=6, color=derived["cp"], colorscale="Viridis", colorbar=dict(title="Cp")),
        ))
        cp_fig.update_layout(title="Pressure coefficient Cp = (p − p∞) / (½ρU∞²)", height=520,
                             xaxis_title="x", yaxis_title="y", **BASE_LAYOUT)
        cp_fig.update_yaxes(scaleanchor="x", scaleratio=1)
        chart(cp_fig)
        st.caption(f"Reference values: U∞ = {params['ref_velocity']:.4g} m/s, "
                   f"p∞ = {params['ref_pressure']:.5g} Pa, ρ = {conditions.density:.4g} kg/m³.")

    with t3:
        dp_dy, dp_dx = np.gradient(fields.pressure, fields.y, fields.x)
        grad = np.hypot(dp_dx, dp_dy)
        chart(grid_contour(fields.x, fields.y, grad, "pressure", title="Pressure gradient magnitude |∇p|"))
        c = st.columns(3)
        c[0].metric("Max |∇p|", f"{np.nanmax(grad):.4g} Pa/m")
        c[1].metric("Mean ∂p/∂x", f"{np.nanmean(dp_dx):.4g} Pa/m")
        c[2].metric("Mean ∂p/∂y", f"{np.nanmean(dp_dy):.4g} Pa/m")
        st.caption("A negative mean ∂p/∂x indicates a favourable pressure gradient driving the flow in +x.")

    with t4:
        bern = bernoulli_consistency(df, conditions.density)
        sample = derived.sample(min(len(derived), 3000), random_state=42)
        fig = go.Figure(go.Scatter(x=sample["dynamic_pressure"], y=sample["pressure"], mode="markers",
                                   marker=dict(size=5, color="#38bdf8", opacity=0.6)))
        fig.update_layout(title="Static vs dynamic pressure", xaxis_title="Dynamic pressure ½ρ|V|² [Pa]",
                          yaxis_title="Static pressure p [Pa]", height=460, **BASE_LAYOUT)
        a, b = st.columns([2, 1])
        with a:
            chart(fig)
        with b:
            st.metric("Correlation p vs ½ρ|V|²", f"{bern['correlation']:.3f}")
            st.metric("Total-pressure spread", f"{bern['total_pressure_spread'] * 100:.1f} %")
            st.caption("For steady, inviscid, incompressible flow, Bernoulli's principle gives "
                       "p + ½ρ|V|² = constant: a correlation near −1 and a small spread. Deviations "
                       "indicate viscous losses, unsteadiness or body forces.")

    with t5:
        a, b = st.columns([1, 2])
        with a:
            section("Static pressure")
            st.dataframe(stats_table(pres, "Pa").style.format("{:.6g}"), width="stretch")
        with b:
            chart(histogram(df["pressure"], "Distribution of static pressure", "#818cf8", "p [Pa]"))


elif page == "3D View":

    hero("Step 03 · 3D", "3D Flow View",
         "See your flow in 3D. Drag to turn the view, scroll to zoom, and double-click to reset. "
         "Higher parts mean bigger values.")

    fields = cached_grid_fields(df)
    names = list(PLAIN_NAMES)
    plain = lambda n: PLAIN_NAMES[n]

    t1, t2, t3, t4 = st.tabs(["3D surface", "3D arrows", "Stacked layers", "Data points"])

    with t1:
        a, b, c = st.columns(3)
        h = a.selectbox("Height shows", names, format_func=plain, key="s3d_h")
        col = b.selectbox("Colour shows", names, index=names.index(h), format_func=plain, key="s3d_c")
        step = c.slider("Detail (lower = more detail)", 1, 6, 2, key="s3d_s")
        chart(surface_3d(fields, h, col, step=step))
        st.caption("Tip: make height = Pressure and colour = Flow speed to see both at once.")

    with t2:
        a, b = st.columns(2)
        lift = a.selectbox("Arrows float at the height of", ["flat"] + names,
                           format_func=lambda n: "Flat (no height)" if n == "flat" else plain(n), key="a3d_l")
        step = b.slider("Space between arrows", 3, 15, 6, key="a3d_s")
        chart(arrows_3d(fields, step=step, lift_field=lift))
        st.caption("Each arrow points where the fluid is going. Bigger and brighter arrows mean faster flow.")

    with t3:
        pick = st.multiselect("Layers (bottom to top)", names, default=["speed", "pressure", "vorticity"],
                              format_func=plain, key="l3d")
        if pick:
            chart(stacked_layers_3d(fields, pick))
            st.caption("Each layer is the same area, coloured by a different value. Compare them to spot links.")
        else:
            st.info("Pick at least one layer.")

    with t4:
        opts = [n for n in ["speed", "u", "v", "pressure"] if n == "speed" or n in df.columns]
        f = st.selectbox("Value", opts, format_func=plain, key="p3d")
        chart(points_3d(df, f))
        st.caption("Your raw data points, raised by their value. No smoothing is applied.")


# =====================================================
# 5. FLOW ANALYSIS
# =====================================================

elif page == "Flow Analysis":

    hero("Step 03 · Visualization", "Advanced Flow Analysis",
         "Measure values along a line, look at one area, find special spots in the flow, "
         "and compare two simulations.")

    fields = cached_grid_fields(df)
    derived = cached_derived(df, cond_tuple)
    xmin, xmax = float(df["x"].min()), float(df["x"].max())
    ymin, ymax = float(df["y"].min()), float(df["y"].max())

    t1, t2, t3, t4, t5 = st.tabs(["3D surfaces", "Line probe", "Region statistics",
                                  "Flow features", "Case comparison"])

    with t1:
        field = st.radio("Field", ["velocity", "pressure"], horizontal=True,
                         format_func=lambda f: "Velocity magnitude" if f == "velocity" else "Pressure")
        chart(surface_plot(df, field))

    with t2:
        section("Probe line", "Sample the flow along a straight line, e.g. across a wake or a boundary layer.")
        l = st.columns(5)
        x0 = l[0].number_input("Start x", value=xmin, format="%.4f")
        y0 = l[1].number_input("Start y", value=(ymin + ymax) / 2, format="%.4f")
        x1 = l[2].number_input("End x", value=xmax, format="%.4f")
        y1 = l[3].number_input("End y", value=(ymin + ymax) / 2, format="%.4f")
        n = l[4].number_input("Samples", value=200, min_value=10, max_value=2000, step=10)
        chosen = st.multiselect("Quantities", ["speed", "u", "v", "pressure", "vorticity"],
                                default=["speed", "u", "v"])
        if (x0, y0) == (x1, y1):
            st.warning("Start and end points must differ.")
        else:
            probe = line_probe(fields, (x0, y0), (x1, y1), int(n))
            a, b = st.columns(2)
            with a:
                fig = grid_contour(fields.x, fields.y, fields.speed, "speed", title="Probe location", height=420)
                chart(add_line(fig, (x0, y0), (x1, y1)))
            with b:
                if chosen:
                    chart(probe_plot(probe, chosen))
            st.download_button("Download probe data (CSV)", probe.to_csv(index=False).encode(),
                               "line_probe.csv", "text/csv")

    with t3:
        section("Region of interest", "Statistics of all points inside the selected rectangle.")
        rx = st.slider("x range", xmin, xmax, (xmin, xmax))
        ry = st.slider("y range", ymin, ymax, (ymin, ymax))
        try:
            stats = region_stats(derived, rx, ry, ["u", "v", "velocity", "pressure", "cp", "vorticity"])
            a, b = st.columns(2)
            with a:
                fig = grid_contour(fields.x, fields.y, fields.speed, "speed", title="Selected region", height=420)
                fig.add_shape(type="rect", x0=rx[0], x1=rx[1], y0=ry[0], y1=ry[1],
                              line=dict(color="#facc15", width=3, dash="dash"))
                chart(fig)
            with b:
                st.dataframe(stats.style.format("{:.5g}"), width="stretch")
        except ValueError as error:
            st.warning(str(error))

    with t4:
        feats = detect_features(df)
        c = st.columns(4)
        c[0].metric("Stagnation points", len(feats["stagnation_points"]))
        c[1].metric("Reverse-flow area", f"{feats['reverse_flow_fraction'] * 100:.1f} %")
        c[2].metric("Max pressure", f"{feats['p_max_location']['pressure']:.5g} Pa")
        c[3].metric("Min pressure", f"{feats['p_min_location']['pressure']:.5g} Pa")
        fig = grid_contour(fields.x, fields.y, fields.speed, "speed", title="Detected flow features")
        add_markers(fig, feats["reverse_flow_points"].head(2000), "Reverse flow (u < 0)", "#f472b6", "circle", 4)
        add_markers(fig, feats["stagnation_points"], "Stagnation (|V| < 2 % of max)", "#ffffff", "x", 10)
        add_markers(fig, pd.DataFrame([feats["p_max_location"]]), "Max pressure", "#ef4444", "star", 14)
        add_markers(fig, pd.DataFrame([feats["p_min_location"]]), "Min pressure", "#3b82f6", "star", 14)
        chart(fig)
        div_rms = float(np.sqrt(np.nanmean(fields.divergence ** 2)))
        scale = float(np.nanmax(fields.speed) / max(xmax - xmin, ymax - ymin)) or 1.0
        st.caption(f"Continuity check: normalised RMS divergence ∇·u = {div_rms / scale:.4f} "
                   "(≈ 0 for incompressible 2D flow).")

    with t5:
        section("Case B", "Upload a second simulation (e.g. a refined mesh). It is resampled onto the "
                "active dataset's grid and compared field by field.")
        file_b = st.file_uploader("Case B dataset", type=SUPPORTED_EXTENSIONS, key="case_b",
                                  label_visibility="collapsed")
        if file_b is not None:
            try:
                raw_b = read_cfd_file(file_b.name, file_b.getvalue())
                df_b = apply_column_mapping(raw_b, guess_column_mapping(raw_b.columns))
                fa, fb = fields, cached_grid_fields(df_b)
                cmp_field = st.selectbox("Field", ["speed", "pressure", "u", "v", "vorticity"])
                summary = pd.DataFrame({
                    "Case A": [len(df), df["velocity"].mean(), df["velocity"].max(), df["pressure"].mean()],
                    "Case B": [len(df_b), df_b["velocity"].mean(), df_b["velocity"].max(), df_b["pressure"].mean()],
                }, index=["Points", "Mean velocity", "Max velocity", "Mean pressure"])
                summary["Δ (B − A)"] = summary["Case B"] - summary["Case A"]
                summary["Δ %"] = 100 * summary["Δ (B − A)"] / summary["Case A"].replace(0, np.nan)
                st.dataframe(summary.style.format("{:.5g}"), width="stretch")
                a, b = st.columns(2)
                with a:
                    chart(grid_contour(fa.x, fa.y, fa.field(cmp_field), cmp_field, title="Case A", height=400))
                with b:
                    chart(grid_contour(fb.x, fb.y, fb.field(cmp_field), cmp_field, title="Case B", height=400))
                chart(difference_plot(fa, fb, cmp_field))
            except Exception as error:
                st.error(f"Comparison error: {error}")


# =====================================================
# 6. ML PREDICTION
# =====================================================

elif page == "ML Prediction":

    hero("Step 04 · Modelling", "Machine-Learning Field Prediction",
         "The computer learns speed or pressure from position (x, y). We test several models, "
         "pick the best one, and use it to fill in the flow in more detail.")

    TARGET_LABELS = {"u": "u velocity", "v": "v velocity", "pressure": "Pressure", "velocity": "Velocity magnitude"}

    with st.container(border=True):
        m1, m2 = st.columns([1, 2])
        target = m1.selectbox("Prediction target", ml_models.TARGETS, format_func=TARGET_LABELS.get)
        chosen = m2.multiselect("Models", ml_models.MODEL_NAMES,
                                default=["Random Forest", "Gradient Boosting", "K-Nearest Neighbors"])
        with st.expander("Hyperparameters & validation", icon=":material/tune:"):
            h = st.columns(5)
            n_est = h[0].slider("Trees (RF / GB)", 50, 500, 200, 50)
            depth = h[1].slider("Max depth (0 = none)", 0, 30, 0)
            knn = h[2].slider("Neighbours (KNN)", 1, 30, 5)
            folds = h[3].slider("CV folds (0 = off)", 0, 10, 5)
            test_size = h[4].slider("Test split", 0.1, 0.5, 0.2, 0.05)
        train = st.button("Train & compare models", type="primary", disabled=not chosen)

    if train:
        try:
            with st.spinner("Training models..."):
                st.session_state.ml_result = ml_models.compare_models(
                    df, target, chosen, {"n_estimators": n_est, "max_depth": depth or None, "n_neighbors": knn},
                    test_size=test_size, cv_folds=folds)
        except Exception as error:
            st.error(f"Training error: {error}")

    result = st.session_state.get("ml_result")

    if not result:
        st.info("Choose a target and models, then select **Train & compare models**.")
    else:
        board = result["leaderboard"]
        best = board.iloc[0]
        c = st.columns(4)
        c[0].metric("Best model", best["Model"])
        c[1].metric("Test R²", f"{best['R²']:.4f}")
        c[2].metric("RMSE", f"{best['RMSE']:.4g}")
        c[3].metric("MAE", f"{best['MAE']:.4g}")

        section("Model leaderboard", f"Target: {TARGET_LABELS[result['target']]} · ranked by test R².")
        st.dataframe(board.set_index("Model").style.format(
            {"R²": "{:.4f}", "CV R²": "{:.4f}", "MAE": "{:.4g}", "RMSE": "{:.4g}", "Train time (s)": "{:.2f}"}),
            width="stretch")

        inspect = st.selectbox("Inspect model", board["Model"].tolist())
        entry = result["models"][inspect]
        test = result["test"]
        actual = test[result["target"]].to_numpy()

        t1, t2, t3, t4 = st.tabs(["Accuracy", "Reconstructed field", "Feature importance", "Predict & export"])
        with t1:
            a, b = st.columns(2)
            with a:
                chart(parity_plot(actual, entry["predicted"], "Predicted vs actual"))
            with b:
                chart(residual_map(test["x"], test["y"], entry["predicted"] - actual))
        with t2:
            res = st.slider("Grid resolution", 30, 200, 80, 10)
            gx, gy, Z = ml_models.predict_grid(entry["model"], df, res)
            fname = "speed" if result["target"] == "velocity" else result["target"]
            fields = cached_grid_fields(df)
            a, b = st.columns(2)
            with a:
                chart(grid_contour(fields.x, fields.y, fields.field(fname), fname, title="CFD field", height=420))
            with b:
                chart(grid_contour(gx, gy, Z, fname, title=f"{inspect} prediction", height=420))
        with t3:
            imp = ml_models.feature_importance(entry["model"], test[ml_models.FEATURES], test[result["target"]])
            chart(bar_chart(imp, "feature", "importance", "Permutation importance (test set)", "std"))
        with t4:
            p = st.columns(3)
            px_ = p[0].number_input("x", value=float(df["x"].mean()), format="%.4f")
            py_ = p[1].number_input("y", value=float(df["y"].mean()), format="%.4f")
            p[2].metric(f"Predicted {TARGET_LABELS[result['target']].lower()}",
                        f"{ml_models.predict_point(entry['model'], px_, py_):.5g}")
            st.download_button(f"Download {inspect} model (.joblib)",
                               ml_models.export_model(entry["model"], result["target"], inspect),
                               f"cfd_{result['target']}_{inspect.split()[0].lower()}.joblib")


# =====================================================
# 7. REPORT & EXPORT
# =====================================================

elif page == "Report & Export":

    hero("Step 05 · Results", "Report & Export",
         "Make a PDF summary and download your data with all the calculated values.")

    derived = cached_derived(df, cond_tuple)
    vel, pres = analyze_velocity(df), analyze_pressure(df)

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            section("PDF analysis report")
            st.write("Dataset summary, velocity and pressure statistics, contour, vector and surface plots.")
            if st.button("Generate PDF report", type="primary"):
                try:
                    with st.spinner("Building report..."):
                        st.session_state.pdf = cached_pdf(df)
                except Exception as error:
                    st.error(f"Report generation error: {error}")
            if st.session_state.get("pdf"):
                st.download_button("Download report (PDF)", st.session_state.pdf,
                                   "CFD_Analysis_Report.pdf", "application/pdf")
    with b:
        with st.container(border=True):
            section("Processed dataset")
            st.write("Original fields plus |V|, dynamic and total pressure, Cp, vorticity and divergence.")
            e1, e2 = st.columns(2)
            e1.download_button("Download CSV", derived.to_csv(index=False).encode(),
                               "cfd_processed_data.csv", "text/csv", width="stretch")
            buf = io.BytesIO()
            derived.to_excel(buf, index=False, sheet_name="cfd_data")
            e2.download_button("Download Excel", buf.getvalue(), "cfd_processed_data.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")

    section("Results summary")
    st.dataframe(pd.DataFrame({
        "Velocity |V| [m/s]": {STAT_LABELS[k]: vel[k] for k in STAT_LABELS},
        "Pressure p [Pa]": {STAT_LABELS[k]: pres[k] for k in STAT_LABELS},
    }).T.style.format("{:.5g}"), width="stretch")

    section("Methodology")
    st.markdown(r"""
| Quantity | Definition | NumPy implementation |
|---|---|---|
| Velocity magnitude | $\lvert V\rvert = \sqrt{u^2 + v^2}$ | `np.hypot(u, v)` |
| Vorticity | $\omega = \partial v/\partial x - \partial u/\partial y$ | `np.gradient` (central differences) |
| Divergence | $\nabla\cdot u = \partial u/\partial x + \partial v/\partial y$ | `np.gradient` |
| Pressure gradient | $\lvert\nabla p\rvert$ | `np.gradient`, `np.hypot` |
| Dynamic pressure | $q = \tfrac12\rho\lvert V\rvert^2$ | vectorised arithmetic |
| Pressure coefficient | $C_p = (p - p_\infty)/(\tfrac12\rho U_\infty^2)$ | vectorised arithmetic |
| Reynolds number | $Re = \rho U_\infty L/\mu$ | scalar |
| Statistics | mean, std, percentiles, RMS | `np.mean`, `np.std`, `np.percentile` |

Scattered CFD points are linearly interpolated onto a regular grid (SciPy `griddata`) before derivatives
are taken. The analysis is two-dimensional, and derivative accuracy depends on mesh density.
""")


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    f'<div class="app-footer">{PROJECT_TITLE} ({PROJECT_SUBTITLE})<br>'
    'Python · NumPy · Pandas · SciPy · Plotly · scikit-learn · Streamlit</div>',
    unsafe_allow_html=True,
)
