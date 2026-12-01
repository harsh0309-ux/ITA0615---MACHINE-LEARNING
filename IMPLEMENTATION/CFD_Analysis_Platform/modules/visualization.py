
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff

from scipy.interpolate import griddata


# Create a smooth, regular grid from scattered CFD coordinates
def create_grid(df, field, resolution=100):

    temp = df[["x", "y", field]].copy()

    temp = temp.replace([np.inf, -np.inf], np.nan)
    temp = temp.dropna()

    # Combine duplicate coordinates
    temp = temp.groupby(["x", "y"], as_index=False)[field].mean()

    if len(temp) < 3:
        raise ValueError("Not enough CFD data points for interpolation.")

    x = temp["x"].to_numpy()
    y = temp["y"].to_numpy()
    values = temp[field].to_numpy()

    points = np.column_stack((x, y))

    # Create a regular grid
    grid_x = np.linspace(x.min(), x.max(), resolution)
    grid_y = np.linspace(y.min(), y.max(), resolution)

    X, Y = np.meshgrid(grid_x, grid_y)

    # Linear interpolation
    try:
        Z = griddata(
            points,
            values,
            (X, Y),
            method="linear"
        )

        # Fill missing boundary areas using nearest interpolation
        Z_nearest = griddata(
            points,
            values,
            (X, Y),
            method="nearest"
        )

        Z = np.where(np.isnan(Z), Z_nearest, Z)

    except Exception:
        Z = griddata(
            points,
            values,
            (X, Y),
            method="nearest"
        )

    grid = pd.DataFrame(
        Z,
        index=grid_y,
        columns=grid_x
    )

    return grid


# Calculate velocity magnitude
def add_velocity(df):

    temp = df.copy()

    temp["velocity"] = np.sqrt(
        temp["u"]**2 + temp["v"]**2
    )

    return temp


# Velocity contour plot
def velocity_plot(df):

    temp = add_velocity(df)

    grid = create_grid(temp, "velocity")

    fig = go.Figure(
        data=go.Contour(
            x=grid.columns,
            y=grid.index,
            z=grid.values,
            colorscale="Turbo",
            ncontours=30,
            connectgaps=True,
            colorbar=dict(title="Velocity"),
            contours=dict(
                coloring="heatmap",
                showlines=False
            )
        )
    )

    fig.update_layout(
        title="Velocity Magnitude Contour",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        template="plotly_dark",
        height=550
    )

    return fig


# Pressure contour plot
def pressure_plot(df):

    grid = create_grid(df, "pressure")

    fig = go.Figure(
        data=go.Contour(
            x=grid.columns,
            y=grid.index,
            z=grid.values,
            colorscale="Viridis",
            ncontours=30,
            connectgaps=True,
            colorbar=dict(title="Pressure"),
            contours=dict(
                coloring="heatmap",
                showlines=False
            )
        )
    )

    fig.update_layout(
        title="Pressure Field Contour",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        template="plotly_dark",
        height=550
    )

    return fig


# Velocity vector plot with controlled point count
def vector_plot(df):

    temp = df[["x", "y", "u", "v"]].dropna()

    # Limit arrows to prevent browser freezing
    max_points = 1200

    if len(temp) > max_points:
        indices = np.linspace(
            0,
            len(temp) - 1,
            max_points,
            dtype=int
        )
        temp = temp.iloc[indices]

    fig = ff.create_quiver(
        temp["x"].to_numpy(),
        temp["y"].to_numpy(),
        temp["u"].to_numpy(),
        temp["v"].to_numpy(),
        scale=0.2,
        arrow_scale=0.3,
        name="Velocity Vectors"
    )

    fig.update_layout(
        title="CFD Velocity Vector Field",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        template="plotly_dark",
        height=550
    )

    return fig


# 3D surface plot
def surface_plot(df, field):

    temp = df.copy()

    if field == "velocity":
        temp = add_velocity(temp)

    if field not in temp.columns:
        raise ValueError(f"Field '{field}' is not available.")

    grid = create_grid(
        temp,
        field,
        resolution=100
    )

    fig = go.Figure(
        data=[
            go.Surface(
                x=grid.columns,
                y=grid.index,
                z=grid.values,
                colorscale="Turbo",
                colorbar=dict(title=field.capitalize()),
                showscale=True
            )
        ]
    )

    fig.update_layout(
        title=f"3D {field.capitalize()} Distribution",
        scene=dict(
            xaxis_title="X Coordinate",
            yaxis_title="Y Coordinate",
            zaxis_title=field.capitalize()
        ),
        template="plotly_dark",
        height=600
    )

    return fig


# =====================================================
# Advanced plots (derived fields, streamlines, ML diagnostics)
# =====================================================

FIELD_STYLE = {
    "speed": ("Velocity magnitude", "Turbo"),
    "pressure": ("Pressure", "Viridis"),
    "vorticity": ("Vorticity ω_z", "RdBu_r"),
    "divergence": ("Divergence ∇·u", "PiYG"),
    "u": ("u velocity", "Plasma"),
    "v": ("v velocity", "Plasma"),
    "cp": ("Pressure coefficient Cp", "Viridis"),
}

BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=60, r=30, t=60, b=50),
)


def grid_contour(gx, gy, Z, field, title=None, symmetric=False, height=520):
    label, scale = FIELD_STYLE.get(field, (field, "Turbo"))
    kwargs = {}
    if symmetric:
        lim = float(np.nanpercentile(np.abs(Z), 99)) or 1.0
        kwargs = dict(zmin=-lim, zmax=lim, zmid=0)
    fig = go.Figure(go.Contour(
        x=gx, y=gy, z=Z, colorscale=scale, ncontours=40,
        contours=dict(coloring="heatmap", showlines=False),
        colorbar=dict(title=label), **kwargs,
    ))
    fig.update_layout(title=title or label, xaxis_title="x", yaxis_title="y", height=height, **BASE_LAYOUT)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def streamline_plot(fields, density=1.2, resolution=60, background="speed", height=560):
    """Streamlines over a background contour. Uses a coarse resampled grid for speed."""
    from scipy.interpolate import RegularGridInterpolator

    gx = np.linspace(fields.x[0], fields.x[-1], resolution)
    gy = np.linspace(fields.y[0], fields.y[-1], resolution)
    X, Y = np.meshgrid(gx, gy)
    pts = np.column_stack((Y.ravel(), X.ravel()))
    U = RegularGridInterpolator((fields.y, fields.x), fields.u)(pts).reshape(X.shape)
    V = RegularGridInterpolator((fields.y, fields.x), fields.v)(pts).reshape(X.shape)

    stream = ff.create_streamline(gx, gy, U, V, density=density, arrow_scale=0.04 * (gx[-1] - gx[0]))
    stream.data[0].update(line=dict(color="white", width=1), name="Streamlines")

    label, scale = FIELD_STYLE.get(background, (background, "Turbo"))
    fig = go.Figure(go.Contour(
        x=fields.x, y=fields.y, z=fields.field(background), colorscale=scale, ncontours=40,
        contours=dict(coloring="heatmap", showlines=False), colorbar=dict(title=label), opacity=0.9,
    ))
    fig.add_traces(stream.data)
    fig.update_layout(title=f"Streamlines over {label.lower()}", xaxis_title="x", yaxis_title="y",
                      height=height, showlegend=False, **BASE_LAYOUT)
    fig.update_xaxes(range=[gx[0], gx[-1]])
    fig.update_yaxes(range=[gy[0], gy[-1]], scaleanchor="x", scaleratio=1)
    return fig


def add_markers(fig, df_points, name, color, symbol="x", size=9):
    if df_points is None or len(df_points) == 0:
        return fig
    fig.add_trace(go.Scatter(x=df_points["x"], y=df_points["y"], mode="markers", name=name,
                             marker=dict(color=color, symbol=symbol, size=size, line=dict(width=1, color="black"))))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15))
    return fig


def add_line(fig, start, end, name="Probe line"):
    fig.add_trace(go.Scatter(x=[start[0], end[0]], y=[start[1], end[1]], mode="lines+markers", name=name,
                             line=dict(color="#facc15", width=3, dash="dash")))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.15))
    return fig


def probe_plot(probe_df, fields_to_plot):
    fig = go.Figure()
    for f in fields_to_plot:
        fig.add_trace(go.Scatter(x=probe_df["distance"], y=probe_df[f], mode="lines",
                                 name=FIELD_STYLE.get(f, (f,))[0]))
    fig.update_layout(title="Line probe profile", xaxis_title="Distance along line",
                      yaxis_title="Value", height=420, legend=dict(orientation="h", y=-0.2), **BASE_LAYOUT)
    return fig


def parity_plot(actual, predicted, title="Predicted vs actual"):
    lo, hi = float(min(np.min(actual), np.min(predicted))), float(max(np.max(actual), np.max(predicted)))
    fig = go.Figure([
        go.Scatter(x=actual, y=predicted, mode="markers", marker=dict(size=5, color="#38bdf8", opacity=0.6), name="Test points"),
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#f87171", dash="dash"), name="Ideal"),
    ])
    fig.update_layout(title=title, xaxis_title="Actual", yaxis_title="Predicted", height=440, **BASE_LAYOUT)
    return fig


def residual_map(x, y, residual, title="Residuals over the domain"):
    lim = float(np.nanmax(np.abs(residual))) or 1.0
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=7, color=residual, colorscale="RdBu_r", cmin=-lim, cmax=lim, colorbar=dict(title="Residual")),
    ))
    fig.update_layout(title=title, xaxis_title="x", yaxis_title="y", height=440, **BASE_LAYOUT)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def bar_chart(df, x, y, title, error=None):
    fig = go.Figure(go.Bar(x=df[x], y=df[y], marker_color="#38bdf8",
                           error_y=dict(type="data", array=df[error]) if error else None))
    fig.update_layout(title=title, height=380, **BASE_LAYOUT)
    return fig


def difference_plot(fields_a, fields_b, field):
    """Field difference B - A after resampling B onto A's grid."""
    from scipy.interpolate import RegularGridInterpolator

    X, Y = np.meshgrid(fields_a.x, fields_a.y)
    interp = RegularGridInterpolator((fields_b.y, fields_b.x), fields_b.field(field), bounds_error=False, fill_value=np.nan)
    Zb = interp(np.column_stack((Y.ravel(), X.ravel()))).reshape(X.shape)
    return grid_contour(fields_a.x, fields_a.y, Zb - fields_a.field(field), field,
                        title=f"Difference (Case B − Case A): {FIELD_STYLE.get(field, (field,))[0]}", symmetric=True)


# =====================================================
# 3D views (simple names for everyday users)
# =====================================================

PLAIN_NAMES = {
    "speed": "Flow speed",
    "u": "Left-right speed (u)",
    "v": "Up-down speed (v)",
    "pressure": "Pressure",
    "vorticity": "Spin (vorticity)",
    "divergence": "Spreading (divergence)",
}

SCENE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=0, r=0, t=50, b=0),
)


def _thin(fields, step):
    """Take every `step`-th grid point so 3D plots stay fast."""
    sl = (slice(None, None, step), slice(None, None, step))
    return fields.x[::step], fields.y[::step], sl


def surface_3d(fields, height_field="speed", color_field=None, step=2, height=650):
    """Hill-style 3D surface: height shows one value, colour can show another."""
    color_field = color_field or height_field
    gx, gy, sl = _thin(fields, step)
    Z = fields.field(height_field)[sl]
    C = fields.field(color_field)[sl]
    _, scale = FIELD_STYLE.get(color_field, (color_field, "Turbo"))
    fig = go.Figure(go.Surface(
        x=gx, y=gy, z=Z, surfacecolor=C, colorscale=scale,
        colorbar=dict(title=PLAIN_NAMES.get(color_field, color_field)),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True)),
        hovertemplate="x=%{x:.3g}<br>y=%{y:.3g}<br>value=%{z:.4g}<extra></extra>",
    ))
    fig.update_layout(
        title=f"3D view: {PLAIN_NAMES.get(height_field, height_field)}",
        scene=dict(xaxis_title="x", yaxis_title="y",
                   zaxis_title=PLAIN_NAMES.get(height_field, height_field),
                   aspectmode="manual", aspectratio=dict(x=1.4, y=1, z=0.6)),
        height=height, **SCENE_LAYOUT,
    )
    return fig


def arrows_3d(fields, step=6, lift_field="pressure", height=650):
    """3D arrows (cones) showing flow direction. Arrows float at a height set by `lift_field`."""
    gx, gy, sl = _thin(fields, step)
    X, Y = np.meshgrid(gx, gy)
    U, V = fields.u[sl], fields.v[sl]
    if lift_field == "flat":
        Z = np.zeros_like(U)
    else:
        Z = fields.field(lift_field)[sl]
    ok = np.isfinite(U) & np.isfinite(V) & np.isfinite(Z)
    fig = go.Figure(go.Cone(
        x=X[ok], y=Y[ok], z=Z[ok], u=U[ok], v=V[ok], w=np.zeros(ok.sum()),
        colorscale="Turbo", sizemode="scaled", sizeref=0.6, anchor="tail",
        colorbar=dict(title="Flow speed"),
        hovertemplate="x=%{x:.3g}<br>y=%{y:.3g}<br>speed=%{norm:.4g}<extra></extra>",
    ))
    zname = "flat" if lift_field == "flat" else PLAIN_NAMES.get(lift_field, lift_field)
    fig.update_layout(
        title="3D arrows: which way the fluid moves",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title=zname,
                   aspectmode="manual", aspectratio=dict(x=1.4, y=1, z=0.5)),
        height=height, **SCENE_LAYOUT,
    )
    return fig


def stacked_layers_3d(fields, names=("speed", "pressure", "vorticity"), step=2, height=700):
    """Several fields shown as flat layers stacked on top of each other."""
    gx, gy, sl = _thin(fields, step)
    fig = go.Figure()
    for level, name in enumerate(names):
        C = fields.field(name)[sl]
        _, scale = FIELD_STYLE.get(name, (name, "Turbo"))
        fig.add_trace(go.Surface(
            x=gx, y=gy, z=np.full_like(C, float(level)), surfacecolor=C,
            colorscale=scale, showscale=False, opacity=0.9, name=PLAIN_NAMES.get(name, name),
            hovertemplate=f"{PLAIN_NAMES.get(name, name)}<br>x=%{{x:.3g}}<br>y=%{{y:.3g}}"
                          "<br>value=%{surfacecolor:.4g}<extra></extra>",
        ))
    fig.update_layout(
        title="Layers: compare values on top of each other",
        scene=dict(xaxis_title="x", yaxis_title="y",
                   zaxis=dict(title="", tickvals=list(range(len(names))),
                              ticktext=[PLAIN_NAMES.get(n, n) for n in names]),
                   aspectmode="manual", aspectratio=dict(x=1.4, y=1, z=1.2)),
        height=height, **SCENE_LAYOUT,
    )
    return fig


def points_3d(df, field="speed", max_points=8000, height=650):
    """Raw data points in 3D, raised by their value."""
    temp = df.copy()
    if field == "speed":
        temp["speed"] = np.hypot(temp["u"], temp["v"])
    if len(temp) > max_points:
        temp = temp.sample(max_points, random_state=0)
    _, scale = FIELD_STYLE.get(field, (field, "Turbo"))
    fig = go.Figure(go.Scatter3d(
        x=temp["x"], y=temp["y"], z=temp[field], mode="markers",
        marker=dict(size=2.5, color=temp[field], colorscale=scale,
                    colorbar=dict(title=PLAIN_NAMES.get(field, field))),
    ))
    fig.update_layout(
        title=f"Data points in 3D: {PLAIN_NAMES.get(field, field)}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title=PLAIN_NAMES.get(field, field),
                   aspectmode="manual", aspectratio=dict(x=1.4, y=1, z=0.6)),
        height=height, **SCENE_LAYOUT,
    )
    return fig
