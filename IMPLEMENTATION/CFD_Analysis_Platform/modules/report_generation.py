
from io import BytesIO

import numpy as np
import pandas as pd

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)


# -------------------------------------------------
# CREATE MATPLOTLIB CHART AND RETURN IMAGE
# -------------------------------------------------

def create_chart(plot_function):

    fig = Figure(figsize=(8, 4.5))
    canvas = FigureCanvasAgg(fig)

    try:
        plot_function(fig)
        buffer = BytesIO()
        canvas.print_png(buffer)
        buffer.seek(0)
        return buffer

    finally:
        fig.clear()


# -------------------------------------------------
# PREPARE CFD DATA
# -------------------------------------------------

def prepare_report_data(df):

    temp = df.copy()

    required = ["x", "y", "u", "v", "pressure"]

    missing = [col for col in required if col not in temp.columns]

    if missing:
        raise ValueError(
            "Missing required CFD columns: " + ", ".join(missing)
        )

    for col in required:
        temp[col] = pd.to_numeric(temp[col], errors="coerce")

    temp = temp.replace([np.inf, -np.inf], np.nan)
    temp = temp.dropna(subset=required)

    if temp.empty:
        raise ValueError("No valid CFD records are available.")

    temp["velocity"] = np.sqrt(
        temp["u"] ** 2 + temp["v"] ** 2
    )

    return temp


# -------------------------------------------------
# VELOCITY CONTOUR
# -------------------------------------------------

def velocity_contour(temp):

    def draw(fig):

        ax = fig.add_subplot(111)

        plot = ax.tricontourf(
            temp["x"],
            temp["y"],
            temp["velocity"],
            levels=25,
            cmap="turbo"
        )

        fig.colorbar(plot, ax=ax, label="Velocity Magnitude")

        ax.set_title("Velocity Magnitude Contour")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")

    return create_chart(draw)


# -------------------------------------------------
# PRESSURE CONTOUR
# -------------------------------------------------

def pressure_contour(temp):

    def draw(fig):

        ax = fig.add_subplot(111)

        plot = ax.tricontourf(
            temp["x"],
            temp["y"],
            temp["pressure"],
            levels=25,
            cmap="viridis"
        )

        fig.colorbar(plot, ax=ax, label="Pressure")

        ax.set_title("Pressure Field Contour")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")

    return create_chart(draw)


# -------------------------------------------------
# VELOCITY VECTOR FIELD
# -------------------------------------------------

def velocity_vector(temp):

    def draw(fig):

        ax = fig.add_subplot(111)

        # Limit arrows for better readability and performance
        max_points = 800

        if len(temp) > max_points:
            indices = np.linspace(
                0,
                len(temp) - 1,
                max_points,
                dtype=int
            )
            sample = temp.iloc[indices]
        else:
            sample = temp

        ax.quiver(
            sample["x"],
            sample["y"],
            sample["u"],
            sample["v"],
            sample["velocity"],
            cmap="turbo",
            angles="xy"
        )

        ax.set_title("CFD Velocity Vector Field")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")

    return create_chart(draw)


# -------------------------------------------------
# 3D VELOCITY SURFACE
# -------------------------------------------------

def velocity_surface(temp):

    def draw(fig):

        ax = fig.add_subplot(111, projection="3d")

        plot = ax.plot_trisurf(
            temp["x"],
            temp["y"],
            temp["velocity"],
            cmap="turbo",
            linewidth=0.1
        )

        fig.colorbar(plot, ax=ax, shrink=0.6, label="Velocity")

        ax.set_title("3D Velocity Distribution")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_zlabel("Velocity")

    return create_chart(draw)


# -------------------------------------------------
# 3D PRESSURE SURFACE
# -------------------------------------------------

def pressure_surface(temp):

    def draw(fig):

        ax = fig.add_subplot(111, projection="3d")

        plot = ax.plot_trisurf(
            temp["x"],
            temp["y"],
            temp["pressure"],
            cmap="viridis",
            linewidth=0.1
        )

        fig.colorbar(plot, ax=ax, shrink=0.6, label="Pressure")

        ax.set_title("3D Pressure Distribution")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_zlabel("Pressure")

    return create_chart(draw)


# -------------------------------------------------
# TABLE DESIGN
# -------------------------------------------------

def create_table(data):

    table = Table(
        data,
        colWidths=[220, 180],
        repeatRows=1
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#24527a")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

            ("PADDING", (0, 0), (-1, -1), 8),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#edf3f8")])
        ])
    )

    return table


# -------------------------------------------------
# PDF REPORT GENERATION
# -------------------------------------------------

def generate_pdf_report(df):

    temp = prepare_report_data(df)

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=21,
            leading=27,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#163b5c"),
            spaceAfter=15
        )
    )

    story = []

    # Calculate statistics
    velocity = temp["velocity"].to_numpy()
    pressure = temp["pressure"].to_numpy()

    # =============================================
    # PAGE 1 - COVER AND DATASET INFORMATION
    # =============================================

    story.append(Spacer(1, 1.0 * inch))

    story.append(
        Paragraph(
            "CFD ANALYSIS AND VISUALIZATION REPORT",
            styles["ReportTitle"]
        )
    )

    story.append(
        Paragraph(
            "NumPy-Based Analysis of CFD Velocity and Pressure Fields",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 0.4 * inch))

    story.append(
        Paragraph(
            "PROJECT OVERVIEW",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            "This report presents the numerical analysis and "
            "visualization of Computational Fluid Dynamics (CFD) "
            "simulation output. Python and NumPy are used to "
            "calculate velocity magnitude and analyze pressure "
            "distribution across the simulation domain.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 0.3 * inch))

    story.append(
        Paragraph(
            "1. Dataset Information",
            styles["Heading2"]
        )
    )

    dataset_data = [
        ["Parameter", "Value"],
        ["Total Data Points", str(len(df))],
        ["Valid CFD Records", str(len(temp))],
        ["Total Columns", str(len(df.columns))],
        ["Missing Values", str(df.isnull().sum().sum())],
        ["Duplicate Rows", str(df.duplicated().sum())],
        ["X Coordinate Range",
         f"{temp['x'].min():.6f} to {temp['x'].max():.6f}"],
        ["Y Coordinate Range",
         f"{temp['y'].min():.6f} to {temp['y'].max():.6f}"]
    ]

    story.append(create_table(dataset_data))

    story.append(Spacer(1, 0.3 * inch))

    story.append(
        Paragraph(
            "2. Velocity Field Analysis",
            styles["Heading2"]
        )
    )

    velocity_data = [
        ["Metric", "Value"],
        ["Mean Velocity", f"{np.mean(velocity):.8f}"],
        ["Maximum Velocity", f"{np.max(velocity):.8f}"],
        ["Minimum Velocity", f"{np.min(velocity):.8f}"],
        ["Standard Deviation", f"{np.std(velocity):.8f}"]
    ]

    story.append(create_table(velocity_data))

    story.append(PageBreak())

    # =============================================
    # PAGE 2 - VELOCITY VISUALIZATION
    # =============================================

    story.append(
        Paragraph(
            "3. Velocity Field Visualization",
            styles["Heading1"]
        )
    )

    story.append(
        Paragraph(
            "The velocity magnitude is calculated using the "
            "horizontal and vertical velocity components:",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "Velocity = sqrt(u² + v²)",
            styles["Heading3"]
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Image(
            velocity_contour(temp),
            width=6.4 * inch,
            height=3.6 * inch
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Image(
            velocity_vector(temp),
            width=6.4 * inch,
            height=3.6 * inch
        )
    )

    story.append(PageBreak())

    # =============================================
    # PAGE 3 - PRESSURE ANALYSIS
    # =============================================

    story.append(
        Paragraph(
            "4. Pressure Field Analysis",
            styles["Heading1"]
        )
    )

    pressure_data = [
        ["Metric", "Value"],
        ["Mean Pressure", f"{np.mean(pressure):.8f}"],
        ["Maximum Pressure", f"{np.max(pressure):.8f}"],
        ["Minimum Pressure", f"{np.min(pressure):.8f}"],
        ["Standard Deviation", f"{np.std(pressure):.8f}"]
    ]

    story.append(create_table(pressure_data))

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Pressure Contour Visualization",
            styles["Heading2"]
        )
    )

    story.append(
        Image(
            pressure_contour(temp),
            width=6.4 * inch,
            height=3.6 * inch
        )
    )

    story.append(PageBreak())

    # =============================================
    # PAGE 4 - 3D VISUALIZATION
    # =============================================

    story.append(
        Paragraph(
            "5. Three-Dimensional CFD Visualization",
            styles["Heading1"]
        )
    )

    story.append(
        Paragraph(
            "The following surface plots represent the variation "
            "of velocity magnitude and pressure across the "
            "simulation coordinates.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "3D Velocity Distribution",
            styles["Heading2"]
        )
    )

    story.append(
        Image(
            velocity_surface(temp),
            width=6.4 * inch,
            height=3.6 * inch
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "3D Pressure Distribution",
            styles["Heading2"]
        )
    )

    story.append(
        Image(
            pressure_surface(temp),
            width=6.4 * inch,
            height=3.6 * inch
        )
    )

    story.append(PageBreak())

    # =============================================
    # PAGE 5 - CONCLUSION
    # =============================================

    story.append(
        Paragraph(
            "6. Performance and Analysis Summary",
            styles["Heading1"]
        )
    )

    performance_data = [
        ["Parameter", "Result"],
        ["Input Records", str(len(df))],
        ["Records Analyzed", str(len(temp))],
        ["Fields Analyzed", "Velocity and Pressure"],
        ["Velocity Calculation", "NumPy Vectorized Operations"],
        ["Visualization", "2D Contour, Vector and 3D Surface"]
    ]

    story.append(create_table(performance_data))

    story.append(Spacer(1, 0.3 * inch))

    story.append(
        Paragraph(
            "7. Conclusion",
            styles["Heading1"]
        )
    )

    story.append(
        Paragraph(
            "The developed CFD analysis platform successfully "
            "processes simulation data using Python, NumPy and "
            "Pandas. It calculates velocity magnitude from the "
            "velocity components and evaluates pressure "
            "distribution across the simulation domain.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "The generated 2D contour plots, velocity vector "
            "visualization and 3D surface plots help users "
            "understand the flow behaviour and identify variations "
            "in velocity and pressure. The platform provides a "
            "visual and numerical approach for examining CFD "
            "simulation output.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "END OF REPORT",
            styles["Heading2"]
        )
    )

    # Build PDF
    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()
