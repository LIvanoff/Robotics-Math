"""Interactive visualizations for 08_linear_systems.

Run from the repository root:

    python linear_algebra/08_linear_systems/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def add_line_from_coefficients(
    fig: go.Figure,
    a: float,
    b: float,
    c: float,
    name: str,
    color: str,
    x_range: tuple[float, float] = (-1.0, 5.0),
) -> None:
    """Draw a 2D line ax + by = c."""
    x = np.linspace(x_range[0], x_range[1], 200)
    if abs(b) > 1e-12:
        y = (c - a * x) / b
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=name,
                line=dict(color=color, width=4),
            )
        )
        return

    x_const = c / a
    fig.add_trace(
        go.Scatter(
            x=[x_const, x_const],
            y=[x_range[0], x_range[1]],
            mode="lines",
            name=name,
            line=dict(color=color, width=4),
        )
    )


def add_point(fig: go.Figure, point: np.ndarray, name: str, color: str) -> None:
    """Add a labeled 2D point."""
    fig.add_trace(
        go.Scatter(
            x=[point[0]],
            y=[point[1]],
            mode="markers+text",
            name=name,
            marker=dict(size=12, color=color),
            text=[name],
            textposition="top center",
        )
    )


def add_vector(fig: go.Figure, vector: np.ndarray, name: str, color: str, width: int = 5) -> None:
    """Draw a 2D vector from the origin."""
    fig.add_trace(
        go.Scatter(
            x=[0.0, vector[0]],
            y=[0.0, vector[1]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width),
            marker=dict(size=[5, 9], color=color),
        )
    )


def make_unique_solution() -> go.Figure:
    """Show two non-parallel lines with one intersection."""
    fig = go.Figure()
    add_line_from_coefficients(fig, 1.0, 1.0, 3.0, "x + y = 3", "#1f77b4")
    add_line_from_coefficients(fig, 1.0, -1.0, 1.0, "x - y = 1", "#ff7f0e")
    add_point(fig, np.array([2.0, 1.0]), "solution [2, 1]", "#2ca02c")

    fig.update_layout(
        title="Unique solution: two lines intersect at one point",
        xaxis=dict(title="x", range=[-1, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_infinite_solutions() -> go.Figure:
    """Show two equations describing the same line."""
    fig = go.Figure()
    add_line_from_coefficients(fig, 1.0, 1.0, 3.0, "x + y = 3", "#1f77b4")
    add_line_from_coefficients(fig, 2.0, 2.0, 6.0, "2x + 2y = 6", "#d62728")

    for point in [np.array([0.0, 3.0]), np.array([1.0, 2.0]), np.array([2.0, 1.0])]:
        add_point(fig, point, f"solution [{point[0]:.0f}, {point[1]:.0f}]", "#2ca02c")

    fig.update_layout(
        title="Infinitely many solutions: both equations are the same line",
        xaxis=dict(title="x", range=[-1, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_no_solution() -> go.Figure:
    """Show two parallel lines with no intersection."""
    fig = go.Figure()
    add_line_from_coefficients(fig, 1.0, 1.0, 3.0, "x + y = 3", "#1f77b4")
    add_line_from_coefficients(fig, 1.0, 1.0, 5.0, "x + y = 5", "#d62728")

    fig.update_layout(
        title="No exact solution: parallel lines do not intersect",
        xaxis=dict(title="x", range=[-1, 6], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 6], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_column_view() -> go.Figure:
    """Show Ax=b as a linear combination of columns."""
    a1 = np.array([2.0, 1.0])
    a2 = np.array([1.0, -1.0])
    b = 2.0 * a1 + 1.0 * a2

    fig = go.Figure()
    add_vector(fig, a1, "first column a1 = [2, 1]", "#1f77b4")
    add_vector(fig, a2, "second column a2 = [1, -1]", "#ff7f0e")
    add_vector(fig, 2.0 * a1, "2*a1", "#1f77b4", width=8)

    fig.add_trace(
        go.Scatter(
            x=[2.0 * a1[0], b[0]],
            y=[2.0 * a1[1], b[1]],
            mode="lines+markers",
            name="add 1*a2",
            line=dict(color="#ff7f0e", width=5, dash="dash"),
            marker=dict(size=8, color="#ff7f0e"),
        )
    )
    add_vector(fig, b, "b = 2*a1 + 1*a2 = [5, 1]", "#2ca02c", width=9)

    fig.update_layout(
        title="Column view: solve Ax=b by combining columns of A",
        xaxis=dict(title="first equation coordinate", range=[-1, 6], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="second equation coordinate", range=[-2, 4], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_least_squares_line_fit() -> go.Figure:
    """Show least squares line fitting for noisy points."""
    x_data = np.array([1.0, 2.0, 3.0])
    y_data = np.array([1.1, 1.9, 3.2])
    A = np.column_stack([np.ones_like(x_data), x_data])
    coeffs, *_ = np.linalg.lstsq(A, y_data, rcond=None)
    y_hat = A @ coeffs

    x_line = np.linspace(0.5, 3.5, 100)
    y_line = coeffs[0] + coeffs[1] * x_line

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_data,
            y=y_data,
            mode="markers+text",
            name="measurements",
            marker=dict(size=12, color="#d62728"),
            text=[f"P{i}" for i in range(len(x_data))],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=f"least squares line: y={coeffs[0]:.2f}+{coeffs[1]:.2f}x",
            line=dict(color="#1f77b4", width=4),
        )
    )

    for idx, (x, y, yh) in enumerate(zip(x_data, y_data, y_hat)):
        show_residual_legend = idx == 0
        fig.add_trace(
            go.Scatter(
                x=[x, x],
                y=[yh, y],
                mode="lines",
                name="residual" if show_residual_legend else None,
                showlegend=show_residual_legend,
                line=dict(color="#ff7f0e", width=3, dash="dot"),
            )
        )

    fig.update_layout(
        title="Least squares fitting: residuals are vertical errors",
        xaxis=dict(title="x", range=[0, 4], zeroline=True),
        yaxis=dict(title="y", range=[0, 4], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_underdetermined_plane() -> go.Figure:
    """Show the solution plane for x1+x2+x3=10."""
    grid = np.linspace(0.0, 10.0, 15)
    x1, x2 = np.meshgrid(grid, grid)
    x3 = 10.0 - x1 - x2

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=x1,
            y=x2,
            z=x3,
            opacity=0.65,
            colorscale="Viridis",
            name="x1 + x2 + x3 = 10",
            showscale=False,
        )
    )
    min_norm = np.array([10.0 / 3.0, 10.0 / 3.0, 10.0 / 3.0])
    fig.add_trace(
        go.Scatter3d(
            x=[min_norm[0]],
            y=[min_norm[1]],
            z=[min_norm[2]],
            mode="markers+text",
            name="minimum-norm solution",
            marker=dict(size=7, color="#d62728"),
            text=["pinv solution"],
            textposition="top center",
        )
    )

    fig.update_layout(
        title="Underdetermined system: infinitely many solutions form a plane",
        scene=dict(
            xaxis_title="x1",
            yaxis_title="x2",
            zaxis_title="x3",
            aspectmode="cube",
        ),
        width=900,
        height=750,
    )
    return fig


def save_figure(fig: go.Figure, output_path: Path) -> None:
    """Save a figure as a local HTML file without opening a browser."""
    fig.write_html(
        str(output_path),
        include_plotlyjs="directory",
        full_html=True,
        auto_open=False,
    )


def main() -> None:
    output_dir = Path(__file__).with_name("html_visualizations")
    output_dir.mkdir(exist_ok=True)

    figures = {
        "01_unique_solution.html": make_unique_solution(),
        "02_infinite_solutions.html": make_infinite_solutions(),
        "03_no_solution.html": make_no_solution(),
        "04_column_view.html": make_column_view(),
        "05_least_squares_line_fit.html": make_least_squares_line_fit(),
        "06_underdetermined_plane.html": make_underdetermined_plane(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
