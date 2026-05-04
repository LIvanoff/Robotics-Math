"""Interactive visualizations for 05_basis_change.

Run from the repository root:

    python linear_algebra/05_basis_change/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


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


def make_standard_vs_custom_basis() -> go.Figure:
    """Show standard basis and a custom basis."""
    ex = np.array([1.0, 0.0])
    ey = np.array([0.0, 1.0])
    b1 = np.array([2.0, 0.0])
    b2 = np.array([1.0, 1.0])

    fig = go.Figure()
    add_vector(fig, ex, "e_x", "gray")
    add_vector(fig, ey, "e_y", "gray")
    add_vector(fig, b1, "b1", "#1f77b4", width=7)
    add_vector(fig, b2, "b2", "#ff7f0e", width=7)

    fig.update_layout(
        title="Standard basis vs custom basis B",
        xaxis=dict(title="x", range=[-1, 3], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 3], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_coordinates_in_basis() -> go.Figure:
    """Show v_B = [1, 3] represented in standard coordinates."""
    b1 = np.array([2.0, 0.0])
    b2 = np.array([1.0, 1.0])
    v_b = np.array([1.0, 3.0])
    v = v_b[0] * b1 + v_b[1] * b2

    fig = go.Figure()
    add_vector(fig, b1, "b1", "#1f77b4")
    add_vector(fig, b2, "b2", "#ff7f0e")
    add_vector(fig, v, "v = 1*b1 + 3*b2 = [5, 3]", "#2ca02c", width=8)
    add_point(fig, v, "v", "#2ca02c")

    fig.add_trace(
        go.Scatter(
            x=[b1[0], v[0]],
            y=[b1[1], v[1]],
            mode="lines",
            name="remaining 3*b2",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title="Coordinates in basis B: v_B = [1, 3]",
        xaxis=dict(title="standard x", range=[-1, 6], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="standard y", range=[-1, 4], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_rotated_basis() -> go.Figure:
    """Show a basis rotated by 90 degrees."""
    b1 = np.array([0.0, 1.0])
    b2 = np.array([-1.0, 0.0])
    v_b = np.array([2.0, 1.0])
    B = np.column_stack([b1, b2])
    v = B @ v_b

    fig = go.Figure()
    add_vector(fig, np.array([1.0, 0.0]), "e_x", "gray")
    add_vector(fig, np.array([0.0, 1.0]), "e_y", "gray")
    add_vector(fig, b1, "b1 rotated", "#1f77b4", width=7)
    add_vector(fig, b2, "b2 rotated", "#ff7f0e", width=7)
    add_vector(fig, v, "v = B [2, 1]", "#2ca02c", width=8)
    add_point(fig, v, "v = [-1, 2]", "#2ca02c")

    fig.update_layout(
        title="Rotated basis: coordinates [2, 1]_B become [-1, 2]",
        xaxis=dict(title="standard x", range=[-3, 2], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="standard y", range=[-1, 3], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_change_basis_path() -> go.Figure:
    """Show the same vector expressed through two bases."""
    B = np.array([[2.0, 1.0], [0.0, 1.0]])
    C = np.array([[1.0, 0.0], [1.0, 2.0]])
    v_b = np.array([1.0, 3.0])
    v = B @ v_b
    v_c = np.linalg.solve(C, v)

    fig = go.Figure()
    add_vector(fig, B[:, 0], "B b1", "#1f77b4")
    add_vector(fig, B[:, 1], "B b2", "#1f77b4")
    add_vector(fig, C[:, 0], "C c1", "#ff7f0e")
    add_vector(fig, C[:, 1], "C c2", "#ff7f0e")
    add_vector(fig, v, f"same v, v_C=[{v_c[0]:.2f}, {v_c[1]:.2f}]", "#2ca02c", width=8)
    add_point(fig, v, "v", "#2ca02c")

    fig.update_layout(
        title="Same vector, different basis coordinates",
        xaxis=dict(title="standard x", range=[-1, 6], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="standard y", range=[-1, 5], zeroline=True),
        width=900,
        height=700,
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
        "01_standard_vs_custom_basis.html": make_standard_vs_custom_basis(),
        "02_coordinates_in_basis.html": make_coordinates_in_basis(),
        "03_rotated_basis.html": make_rotated_basis(),
        "04_change_basis_path.html": make_change_basis_path(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
