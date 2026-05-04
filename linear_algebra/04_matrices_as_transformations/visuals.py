"""Interactive visualizations for 04_matrices_as_transformations.

Run from the repository root:

    python linear_algebra/04_matrices_as_transformations/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def rotation_matrix(theta_rad: float) -> np.ndarray:
    """Return a 2D rotation matrix."""
    c = np.cos(theta_rad)
    s = np.sin(theta_rad)
    return np.array([[c, -s], [s, c]])


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Transform row-wise 2D points by matrix."""
    return points @ matrix.T


def square_points() -> np.ndarray:
    """Return a simple square polygon."""
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )


def add_polygon(fig: go.Figure, points: np.ndarray, name: str, color: str) -> None:
    """Add a 2D polygon line to a figure."""
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=4),
            marker=dict(size=7, color=color),
        )
    )


def add_basis_vectors(fig: go.Figure, matrix: np.ndarray, prefix: str = "A") -> None:
    """Show transformed basis vectors as arrows from origin."""
    ex = matrix @ np.array([1.0, 0.0])
    ey = matrix @ np.array([0.0, 1.0])

    for vector, name, color in [
        (ex, f"{prefix} e_x", "#1f77b4"),
        (ey, f"{prefix} e_y", "#ff7f0e"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[0.0, vector[0]],
                y=[0.0, vector[1]],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=5),
                marker=dict(size=[5, 9], color=color),
            )
        )


def make_basis_transform() -> go.Figure:
    """Show how matrix columns transform basis vectors."""
    matrix = np.array([[2.0, 1.0], [0.0, 3.0]])
    original = square_points()
    transformed = transform_points(original, matrix)

    fig = go.Figure()
    add_polygon(fig, original, "original unit square", "gray")
    add_polygon(fig, transformed, "transformed by A", "#2ca02c")
    add_basis_vectors(fig, np.eye(2), "I")
    add_basis_vectors(fig, matrix, "A")

    fig.update_layout(
        title="Matrix columns as transformed basis vectors",
        xaxis=dict(title="x", range=[-1, 4], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 4], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_scaling_transform() -> go.Figure:
    """Show non-uniform scaling."""
    matrix = np.array([[2.0, 0.0], [0.0, 0.5]])
    original = square_points()
    transformed = transform_points(original, matrix)

    fig = go.Figure()
    add_polygon(fig, original, "original", "gray")
    add_polygon(fig, transformed, "scaled: sx=2, sy=0.5", "#1f77b4")

    fig.update_layout(
        title="Scaling transformation",
        xaxis=dict(title="x", range=[-0.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-0.5, 1.5], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_rotation_transform() -> go.Figure:
    """Show rotation of a square by 45 degrees."""
    matrix = rotation_matrix(np.deg2rad(45.0))
    original = square_points()
    transformed = transform_points(original, matrix)

    fig = go.Figure()
    add_polygon(fig, original, "original", "gray")
    add_polygon(fig, transformed, "rotated 45 degrees", "#d62728")

    fig.update_layout(
        title="Rotation transformation",
        xaxis=dict(title="x", range=[-1.5, 1.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-0.5, 2.0], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_shear_transform() -> go.Figure:
    """Show shear deformation."""
    matrix = np.array([[1.0, 1.0], [0.0, 1.0]])
    original = square_points()
    transformed = transform_points(original, matrix)

    fig = go.Figure()
    add_polygon(fig, original, "original", "gray")
    add_polygon(fig, transformed, "sheared: x' = x + y", "#ff7f0e")

    fig.update_layout(
        title="Shear transformation",
        xaxis=dict(title="x", range=[-0.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-0.5, 1.5], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_composition_order() -> go.Figure:
    """Compare S R x versus R S x on the same square."""
    square = square_points()
    rotation = rotation_matrix(np.deg2rad(45.0))
    scaling = np.array([[2.0, 0.0], [0.0, 1.0]])

    rotate_then_scale = transform_points(transform_points(square, rotation), scaling)
    scale_then_rotate = transform_points(transform_points(square, scaling), rotation)

    fig = go.Figure()
    add_polygon(fig, square, "original", "gray")
    add_polygon(fig, rotate_then_scale, "rotate then scale: S R x", "#2ca02c")
    add_polygon(fig, scale_then_rotate, "scale then rotate: R S x", "#d62728")

    fig.update_layout(
        title="Composition order matters",
        xaxis=dict(title="x", range=[-2.0, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-0.5, 3.0], zeroline=True),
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
        "01_basis_transform.html": make_basis_transform(),
        "02_scaling_transform.html": make_scaling_transform(),
        "03_rotation_transform.html": make_rotation_transform(),
        "04_shear_transform.html": make_shear_transform(),
        "05_composition_order.html": make_composition_order(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
