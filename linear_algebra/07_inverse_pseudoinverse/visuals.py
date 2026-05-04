"""Interactive visualizations for 07_inverse_pseudoinverse.

Run from the repository root:

    python linear_algebra/07_inverse_pseudoinverse/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def square_points() -> np.ndarray:
    """Return a square polygon centered at the origin."""
    return np.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ]
    )


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Transform row-wise 2D points by a matrix."""
    return points @ matrix.T


def add_polygon(fig: go.Figure, points: np.ndarray, name: str, color: str, width: int = 4) -> None:
    """Add a 2D polygon line."""
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width),
            marker=dict(size=7, color=color),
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


def add_line(fig: go.Figure, direction: np.ndarray, name: str, color: str) -> None:
    """Draw a line through the origin."""
    t = np.linspace(-3.0, 3.0, 100)
    points = t[:, None] * direction[None, :]
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="lines",
            name=name,
            line=dict(color=color, width=3, dash="dash"),
        )
    )


def make_invertible_transform() -> go.Figure:
    """Show an invertible transform and its inverse."""
    matrix = np.array([[1.4, 0.6], [0.2, 1.1]])
    inverse = np.linalg.inv(matrix)
    original = square_points()
    transformed = transform_points(original, matrix)
    recovered = transform_points(transformed, inverse)

    fig = go.Figure()
    add_polygon(fig, original, "original square", "gray")
    add_polygon(fig, transformed, "after A", "#1f77b4", width=5)
    add_polygon(fig, recovered, "after A^-1 A", "#2ca02c")

    fig.update_layout(
        title="Invertible transform: inverse recovers the original shape",
        xaxis=dict(title="x", range=[-2.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-2.5, 2.5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_noninvertible_projection() -> go.Figure:
    """Show a rank-deficient projection losing one coordinate."""
    matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
    original = square_points()
    projected = transform_points(original, matrix)

    fig = go.Figure()
    add_polygon(fig, original, "original square", "gray")
    add_polygon(fig, projected, "projected by rank-1 matrix", "#d62728", width=7)
    add_line(fig, np.array([1.0, 0.0]), "image / column space", "#d62728")
    add_line(fig, np.array([0.0, 1.0]), "lost direction / null space", "#1f77b4")

    fig.update_layout(
        title="Non-invertible transform: a plane collapses to a line",
        xaxis=dict(title="x", range=[-2.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1.5, 1.5], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_least_squares_projection() -> go.Figure:
    """Visualize least squares as projection onto a column space."""
    direction = np.array([1.0, 0.6])
    direction = direction / np.linalg.norm(direction)
    b = np.array([2.0, 2.6])
    b_hat = direction * np.dot(direction, b)
    residual = b - b_hat

    fig = go.Figure()
    add_line(fig, direction, "Col(A)", "#1f77b4")
    add_vector(fig, b, "b: measured vector", "#d62728", width=8)
    add_vector(fig, b_hat, "b_hat: projection onto Col(A)", "#2ca02c", width=8)

    fig.add_trace(
        go.Scatter(
            x=[b_hat[0], b[0]],
            y=[b_hat[1], b[1]],
            mode="lines+markers",
            name=f"residual, norm={np.linalg.norm(residual):.2f}",
            line=dict(color="#ff7f0e", width=4, dash="dot"),
            marker=dict(size=7, color="#ff7f0e"),
        )
    )

    fig.update_layout(
        title="Least squares: project b onto the column space",
        xaxis=dict(title="x", range=[-0.5, 3.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-0.5, 3.5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_minimum_norm_solution() -> go.Figure:
    """Show that pseudoinverse chooses the minimum-norm solution."""
    x1_values = np.linspace(-1.0, 3.0, 100)
    x2_values = 2.0 - x1_values
    min_norm_solution = np.array([1.0, 1.0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x1_values,
            y=x2_values,
            mode="lines",
            name="all solutions: x1 + x2 = 2",
            line=dict(color="#1f77b4", width=4),
        )
    )
    add_vector(fig, min_norm_solution, "pinv solution [1, 1]", "#2ca02c", width=8)
    fig.add_trace(
        go.Scatter(
            x=[min_norm_solution[0]],
            y=[min_norm_solution[1]],
            mode="markers+text",
            name="minimum norm",
            marker=dict(size=12, color="#2ca02c"),
            text=["minimum norm"],
            textposition="top center",
        )
    )

    fig.update_layout(
        title="Underdetermined system: pseudoinverse selects minimum norm",
        xaxis=dict(title="x1", range=[-1.0, 3.0], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="x2", range=[-1.0, 3.0], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_ill_conditioning_noise() -> go.Figure:
    """Show how a nearly singular matrix amplifies changes in b."""
    matrix = np.array([[1.0, 1.0], [1.0, 1.02]])
    b = np.array([2.0, 2.02])
    b_noisy = np.array([2.0, 2.04])
    x = np.linalg.solve(matrix, b)
    x_noisy = np.linalg.solve(matrix, b_noisy)

    fig = go.Figure()
    add_vector(fig, x, f"solution for b: [{x[0]:.2f}, {x[1]:.2f}]", "#2ca02c", width=8)
    add_vector(fig, x_noisy, f"solution for noisy b: [{x_noisy[0]:.2f}, {x_noisy[1]:.2f}]", "#d62728", width=8)

    fig.update_layout(
        title=f"Ill-conditioning amplifies noise, cond(A)={np.linalg.cond(matrix):.1f}",
        xaxis=dict(title="x1", range=[-2.5, 3.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="x2", range=[-1.0, 3.5], zeroline=True),
        width=850,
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
        "01_invertible_transform.html": make_invertible_transform(),
        "02_noninvertible_projection.html": make_noninvertible_projection(),
        "03_least_squares_projection.html": make_least_squares_projection(),
        "04_minimum_norm_solution.html": make_minimum_norm_solution(),
        "05_ill_conditioning_noise.html": make_ill_conditioning_noise(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
