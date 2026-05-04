"""Interactive visualizations for 02_dot_product.

Run from the repository root:

    python linear_algebra/02_dot_product/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def normalize(v: np.ndarray) -> np.ndarray:
    """Return a unit vector with the same direction as v."""
    length = np.linalg.norm(v)
    if length == 0:
        raise ValueError("Cannot normalize a zero vector.")
    return v / length


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Return angle between vectors in degrees."""
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError("Angle is undefined for a zero vector.")
    cos_theta = np.dot(a, b) / denominator
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def add_vector_2d(fig: go.Figure, vector: np.ndarray, name: str, color: str) -> None:
    """Draw a 2D vector from the origin."""
    fig.add_trace(
        go.Scatter(
            x=[0.0, vector[0]],
            y=[0.0, vector[1]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=4),
            marker=dict(size=[6, 10], color=color),
        )
    )
    fig.add_annotation(
        x=vector[0],
        y=vector[1],
        ax=0,
        ay=0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.3,
        arrowwidth=2,
        arrowcolor=color,
    )


def make_dot_angle_2d(a: np.ndarray | None = None, b: np.ndarray | None = None) -> go.Figure:
    """Show two vectors, their dot product, and the angle between them."""
    if a is None:
        a = np.array([3.0, 1.0])
    if b is None:
        b = np.array([1.0, 3.0])

    dot = float(np.dot(a, b))
    theta = angle_between(a, b)

    fig = go.Figure()
    add_vector_2d(fig, a, "a", "#1f77b4")
    add_vector_2d(fig, b, "b", "#ff7f0e")

    fig.update_layout(
        title=f"Dot product and angle: a · b = {dot:.2f}, angle = {theta:.1f}°",
        xaxis=dict(title="x", range=[-4, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-4, 5], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_dot_sign_examples() -> go.Figure:
    """Show positive, zero, and negative dot product examples."""
    forward = np.array([1.0, 0.0])
    examples = [
        ("positive dot", np.array([3.0, 1.0]), "#2ca02c"),
        ("zero dot", np.array([0.0, 3.0]), "#1f77b4"),
        ("negative dot", np.array([-3.0, 1.0]), "#d62728"),
    ]

    fig = go.Figure()
    add_vector_2d(fig, forward * 3.0, "forward direction", "black")

    for name, vector, color in examples:
        dot = float(np.dot(forward, vector))
        add_vector_2d(fig, vector, f"{name}: dot = {dot:.1f}", color)

    fig.update_layout(
        title="Sign of dot product relative to forward direction",
        xaxis=dict(title="x", range=[-4, 4], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 4], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_projection_2d() -> go.Figure:
    """Show vector projection of a onto unit vector b."""
    a = np.array([3.0, 4.0])
    b_hat = np.array([1.0, 0.0])
    projection = np.dot(a, b_hat) * b_hat

    fig = go.Figure()
    add_vector_2d(fig, a, "a = [3, 4]", "#1f77b4")
    add_vector_2d(fig, b_hat * 4.0, "axis b_hat = [1, 0]", "black")
    add_vector_2d(fig, projection, "projection of a on b_hat", "#2ca02c")

    fig.add_trace(
        go.Scatter(
            x=[a[0], projection[0]],
            y=[a[1], projection[1]],
            mode="lines",
            name="orthogonal residual",
            line=dict(color="gray", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title="Vector projection using dot product",
        xaxis=dict(title="x", range=[-1, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 5], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def make_forward_filter_bev() -> go.Figure:
    """Show BEV points classified by dot product with forward direction."""
    points = np.array(
        [
            [10.0, 2.0],
            [-5.0, 1.0],
            [0.0, 4.0],
            [7.0, -3.0],
            [-2.0, -2.0],
        ]
    )
    forward = np.array([1.0, 0.0])
    dots = points @ forward
    colors = np.where(dots > 0, "#2ca02c", np.where(dots < 0, "#d62728", "#1f77b4"))
    labels = [f"P{i}: dot={dot:.1f}" for i, dot in enumerate(dots)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers+text",
            marker=dict(size=14, color=colors),
            text=labels,
            textposition="top center",
            name="BEV points",
        )
    )
    add_vector_2d(fig, forward * 5.0, "forward", "black")

    fig.update_layout(
        title="Forward/behind classification with dot product",
        xaxis=dict(title="x forward", range=[-7, 12], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y left", range=[-5, 6], zeroline=True),
        width=900,
        height=650,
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
        "01_dot_angle_2d.html": make_dot_angle_2d(),
        "02_dot_sign_examples.html": make_dot_sign_examples(),
        "03_projection_2d.html": make_projection_2d(),
        "04_forward_filter_bev.html": make_forward_filter_bev(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
