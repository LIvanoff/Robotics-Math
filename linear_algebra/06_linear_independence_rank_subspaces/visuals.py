"""Interactive visualizations for 06_linear_independence_rank_subspaces.

Run from the repository root:

    python linear_algebra/06_linear_independence_rank_subspaces/visuals.py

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


def add_line_span(
    fig: go.Figure,
    direction: np.ndarray,
    name: str,
    color: str,
    t_min: float = -3.0,
    t_max: float = 3.0,
) -> None:
    """Draw the line spanned by a non-zero 2D direction."""
    t = np.linspace(t_min, t_max, 100)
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


def make_span_one_vector() -> go.Figure:
    """Show that one non-zero vector spans a line."""
    v = np.array([2.0, 1.0])

    fig = go.Figure()
    add_line_span(fig, v, "span(v): all multiples of v", "#1f77b4")
    add_vector(fig, v, "v = [2, 1]", "#1f77b4", width=8)
    add_vector(fig, 2.0 * v, "2v = [4, 2]", "#2ca02c")
    add_vector(fig, -1.5 * v, "-1.5v = [-3, -1.5]", "#ff7f0e")

    fig.update_layout(
        title="Span of one vector is a line",
        xaxis=dict(title="x", range=[-4, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-3, 3], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_independent_vs_dependent() -> go.Figure:
    """Compare two independent vectors with two dependent vectors."""
    independent_a = np.array([2.0, 0.5])
    independent_b = np.array([0.5, 2.0])
    dependent_a = np.array([1.5, 1.0])
    dependent_b = 2.0 * dependent_a

    fig = go.Figure()
    add_vector(fig, independent_a, "independent a", "#1f77b4", width=8)
    add_vector(fig, independent_b, "independent b", "#ff7f0e", width=8)
    add_vector(fig, dependent_a, "dependent c", "#2ca02c")
    add_vector(fig, dependent_b, "dependent d = 2c", "#d62728")
    add_line_span(fig, dependent_a, "span(c, d): one line", "#2ca02c")

    fig.update_layout(
        title="Independent directions add information, dependent directions repeat it",
        xaxis=dict(title="x", range=[-4, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-3, 5], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_rank_deficient_transform() -> go.Figure:
    """Show a rank-1 matrix collapsing a square onto a line."""
    matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
    square = np.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ]
    )
    transformed = square @ matrix.T

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=square[:, 0],
            y=square[:, 1],
            mode="lines+markers",
            name="original square",
            line=dict(color="gray", width=4),
            marker=dict(size=7, color="gray"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=transformed[:, 0],
            y=transformed[:, 1],
            mode="lines+markers",
            name="after A: y is lost",
            line=dict(color="#d62728", width=6),
            marker=dict(size=9, color="#d62728"),
        )
    )
    add_line_span(fig, np.array([1.0, 0.0]), "column space: x-axis", "#d62728", -2.5, 2.5)
    add_line_span(fig, np.array([0.0, 1.0]), "null space: y-axis", "#1f77b4", -1.5, 1.5)

    fig.update_layout(
        title="Rank-1 transform: a plane collapses onto a line",
        xaxis=dict(title="x", range=[-2.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1.5, 1.5], zeroline=True),
        width=900,
        height=650,
    )
    return fig


def make_column_space_membership() -> go.Figure:
    """Show which target vectors belong to the column space."""
    direction = np.array([1.0, 1.0])
    b_in = np.array([3.0, 3.0])
    b_out = np.array([3.0, 4.0])

    fig = go.Figure()
    add_line_span(fig, direction, "Col(A) = span([1, 1])", "#1f77b4", -1.0, 4.0)
    add_vector(fig, b_in, "b = [3, 3] is reachable", "#2ca02c", width=8)
    add_vector(fig, b_out, "c = [3, 4] is not reachable", "#d62728", width=8)

    fig.update_layout(
        title="Solving Ax = b requires b to lie in the column space",
        xaxis=dict(title="x", range=[-1, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_near_degenerate_points_3d() -> go.Figure:
    """Show 3D points with poor geometry for estimating a plane."""
    line_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.05],
            [2.0, 2.0, -0.04],
            [3.0, 3.0, 0.03],
            [4.0, 4.0, -0.02],
        ]
    )
    good_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.05],
            [0.0, 2.0, -0.03],
            [2.0, 2.0, 0.02],
            [1.0, 1.5, -0.01],
        ]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=line_points[:, 0],
            y=line_points[:, 1],
            z=line_points[:, 2],
            mode="markers+lines",
            name="near-degenerate: almost one line",
            marker=dict(size=6, color="#d62728"),
            line=dict(color="#d62728", width=5),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=good_points[:, 0],
            y=good_points[:, 1],
            z=good_points[:, 2],
            mode="markers",
            name="better geometry: spread over a plane",
            marker=dict(size=6, color="#2ca02c"),
        )
    )

    fig.update_layout(
        title="Degenerate geometry: points on a line do not constrain a plane well",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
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
        "01_span_one_vector.html": make_span_one_vector(),
        "02_independent_vs_dependent.html": make_independent_vs_dependent(),
        "03_rank_deficient_transform.html": make_rank_deficient_transform(),
        "04_column_space_membership.html": make_column_space_membership(),
        "05_near_degenerate_points_3d.html": make_near_degenerate_points_3d(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
