"""Interactive visualizations for 10_orthogonality_projections.

Run from the repository root:

    python linear_algebra/10_orthogonality_projections/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def add_vector_2d(fig: go.Figure, vector: np.ndarray, name: str, color: str, width: int = 5) -> None:
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(vector[0])],
            y=[0.0, float(vector[1])],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width),
            marker=dict(size=[5, 9], color=color),
        )
    )


def add_line_span(fig: go.Figure, direction: np.ndarray, name: str, color: str) -> None:
    direction = np.asarray(direction, dtype=float)
    t = np.linspace(-3.0, 3.0, 150)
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


def proj(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return (v @ u) / (u @ u) * u


def make_projection_on_line() -> go.Figure:
    """Project v onto span(u) and show perpendicular residual."""
    u = np.array([2.0, 1.0])
    v = np.array([3.0, 2.5])
    v_par = proj(u, v)
    v_perp = v - v_par

    fig = go.Figure()
    add_line_span(fig, u, "span(u)", "#1f77b4")
    add_vector_2d(fig, u, "u", "#1f77b4")
    add_vector_2d(fig, v, "v", "#d62728", width=7)
    add_vector_2d(fig, v_par, "proj_u(v)", "#2ca02c", width=7)

    fig.add_trace(
        go.Scatter(
            x=[v_par[0], v[0]],
            y=[v_par[1], v[1]],
            mode="lines+markers",
            name=f"residual v - proj, dot(u,res)={float(u @ v_perp):.2f}",
            line=dict(color="#ff7f0e", width=4, dash="dot"),
            marker=dict(size=7, color="#ff7f0e"),
        )
    )

    fig.update_layout(
        title="Orthogonal projection onto a line: residual is perpendicular",
        xaxis=dict(title="x", range=[-3, 4], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-3, 4], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_projection_matrix_properties() -> go.Figure:
    """Show that P is symmetric and idempotent for span(u)."""
    u = np.array([1.0, 2.0])
    P = np.outer(u, u) / (u @ u)

    # Show effect on a few sample vectors
    vectors = [
        np.array([2.0, 0.0]),
        np.array([0.0, 2.0]),
        np.array([2.0, 2.0]),
    ]

    fig = go.Figure()
    add_line_span(fig, u, "span(u)", "#1f77b4")

    for i, v in enumerate(vectors):
        pv = P @ v
        p2v = (P @ P) @ v
        fig.add_trace(
            go.Scatter(
                x=[v[0], pv[0], p2v[0]],
                y=[v[1], pv[1], p2v[1]],
                mode="markers+text",
                name=f"v{i}",
                marker=dict(size=9),
                text=["v", "Pv", "P^2v"],
                textposition="top center",
            )
        )

    fig.update_layout(
        title=f"Projection matrix P: symmetric={np.allclose(P, P.T)}, idempotent={np.allclose(P@P, P)}",
        xaxis=dict(title="x", range=[-3, 3], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-3, 3], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_projection_to_ground_plane() -> go.Figure:
    """Project 3D points onto z=0 plane (BEV-like)."""
    points = np.array(
        [
            [5.0, 2.0, 0.5],
            [8.0, -1.0, 1.0],
            [3.0, 4.0, 0.2],
            [12.0, 0.0, 1.5],
            [10.0, -3.0, 0.8],
        ]
    )

    projected = points.copy()
    projected[:, 2] = 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers+text",
            name="3D points",
            marker=dict(size=6, color=points[:, 2], colorscale="Viridis", colorbar=dict(title="z")),
            text=[f"P{i}" for i in range(len(points))],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=projected[:, 0],
            y=projected[:, 1],
            z=projected[:, 2],
            mode="markers",
            name="projection onto z=0",
            marker=dict(size=5, color="#ff7f0e", symbol="circle-open"),
        )
    )
    for p, pp in zip(points, projected):
        fig.add_trace(
            go.Scatter3d(
                x=[p[0], pp[0]],
                y=[p[1], pp[1]],
                z=[p[2], pp[2]],
                mode="lines",
                showlegend=False,
                line=dict(color="gray", width=2, dash="dot"),
            )
        )

    fig.update_layout(
        title="Projection onto ground plane (BEV): drop the z component",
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


def make_least_squares_as_projection() -> go.Figure:
    """Show b projected onto Col(A) in 2D output space."""
    direction = np.array([1.0, 0.6])
    direction = direction / np.linalg.norm(direction)
    b = np.array([2.0, 2.6])
    b_hat = direction * (direction @ b)
    residual = b - b_hat

    fig = go.Figure()
    add_line_span(fig, direction, "Col(A) (a 1D subspace)", "#1f77b4")
    add_vector_2d(fig, b, "b", "#d62728", width=8)
    add_vector_2d(fig, b_hat, "b_hat = projection", "#2ca02c", width=8)
    fig.add_trace(
        go.Scatter(
            x=[b_hat[0], b[0]],
            y=[b_hat[1], b[1]],
            mode="lines+markers",
            name=f"residual, dot(col,res)={float(direction @ residual):.2f}",
            line=dict(color="#ff7f0e", width=4, dash="dot"),
            marker=dict(size=7, color="#ff7f0e"),
        )
    )

    fig.update_layout(
        title="Least squares as orthogonal projection onto column space",
        xaxis=dict(title="output axis 1", range=[-0.5, 3.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="output axis 2", range=[-0.5, 3.5], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def save_figure(fig: go.Figure, output_path: Path) -> None:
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
        "01_projection_on_line.html": make_projection_on_line(),
        "02_projection_matrix_properties.html": make_projection_matrix_properties(),
        "03_projection_to_ground_plane.html": make_projection_to_ground_plane(),
        "04_least_squares_as_projection.html": make_least_squares_as_projection(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()

