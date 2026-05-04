"""Interactive visualizations for 09_norms_distances_metrics.

Run from the repository root:

    python linear_algebra/09_norms_distances_metrics/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def add_polygon(fig: go.Figure, points: np.ndarray, name: str, color: str, width: int = 4) -> None:
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="lines",
            name=name,
            line=dict(color=color, width=width),
        )
    )


def make_unit_balls() -> go.Figure:
    """Compare unit balls for L2, L1 and Linf norms in 2D."""
    t = np.linspace(0.0, 2.0 * np.pi, 300)
    circle = np.column_stack([np.cos(t), np.sin(t)])

    diamond = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
            [1.0, 0.0],
        ]
    )

    square = np.array(
        [
            [1.0, 1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )

    fig = go.Figure()
    add_polygon(fig, circle, "L2 unit ball: ||x||2 = 1", "#1f77b4")
    add_polygon(fig, diamond, "L1 unit ball: ||x||1 = 1", "#ff7f0e")
    add_polygon(fig, square, "Linf unit ball: ||x||inf = 1", "#2ca02c")

    fig.update_layout(
        title="Unit balls: different norms, different geometry",
        xaxis=dict(title="x", range=[-1.5, 1.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1.5, 1.5], zeroline=True),
        width=850,
        height=700,
    )
    return fig


def make_distance_between_points() -> go.Figure:
    """Show distance as norm of difference p-q."""
    p = np.array([1.0, 2.0])
    q = np.array([4.0, 6.0])
    d = q - p
    l2 = float(np.linalg.norm(d))
    l1 = float(np.linalg.norm(d, ord=1))
    linf = float(np.linalg.norm(d, ord=np.inf))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[p[0], q[0]],
            y=[p[1], q[1]],
            mode="markers+text",
            name="points",
            marker=dict(size=12, color="#d62728"),
            text=["p", "q"],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[p[0], q[0]],
            y=[p[1], q[1]],
            mode="lines",
            name=f"vector q-p, L2={l2:.2f}, L1={l1:.2f}, Linf={linf:.2f}",
            line=dict(color="#1f77b4", width=4),
        )
    )

    fig.update_layout(
        title="Distance between points is norm of (p - q)",
        xaxis=dict(title="x", range=[0, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[1, 7], zeroline=True),
        width=850,
        height=650,
    )
    return fig


def make_reprojection_error() -> go.Figure:
    """Show reprojection error as pixel residual vector."""
    u = np.array([100.0, 50.0])
    u_hat = np.array([103.0, 46.0])
    e = u - u_hat
    e_l2 = float(np.linalg.norm(e))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[u[0], u_hat[0]],
            y=[u[1], u_hat[1]],
            mode="markers+text",
            name="pixels",
            marker=dict(size=12, color=["#d62728", "#1f77b4"]),
            text=["u (observed)", "u_hat (predicted)"],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[u_hat[0], u[0]],
            y=[u_hat[1], u[1]],
            mode="lines+markers",
            name=f"error e = u - u_hat, ||e||2 = {e_l2:.2f} px",
            line=dict(color="#ff7f0e", width=4),
            marker=dict(size=7, color="#ff7f0e"),
        )
    )
    fig.update_layout(
        title="Reprojection error: pixel residual vector",
        xaxis=dict(title="u_x (px)", range=[90, 110], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="u_y (px)", range=[40, 60], zeroline=True),
        width=900,
        height=650,
    )
    return fig


def make_outlier_effect() -> go.Figure:
    """Compare squared L2 vs L1 sensitivity to an outlier."""
    r1 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    r2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 10.0])

    sse1 = float(np.linalg.norm(r1) ** 2)
    sse2 = float(np.linalg.norm(r2) ** 2)
    l1_1 = float(np.linalg.norm(r1, ord=1))
    l1_2 = float(np.linalg.norm(r2, ord=1))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["r1", "r2"],
            y=[sse1, sse2],
            name="SSE = ||r||2^2 (squared L2)",
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Bar(
            x=["r1", "r2"],
            y=[l1_1, l1_2],
            name="L1 = ||r||1",
            marker_color="#ff7f0e",
        )
    )

    fig.update_layout(
        title="Outlier sensitivity: squared L2 grows much faster than L1",
        barmode="group",
        xaxis=dict(title="residual vector"),
        yaxis=dict(title="value"),
        width=900,
        height=650,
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
        "01_unit_balls.html": make_unit_balls(),
        "02_distance_between_points.html": make_distance_between_points(),
        "03_reprojection_error.html": make_reprojection_error(),
        "04_outlier_effect.html": make_outlier_effect(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()

