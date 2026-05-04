"""Interactive visualizations for 01_vectors_coordinates.

Run from the repository root:

    python linear_algebra/01_vectors_coordinates/visuals.py

The script saves Plotly figures as local HTML files. Open those files in a
browser to rotate, zoom, and inspect the visualizations interactively.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def vector_length(v: np.ndarray) -> float:
    """Return Euclidean length of a vector."""
    return float(np.linalg.norm(v))


def normalize(v: np.ndarray) -> np.ndarray:
    """Return unit vector with the same direction as v."""
    length = vector_length(v)
    if length == 0:
        raise ValueError("Cannot normalize a zero vector.")
    return v / length


def add_vector_2d(
    fig: go.Figure,
    start: np.ndarray,
    vector: np.ndarray,
    name: str,
    color: str,
) -> None:
    """Draw a 2D vector as a line with an arrow-like marker at the end."""
    end = start + vector

    fig.add_trace(
        go.Scatter(
            x=[start[0], end[0]],
            y=[start[1], end[1]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=4),
            marker=dict(size=[6, 12], color=color),
        )
    )

    fig.add_annotation(
        x=end[0],
        y=end[1],
        ax=start[0],
        ay=start[1],
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.4,
        arrowwidth=2,
        arrowcolor=color,
    )


def make_vector_addition_2d() -> go.Figure:
    """Visualize a + b as sequential displacement in 2D."""
    a = np.array([2.0, 1.0])
    b = np.array([1.0, 3.0])
    origin = np.array([0.0, 0.0])

    fig = go.Figure()
    add_vector_2d(fig, origin, a, "a = [2, 1]", "#1f77b4")
    add_vector_2d(fig, a, b, "b = [1, 3] shifted to end of a", "#ff7f0e")
    add_vector_2d(fig, origin, a + b, "a + b = [3, 4]", "#2ca02c")

    fig.update_layout(
        title="2D vector addition: sequential displacements",
        xaxis=dict(title="x", range=[-1, 5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-1, 5], zeroline=True),
        width=800,
        height=650,
    )
    return fig


def add_vector_3d(
    fig: go.Figure,
    start: np.ndarray,
    vector: np.ndarray,
    name: str,
    color: str,
) -> None:
    """Draw a 3D vector as a line segment."""
    end = start + vector
    fig.add_trace(
        go.Scatter3d(
            x=[start[0], end[0]],
            y=[start[1], end[1]],
            z=[start[2], end[2]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=8),
            marker=dict(size=[3, 6], color=color),
        )
    )


def make_camera_ray_3d() -> go.Figure:
    """Visualize a point in camera frame and its normalized direction ray."""
    camera_origin = np.array([0.0, 0.0, 0.0])
    point_c = np.array([2.0, 1.0, 10.0])
    ray = normalize(point_c)

    fig = go.Figure()
    add_vector_3d(fig, camera_origin, point_c, "point vector Pc = [2, 1, 10]", "#1f77b4")
    add_vector_3d(fig, camera_origin, ray * 4.0, "unit ray direction scaled for display", "#d62728")

    fig.add_trace(
        go.Scatter3d(
            x=[point_c[0]],
            y=[point_c[1]],
            z=[point_c[2]],
            mode="markers+text",
            name="3D point",
            marker=dict(size=6, color="#1f77b4"),
            text=["P_c"],
            textposition="top center",
        )
    )

    fig.update_layout(
        title="Camera frame: 3D point and normalized viewing ray",
        scene=dict(
            xaxis_title="X camera",
            yaxis_title="Y camera",
            zaxis_title="Z camera",
            aspectmode="data",
        ),
        width=900,
        height=750,
    )
    return fig


def make_lidar_points_3d() -> go.Figure:
    """Show LiDAR points in 3D and their projection to the BEV plane."""
    points = np.array(
        [
            [5.0, 2.0, 0.5],
            [8.0, -1.0, 1.0],
            [3.0, 4.0, 0.2],
            [12.0, 0.0, 1.5],
            [10.0, -3.0, 0.8],
            [6.0, -4.0, 0.3],
        ]
    )

    fig_3d = go.Figure()
    fig_3d.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers+text",
            name="LiDAR points",
            marker=dict(size=6, color=points[:, 2], colorscale="Viridis", colorbar=dict(title="z")),
            text=[f"P{i}" for i in range(len(points))],
            textposition="top center",
        )
    )

    fig_3d.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=np.zeros(len(points)),
            mode="markers",
            name="BEV projection on z=0",
            marker=dict(size=5, color="#ff7f0e", symbol="circle-open"),
        )
    )

    for p in points:
        fig_3d.add_trace(
            go.Scatter3d(
                x=[p[0], p[0]],
                y=[p[1], p[1]],
                z=[0.0, p[2]],
                mode="lines",
                showlegend=False,
                line=dict(color="gray", width=2, dash="dot"),
            )
        )

    fig_3d.update_layout(
        title="LiDAR points and their BEV projection onto the ground plane",
        scene=dict(
            xaxis_title="x forward, meters",
            yaxis_title="y left, meters",
            zaxis_title="z up, meters",
            aspectmode="data",
        ),
        width=900,
        height=750,
    )
    return fig_3d


def make_bev_projection_2d() -> go.Figure:
    """Show BEV projection of LiDAR points as a 2D top-down view."""
    points = np.array(
        [
            [5.0, 2.0, 0.5],
            [8.0, -1.0, 1.0],
            [3.0, 4.0, 0.2],
            [12.0, 0.0, 1.5],
            [10.0, -3.0, 0.8],
            [6.0, -4.0, 0.3],
        ]
    )

    fig_bev = go.Figure()
    fig_bev.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers+text",
            name="BEV points (x, y)",
            marker=dict(size=12, color=points[:, 2], colorscale="Viridis", colorbar=dict(title="height z")),
            text=[f"P{i}" for i in range(len(points))],
            textposition="top center",
        )
    )

    fig_bev.update_layout(
        title="BEV view: keep only (x, y), color shows height z",
        xaxis=dict(title="x forward, meters", range=[0, 14], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y left, meters", range=[-6, 6], zeroline=True),
        width=800,
        height=650,
    )
    return fig_bev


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
        "01_vector_addition_2d.html": make_vector_addition_2d(),
        "02_camera_ray_3d.html": make_camera_ray_3d(),
        "03_lidar_points_3d.html": make_lidar_points_3d(),
        "04_bev_projection_2d.html": make_bev_projection_2d(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
