"""Interactive visualizations for 03_cross_product.

Run from the repository root:

    python linear_algebra/03_cross_product/visuals.py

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


def add_vector_3d(
    fig: go.Figure,
    vector: np.ndarray,
    name: str,
    color: str,
    width: int = 7,
) -> None:
    """Draw a 3D vector from the origin."""
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, vector[0]],
            y=[0.0, vector[1]],
            z=[0.0, vector[2]],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width),
            marker=dict(size=[3, 6], color=color),
        )
    )


def make_cross_product_basis() -> go.Figure:
    """Show e_x x e_y = e_z."""
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.cross(ex, ey)

    fig = go.Figure()
    add_vector_3d(fig, ex, "e_x = [1, 0, 0]", "#1f77b4")
    add_vector_3d(fig, ey, "e_y = [0, 1, 0]", "#ff7f0e")
    add_vector_3d(fig, ez, "e_x x e_y = e_z", "#2ca02c", width=9)

    fig.update_layout(
        title="Basis vectors: e_x x e_y = e_z",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            xaxis=dict(range=[-0.2, 1.2]),
            yaxis=dict(range=[-0.2, 1.2]),
            zaxis=dict(range=[-0.2, 1.2]),
            aspectmode="cube",
        ),
        width=850,
        height=750,
    )
    return fig


def make_cross_product_order() -> go.Figure:
    """Show that changing order flips the cross product direction."""
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    axb = np.cross(a, b)
    bxa = np.cross(b, a)

    fig = go.Figure()
    add_vector_3d(fig, a, "a", "#1f77b4")
    add_vector_3d(fig, b, "b", "#ff7f0e")
    add_vector_3d(fig, axb, "a x b", "#2ca02c", width=9)
    add_vector_3d(fig, bxa, "b x a", "#d62728", width=9)

    fig.update_layout(
        title="Order matters: a x b = -(b x a)",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            xaxis=dict(range=[-0.2, 1.2]),
            yaxis=dict(range=[-0.2, 1.2]),
            zaxis=dict(range=[-1.2, 1.2]),
            aspectmode="cube",
        ),
        width=850,
        height=750,
    )
    return fig


def make_plane_normal() -> go.Figure:
    """Show a plane triangle and its normal from cross product."""
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([2.0, 0.0, 0.0])
    p3 = np.array([0.0, 1.5, 0.0])

    u = p2 - p1
    v = p3 - p1
    n = normalize(np.cross(u, v))

    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=[p1[0], p2[0], p3[0]],
            y=[p1[1], p2[1], p3[1]],
            z=[p1[2], p2[2], p3[2]],
            i=[0],
            j=[1],
            k=[2],
            opacity=0.35,
            color="#8ecae6",
            name="plane patch",
        )
    )
    add_vector_3d(fig, u, "u = P2 - P1", "#1f77b4")
    add_vector_3d(fig, v, "v = P3 - P1", "#ff7f0e")
    add_vector_3d(fig, n, "normalized normal u x v", "#2ca02c", width=9)

    fig.update_layout(
        title="Plane normal from cross product",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            xaxis=dict(range=[-0.3, 2.3]),
            yaxis=dict(range=[-0.3, 2.0]),
            zaxis=dict(range=[-0.3, 1.5]),
            aspectmode="cube",
        ),
        width=900,
        height=750,
    )
    return fig


def make_area_from_cross_product() -> go.Figure:
    """Show parallelogram area represented by ||a x b||."""
    a = np.array([2.0, 0.0, 0.0])
    b = np.array([0.8, 1.4, 0.0])
    c = np.cross(a, b)

    p0 = np.array([0.0, 0.0, 0.0])
    p1 = a
    p2 = a + b
    p3 = b

    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=[p0[0], p1[0], p2[0], p3[0]],
            y=[p0[1], p1[1], p2[1], p3[1]],
            z=[p0[2], p1[2], p2[2], p3[2]],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            opacity=0.35,
            color="#ffb703",
            name="parallelogram",
        )
    )
    add_vector_3d(fig, a, "a", "#1f77b4")
    add_vector_3d(fig, b, "b", "#ff7f0e")
    add_vector_3d(fig, normalize(c), "direction of a x b", "#2ca02c", width=9)

    fig.update_layout(
        title=f"Area of parallelogram: ||a x b|| = {np.linalg.norm(c):.2f}",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            xaxis=dict(range=[-0.3, 3.2]),
            yaxis=dict(range=[-0.3, 2.0]),
            zaxis=dict(range=[-0.3, 1.5]),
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
        "01_cross_product_basis.html": make_cross_product_basis(),
        "02_cross_product_order.html": make_cross_product_order(),
        "03_plane_normal.html": make_plane_normal(),
        "04_area_from_cross_product.html": make_area_from_cross_product(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
