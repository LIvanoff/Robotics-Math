"""Interactive visualizations for 11_eigenvalues_eigenvectors.

Run from the repository root:

    python linear_algebra/11_eigenvalues_eigenvectors/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def add_vector(fig: go.Figure, vector: np.ndarray, name: str, color: str, width: int = 6) -> None:
    v = np.asarray(vector, dtype=float)
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(v[0])],
            y=[0.0, float(v[1])],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width),
            marker=dict(size=[5, 9], color=color),
        )
    )


def add_line_span(fig: go.Figure, direction: np.ndarray, name: str, color: str) -> None:
    d = np.asarray(direction, dtype=float)
    t = np.linspace(-3.0, 3.0, 150)
    pts = t[:, None] * d[None, :]
    fig.add_trace(
        go.Scatter(
            x=pts[:, 0],
            y=pts[:, 1],
            mode="lines",
            name=name,
            line=dict(color=color, width=3, dash="dash"),
        )
    )


def make_eigen_directions() -> go.Figure:
    """Show eigenvectors as invariant directions for a 2x2 matrix."""
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    vals, vecs = np.linalg.eig(A)

    # normalize for display
    v1 = vecs[:, 0] / np.linalg.norm(vecs[:, 0])
    v2 = vecs[:, 1] / np.linalg.norm(vecs[:, 1])

    Av1 = A @ v1
    Av2 = A @ v2

    fig = go.Figure()
    add_line_span(fig, v1, f"eigenspace λ={vals[0]:.2f}", "#1f77b4")
    add_line_span(fig, v2, f"eigenspace λ={vals[1]:.2f}", "#ff7f0e")
    add_vector(fig, v1, "v1 (eigenvector)", "#1f77b4")
    add_vector(fig, Av1 / np.linalg.norm(Av1), "A v1 (same direction)", "#1f77b4", width=3)
    add_vector(fig, v2, "v2 (eigenvector)", "#ff7f0e")
    add_vector(fig, Av2 / np.linalg.norm(Av2), "A v2 (same direction)", "#ff7f0e", width=3)

    fig.update_layout(
        title="Eigenvectors: directions unchanged by A (only scaled)",
        xaxis=dict(title="x", range=[-2.5, 2.5], zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", range=[-2.5, 2.5], zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_iterated_dynamics() -> go.Figure:
    """Show how repeated multiplication aligns with dominant eigenvector."""
    A = np.array([[1.2, 0.3], [0.0, 0.8]])
    vals, vecs = np.linalg.eig(A)

    x = np.array([1.0, 1.0])
    xs = [x.copy()]
    for _ in range(10):
        x = A @ x
        xs.append(x.copy())
    xs = np.array(xs)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs[:, 0],
            y=xs[:, 1],
            mode="lines+markers+text",
            name="x_k trajectory",
            line=dict(color="#d62728", width=4),
            marker=dict(size=7, color="#d62728"),
            text=[f"k={k}" for k in range(len(xs))],
            textposition="top center",
        )
    )

    dominant_idx = int(np.argmax(np.abs(vals)))
    v_dom = vecs[:, dominant_idx] / np.linalg.norm(vecs[:, dominant_idx])
    add_line_span(fig, v_dom, f"dominant eigenvector (|λ|max={vals[dominant_idx]:.2f})", "#1f77b4")

    fig.update_layout(
        title="Dynamics x_{k+1}=A x_k: growth aligns with dominant eigenvector",
        xaxis=dict(title="x", zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", zeroline=True),
        width=900,
        height=700,
    )
    return fig


def make_covariance_pca_demo() -> go.Figure:
    """Show a 2D point cloud and principal eigenvector of covariance."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 2)) @ np.array([[3.0, 1.0], [0.0, 1.0]])
    C = np.cov(X.T)
    vals, vecs = np.linalg.eig(C)
    idx = int(np.argmax(vals))
    v = vecs[:, idx]
    v = v / np.linalg.norm(v)

    mean = X.mean(axis=0)
    scale = float(np.sqrt(vals[idx]))  # std along principal direction
    arrow = v * scale * 2.5

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=X[:, 0],
            y=X[:, 1],
            mode="markers",
            name="points",
            marker=dict(size=4, color="rgba(31,119,180,0.45)"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[mean[0], mean[0] + arrow[0]],
            y=[mean[1], mean[1] + arrow[1]],
            mode="lines+markers",
            name=f"principal eigenvector (λ={vals[idx]:.2f})",
            line=dict(color="#d62728", width=6),
            marker=dict(size=[6, 10], color="#d62728"),
        )
    )

    fig.update_layout(
        title="PCA idea: eigenvector of covariance gives principal direction",
        xaxis=dict(title="x", zeroline=True, scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y", zeroline=True),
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
        "01_eigen_directions.html": make_eigen_directions(),
        "02_iterated_dynamics.html": make_iterated_dynamics(),
        "03_covariance_pca_demo.html": make_covariance_pca_demo(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()

