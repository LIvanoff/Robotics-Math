"""Interactive visualizations for 12_svd.

Run from the repository root:

    python linear_algebra/12_svd/visuals.py

The script saves Plotly figures as local HTML files. The same functions are
also used from lecture.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _add_vector(
    fig: go.Figure,
    vector: np.ndarray,
    *,
    row: int,
    col: int,
    name: str,
    color: str,
    dash: str = "solid",
) -> None:
    fig.add_trace(
        go.Scatter(
            x=[0.0, float(vector[0])],
            y=[0.0, float(vector[1])],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=4, dash=dash),
            marker=dict(size=[1, 8], color=color),
            showlegend=True,
        ),
        row=row,
        col=col,
    )


def make_svd_decomposition_steps() -> go.Figure:
    """Show the classic SVD action: circle -> rotate -> scale -> rotate."""
    A = np.array(
        [
            [4.0, 1.0],
            [2.0, 3.0],
        ]
    )
    U, S, Vt = np.linalg.svd(A)
    Sigma = np.diag(S)

    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    circle = np.vstack([np.cos(theta), np.sin(theta)])

    after_vt = Vt @ circle
    after_sigma = Sigma @ after_vt
    after_u = U @ after_sigma

    stages = [
        ("1. Input x", circle),
        ("2. V^T x: input axes", after_vt),
        ("3. Sigma V^T x: scale", after_sigma),
        ("4. U Sigma V^T x = Ax", after_u),
    ]

    fig = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=[title for title, _ in stages],
        horizontal_spacing=0.04,
    )

    colors = {
        "curve": "#1f77b4",
        "v1": "#2ca02c",
        "v2": "#9467bd",
        "s1": "#ff7f0e",
        "s2": "#d62728",
        "u1": "#17becf",
        "u2": "#bcbd22",
    }

    for col, (_, points) in enumerate(stages, start=1):
        fig.add_trace(
            go.Scatter(
                x=points[0],
                y=points[1],
                mode="lines",
                name="transformed unit circle" if col == 1 else None,
                line=dict(color=colors["curve"], width=4),
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )

    v1 = Vt.T[:, 0]
    v2 = Vt.T[:, 1]
    u1 = U[:, 0]
    u2 = U[:, 1]

    _add_vector(fig, v1, row=1, col=1, name="v1 input direction", color=colors["v1"])
    _add_vector(fig, v2, row=1, col=1, name="v2 input direction", color=colors["v2"])
    _add_vector(fig, np.array([1.0, 0.0]), row=1, col=2, name="V^T v1 = e1", color=colors["v1"])
    _add_vector(fig, np.array([0.0, 1.0]), row=1, col=2, name="V^T v2 = e2", color=colors["v2"])
    _add_vector(fig, np.array([S[0], 0.0]), row=1, col=3, name="sigma1 e1", color=colors["s1"])
    _add_vector(fig, np.array([0.0, S[1]]), row=1, col=3, name="sigma2 e2", color=colors["s2"])
    _add_vector(fig, S[0] * u1, row=1, col=4, name="sigma1 u1", color=colors["u1"])
    _add_vector(fig, S[1] * u2, row=1, col=4, name="sigma2 u2", color=colors["u2"])

    max_range = float(np.max(np.abs(after_u))) + 0.7
    for axis_idx in range(1, 5):
        suffix = "" if axis_idx == 1 else str(axis_idx)
        fig.update_xaxes(
            title_text="x",
            range=[-max_range, max_range],
            zeroline=True,
            scaleanchor=f"y{suffix}",
            scaleratio=1,
            row=1,
            col=axis_idx,
        )
        fig.update_yaxes(
            title_text="y",
            range=[-max_range, max_range],
            zeroline=True,
            row=1,
            col=axis_idx,
        )

    fig.update_layout(
        title=(
            "Classic SVD visualization: unit circle -> V^T -> Sigma -> U "
            f"(sigma1={S[0]:.2f}, sigma2={S[1]:.2f})"
        ),
        width=1400,
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig


def make_singular_values_spectrum() -> go.Figure:
    """Show singular values decay for a random matrix."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 20))
    _, S, _ = np.linalg.svd(A, full_matrices=False)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(S) + 1),
            y=S,
            mode="lines+markers",
            name="singular values",
            line=dict(color="#1f77b4", width=4),
            marker=dict(size=7, color="#1f77b4"),
        )
    )
    fig.update_layout(
        title="Singular values spectrum (example)",
        xaxis=dict(title="index i"),
        yaxis=dict(title="sigma_i"),
        width=900,
        height=650,
    )
    return fig


def make_rank_deficiency_demo() -> go.Figure:
    """Show singular values for a rank-1 matrix."""
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    _, S, _ = np.linalg.svd(A, full_matrices=False)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["sigma1", "sigma2"],
            y=[float(S[0]), float(S[1])],
            name="singular values",
            marker_color=["#1f77b4", "#d62728"],
        )
    )
    fig.update_layout(
        title=f"Rank deficiency: one sigma ~ 0 (rank={np.linalg.matrix_rank(A)})",
        xaxis=dict(title=""),
        yaxis=dict(title="value"),
        width=850,
        height=600,
    )
    return fig


def make_low_rank_approximation_heatmap() -> go.Figure:
    """Show A and its rank-k approximations as heatmaps."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((20, 20))
    U, S, Vt = np.linalg.svd(A, full_matrices=False)

    def approx(k: int) -> np.ndarray:
        return (U[:, :k] * S[:k]) @ Vt[:k, :]

    A1 = approx(1)
    A3 = approx(3)

    fig = go.Figure()
    for i, (M, title) in enumerate([(A, "A (original)"), (A1, "A1 (rank 1)"), (A3, "A3 (rank 3)")], start=1):
        fig.add_trace(
            go.Heatmap(
                z=M,
                colorscale="RdBu",
                zmid=0,
                name=title,
                showscale=i == 1,
            )
        )

    fig.update_layout(
        title="Low-rank approximation (heatmaps shown sequentially in legend)",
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
        "01_svd_decomposition_steps.html": make_svd_decomposition_steps(),
        "02_singular_values_spectrum.html": make_singular_values_spectrum(),
        "03_rank_deficiency_demo.html": make_rank_deficiency_demo(),
        "04_low_rank_approximation_heatmap.html": make_low_rank_approximation_heatmap(),
    }

    for filename, fig in figures.items():
        save_figure(fig, output_dir / filename)

    print("Saved interactive visualizations:")
    for filename in figures:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()

