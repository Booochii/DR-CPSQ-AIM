from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "paper_framework_architecture"
DESKTOP = Path("E:/desktop/diagrams/architecture")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.8,
    }
)

COL = {
    "ink": "#111827",
    "muted": "#5F6B7A",
    "line": "#1F2937",
    "panel": "#ECF6E8",
    "panel_edge": "#5C7A57",
    "blue": "#CFE2F8",
    "blue2": "#EAF2FF",
    "orange": "#FCE4CF",
    "yellow": "#FFF1B8",
    "green": "#DFF0E5",
    "purple": "#EEE7FF",
    "gray": "#F3F4F6",
    "red": "#D92D20",
    "gold": "#D6A000",
}


def txt(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, weight=weight, color=color or COL["ink"], ha=ha, va=va, **kw)


def box(ax, x, y, w, h, label="", fc="white", ec=None, lw=1.0, r=0.012, size=8, weight="bold"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec or COL["line"],
        linewidth=lw,
    )
    ax.add_patch(patch)
    if label:
        lines = label.split("\n")
        step = h / (len(lines) + 1)
        for i, line in enumerate(lines):
            txt(
                ax,
                x + w / 2,
                y + h - step * (i + 1),
                line,
                size=size if i == 0 else max(size - 1, 5.8),
                weight=weight if i == 0 else "normal",
                color=COL["ink"] if i == 0 else COL["muted"],
            )
    return patch


def rect(ax, x, y, w, h, fc="white", ec=None, lw=0.8):
    patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec or COL["line"], linewidth=lw)
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, label=None, color=None, lw=1.0, ms=8, rad=0.0, label_xy=None):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color or COL["line"],
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        if label_xy is None:
            label_xy = ((x1 + x2) / 2, (y1 + y2) / 2 + 0.020)
        txt(ax, label_xy[0], label_xy[1], label, size=6.4, color=color or COL["muted"])


def route(ax, points, color=None, lw=1.0, ms=8, label=None, label_xy=None):
    color = color or COL["line"]
    for p1, p2 in zip(points[:-2], points[1:-1]):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw)
    p1, p2 = points[-2], points[-1]
    arrow(ax, p1[0], p1[1], p2[0], p2[1], color=color, lw=lw, ms=ms)
    if label:
        txt(ax, *(label_xy or points[len(points) // 2]), label, size=6.4, color=color)


def step(ax, x, y, n):
    ax.add_patch(Circle((x, y), 0.016, facecolor=COL["red"], edgecolor="white", linewidth=0.8))
    txt(ax, x, y, str(n), size=7.0, weight="bold", color="white")


def matrix_icon(ax, x, y, w, h, cmap="Blues", title="", subtitle="", seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(7, 10))
    data = np.cumsum(data, axis=1)
    data = (data - data.min()) / (data.max() - data.min())
    ax.imshow(data, extent=(x, x + w, y, y + h), origin="lower", cmap=cmap, aspect="auto")
    rect(ax, x, y, w, h, fc="none", ec=COL["line"], lw=0.8)
    if title:
        txt(ax, x + w / 2, y + h + 0.030, title, size=8, weight="bold")
    if subtitle:
        txt(ax, x + w / 2, y - 0.022, subtitle, size=6.5, color=COL["muted"])


def projection_stack(ax, x, y, prefix, fc):
    box(ax, x, y + 0.125, 0.065, 0.047, f"Q{prefix}", fc=fc, r=0.006, size=8)
    box(ax, x, y + 0.062, 0.065, 0.047, f"K{prefix}", fc=fc, r=0.006, size=8)
    box(ax, x, y, 0.065, 0.047, f"V{prefix}", fc=fc, r=0.006, size=8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    DESKTOP.mkdir(parents=True, exist_ok=True)
    for folder in (OUT, DESKTOP):
        fig.savefig(folder / f"{name}.png", dpi=350, bbox_inches="tight", facecolor="white")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_ecp():
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.020, 0.040, 0.960, 0.900, "", fc=COL["panel"], ec=COL["panel_edge"], lw=1.1, r=0.010)
    txt(ax, 0.045, 0.910, "Cross-panel attention encoder (Ecp)", size=13.5, weight="bold", ha="left")
    txt(ax, 0.945, 0.910, "bidirectional front-back field alignment", size=7.2, color=COL["muted"], ha="right")

    # Inputs.
    matrix_icon(ax, 0.060, 0.620, 0.110, 0.115, "Blues", "Front tokens", "Ef: 24 x d", 1)
    matrix_icon(ax, 0.060, 0.275, 0.110, 0.115, "Oranges", "Back tokens", "Eb: 24 x d", 2)
    step(ax, 0.045, 0.835, 1)
    txt(ax, 0.075, 0.835, "panel tokens", size=7.0, weight="bold", ha="left")

    # Projections.
    box(ax, 0.225, 0.638, 0.060, 0.055, "LN", fc=COL["gray"], r=0.006, size=8)
    box(ax, 0.225, 0.292, 0.060, 0.055, "LN", fc=COL["gray"], r=0.006, size=8)
    projection_stack(ax, 0.335, 0.565, "f", COL["blue2"])
    projection_stack(ax, 0.335, 0.220, "b", COL["orange"])
    step(ax, 0.300, 0.835, 2)
    txt(ax, 0.330, 0.835, "Q/K/V projections", size=7.0, weight="bold", ha="left")

    arrow(ax, 0.170, 0.678, 0.225, 0.666)
    arrow(ax, 0.170, 0.333, 0.225, 0.320)
    route(ax, [(0.285, 0.666), (0.310, 0.666), (0.335, 0.713)])
    route(ax, [(0.285, 0.666), (0.310, 0.666), (0.335, 0.650)])
    route(ax, [(0.285, 0.666), (0.310, 0.666), (0.335, 0.588)])
    route(ax, [(0.285, 0.320), (0.310, 0.320), (0.335, 0.368)])
    route(ax, [(0.285, 0.320), (0.310, 0.320), (0.335, 0.305)])
    route(ax, [(0.285, 0.320), (0.310, 0.320), (0.335, 0.243)])

    # Attention core as two inset cards.
    box(ax, 0.455, 0.555, 0.220, 0.205, "", fc="#FFFFFF", ec=COL["panel_edge"], r=0.008)
    txt(ax, 0.475, 0.733, "front attends back", size=8.5, weight="bold", ha="left")
    box(ax, 0.482, 0.665, 0.055, 0.044, "Qf", fc=COL["blue2"], r=0.006, size=7.2)
    box(ax, 0.555, 0.665, 0.055, 0.044, "Kb", fc=COL["orange"], r=0.006, size=7.2)
    box(ax, 0.515, 0.615, 0.100, 0.038, "attention map", fc=COL["yellow"], r=0.006, size=6.8)
    box(ax, 0.515, 0.575, 0.100, 0.038, "Hf = A Vb", fc=COL["green"], r=0.006, size=7)

    box(ax, 0.455, 0.215, 0.220, 0.205, "", fc="#FFFFFF", ec=COL["panel_edge"], r=0.008)
    txt(ax, 0.475, 0.393, "back attends front", size=8.5, weight="bold", ha="left")
    box(ax, 0.482, 0.325, 0.055, 0.044, "Qb", fc=COL["orange"], r=0.006, size=7.2)
    box(ax, 0.555, 0.325, 0.055, 0.044, "Kf", fc=COL["blue2"], r=0.006, size=7.2)
    box(ax, 0.515, 0.275, 0.100, 0.038, "attention map", fc=COL["yellow"], r=0.006, size=6.8)
    box(ax, 0.515, 0.235, 0.100, 0.038, "Hb = A Vf", fc=COL["green"], r=0.006, size=7)
    step(ax, 0.505, 0.835, 3)
    txt(ax, 0.535, 0.835, "cross-panel attention", size=7.0, weight="bold", ha="left")

    route(ax, [(0.400, 0.713), (0.435, 0.713), (0.482, 0.687)], label="Qf", label_xy=(0.430, 0.735))
    route(ax, [(0.400, 0.305), (0.435, 0.305), (0.555, 0.687)], label="Kb", label_xy=(0.425, 0.480))
    route(ax, [(0.400, 0.368), (0.435, 0.368), (0.482, 0.347)], label="Qb", label_xy=(0.430, 0.390))
    route(ax, [(0.400, 0.650), (0.435, 0.650), (0.555, 0.347)], label="Kf", label_xy=(0.425, 0.535))

    # Output fusion.
    box(ax, 0.705, 0.570, 0.095, 0.055, "Concat", fc=COL["gray"], r=0.006, size=8)
    box(ax, 0.705, 0.465, 0.095, 0.055, "Linear Wo", fc=COL["blue2"], r=0.006, size=8)
    box(ax, 0.705, 0.360, 0.095, 0.055, "Add + LN", fc=COL["gray"], r=0.006, size=8)
    box(ax, 0.850, 0.420, 0.090, 0.120, "Ecp\n48 x d", fc=COL["green"], r=0.008, size=9)
    step(ax, 0.700, 0.835, 4)
    txt(ax, 0.730, 0.835, "residual fusion", size=7.0, weight="bold", ha="left")
    arrow(ax, 0.675, 0.600, 0.705, 0.600)
    arrow(ax, 0.675, 0.260, 0.705, 0.595, rad=-0.18)
    arrow(ax, 0.753, 0.570, 0.753, 0.520)
    arrow(ax, 0.753, 0.465, 0.753, 0.415)
    arrow(ax, 0.800, 0.388, 0.850, 0.480)
    route(ax, [(0.172, 0.678), (0.205, 0.785), (0.755, 0.785), (0.755, 0.415)], color="#2E7D32", lw=0.9, label="Ef/Eb residual", label_xy=(0.580, 0.805))

    save(fig, "ecp_detail_refined")


def draw_query():
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.020, 0.040, 0.960, 0.900, "", fc=COL["panel"], ec=COL["panel_edge"], lw=1.1, r=0.010)
    txt(ax, 0.045, 0.910, "Source-query encoder and prediction heads", size=13.5, weight="bold", ha="left")
    txt(ax, 0.945, 0.910, "set prediction for single/dual sources", size=7.2, color=COL["muted"], ha="right")

    # Query and memory bank.
    box(ax, 0.065, 0.585, 0.145, 0.120, "source query bank\nsq1, sq2", fc=COL["purple"], r=0.010, size=8.5)
    for i, c in enumerate(["#B7A7FF", "#E5DFFF"]):
        ax.add_patch(Circle((0.090 + i * 0.030, 0.615), 0.010, facecolor=c, edgecolor=COL["line"], linewidth=0.6))
    box(ax, 0.065, 0.305, 0.145, 0.130, "acoustic memory\nM: 48 x d", fc=COL["green"], r=0.010, size=8.5)
    matrix_icon(ax, 0.090, 0.328, 0.085, 0.045, "Greens", "", "", 4)
    step(ax, 0.045, 0.805, 1)
    txt(ax, 0.075, 0.805, "query and memory inputs", size=7, weight="bold", ha="left")

    # Projection bank.
    box(ax, 0.280, 0.625, 0.070, 0.050, "LN", fc=COL["gray"], r=0.006, size=8)
    projection_stack(ax, 0.405, 0.560, "sq", COL["blue2"])
    box(ax, 0.280, 0.330, 0.070, 0.050, "LN", fc=COL["gray"], r=0.006, size=8)
    projection_stack(ax, 0.405, 0.245, "m", COL["orange"])
    step(ax, 0.260, 0.805, 2)
    txt(ax, 0.290, 0.805, "Q/K/V projection", size=7, weight="bold", ha="left")
    arrow(ax, 0.210, 0.645, 0.280, 0.650, label="queries", label_xy=(0.245, 0.670))
    arrow(ax, 0.210, 0.370, 0.280, 0.355, label="memory", label_xy=(0.245, 0.333))
    route(ax, [(0.350, 0.650), (0.378, 0.650), (0.405, 0.708)])
    route(ax, [(0.350, 0.355), (0.378, 0.355), (0.405, 0.393)])
    route(ax, [(0.350, 0.355), (0.378, 0.355), (0.405, 0.268)])

    # Cross attention module.
    box(ax, 0.555, 0.520, 0.175, 0.170, "", fc="#FFFFFF", ec=COL["panel_edge"], r=0.008)
    txt(ax, 0.575, 0.657, "multi-head cross-attention", size=8.5, weight="bold", ha="left")
    box(ax, 0.580, 0.590, 0.045, 0.045, "Q", fc=COL["blue2"], r=0.005, size=7)
    box(ax, 0.642, 0.590, 0.045, 0.045, "K", fc=COL["orange"], r=0.005, size=7)
    box(ax, 0.642, 0.535, 0.045, 0.045, "V", fc=COL["orange"], r=0.005, size=7)
    txt(ax, 0.641, 0.500, r"$H_s=\mathrm{softmax}(Q_sK_m^T/\sqrt{d})V_m$", size=6.4)
    step(ax, 0.535, 0.805, 3)
    txt(ax, 0.565, 0.805, "source-specific readout", size=7, weight="bold", ha="left")
    route(ax, [(0.470, 0.708), (0.515, 0.708), (0.580, 0.613)], label="Qsq", label_xy=(0.510, 0.730))
    route(ax, [(0.470, 0.393), (0.515, 0.393), (0.642, 0.613)], label="Km", label_xy=(0.515, 0.450))
    route(ax, [(0.470, 0.268), (0.515, 0.268), (0.642, 0.558)], label="Vm", label_xy=(0.515, 0.310))

    # Transformer update and heads.
    box(ax, 0.785, 0.650, 0.090, 0.055, "Add + LN", fc=COL["gray"], r=0.006, size=8)
    box(ax, 0.785, 0.550, 0.090, 0.055, "FFN", fc=COL["purple"], r=0.006, size=8)
    box(ax, 0.785, 0.450, 0.090, 0.055, "Add + LN", fc=COL["gray"], r=0.006, size=8)
    box(ax, 0.895, 0.530, 0.055, 0.100, "sq*\nK x d", fc=COL["purple"], r=0.008, size=8)
    step(ax, 0.770, 0.805, 4)
    txt(ax, 0.800, 0.805, "query update", size=7, weight="bold", ha="left")
    arrow(ax, 0.730, 0.610, 0.785, 0.678)
    arrow(ax, 0.830, 0.650, 0.830, 0.605)
    arrow(ax, 0.830, 0.550, 0.830, 0.505)
    arrow(ax, 0.875, 0.478, 0.895, 0.580)
    route(ax, [(0.210, 0.645), (0.240, 0.760), (0.830, 0.760), (0.830, 0.705)], color="#2E7D32", lw=0.9, label="query residual", label_xy=(0.520, 0.780))

    head_y = 0.155
    box(ax, 0.525, head_y, 0.120, 0.070, "coordinate head\n(x,y,z)", fc=COL["yellow"], r=0.008, size=8)
    box(ax, 0.665, head_y, 0.120, 0.070, "presence head\np", fc=COL["yellow"], r=0.008, size=8)
    box(ax, 0.805, head_y, 0.120, 0.070, "count head\nn", fc=COL["yellow"], r=0.008, size=8)
    box(ax, 0.805, 0.285, 0.120, 0.076, "unordered set\n{coord, p, n}", fc="#FFFFFF", r=0.008, size=8)
    step(ax, 0.500, 0.315, 5)
    txt(ax, 0.530, 0.315, "prediction heads and set output", size=7, weight="bold", ha="left")
    # Route sq* down the right margin, then fan out locally to heads.
    route(ax, [(0.922, 0.530), (0.945, 0.530), (0.945, 0.250), (0.865, 0.250), (0.865, head_y + 0.070)], lw=0.9)
    route(ax, [(0.945, 0.250), (0.725, 0.250), (0.725, head_y + 0.070)], lw=0.9)
    route(ax, [(0.945, 0.250), (0.585, 0.250), (0.585, head_y + 0.070)], lw=0.9)
    arrow(ax, 0.865, head_y + 0.070, 0.865, 0.285)
    txt(ax, 0.555, 0.095, "Hungarian matching is used during training to remove source-order ambiguity.", size=7.2, color=COL["muted"])

    save(fig, "source_query_detail_refined")


def main():
    draw_ecp()
    draw_query()
    print(f"saved refined architecture figures to {OUT} and {DESKTOP}")


if __name__ == "__main__":
    main()
