from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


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
    "muted": "#667085",
    "line": "#1F2937",
    "panel": "#F7FBF4",
    "panel_edge": "#66805E",
    "blue": "#BFD7F5",
    "blue_dark": "#6B93C4",
    "blue_side": "#8FB3DD",
    "orange": "#FFD7B8",
    "orange_side": "#EFB27D",
    "green": "#DFF0E5",
    "green_side": "#9BC8AA",
    "purple": "#DDD3FF",
    "purple_side": "#A99BE2",
    "yellow": "#FFF0B8",
    "yellow_side": "#D9B85C",
    "gray": "#F3F4F6",
    "gray_side": "#CBD5E1",
}


def txt(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color or COL["ink"], ha=ha, va=va, **kw)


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
        lx, ly = label_xy or ((x1 + x2) / 2, (y1 + y2) / 2 + 0.020)
        txt(ax, lx, ly, label, size=6.4, color=color or COL["muted"])


def route(ax, pts, color=None, lw=1.0, ms=8, label=None, label_xy=None):
    color = color or COL["line"]
    for p1, p2 in zip(pts[:-2], pts[1:-1]):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw)
    p1, p2 = pts[-2], pts[-1]
    arrow(ax, p1[0], p1[1], p2[0], p2[1], color=color, lw=lw, ms=ms)
    if label:
        txt(ax, *(label_xy or pts[len(pts) // 2]), label, size=6.4, color=color)


def rounded(ax, x, y, w, h, label="", fc="white", ec=None, r=0.012, lw=1.0, size=8):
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
            txt(ax, x + w / 2, y + h - step * (i + 1), line, size=size if i == 0 else size - 0.8, weight="bold" if i == 0 else "normal", color=COL["ink"] if i == 0 else COL["muted"])
    return patch


def cuboid(ax, x, y, w, h, dx=0.018, dy=0.018, fc="#BFD7F5", side="#8FB3DD", ec=None, label="", sub="", size=8):
    ec = ec or COL["line"]
    front = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=0.9)
    top = Polygon([[x, y + h], [x + dx, y + h + dy], [x + w + dx, y + h + dy], [x + w, y + h]], facecolor=side, edgecolor=ec, linewidth=0.75)
    sidep = Polygon([[x + w, y], [x + w + dx, y + dy], [x + w + dx, y + h + dy], [x + w, y + h]], facecolor=side, edgecolor=ec, linewidth=0.75)
    ax.add_patch(front)
    ax.add_patch(top)
    ax.add_patch(sidep)
    if label:
        txt(ax, x + w / 2, y + h / 2 + 0.006, label, size=size, weight="bold")
    if sub:
        txt(ax, x + w / 2, y - 0.026, sub, size=max(size - 1.2, 5.8), color=COL["muted"])


def tensor_stack(ax, x, y, w, h, n=4, fc=COL["blue"], side=COL["blue_side"], label="", sub=""):
    for i in range(n):
        cuboid(ax, x + i * 0.010, y + i * 0.007, w, h, dx=0.014, dy=0.014, fc=fc, side=side, ec="#334155")
    if label:
        txt(ax, x + w / 2 + 0.020, y + h + 0.065, label, size=8.5, weight="bold")
    if sub:
        txt(ax, x + w / 2 + 0.020, y - 0.030, sub, size=6.7, color=COL["muted"])


def heatmap(ax, x, y, w, h, rows=8, cols=12, seed=0, cmap="viridis", label="", sub=""):
    rng = np.random.default_rng(seed)
    data = rng.random((rows, cols))
    data = np.cumsum(data - 0.5, axis=1)
    data = (data - data.min()) / (data.max() - data.min() + 1e-9)
    ax.imshow(data, extent=(x, x + w, y, y + h), origin="lower", cmap=cmap, aspect="auto", interpolation="nearest", zorder=2)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=COL["line"], linewidth=0.8))
    for i in range(1, cols):
        xx = x + w * i / cols
        ax.plot([xx, xx], [y, y + h], color="white", lw=0.18, alpha=0.55, zorder=3)
    for j in range(1, rows):
        yy = y + h * j / rows
        ax.plot([x, x + w], [yy, yy], color="white", lw=0.18, alpha=0.55, zorder=3)
    if label:
        txt(ax, x + w / 2, y + h + 0.030, label, size=8, weight="bold")
    if sub:
        txt(ax, x + w / 2, y - 0.024, sub, size=6.3, color=COL["muted"])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    DESKTOP.mkdir(parents=True, exist_ok=True)
    for folder in (OUT, DESKTOP):
        fig.savefig(folder / f"{name}.png", dpi=360, bbox_inches="tight", facecolor="white")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_ecp_tensor():
    fig, ax = plt.subplots(figsize=(12.6, 6.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rounded(ax, 0.025, 0.045, 0.950, 0.890, "", fc=COL["panel"], ec=COL["panel_edge"], lw=1.1)
    txt(ax, 0.055, 0.905, "Cross-panel attention encoder (Ecp)", size=14, weight="bold", ha="left")
    txt(ax, 0.940, 0.905, "front-back acoustic token alignment", size=7.5, color=COL["muted"], ha="right")

    tensor_stack(ax, 0.070, 0.615, 0.080, 0.100, n=5, fc=COL["blue"], side=COL["blue_side"], label="front acoustic tokens", sub="Ef: 24 x d")
    tensor_stack(ax, 0.070, 0.285, 0.080, 0.100, n=5, fc=COL["orange"], side=COL["orange_side"], label="back acoustic tokens", sub="Eb: 24 x d")

    rounded(ax, 0.245, 0.646, 0.060, 0.055, "LN", fc=COL["gray"], r=0.007)
    rounded(ax, 0.245, 0.316, 0.060, 0.055, "LN", fc=COL["gray"], r=0.007)
    arrow(ax, 0.160, 0.675, 0.245, 0.674)
    arrow(ax, 0.160, 0.345, 0.245, 0.344)

    for y, lab, fc, side in [(0.705, "Qf", COL["blue"], COL["blue_side"]), (0.640, "Kf", COL["blue"], COL["blue_side"]), (0.575, "Vf", COL["blue"], COL["blue_side"])]:
        cuboid(ax, 0.355, y, 0.060, 0.038, fc=fc, side=side, label=lab, size=7.5)
    for y, lab, fc, side in [(0.375, "Qb", COL["orange"], COL["orange_side"]), (0.310, "Kb", COL["orange"], COL["orange_side"]), (0.245, "Vb", COL["orange"], COL["orange_side"])]:
        cuboid(ax, 0.355, y, 0.060, 0.038, fc=fc, side=side, label=lab, size=7.5)

    route(ax, [(0.305, 0.674), (0.330, 0.674), (0.355, 0.724)])
    route(ax, [(0.305, 0.674), (0.330, 0.674), (0.355, 0.659)])
    route(ax, [(0.305, 0.674), (0.330, 0.674), (0.355, 0.594)])
    route(ax, [(0.305, 0.344), (0.330, 0.344), (0.355, 0.394)])
    route(ax, [(0.305, 0.344), (0.330, 0.344), (0.355, 0.329)])
    route(ax, [(0.305, 0.344), (0.330, 0.344), (0.355, 0.264)])

    rounded(ax, 0.485, 0.555, 0.205, 0.205, "", fc="white", ec=COL["panel_edge"], r=0.010)
    txt(ax, 0.505, 0.735, "front attends back", size=8.5, weight="bold", ha="left")
    heatmap(ax, 0.517, 0.625, 0.070, 0.065, rows=8, cols=8, seed=2, cmap="viridis", label="", sub="")
    cuboid(ax, 0.615, 0.625, 0.048, 0.052, fc=COL["orange"], side=COL["orange_side"], label="Vb", size=7)
    cuboid(ax, 0.552, 0.575, 0.075, 0.036, fc=COL["green"], side=COL["green_side"], label="Hf", size=7)
    txt(ax, 0.552, 0.705, "attention map", size=6.5, color=COL["muted"])

    rounded(ax, 0.485, 0.215, 0.205, 0.205, "", fc="white", ec=COL["panel_edge"], r=0.010)
    txt(ax, 0.505, 0.395, "back attends front", size=8.5, weight="bold", ha="left")
    heatmap(ax, 0.517, 0.285, 0.070, 0.065, rows=8, cols=8, seed=5, cmap="plasma", label="", sub="")
    cuboid(ax, 0.615, 0.285, 0.048, 0.052, fc=COL["blue"], side=COL["blue_side"], label="Vf", size=7)
    cuboid(ax, 0.552, 0.235, 0.075, 0.036, fc=COL["green"], side=COL["green_side"], label="Hb", size=7)
    txt(ax, 0.552, 0.365, "attention map", size=6.5, color=COL["muted"])

    route(ax, [(0.415, 0.724), (0.455, 0.724), (0.517, 0.665)], label="Qf", label_xy=(0.455, 0.745))
    route(ax, [(0.415, 0.329), (0.455, 0.329), (0.517, 0.648)], label="Kb", label_xy=(0.452, 0.485))
    route(ax, [(0.415, 0.394), (0.455, 0.394), (0.517, 0.325)], label="Qb", label_xy=(0.455, 0.410))
    route(ax, [(0.415, 0.659), (0.455, 0.659), (0.517, 0.308)], label="Kf", label_xy=(0.452, 0.540))

    rounded(ax, 0.735, 0.575, 0.080, 0.055, "Concat", fc=COL["gray"], r=0.007)
    cuboid(ax, 0.735, 0.465, 0.080, 0.050, fc=COL["blue"], side=COL["blue_side"], label="Wo", size=7.5)
    rounded(ax, 0.735, 0.355, 0.080, 0.055, "Add + LN", fc=COL["gray"], r=0.007)
    tensor_stack(ax, 0.875, 0.430, 0.055, 0.095, n=4, fc=COL["green"], side=COL["green_side"], label="Ecp output", sub="48 x d")
    arrow(ax, 0.690, 0.655, 0.735, 0.605)
    arrow(ax, 0.690, 0.315, 0.735, 0.602, rad=-0.20)
    arrow(ax, 0.775, 0.575, 0.775, 0.515)
    arrow(ax, 0.775, 0.465, 0.775, 0.410)
    arrow(ax, 0.815, 0.382, 0.875, 0.485)
    route(ax, [(0.160, 0.675), (0.205, 0.805), (0.775, 0.805), (0.775, 0.410)], color="#2E7D32", lw=0.9, label="panel residual", label_xy=(0.520, 0.827))

    txt(ax, 0.245, 0.780, "shared panel normalization", size=6.5, color=COL["muted"])
    txt(ax, 0.365, 0.780, "Q/K/V tensor projections", size=6.5, color=COL["muted"])
    save(fig, "ecp_detail_tensor")


def draw_query_tensor():
    fig, ax = plt.subplots(figsize=(12.6, 6.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rounded(ax, 0.025, 0.045, 0.950, 0.890, "", fc=COL["panel"], ec=COL["panel_edge"], lw=1.1)
    txt(ax, 0.055, 0.905, "Source-query encoder and prediction heads", size=14, weight="bold", ha="left")
    txt(ax, 0.940, 0.905, "query-based unordered source set prediction", size=7.5, color=COL["muted"], ha="right")

    tensor_stack(ax, 0.070, 0.615, 0.060, 0.075, n=2, fc=COL["purple"], side=COL["purple_side"], label="learnable source queries", sub="SQ: K x d")
    tensor_stack(ax, 0.070, 0.300, 0.090, 0.105, n=5, fc=COL["green"], side=COL["green_side"], label="acoustic memory", sub="M: 48 x d")

    rounded(ax, 0.245, 0.642, 0.060, 0.055, "LN", fc=COL["gray"], r=0.007)
    rounded(ax, 0.245, 0.330, 0.060, 0.055, "LN", fc=COL["gray"], r=0.007)
    arrow(ax, 0.145, 0.655, 0.245, 0.670)
    arrow(ax, 0.160, 0.355, 0.245, 0.358)

    cuboid(ax, 0.360, 0.705, 0.060, 0.040, fc=COL["blue"], side=COL["blue_side"], label="Qsq", size=7)
    cuboid(ax, 0.360, 0.385, 0.060, 0.040, fc=COL["orange"], side=COL["orange_side"], label="Km", size=7)
    cuboid(ax, 0.360, 0.305, 0.060, 0.040, fc=COL["orange"], side=COL["orange_side"], label="Vm", size=7)
    route(ax, [(0.305, 0.670), (0.335, 0.670), (0.360, 0.725)])
    route(ax, [(0.305, 0.358), (0.335, 0.358), (0.360, 0.405)])
    route(ax, [(0.305, 0.358), (0.335, 0.358), (0.360, 0.325)])

    rounded(ax, 0.505, 0.505, 0.230, 0.205, "", fc="white", ec=COL["panel_edge"], r=0.010)
    txt(ax, 0.525, 0.685, "source-query cross-attention", size=8.5, weight="bold", ha="left")
    heatmap(ax, 0.535, 0.585, 0.082, 0.068, rows=2, cols=12, seed=8, cmap="magma", label="", sub="")
    txt(ax, 0.576, 0.665, "score map", size=6.3, color=COL["muted"])
    cuboid(ax, 0.650, 0.585, 0.050, 0.054, fc=COL["orange"], side=COL["orange_side"], label="Vm", size=7)
    cuboid(ax, 0.585, 0.525, 0.080, 0.040, fc=COL["purple"], side=COL["purple_side"], label="Hs", size=7)
    route(ax, [(0.420, 0.725), (0.470, 0.725), (0.535, 0.630)], label="Qsq", label_xy=(0.470, 0.745))
    route(ax, [(0.420, 0.405), (0.470, 0.405), (0.535, 0.610)], label="Km", label_xy=(0.470, 0.455))
    route(ax, [(0.420, 0.325), (0.470, 0.325), (0.650, 0.610)], label="Vm", label_xy=(0.470, 0.345))

    rounded(ax, 0.790, 0.660, 0.080, 0.055, "Add + LN", fc=COL["gray"], r=0.007)
    cuboid(ax, 0.790, 0.555, 0.080, 0.050, fc=COL["purple"], side=COL["purple_side"], label="FFN", size=7.5)
    rounded(ax, 0.790, 0.450, 0.080, 0.055, "Add + LN", fc=COL["gray"], r=0.007)
    tensor_stack(ax, 0.910, 0.535, 0.043, 0.080, n=2, fc=COL["purple"], side=COL["purple_side"], label="updated queries", sub="SQ*: K x d")
    arrow(ax, 0.735, 0.605, 0.790, 0.688)
    arrow(ax, 0.830, 0.660, 0.830, 0.605)
    arrow(ax, 0.830, 0.555, 0.830, 0.505)
    arrow(ax, 0.870, 0.475, 0.910, 0.585)
    route(ax, [(0.145, 0.655), (0.190, 0.790), (0.830, 0.790), (0.830, 0.715)], color="#2E7D32", lw=0.9, label="query residual", label_xy=(0.535, 0.815))

    # Heads are represented as output tensor slabs, not just boxes.
    txt(ax, 0.560, 0.305, "source-specific prediction heads", size=8.2, weight="bold")
    cuboid(ax, 0.455, 0.190, 0.090, 0.052, fc=COL["yellow"], side=COL["yellow_side"], label="coord", sub="(x,y,z)", size=7.5)
    cuboid(ax, 0.585, 0.190, 0.090, 0.052, fc=COL["yellow"], side=COL["yellow_side"], label="presence", sub="p", size=7.5)
    cuboid(ax, 0.715, 0.190, 0.090, 0.052, fc=COL["yellow"], side=COL["yellow_side"], label="count", sub="n", size=7.5)
    rounded(ax, 0.850, 0.185, 0.095, 0.070, "source set\n{coord,p,n}", fc="white", r=0.008, size=7.5)
    route(ax, [(0.930, 0.535), (0.950, 0.535), (0.950, 0.290), (0.500, 0.290), (0.500, 0.242)], lw=0.9)
    route(ax, [(0.950, 0.290), (0.630, 0.290), (0.630, 0.242)], lw=0.9)
    route(ax, [(0.950, 0.290), (0.760, 0.290), (0.760, 0.242)], lw=0.9)
    arrow(ax, 0.805, 0.215, 0.850, 0.220)

    txt(ax, 0.555, 0.090, "Hungarian matching is used during training to remove source-order ambiguity.", size=7.2, color=COL["muted"])
    save(fig, "source_query_detail_tensor")


def main():
    draw_ecp_tensor()
    draw_query_tensor()
    print(f"saved tensor-style architecture figures to {OUT} and {DESKTOP}")


if __name__ == "__main__":
    main()
