from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "paper_framework_architecture"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.7,
    }
)


COL = {
    "ink": "#111827",
    "muted": "#667085",
    "line": "#1F2937",
    "blue": "#4E79A7",
    "orange": "#F28E2B",
    "green": "#2E7D32",
    "purple": "#7E57C2",
    "freq": "#D9E8FF",
    "fusion": "#E4F4E8",
    "query": "#EEE7FF",
    "out": "#FFF1B8",
    "attn": "#EAF2FF",
    "soft": "#FFF4C7",
    "norm": "#F3F4F6",
}


def txt(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, weight=weight, color=color or COL["ink"], ha=ha, va=va, **kw)


def box(ax, x, y, w, h, label="", fc="white", ec=None, lw=1.0, r=0.012, size=8, weight="bold"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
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
                size=size if i == 0 else size - 1,
                weight=weight if i == 0 else "normal",
                color=COL["ink"] if i == 0 else COL["muted"],
            )
    return patch


def rect(ax, x, y, w, h, label="", fc="white", ec=None, lw=0.9, size=8, weight="bold"):
    patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec or COL["line"], linewidth=lw)
    ax.add_patch(patch)
    if label:
        txt(ax, x + w / 2, y + h / 2, label, size=size, weight=weight)
    return patch


def arrow(ax, x1, y1, x2, y2, label=None, color=None, lw=1.0, ms=9, rad=0.0, label_offset=0.018):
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
        txt(ax, (x1 + x2) / 2, (y1 + y2) / 2 + label_offset, label, size=6.5, color=color or COL["muted"])


def token_stack(ax, x, y, color, label, rows=6):
    for i in range(rows):
        rect(ax, x + i * 0.010, y + i * 0.006, 0.030, 0.105, fc=color, ec="#344054", lw=0.55)
    txt(ax, x + 0.045, y - 0.025, label, size=7.2, weight="bold", color=COL["muted"])


def projection_column(ax, x, y, label, color):
    box(ax, x, y, 0.070, 0.052, label, fc=color, r=0.006, size=9)


def draw_ecp(ax, x0=0.02, y0=0.05, scale=1.0):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.015, 0.020, 0.970, 0.940, "", fc="#FFFFFF", ec="#E03131", lw=1.2, r=0.010)
    txt(ax, 0.045, 0.930, "Ecp: Cross-Panel Attention Encoder", size=13, weight="bold", color="#E03131", ha="left")
    txt(ax, 0.045, 0.895, "Front/back panel tokens are correlated before fusion into cross-panel acoustic tokens.", size=7.3, color=COL["muted"], ha="left")

    token_stack(ax, 0.055, 0.635, "#D9E8FF", "front tokens Ef")
    token_stack(ax, 0.055, 0.375, "#FFE7D6", "back tokens Eb")

    box(ax, 0.175, 0.690, 0.085, 0.058, "LN", fc=COL["norm"], r=0.006, size=8)
    box(ax, 0.175, 0.430, 0.085, 0.058, "LN", fc=COL["norm"], r=0.006, size=8)
    arrow(ax, 0.135, 0.700, 0.175, 0.720, lw=0.8, ms=7)
    arrow(ax, 0.135, 0.440, 0.175, 0.460, lw=0.8, ms=7)

    projection_column(ax, 0.305, 0.785, "Wq", COL["attn"])
    projection_column(ax, 0.305, 0.685, "Wk", COL["attn"])
    projection_column(ax, 0.305, 0.585, "Wv", COL["attn"])
    projection_column(ax, 0.305, 0.430, "Wq", COL["attn"])
    projection_column(ax, 0.305, 0.330, "Wk", COL["attn"])
    projection_column(ax, 0.305, 0.230, "Wv", COL["attn"])

    arrow(ax, 0.260, 0.720, 0.305, 0.812, label="front", lw=0.8, ms=7)
    arrow(ax, 0.260, 0.720, 0.305, 0.712, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.720, 0.305, 0.612, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.460, 0.305, 0.457, label="back", lw=0.8, ms=7, label_offset=-0.020)
    arrow(ax, 0.260, 0.460, 0.305, 0.357, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.460, 0.305, 0.257, lw=0.8, ms=7)

    box(ax, 0.430, 0.675, 0.130, 0.085, "Attention map\nAf<-b", fc=COL["soft"], r=0.008, size=8)
    box(ax, 0.430, 0.405, 0.130, 0.085, "Attention map\nAb<-f", fc=COL["soft"], r=0.008, size=8)
    txt(ax, 0.495, 0.620, "softmax(Qf Kb^T / sqrt(d))", size=6.6, color=COL["muted"])
    txt(ax, 0.495, 0.350, "softmax(Qb Kf^T / sqrt(d))", size=6.6, color=COL["muted"])

    arrow(ax, 0.375, 0.812, 0.430, 0.735, label="Qf", lw=0.8, ms=7)
    arrow(ax, 0.375, 0.357, 0.430, 0.705, label="Kb", lw=0.8, ms=7, rad=0.25)
    arrow(ax, 0.375, 0.457, 0.430, 0.465, label="Qb", lw=0.8, ms=7)
    arrow(ax, 0.375, 0.712, 0.430, 0.435, label="Kf", lw=0.8, ms=7, rad=-0.25)

    box(ax, 0.625, 0.690, 0.130, 0.065, "Af<-b Vb", fc=COL["fusion"], r=0.008, size=8.5)
    box(ax, 0.625, 0.420, 0.130, 0.065, "Ab<-f Vf", fc=COL["fusion"], r=0.008, size=8.5)
    arrow(ax, 0.560, 0.718, 0.625, 0.723, lw=0.8, ms=7)
    arrow(ax, 0.375, 0.257, 0.625, 0.710, label="Vb", lw=0.8, ms=7, rad=0.18)
    arrow(ax, 0.560, 0.448, 0.625, 0.453, lw=0.8, ms=7)
    arrow(ax, 0.375, 0.612, 0.625, 0.465, label="Vf", lw=0.8, ms=7, rad=-0.18)

    box(ax, 0.795, 0.575, 0.090, 0.060, "Concat\nheads", fc=COL["norm"], r=0.008, size=7.8)
    box(ax, 0.795, 0.460, 0.090, 0.060, "Wo", fc=COL["attn"], r=0.008, size=8.8)
    box(ax, 0.795, 0.335, 0.090, 0.060, "Add + LN", fc=COL["norm"], r=0.008, size=7.8)
    box(ax, 0.910, 0.410, 0.060, 0.140, "Ecp\n48 x d", fc=COL["fusion"], r=0.008, size=9)

    arrow(ax, 0.755, 0.723, 0.795, 0.615, lw=0.8, ms=7)
    arrow(ax, 0.755, 0.453, 0.795, 0.595, lw=0.8, ms=7)
    arrow(ax, 0.840, 0.575, 0.840, 0.520, lw=0.8, ms=7)
    arrow(ax, 0.840, 0.460, 0.840, 0.395, lw=0.8, ms=7)
    arrow(ax, 0.885, 0.365, 0.910, 0.480, lw=0.8, ms=7)

    arrow(ax, 0.145, 0.690, 0.795, 0.355, label="residual Ef/Eb", color=COL["green"], lw=0.8, ms=7, rad=-0.22)


def draw_query_decoder(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.015, 0.020, 0.970, 0.940, "", fc="#FFFFFF", ec="#E03131", lw=1.2, r=0.010)
    txt(ax, 0.045, 0.930, "Source-Query Decoder", size=13, weight="bold", color="#E03131", ha="left")
    txt(ax, 0.045, 0.895, "Learned source queries read fused acoustic memory and produce unordered source predictions.", size=7.3, color=COL["muted"], ha="left")

    box(ax, 0.055, 0.610, 0.130, 0.095, "source queries\nsq1, sq2", fc=COL["query"], r=0.010, size=8.5)
    box(ax, 0.055, 0.315, 0.130, 0.120, "acoustic memory\nM = 48 x d", fc=COL["fusion"], r=0.010, size=8.5)

    box(ax, 0.235, 0.640, 0.080, 0.060, "LN", fc=COL["norm"], r=0.007, size=8)
    box(ax, 0.235, 0.340, 0.080, 0.060, "LN", fc=COL["norm"], r=0.007, size=8)
    arrow(ax, 0.185, 0.660, 0.235, 0.670, label="queries", lw=0.8, ms=7)
    arrow(ax, 0.185, 0.375, 0.235, 0.370, label="memory", lw=0.8, ms=7, label_offset=-0.020)

    projection_column(ax, 0.365, 0.700, "Wq", COL["attn"])
    projection_column(ax, 0.365, 0.420, "Wk", COL["attn"])
    projection_column(ax, 0.365, 0.320, "Wv", COL["attn"])
    arrow(ax, 0.315, 0.670, 0.365, 0.728, label="Qsq", lw=0.8, ms=7)
    arrow(ax, 0.315, 0.370, 0.365, 0.448, label="Km", lw=0.8, ms=7)
    arrow(ax, 0.315, 0.370, 0.365, 0.348, label="Vm", lw=0.8, ms=7)

    box(ax, 0.500, 0.575, 0.130, 0.095, "MHCA\nmulti-head\ncross attention", fc=COL["attn"], r=0.010, size=8.4)
    txt(ax, 0.565, 0.525, "softmax(Qsq Km^T / sqrt(d)) Vm", size=6.5, color=COL["muted"])
    arrow(ax, 0.435, 0.728, 0.500, 0.635, lw=0.8, ms=7)
    arrow(ax, 0.435, 0.448, 0.500, 0.610, lw=0.8, ms=7)
    arrow(ax, 0.435, 0.348, 0.500, 0.590, lw=0.8, ms=7)

    box(ax, 0.680, 0.605, 0.085, 0.060, "Add\n+ LN", fc=COL["norm"], r=0.008, size=8)
    box(ax, 0.680, 0.485, 0.085, 0.060, "FFN", fc=COL["query"], r=0.008, size=8.5)
    box(ax, 0.680, 0.365, 0.085, 0.060, "Add\n+ LN", fc=COL["norm"], r=0.008, size=8)
    box(ax, 0.815, 0.485, 0.090, 0.095, "updated\nqueries\nsq*", fc=COL["query"], r=0.010, size=8.2)

    arrow(ax, 0.630, 0.625, 0.680, 0.635, lw=0.8, ms=7)
    arrow(ax, 0.722, 0.605, 0.722, 0.545, lw=0.8, ms=7)
    arrow(ax, 0.722, 0.485, 0.722, 0.425, lw=0.8, ms=7)
    arrow(ax, 0.765, 0.395, 0.815, 0.530, lw=0.8, ms=7)
    arrow(ax, 0.185, 0.660, 0.680, 0.625, label="query residual", color=COL["green"], lw=0.8, ms=7, rad=-0.16)

    box(ax, 0.280, 0.110, 0.120, 0.070, "Coord Head\n(x,y,z)", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.445, 0.110, 0.120, 0.070, "Presence Head\np", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.610, 0.110, 0.120, 0.070, "Count Head\nn", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.775, 0.105, 0.135, 0.080, "set output\ny = {(x,y,z),p}", fc="#FFFFFF", r=0.010, size=8)
    arrow(ax, 0.860, 0.485, 0.340, 0.180, lw=0.8, ms=7, rad=0.10)
    arrow(ax, 0.860, 0.485, 0.505, 0.180, lw=0.8, ms=7, rad=0.04)
    arrow(ax, 0.860, 0.485, 0.670, 0.180, lw=0.8, ms=7, rad=-0.02)
    arrow(ax, 0.730, 0.145, 0.775, 0.145, lw=0.8, ms=7)


def save_panel(name, draw_fn, figsize=(8.5, 4.9)):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    draw_fn(ax)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def draw_combined(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    left = ax.inset_axes([0.000, 0.000, 0.495, 1.000])
    right = ax.inset_axes([0.505, 0.000, 0.495, 1.000])
    draw_ecp(left)
    draw_query_decoder(right)


def draw_ecp_simplified(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.020, 0.055, 0.960, 0.870, "", fc="#FFFFFF", ec="#E03131", lw=1.2, r=0.012)
    txt(ax, 0.055, 0.875, "Ecp: Cross-Panel Attention", size=13, weight="bold", color="#E03131", ha="left")

    token_stack(ax, 0.070, 0.600, "#D9E8FF", "front tokens Ef", rows=5)
    token_stack(ax, 0.070, 0.300, "#FFE7D6", "back tokens Eb", rows=5)
    box(ax, 0.245, 0.615, 0.105, 0.060, "LN", fc=COL["norm"], r=0.008, size=8.5)
    box(ax, 0.245, 0.315, 0.105, 0.060, "LN", fc=COL["norm"], r=0.008, size=8.5)
    box(ax, 0.425, 0.555, 0.170, 0.150, "Q/K/V\nprojection", fc=COL["attn"], r=0.010, size=9.5)
    box(ax, 0.425, 0.255, 0.170, 0.150, "Q/K/V\nprojection", fc=COL["attn"], r=0.010, size=9.5)
    box(ax, 0.670, 0.415, 0.175, 0.155, "cross-panel\nattention", fc=COL["soft"], r=0.012, size=9.5)
    box(ax, 0.875, 0.430, 0.080, 0.120, "Ecp\n48 x d", fc=COL["fusion"], r=0.010, size=9.5)

    arrow(ax, 0.150, 0.660, 0.245, 0.645, lw=0.9, ms=8)
    arrow(ax, 0.150, 0.360, 0.245, 0.345, lw=0.9, ms=8)
    arrow(ax, 0.350, 0.645, 0.425, 0.630, lw=0.9, ms=8)
    arrow(ax, 0.350, 0.345, 0.425, 0.330, lw=0.9, ms=8)
    arrow(ax, 0.595, 0.630, 0.670, 0.515, lw=0.9, ms=8)
    arrow(ax, 0.595, 0.330, 0.670, 0.470, lw=0.9, ms=8)
    arrow(ax, 0.845, 0.492, 0.875, 0.492, lw=0.9, ms=8)
    arrow(ax, 0.170, 0.645, 0.875, 0.455, color=COL["green"], lw=0.8, ms=7, rad=-0.14)


def draw_query_decoder_simplified(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.020, 0.055, 0.960, 0.870, "", fc="#FFFFFF", ec="#E03131", lw=1.2, r=0.012)
    txt(ax, 0.055, 0.875, "Source-Query Decoder", size=13, weight="bold", color="#E03131", ha="left")

    box(ax, 0.070, 0.620, 0.145, 0.090, "source queries\nsq1, sq2", fc=COL["query"], r=0.010, size=8.5)
    box(ax, 0.070, 0.335, 0.145, 0.100, "acoustic memory\nM: 48 x d", fc=COL["fusion"], r=0.010, size=8.5)
    box(ax, 0.300, 0.500, 0.170, 0.130, "multi-head\ncross-attention", fc=COL["attn"], r=0.012, size=9.0)
    box(ax, 0.545, 0.575, 0.095, 0.060, "Add + LN", fc=COL["norm"], r=0.008, size=8.0)
    box(ax, 0.545, 0.455, 0.095, 0.060, "FFN", fc=COL["query"], r=0.008, size=8.8)
    box(ax, 0.690, 0.505, 0.110, 0.090, "updated\nqueries sq*", fc=COL["query"], r=0.010, size=8.2)
    box(ax, 0.835, 0.520, 0.110, 0.070, "heads\ncoord / p / n", fc=COL["out"], r=0.010, size=8.2)
    box(ax, 0.835, 0.330, 0.110, 0.075, "set output\ny", fc="#FFFFFF", r=0.010, size=8.2)

    arrow(ax, 0.215, 0.665, 0.300, 0.585, lw=0.9, ms=8)
    arrow(ax, 0.215, 0.385, 0.300, 0.540, lw=0.9, ms=8)
    arrow(ax, 0.470, 0.565, 0.545, 0.605, lw=0.9, ms=8)
    arrow(ax, 0.592, 0.575, 0.592, 0.515, lw=0.9, ms=8)
    arrow(ax, 0.640, 0.485, 0.690, 0.550, lw=0.9, ms=8)
    arrow(ax, 0.800, 0.550, 0.835, 0.555, lw=0.9, ms=8)
    arrow(ax, 0.890, 0.520, 0.890, 0.405, lw=0.9, ms=8)
    arrow(ax, 0.215, 0.665, 0.545, 0.605, color=COL["green"], lw=0.8, ms=7, rad=-0.16)


def draw_simplified_combined(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    left = ax.inset_axes([0.000, 0.000, 0.495, 1.000])
    right = ax.inset_axes([0.505, 0.000, 0.495, 1.000])
    draw_ecp_simplified(left)
    draw_query_decoder_simplified(right)


def main():
    save_panel("ecp_detail", draw_ecp, figsize=(8.2, 4.8))
    save_panel("query_decoder_detail", draw_query_decoder, figsize=(8.2, 4.8))
    save_panel("ecp_query_decoder_detail", draw_combined, figsize=(15.8, 4.9))
    save_panel("ecp_simplified", draw_ecp_simplified, figsize=(7.2, 3.4))
    save_panel("query_decoder_simplified", draw_query_decoder_simplified, figsize=(7.2, 3.4))
    save_panel("ecp_query_decoder_simplified", draw_simplified_combined, figsize=(13.8, 3.5))
    print(f"Saved detailed SVG panels to {OUT}")


if __name__ == "__main__":
    main()
