from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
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
    "dash": "#E03131",
    "freq": "#D9E8FF",
    "time": "#FFE7D6",
    "fusion": "#E4F4E8",
    "query": "#EEE7FF",
    "out": "#FFF1B8",
    "attn": "#EAF2FF",
    "soft": "#FFF4C7",
    "norm": "#F3F4F6",
    "blue": "#4E79A7",
    "orange": "#F28E2B",
    "green": "#2E7D32",
}


def txt(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, weight=weight, color=color or COL["ink"], ha=ha, va=va, **kw)


def box(ax, x, y, w, h, label="", fc="white", ec=None, lw=1.0, r=0.012, size=8, weight="bold"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.005,rounding_size={r}",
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
    txt(ax, x + 0.045, y - 0.026, label, size=7.2, weight="bold", color=COL["muted"])


def projection(ax, x, y, label):
    box(ax, x, y, 0.070, 0.052, label, fc=COL["attn"], r=0.006, size=9)


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_ecp_cross_panel_attention():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.015, 0.020, 0.970, 0.940, "", fc="#FFFFFF", ec=COL["dash"], lw=1.2, r=0.010)
    txt(ax, 0.045, 0.930, "Ecp: cross-panel attention encoder", size=14, weight="bold", color=COL["dash"], ha="left")
    txt(
        ax,
        0.045,
        0.895,
        "The front and back acoustic tokens are aligned by bidirectional attention before forming cross-panel acoustic representation.",
        size=7.5,
        color=COL["muted"],
        ha="left",
    )

    token_stack(ax, 0.055, 0.635, COL["freq"], "front tokens Ef: 24 x d")
    token_stack(ax, 0.055, 0.375, COL["time"], "back tokens Eb: 24 x d")

    box(ax, 0.175, 0.690, 0.085, 0.058, "LN", fc=COL["norm"], r=0.006)
    box(ax, 0.175, 0.430, 0.085, 0.058, "LN", fc=COL["norm"], r=0.006)
    arrow(ax, 0.135, 0.700, 0.175, 0.720, lw=0.8, ms=7)
    arrow(ax, 0.135, 0.440, 0.175, 0.460, lw=0.8, ms=7)

    projection(ax, 0.305, 0.785, "Wq")
    projection(ax, 0.305, 0.685, "Wk")
    projection(ax, 0.305, 0.585, "Wv")
    projection(ax, 0.305, 0.430, "Wq")
    projection(ax, 0.305, 0.330, "Wk")
    projection(ax, 0.305, 0.230, "Wv")

    arrow(ax, 0.260, 0.720, 0.305, 0.812, label="front", lw=0.8, ms=7)
    arrow(ax, 0.260, 0.720, 0.305, 0.712, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.720, 0.305, 0.612, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.460, 0.305, 0.457, label="back", lw=0.8, ms=7, label_offset=-0.020)
    arrow(ax, 0.260, 0.460, 0.305, 0.357, lw=0.8, ms=7)
    arrow(ax, 0.260, 0.460, 0.305, 0.257, lw=0.8, ms=7)

    box(ax, 0.430, 0.675, 0.130, 0.085, "Af<-b\nfront attends back", fc=COL["soft"], r=0.008, size=8)
    box(ax, 0.430, 0.405, 0.130, 0.085, "Ab<-f\nback attends front", fc=COL["soft"], r=0.008, size=8)
    txt(ax, 0.495, 0.620, "softmax(Qf Kb^T / sqrt(d))", size=6.7, color=COL["muted"])
    txt(ax, 0.495, 0.350, "softmax(Qb Kf^T / sqrt(d))", size=6.7, color=COL["muted"])

    arrow(ax, 0.375, 0.812, 0.430, 0.735, label="Qf", lw=0.8, ms=7)
    arrow(ax, 0.375, 0.357, 0.430, 0.705, label="Kb", lw=0.8, ms=7, rad=0.25)
    arrow(ax, 0.375, 0.457, 0.430, 0.465, label="Qb", lw=0.8, ms=7)
    arrow(ax, 0.375, 0.712, 0.430, 0.435, label="Kf", lw=0.8, ms=7, rad=-0.25)

    box(ax, 0.625, 0.690, 0.130, 0.065, "Hf = Af<-b Vb", fc=COL["fusion"], r=0.008, size=8.5)
    box(ax, 0.625, 0.420, 0.130, 0.065, "Hb = Ab<-f Vf", fc=COL["fusion"], r=0.008, size=8.5)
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

    save(fig, "ecp_cross_panel_attention_v2")


def draw_source_query_decoder():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.015, 0.020, 0.970, 0.940, "", fc="#FFFFFF", ec=COL["dash"], lw=1.2, r=0.010)
    txt(ax, 0.045, 0.930, "Source-query encoder and prediction heads", size=14, weight="bold", color=COL["dash"], ha="left")
    txt(
        ax,
        0.045,
        0.895,
        "Learned source queries retrieve source-specific evidence from acoustic memory and output an unordered source set.",
        size=7.5,
        color=COL["muted"],
        ha="left",
    )

    box(ax, 0.055, 0.610, 0.130, 0.095, "source queries\nsq1, sq2", fc=COL["query"], r=0.010, size=8.5)
    box(ax, 0.055, 0.315, 0.130, 0.120, "acoustic memory\nM = 48 x d", fc=COL["fusion"], r=0.010, size=8.5)

    box(ax, 0.235, 0.640, 0.080, 0.060, "LN", fc=COL["norm"], r=0.007)
    box(ax, 0.235, 0.340, 0.080, 0.060, "LN", fc=COL["norm"], r=0.007)
    arrow(ax, 0.185, 0.660, 0.235, 0.670, label="queries", lw=0.8, ms=7)
    arrow(ax, 0.185, 0.375, 0.235, 0.370, label="memory", lw=0.8, ms=7, label_offset=-0.020)

    projection(ax, 0.365, 0.700, "Wq")
    projection(ax, 0.365, 0.420, "Wk")
    projection(ax, 0.365, 0.320, "Wv")
    arrow(ax, 0.315, 0.670, 0.365, 0.728, label="Qsq", lw=0.8, ms=7)
    arrow(ax, 0.315, 0.370, 0.365, 0.448, label="Km", lw=0.8, ms=7)
    arrow(ax, 0.315, 0.370, 0.365, 0.348, label="Vm", lw=0.8, ms=7)

    box(ax, 0.500, 0.575, 0.130, 0.095, "MHCA\nmulti-head\ncross attention", fc=COL["attn"], r=0.010, size=8.4)
    txt(ax, 0.565, 0.525, "softmax(Qsq Km^T / sqrt(d)) Vm", size=6.5, color=COL["muted"])
    arrow(ax, 0.435, 0.728, 0.500, 0.635, lw=0.8, ms=7)
    arrow(ax, 0.435, 0.448, 0.500, 0.610, lw=0.8, ms=7)
    arrow(ax, 0.435, 0.348, 0.500, 0.590, lw=0.8, ms=7)

    box(ax, 0.680, 0.605, 0.085, 0.060, "Add\n+ LN", fc=COL["norm"], r=0.008)
    box(ax, 0.680, 0.485, 0.085, 0.060, "FFN", fc=COL["query"], r=0.008, size=8.5)
    box(ax, 0.680, 0.365, 0.085, 0.060, "Add\n+ LN", fc=COL["norm"], r=0.008)
    box(ax, 0.815, 0.485, 0.090, 0.095, "updated\nqueries\nsq*", fc=COL["query"], r=0.010, size=8.2)

    arrow(ax, 0.630, 0.625, 0.680, 0.635, lw=0.8, ms=7)
    arrow(ax, 0.722, 0.605, 0.722, 0.545, lw=0.8, ms=7)
    arrow(ax, 0.722, 0.485, 0.722, 0.425, lw=0.8, ms=7)
    arrow(ax, 0.765, 0.395, 0.815, 0.530, lw=0.8, ms=7)
    arrow(ax, 0.185, 0.660, 0.680, 0.625, label="query residual", color=COL["green"], lw=0.8, ms=7, rad=-0.16)

    box(ax, 0.250, 0.115, 0.125, 0.070, "coordinate head\n(x,y,z)", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.425, 0.115, 0.125, 0.070, "presence head\np", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.600, 0.115, 0.125, 0.070, "count head\nn", fc=COL["out"], r=0.010, size=8)
    box(ax, 0.775, 0.105, 0.140, 0.085, "set output\ny = {(x,y,z),p}", fc="#FFFFFF", r=0.010, size=8)
    arrow(ax, 0.860, 0.485, 0.312, 0.185, lw=0.8, ms=7, rad=0.10)
    arrow(ax, 0.860, 0.485, 0.488, 0.185, lw=0.8, ms=7, rad=0.04)
    arrow(ax, 0.860, 0.485, 0.662, 0.185, lw=0.8, ms=7, rad=-0.02)
    arrow(ax, 0.725, 0.150, 0.775, 0.148, lw=0.8, ms=7)

    txt(ax, 0.515, 0.050, "Training uses permutation-invariant Hungarian matching for unordered single/dual-source coordinates.", size=7.2, color=COL["muted"])
    save(fig, "source_query_decoder_v2")


def draw_input_feature_visualization():
    rng = np.random.default_rng(7)
    coords = np.linspace(-1, 1, 48)
    re = np.sin(np.linspace(0, 3 * np.pi, 48)) + 0.15 * rng.normal(size=48)
    im = np.cos(np.linspace(0.3, 3.3 * np.pi, 48)) + 0.15 * rng.normal(size=48)
    amp = np.sqrt(re**2 + im**2)
    phase = np.arctan2(im, re)
    mat = np.vstack(
        [
            coords,
            np.roll(coords, 10),
            np.linspace(1, -1, 48),
            re,
            im,
            amp / amp.max(),
            phase / np.pi,
        ]
    ).T

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=-1.2, vmax=1.2)
    ax.set_xticks(range(7))
    ax.set_xticklabels(["x", "y", "z", "Re", "Im", "Abs", "Phase"], rotation=0, ha="center", fontsize=11)
    ax.set_yticks([0, 23, 47])
    ax.set_yticklabels(["s1", "s24", "s48"], fontsize=10)
    ax.set_xlabel("seven features per sensor", fontsize=10, labelpad=10, color=COL["muted"])
    ax.set_ylabel("48 dual-planar sensors", fontsize=10, labelpad=10, color=COL["muted"])
    ax.set_title(r"Input feature matrix  $\mathbf{X}(f)\in\mathbb{R}^{48\times7}$", fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#344054")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.030)
    cbar.ax.tick_params(labelsize=8, length=2)
    cbar.set_label("normalized value", fontsize=9)
    fig.text(
        0.500,
        0.020,
        r"$\mathbf{u}_i(f)=[x_i,\ y_i,\ z_i,\ \mathrm{Re}(P_i),\ \mathrm{Im}(P_i),\ |P_i|,\ \mathrm{Phase}(P_i)]$",
        ha="center",
        va="bottom",
        fontsize=10,
        color=COL["ink"],
    )
    fig.subplots_adjust(left=0.120, right=0.900, bottom=0.150, top=0.860)

    save(fig, "input_feature_visualization_v2")


def main():
    draw_ecp_cross_panel_attention()
    draw_source_query_decoder()
    draw_input_feature_visualization()
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    main()
