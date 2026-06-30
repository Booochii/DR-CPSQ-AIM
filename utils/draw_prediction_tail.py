from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "paper_framework_architecture"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


COL = {
    "ink": "#111827",
    "muted": "#667085",
    "line": "#1F2937",
    "out": "#FFF1B8",
    "post": "#F8FAFC",
    "final": "#E4F4E8",
    "red": "#E03131",
    "green": "#2E7D32",
}


def txt(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, weight=weight, color=color or COL["ink"], ha=ha, va=va)


def box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=None):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        facecolor=fc,
        edgecolor=ec or COL["line"],
        linewidth=1.1,
    )
    ax.add_patch(patch)
    txt(ax, x + w / 2, y + h * 0.62, title, size=9.0, weight="bold")
    if subtitle:
        txt(ax, x + w / 2, y + h * 0.33, subtitle, size=6.5, color=COL["muted"])
    return patch


def arrow(ax, x1, y1, x2, y2, label=None):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.0,
            color=COL["line"],
        )
    )
    if label:
        txt(ax, (x1 + x2) / 2, (y1 + y2) / 2 + 0.035, label, size=6.4, color=COL["muted"])


def draw_prediction_tail(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    txt(ax, 0.045, 0.925, "Prediction aggregation", size=12.0, weight="bold", color=COL["red"], ha="left")

    box(ax, 0.050, 0.585, 0.180, 0.145, "set output", "y_f", fc="#FFFFFF")
    box(ax, 0.300, 0.585, 0.210, 0.145, "frequency-wise", "predictions over f", fc=COL["post"])
    box(ax, 0.580, 0.585, 0.190, 0.145, "frequency fusion", "weighted centroid", fc=COL["out"])
    box(ax, 0.835, 0.585, 0.130, 0.145, "final", "S-hat", fc=COL["final"])

    arrow(ax, 0.230, 0.657, 0.300, 0.657)
    arrow(ax, 0.510, 0.657, 0.580, 0.657)
    arrow(ax, 0.770, 0.657, 0.835, 0.657)

    txt(ax, 0.405, 0.505, "y_f = {((x_i,y_i,z_i), p_i)}", size=7.3, color=COL["muted"])
    txt(ax, 0.675, 0.505, "inference aggregation", size=7.0, color=COL["muted"])
    txt(ax, 0.900, 0.505, "single / dual\nsource coordinates", size=7.0, color=COL["muted"])

    # Tiny localization glyph.
    ax.plot([0.862, 0.938], [0.340, 0.340], color=COL["line"], lw=0.8)
    ax.plot([0.862, 0.862], [0.340, 0.420], color=COL["line"], lw=0.8)
    ax.plot([0.862, 0.915], [0.340, 0.395], color=COL["line"], lw=0.8)
    ax.scatter([0.887, 0.920], [0.385, 0.355], s=32, color=COL["red"], zorder=3)
    txt(ax, 0.890, 0.285, "localization", size=7.2, weight="bold")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    fig.patch.set_facecolor("white")
    draw_prediction_tail(ax)
    fig.savefig(OUT / "prediction_tail.svg", bbox_inches="tight")
    fig.savefig(OUT / "prediction_tail.pdf", bbox_inches="tight")
    fig.savefig(OUT / "prediction_tail.png", dpi=360, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved prediction tail to {OUT}")


if __name__ == "__main__":
    main()
