from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "model_architecture"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
    }
)


COLORS = {
    "bg": "#FAFBFC",
    "ink": "#172033",
    "muted": "#667085",
    "stroke": "#344054",
    "freq": "#D9E8FF",
    "time": "#FFE7D6",
    "fusion": "#E7F6EA",
    "query": "#EFE7FF",
    "output": "#FFF3C4",
    "loss": "#F8D7DA",
    "panel": "#FFFFFF",
    "sensor": "#4E79A7",
    "accent": "#2E7D32",
    "blue": "#4E79A7",
    "red": "#E15759",
}


def rounded_box(ax, xy, wh, title, subtitle=None, fc="#FFFFFF", ec=None, lw=1.25, radius=0.035, title_size=8.4):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec or COLORS["stroke"],
        linewidth=lw,
    )
    ax.add_patch(patch)
    wrapped_title = "\n".join(textwrap.wrap(title, width=max(12, int(w * 70))))
    ax.text(x + w / 2, y + h * (0.62 if subtitle else 0.50), wrapped_title, ha="center", va="center",
            color=COLORS["ink"], fontsize=title_size, weight="bold", linespacing=1.08)
    if subtitle:
        wrapped_sub = "\n".join(textwrap.wrap(subtitle, width=max(18, int(w * 90))))
        ax.text(x + w / 2, y + h * 0.25, wrapped_sub, ha="center", va="center",
                color=COLORS["muted"], fontsize=6.6, linespacing=1.10)
    return patch


def arrow(ax, start, end, color=None, rad=0.0, lw=1.15, mutation=11):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color or COLORS["stroke"],
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def lane(ax, x, y, w, h, label, color):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor=color,
        edgecolor="none",
        alpha=0.28,
    )
    ax.add_patch(patch)
    ax.text(x + 0.015, y + h - 0.035, label, ha="left", va="top",
            fontsize=7.2, weight="bold", color=COLORS["stroke"])


def draw_sensor_panel(ax, x, y, label):
    rounded_box(ax, (x, y), (0.115, 0.115), label, "24 sensors\n7 features", fc="#FFFFFF", title_size=7.0)
    for i in range(6):
        for j in range(4):
            ax.scatter(x + 0.025 + j * 0.018, y + 0.024 + i * 0.012, s=8, color=COLORS["sensor"], alpha=0.85)


def save_all(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def simple_box(ax, x, y, w, h, lines, fc, ec=None, lw=1.35, fs=9.0, weight="bold"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.028",
        facecolor=fc,
        edgecolor=ec or COLORS["stroke"],
        linewidth=lw,
    )
    ax.add_patch(patch)
    if isinstance(lines, str):
        lines = lines.split("\n")
    n = len(lines)
    if n == 1:
        ys = [y + h / 2]
    else:
        center = y + h / 2
        step = min(0.038, h / (n + 1))
        ys = [center + step * (n - 1) / 2 - i * step for i in range(n)]
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            ys[i],
            line,
            ha="center",
            va="center",
            fontsize=fs if i == 0 else fs - 1.2,
            weight=weight if i == 0 else "normal",
            color=COLORS["ink"] if i == 0 else COLORS["muted"],
        )
    return patch


def make_clean_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.04, 0.94, "Frequency-time source-query acoustic inverse model",
            ha="left", va="top", fontsize=17, weight="bold", color=COLORS["ink"])
    ax.text(0.04, 0.895,
            "A dual-planar vest records thoracic acoustic responses; paired sources are decoded as an unordered set.",
            ha="left", va="top", fontsize=9.2, color=COLORS["muted"])

    # Soft background bands
    for y, h, color, label in [
        (0.60, 0.20, "#EEF5FF", ""),
        (0.36, 0.20, "#FFF1E7", ""),
        (0.12, 0.16, "#F5F0FF", ""),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (0.035, y),
                0.93,
                h,
                boxstyle="round,pad=0.012,rounding_size=0.035",
                facecolor=color,
                edgecolor="none",
            )
        )
        if label:
            ax.text(0.052, y + h - 0.026, label.upper(), ha="left", va="top", fontsize=6.8, weight="bold", color=COLORS["muted"])

    # Main blocks
    simple_box(ax, 0.06, 0.49, 0.13, 0.18, ["Dual-planar vest", "48 front-back sensors"], "#FFFFFF", fs=8.8)

    simple_box(ax, 0.25, 0.63, 0.16, 0.12, ["Frequency encoder", "shared panel CNN"], COLORS["freq"], fs=8.7)
    simple_box(ax, 0.45, 0.63, 0.16, 0.12, ["Cross-panel fusion", "front-back attention"], COLORS["freq"], fs=8.7)
    simple_box(ax, 0.25, 0.39, 0.16, 0.12, ["Temporal encoder", "crackle-like waveforms"], COLORS["time"], fs=8.7)
    simple_box(ax, 0.45, 0.39, 0.16, 0.12, ["Time residual tokens", "scaled temporal prior"], COLORS["time"], fs=8.7)

    simple_box(ax, 0.66, 0.52, 0.15, 0.16, ["Fused acoustic", "memory", "frequency + time tokens"], COLORS["fusion"], fs=8.1)
    simple_box(ax, 0.84, 0.52, 0.12, 0.16, ["Transformer", "memory", "global context"], COLORS["fusion"], fs=8.0)

    simple_box(ax, 0.25, 0.15, 0.15, 0.10, ["2 source queries", "learned candidates"], COLORS["query"], fs=8.2)
    simple_box(ax, 0.45, 0.15, 0.16, 0.10, ["Query decoder", "attends to memory"], COLORS["query"], fs=8.2)
    simple_box(ax, 0.67, 0.15, 0.13, 0.10, ["Output heads", "coordinates + presence"], COLORS["output"], fs=8.2)
    simple_box(ax, 0.84, 0.15, 0.12, 0.10, ["Multi-frequency", "fusion", "case-level result"], COLORS["output"], fs=7.6)

    # Training objective
    simple_box(ax, 0.43, 0.015, 0.29, 0.065, ["Training loss", "Hungarian coordinate matching + presence/count supervision"], COLORS["loss"], fs=7.6)

    # Arrows
    arrow(ax, (0.19, 0.60), (0.25, 0.69))
    arrow(ax, (0.19, 0.56), (0.25, 0.45))
    arrow(ax, (0.41, 0.69), (0.45, 0.69))
    arrow(ax, (0.41, 0.45), (0.45, 0.45))
    arrow(ax, (0.61, 0.69), (0.67, 0.61), rad=-0.06)
    arrow(ax, (0.61, 0.45), (0.67, 0.58), rad=0.06)
    arrow(ax, (0.81, 0.60), (0.84, 0.60))
    arrow(ax, (0.90, 0.52), (0.53, 0.25), color=COLORS["accent"], rad=0.18, lw=1.4)
    ax.text(0.73, 0.34, "memory guides source queries", fontsize=7.0, color=COLORS["accent"], ha="center")
    arrow(ax, (0.40, 0.20), (0.45, 0.20))
    arrow(ax, (0.61, 0.20), (0.67, 0.20))
    arrow(ax, (0.80, 0.20), (0.84, 0.20))
    arrow(ax, (0.73, 0.15), (0.58, 0.08), color="#B42318", rad=0.08, lw=1.2)
    arrow(ax, (0.53, 0.15), (0.54, 0.08), color="#B42318", rad=0.0, lw=1.2)

    ax.text(0.90, 0.105, "one or two 3D pulmonary source locations", ha="center", va="top", fontsize=7.0, color=COLORS["muted"])

    save_all(fig, "source_query_model_architecture_clean")


def make_main_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 6.3))
    ax.set_facecolor(COLORS["bg"])
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.965, "Dual-planar frequency-time acoustic inverse model",
            fontsize=15, weight="bold", color=COLORS["ink"], ha="left", va="top")
    ax.text(0.02, 0.925,
            "Source-query decoding treats single and paired pulmonary crackle-like sources as a set prediction problem.",
            fontsize=8.5, color=COLORS["muted"], ha="left", va="top")

    lane(ax, 0.02, 0.67, 0.93, 0.20, "Frequency-domain branch", COLORS["freq"])
    lane(ax, 0.02, 0.39, 0.93, 0.20, "Time-domain residual branch", COLORS["time"])
    lane(ax, 0.02, 0.13, 0.93, 0.18, "Set prediction and multi-frequency inference", COLORS["query"])

    draw_sensor_panel(ax, 0.04, 0.72, "Front panel")
    draw_sensor_panel(ax, 0.04, 0.565, "Back panel")
    rounded_box(ax, (0.19, 0.665), (0.13, 0.135), "Shared 2D CNN encoder",
                "same weights for front/back panels", fc=COLORS["freq"])
    rounded_box(ax, (0.36, 0.665), (0.13, 0.135), "Cross-panel attention",
                "front-back acoustic field correlation", fc=COLORS["freq"])
    rounded_box(ax, (0.53, 0.665), (0.14, 0.135), "Frequency tokens",
                "48 spatial sensor tokens", fc=COLORS["freq"])

    rounded_box(ax, (0.04, 0.435), (0.125, 0.11), "Sensor waveforms",
                "48 x T crackle-like signals", fc="#FFFFFF")
    rounded_box(ax, (0.19, 0.425), (0.13, 0.13), "Temporal encoder",
                "1D CNN over waveform", fc=COLORS["time"])
    rounded_box(ax, (0.36, 0.425), (0.13, 0.13), "Coordinate embedding",
                "sensor x, y, z prior", fc=COLORS["time"])
    rounded_box(ax, (0.53, 0.425), (0.14, 0.13), "Time residual tokens",
                "scaled and regularized temporal evidence", fc=COLORS["time"])

    rounded_box(ax, (0.71, 0.525), (0.14, 0.155), "Token fusion",
                "frequency tokens + time residual tokens", fc=COLORS["fusion"])
    rounded_box(ax, (0.88, 0.525), (0.10, 0.155), "Transformer memory",
                "global acoustic context", fc=COLORS["fusion"])

    rounded_box(ax, (0.17, 0.18), (0.14, 0.11), "Two learned source queries",
                "candidate source slots", fc=COLORS["query"])
    rounded_box(ax, (0.36, 0.18), (0.14, 0.11), "Transformer decoder",
                "queries attend to acoustic memory", fc=COLORS["query"])
    rounded_box(ax, (0.55, 0.18), (0.13, 0.11), "Coordinate head",
                "x, y, z for each query", fc=COLORS["output"])
    rounded_box(ax, (0.71, 0.18), (0.12, 0.11), "Presence / count head",
                "single vs paired source evidence", fc=COLORS["output"])
    rounded_box(ax, (0.86, 0.18), (0.11, 0.11), "Multi-frequency fusion",
                "case-level centroid prediction", fc=COLORS["output"])

    rounded_box(ax, (0.36, 0.025), (0.24, 0.07), "Training objective",
                "Hungarian/set coordinate loss + presence BCE + count loss", fc=COLORS["loss"], title_size=7.4)

    # Frequency arrows
    arrow(ax, (0.155, 0.775), (0.19, 0.735))
    arrow(ax, (0.155, 0.62), (0.19, 0.735), rad=-0.15)
    arrow(ax, (0.32, 0.735), (0.36, 0.735))
    arrow(ax, (0.49, 0.735), (0.53, 0.735))
    arrow(ax, (0.67, 0.735), (0.71, 0.62), rad=-0.12)

    # Time arrows
    arrow(ax, (0.165, 0.49), (0.19, 0.49))
    arrow(ax, (0.32, 0.49), (0.36, 0.49))
    arrow(ax, (0.49, 0.49), (0.53, 0.49))
    arrow(ax, (0.67, 0.49), (0.71, 0.58), rad=0.12)
    arrow(ax, (0.85, 0.60), (0.88, 0.60))

    # Decoder arrows
    arrow(ax, (0.93, 0.525), (0.43, 0.29), rad=0.16, color=COLORS["accent"], lw=1.25)
    ax.text(0.62, 0.345, "memory attends to queries", fontsize=6.6, color=COLORS["accent"], ha="center")
    arrow(ax, (0.31, 0.235), (0.36, 0.235))
    arrow(ax, (0.50, 0.235), (0.55, 0.235))
    arrow(ax, (0.68, 0.235), (0.71, 0.235))
    arrow(ax, (0.83, 0.235), (0.86, 0.235))

    # Loss arrows
    arrow(ax, (0.61, 0.18), (0.47, 0.095), rad=0.08, color="#B42318")
    arrow(ax, (0.77, 0.18), (0.50, 0.095), rad=0.12, color="#B42318")

    # Small annotations
    ax.text(0.042, 0.525, "Input layout", fontsize=7, weight="bold", color=COLORS["stroke"])
    ax.text(0.042, 0.505, "48 sensors = 24 front + 24 back\nfeatures: x,y,z, real, imag, abs, phase",
            fontsize=6.5, color=COLORS["muted"], va="top")
    ax.text(0.86, 0.125, "Output: one or two 3D source coordinates", fontsize=7.2, weight="bold",
            color=COLORS["ink"], ha="center")

    save_all(fig, "source_query_model_architecture")


def make_compact_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.set_facecolor(COLORS["bg"])
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.02, 0.94, "Frequency-time source-query architecture", fontsize=13, weight="bold", color=COLORS["ink"])

    boxes = [
        ((0.03, 0.58), (0.13, 0.18), "Dual-planar\nsensor input", "front/back 48 sensors", COLORS["panel"]),
        ((0.22, 0.70), (0.15, 0.16), "Frequency\nencoder", "shared 2D CNN + attention", COLORS["freq"]),
        ((0.22, 0.42), (0.15, 0.16), "Time residual\nencoder", "1D CNN + sensor coordinates", COLORS["time"]),
        ((0.44, 0.56), (0.16, 0.18), "Fused acoustic\nmemory", "frequency tokens + time residual tokens", COLORS["fusion"]),
        ((0.67, 0.56), (0.13, 0.18), "Source-query\ndecoder", "two learned queries", COLORS["query"]),
        ((0.86, 0.56), (0.11, 0.18), "3D source\ncoordinates", "single or paired sources", COLORS["output"]),
    ]
    for xy, wh, title, sub, color in boxes:
        rounded_box(ax, xy, wh, title, sub, color, title_size=7.8)

    arrow(ax, (0.16, 0.67), (0.22, 0.78))
    arrow(ax, (0.16, 0.67), (0.22, 0.50), rad=-0.05)
    arrow(ax, (0.37, 0.78), (0.44, 0.65), rad=-0.04)
    arrow(ax, (0.37, 0.50), (0.44, 0.62), rad=0.04)
    arrow(ax, (0.60, 0.65), (0.67, 0.65))
    arrow(ax, (0.80, 0.65), (0.86, 0.65))
    rounded_box(ax, (0.39, 0.13), (0.27, 0.12), "Set-prediction training",
                "Hungarian coordinate matching + source presence supervision", COLORS["loss"], title_size=7.5)
    arrow(ax, (0.735, 0.56), (0.53, 0.25), rad=0.18, color="#B42318")
    save_all(fig, "source_query_model_architecture_compact")


def write_mermaid_and_ir():
    OUT.mkdir(parents=True, exist_ok=True)
    mermaid = """flowchart LR
    A[Dual-planar sensor vest<br/>48 sensors: front + back] --> B1[Frequency branch<br/>Real / Imag / Abs / Phase]
    A --> B2[Time branch<br/>Crackle-like sensor waveforms]
    B1 --> C1[Shared 2D CNN panel encoder]
    C1 --> C2[Cross-panel attention]
    C2 --> D[Frequency tokens]
    B2 --> E1[1D temporal encoder]
    A --> E2[Sensor coordinate embedding]
    E1 --> F[Time residual tokens]
    E2 --> F
    D --> G[Fused acoustic memory]
    F --> G
    G --> H[Transformer memory encoder]
    Q[Two learned source queries] --> I[Transformer query decoder]
    H --> I
    I --> J1[Coordinate head<br/>x, y, z per query]
    I --> J2[Presence / count head]
    J1 --> K[Multi-frequency fusion]
    J2 --> K
    K --> L[Single or paired pulmonary source locations]
    J1 -. training .-> M[Hungarian / set coordinate loss]
    J2 -. training .-> M
"""
    (OUT / "source_query_model_architecture.mermaid").write_text(mermaid, encoding="utf-8")
    ir = {
        "title": "Dual-planar frequency-time source-query acoustic inverse model",
        "nodes": [
            {"id": "input", "label": "Dual-planar 48-sensor vest", "type": "input"},
            {"id": "freq", "label": "Frequency branch: shared 2D CNN + cross-panel attention", "type": "encoder"},
            {"id": "time", "label": "Time residual branch: 1D temporal encoder + coordinate embedding", "type": "encoder"},
            {"id": "memory", "label": "Fused acoustic memory", "type": "fusion"},
            {"id": "query", "label": "Two learned source queries + transformer decoder", "type": "decoder"},
            {"id": "heads", "label": "Coordinate, presence and count heads", "type": "output"},
            {"id": "fusion", "label": "Multi-frequency fusion", "type": "postprocess"},
        ],
        "edges": [
            ["input", "freq"],
            ["input", "time"],
            ["freq", "memory"],
            ["time", "memory"],
            ["memory", "query"],
            ["query", "heads"],
            ["heads", "fusion"],
        ],
        "layout_hint": "left-to-right, grouped frequency and time branches",
    }
    import json

    (OUT / "source_query_model_architecture.ir.json").write_text(json.dumps(ir, indent=2), encoding="utf-8")


def main():
    make_clean_architecture()
    make_main_architecture()
    make_compact_architecture()
    write_mermaid_and_ir()
    print(f"Saved architecture diagrams to {OUT}")


if __name__ == "__main__":
    main()
