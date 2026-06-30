from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs_v2" / "latex_manuscript" / "figures"
EXPORT_DIR = ROOT / "outputs_v2" / "figure_exports_no_workflow"
RESULT_DIR = ROOT / "outputs_v2" / "query_experiments_remote_20260601"


COLORS = {
    "blue": "#4E79A7",
    "orange": "#F28E2B",
    "green": "#59A14F",
    "red": "#E15759",
    "purple": "#8B6BB1",
    "gray": "#5D6978",
    "light_blue": "#D8E6F3",
    "light_green": "#DDEFE2",
    "light_orange": "#FBE3CA",
    "light_red": "#F6D6D7",
    "ink": "#1D2733",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save_figure(fig: plt.Figure, stem: str, dpi: int = 600) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for out_dir in (FIG_DIR, EXPORT_DIR):
        png = out_dir / f"{stem}.png"
        svg = out_dir / f"{stem}.svg"
        pdf = out_dir / f"{stem}.pdf"
        fig.savefig(png, dpi=dpi, bbox_inches="tight")
        fig.savefig(svg, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        print(f"saved: {png}")
        print(f"saved: {svg}")
        print(f"saved: {pdf}")
    plt.close(fig)


def add_arrow(ax, start, end, color=COLORS["ink"], lw=1.2, rad=0.0, mutation_scale=10):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        lw=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)
    return arrow


def sensor_grid(x0: float, y0: float, w: float = 0.11, h: float = 0.58) -> np.ndarray:
    xs = np.linspace(x0 + w * 0.18, x0 + w * 0.82, 4)
    ys = np.linspace(y0 + h * 0.08, y0 + h * 0.92, 6)
    xx, yy = np.meshgrid(xs, ys)
    return np.c_[xx.ravel(), yy.ravel()]


def gaussian_field(points: np.ndarray, source: np.ndarray, sigma: float, amp: float = 1.0) -> np.ndarray:
    d = np.linalg.norm(points - source[None, :], axis=1)
    return amp * np.exp(-(d**2) / (2 * sigma**2))


def draw_wave_rings(ax, source: tuple[float, float], color: str, alpha: float = 0.42) -> None:
    for radius, lw in zip([0.07, 0.14, 0.21, 0.28], [1.2, 1.0, 0.8, 0.65]):
        ax.add_patch(Circle(source, radius, fill=False, ec=color, lw=lw, alpha=alpha))


def add_cov_ellipse_2d(ax, points: np.ndarray, color: str, n_std: float = 1.8, alpha: float = 0.16) -> None:
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 3:
        return
    center = points.mean(axis=0)
    cov = np.cov(points.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-6)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ax.add_patch(Ellipse(center, width, height, angle=angle, fc=color, ec=color, lw=1.2, alpha=alpha))


def figure_dual_source_mechanism() -> None:
    fig = plt.figure(figsize=(7.15, 6.35), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.22])

    # A: acoustic superposition around two active sources.
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("A  superposed dual-source field", loc="left", fontweight="bold")
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_aspect("equal")
    ax0.axis("off")

    front = sensor_grid(0.04, 0.18)
    back = sensor_grid(0.84, 0.18)
    s1 = np.array([0.41, 0.66])
    s2 = np.array([0.58, 0.34])
    gx, gy = np.meshgrid(np.linspace(0.02, 0.98, 220), np.linspace(0.08, 0.92, 220))
    grid = np.c_[gx.ravel(), gy.ravel()]
    field1 = gaussian_field(grid, s1, 0.18, 1.00)
    field2 = gaussian_field(grid, s2, 0.18, 0.82)
    total = (field1 + field2).reshape(gx.shape)
    ax0.contourf(gx, gy, total, levels=18, cmap="YlOrRd", alpha=0.62)
    ax0.contour(gx, gy, total, levels=5, colors="white", linewidths=0.45, alpha=0.55)
    for x, label in [(0.04, "front panel"), (0.84, "back panel")]:
        ax0.add_patch(Rectangle((x, 0.18), 0.11, 0.58, fc="#EEF6FB", ec=COLORS["blue"], lw=1.0))
        ax0.text(x + 0.055, 0.11, label, ha="center", va="top", fontsize=7, color=COLORS["gray"])
    sensors = np.vstack([front, back])
    sensor_response = gaussian_field(sensors, s1, 0.20, 1.0) + gaussian_field(sensors, s2, 0.20, 0.82)
    sensor_response = (sensor_response - sensor_response.min()) / (sensor_response.ptp() + 1e-12)
    ax0.scatter(sensors[:, 0], sensors[:, 1], s=26 + 42 * sensor_response, c=sensor_response, cmap="viridis", ec="white", lw=0.45, zorder=5)
    for source, color, label in [(s1, COLORS["green"], "source 1"), (s2, COLORS["purple"], "source 2")]:
        draw_wave_rings(ax0, tuple(source), color)
        ax0.scatter(source[0], source[1], s=58, marker="*", color=color, ec=COLORS["ink"], lw=0.45, zorder=8)
        ax0.text(source[0], source[1] + 0.075, label, ha="center", fontsize=7, color=color, fontweight="bold")
    ax0.text(0.50, 0.93, "sensor input = field 1 + field 2", ha="center", fontsize=7.2, color=COLORS["ink"])

    # B: response bias in the observed 48-sensor signature.
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("B  response bias after superposition", loc="left", fontweight="bold")
    idx = np.arange(48)
    response1 = np.r_[gaussian_field(front, s1, 0.20, 1.0), gaussian_field(back, s1, 0.20, 1.0)]
    response2 = np.r_[gaussian_field(front, s2, 0.20, 0.82), gaussian_field(back, s2, 0.20, 0.82)]
    observed = response1 + response2
    scale = observed.max()
    response1, response2, observed = response1 / scale, response2 / scale, observed / scale
    ax1.plot(idx, response1, color=COLORS["green"], lw=1.3, label="source 1 alone")
    ax1.plot(idx, response2, color=COLORS["purple"], lw=1.3, label="source 2 alone")
    ax1.plot(idx, observed, color=COLORS["ink"], lw=2.0, label="observed mixture")
    ax1.fill_between(idx, 0, observed, color=COLORS["light_orange"], alpha=0.35)
    ax1.axvline(23.5, color="#B0B8C2", lw=0.9, ls="--")
    ax1.text(11.5, 1.02, "front", ha="center", fontsize=7, color=COLORS["gray"])
    ax1.text(35.5, 1.02, "back", ha="center", fontsize=7, color=COLORS["gray"])
    top = np.argsort(observed)[-2:]
    for k in top:
        ax1.scatter(idx[k], observed[k], s=42, marker="v", color=COLORS["red"], zorder=5)
    ax1.annotate(
        "mixture peaks are not source labels",
        xy=(idx[top[-1]], observed[top[-1]]),
        xytext=(27, 1.04),
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": COLORS["red"]},
        fontsize=7,
        color=COLORS["red"],
    )
    ax1.set_xlabel("sensor index")
    ax1.set_ylabel("normalized response")
    ax1.set_xlim(0, 47)
    ax1.set_xticks([0, 12, 24, 36, 47])
    ax1.set_ylim(0, 1.1)
    ax1.grid(True, color="#E8EDF3", lw=0.55)
    ax1.legend(loc="upper left", frameon=False)

    # C: detailed mechanism sketch for query bias.
    ax2 = fig.add_subplot(gs[1, :])
    ax2.set_title("C  explicit cross-panel memory-to-query bias", loc="left", fontweight="bold")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")

    # Step 1: the mixed sensor response produces two broad memory lobes, with
    # one lobe dominating after front/back panel fusion.
    ax2.add_patch(Rectangle((0.025, 0.57), 0.24, 0.33, fc="#FFFFFF", ec="#B9C2CE", lw=0.9))
    ax2.text(0.145, 0.925, "acoustic memory", ha="center", fontsize=7.0, color=COLORS["ink"], fontweight="bold")
    memory = np.array(
        [
            [0.10, 0.18, 0.35, 0.65, 0.95, 0.70, 0.32, 0.18],
            [0.08, 0.16, 0.28, 0.48, 0.76, 0.92, 0.58, 0.24],
            [0.06, 0.10, 0.16, 0.24, 0.38, 0.72, 0.88, 0.52],
        ]
    )
    for r in range(memory.shape[0]):
        for c in range(memory.shape[1]):
            x0 = 0.048 + c * 0.024
            y0 = 0.63 + (2 - r) * 0.055
            ax2.add_patch(Rectangle((x0, y0), 0.021, 0.041, fc=plt.cm.YlOrRd(memory[r, c]), ec="#D2B9A2", lw=0.25))
    ax2.add_patch(Ellipse((0.170, 0.745), 0.145, 0.16, ec=COLORS["red"], fc="none", lw=1.1, ls="--"))
    ax2.text(0.145, 0.592, "dominant mixed lobe", ha="center", fontsize=6.4, color=COLORS["red"])

    # Step 2: the two source queries should separate, but both attend to the
    # same dominant lobe because the mixture feature is stronger.
    ax2.add_patch(Rectangle((0.340, 0.57), 0.255, 0.33, fc="#FFFFFF", ec="#B9C2CE", lw=0.9))
    ax2.text(0.468, 0.925, "query attention", ha="center", fontsize=7.0, color=COLORS["ink"], fontweight="bold")
    ax2.text(0.365, 0.80, "q1", ha="right", va="center", fontsize=6.8, color=COLORS["blue"], fontweight="bold")
    ax2.text(0.365, 0.68, "q2", ha="right", va="center", fontsize=6.8, color=COLORS["purple"], fontweight="bold")
    for y, vals, color in [
        (0.80, [0.08, 0.18, 0.42, 0.78, 1.0, 0.74, 0.35], COLORS["blue"]),
        (0.68, [0.07, 0.16, 0.38, 0.72, 0.95, 0.79, 0.40], COLORS["purple"]),
    ]:
        for i, v in enumerate(vals):
            ax2.add_patch(Rectangle((0.385 + i * 0.028, y - 0.024), 0.023, 0.048, fc=plt.cm.Reds(v), ec="#D4A0A0", lw=0.25))
        ax2.plot([0.385 + 4 * 0.028 + 0.0115], [y], marker="v", color=color, ms=5)
    ax2.text(0.468, 0.592, "q1 and q2 peak at the\nsame mixed-memory region", ha="center", fontsize=6.4, color=COLORS["red"])

    # Step 3: decoded coordinates inherit the shared attention and move toward
    # the same biased center before Hungarian matching.
    ax2.add_patch(Rectangle((0.685, 0.47), 0.235, 0.43, fc="#FFFFFF", ec="#B9C2CE", lw=0.9))
    ax2.text(0.803, 0.925, "decoded coordinates", ha="center", fontsize=7.0, color=COLORS["ink"], fontweight="bold")
    true_a, true_b = np.array([0.735, 0.78]), np.array([0.885, 0.54])
    bias_center = np.array([0.805, 0.66])
    pred_a, pred_b = np.array([0.790, 0.675]), np.array([0.835, 0.635])
    ax2.scatter([true_a[0], true_b[0]], [true_a[1], true_b[1]], s=70, marker="*", color=COLORS["green"], ec=COLORS["ink"], lw=0.45, label="true sources")
    ax2.scatter([pred_a[0], pred_b[0]], [pred_a[1], pred_b[1]], s=55, marker="X", color=COLORS["red"], label="decoded queries")
    ax2.scatter([bias_center[0]], [bias_center[1]], s=42, marker="o", color=COLORS["orange"], ec=COLORS["ink"], lw=0.45)
    for true, pred in [(true_a, pred_a), (true_b, pred_b)]:
        ax2.annotate("", xy=pred, xytext=true, arrowprops={"arrowstyle": "->", "lw": 0.9, "color": COLORS["red"]})
    ax2.text(bias_center[0], bias_center[1] - 0.065, "biased center", ha="center", fontsize=6.6, color=COLORS["red"])
    ax2.text(
        0.803,
        0.485,
        "retrained case: $e_1$=1.13 cm, $e_2$=18.09 cm",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=COLORS["ink"],
    )

    # Step 4: a small assignment matrix shows why this becomes a structural
    # ambiguity rather than only a label-order issue.
    ax2.add_patch(Rectangle((0.700, 0.13), 0.215, 0.22, fc="#FFFFFF", ec="#B9C2CE", lw=0.9))
    ax2.text(0.808, 0.365, "matching cost", ha="center", fontsize=6.8, color=COLORS["ink"], fontweight="bold")
    costs = np.array([[2.0, 3.4], [2.2, 3.1]])
    for r in range(2):
        for c in range(2):
            x0 = 0.738 + c * 0.052
            y0 = 0.185 + (1 - r) * 0.055
            fc = COLORS["light_red"] if c == 0 else "#F2F2F2"
            ax2.add_patch(Rectangle((x0, y0), 0.052, 0.052, fc=fc, ec="#9EA8B3", lw=0.7))
            ax2.text(x0 + 0.026, y0 + 0.026, f"{costs[r, c]:.1f}", ha="center", va="center", fontsize=6.5)
    ax2.text(0.808, 0.105, "both queries compete\nfor one nearby source", ha="center", fontsize=6.3, color=COLORS["gray"])

    add_arrow(ax2, (0.272, 0.73), (0.333, 0.73), color=COLORS["gray"], lw=1.0)
    add_arrow(ax2, (0.603, 0.73), (0.676, 0.70), color=COLORS["gray"], lw=1.0)
    add_arrow(ax2, (0.803, 0.47), (0.803, 0.36), color=COLORS["gray"], lw=1.0)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.03, 0.08), fontsize=6.2)

    save_figure(fig, "fig_dual_source_matching_failure")


def add_cov_ellipsoid_3d(ax, points: np.ndarray, color: str, n_std: float = 1.35, alpha: float = 0.16):
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 4:
        return None
    center = points.mean(axis=0)
    cov = np.cov(points.T)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-5)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    u = np.linspace(0, 2 * np.pi, 44)
    v = np.linspace(0, np.pi, 22)
    sphere = np.stack(
        [
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ],
        axis=0,
    )
    radii = n_std * np.sqrt(vals)
    ellipsoid = np.einsum("ij,jkl->ikl", vecs @ np.diag(radii), sphere)
    x = ellipsoid[0] + center[0]
    y = ellipsoid[1] + center[1]
    z = ellipsoid[2] + center[2]
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0, shade=False)
    ax.plot_wireframe(x, y, z, color=color, alpha=min(0.34, alpha + 0.12), linewidth=0.30, rstride=4, cstride=4)
    return center


def set_local_error_axes(ax, limit: float = 7.0) -> None:
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))


def set_dual_display_axes(ax, limit: float = 8.0) -> None:
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))


def rows_for_case(pred: pd.DataFrame, scenario: str) -> pd.DataFrame:
    return pred[pred["Scenario"] == scenario].sort_values("Frequency")


def draw_single_case(ax, rows: pd.DataFrame, fused_row: pd.Series, color: str, title: str, note: str) -> None:
    true = fused_row[["True_X1", "True_Y1", "True_Z1"]].to_numpy(float)
    pts = rows[["Pred_X1", "Pred_Y1", "Pred_Z1"]].to_numpy(float) - true[None, :]
    fused = fused_row[["Fused_X1", "Fused_Y1", "Fused_Z1"]].to_numpy(float) - true
    true_origin = np.zeros(3)
    add_cov_ellipsoid_3d(ax, pts, color, n_std=2.0, alpha=0.15)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=22, color=color, alpha=0.82, label="frequency predictions")
    ax.scatter(*true_origin, s=90, marker="*", color=COLORS["green"], ec=COLORS["ink"], lw=0.45, label="true source")
    ax.scatter(*fused, s=58, marker="D", color=COLORS["orange"], ec="white", lw=0.7, label="fused estimate")
    ax.plot([0, fused[0]], [0, fused[1]], [0, fused[2]], ls="--", lw=1.0, color=COLORS["red"])
    set_local_error_axes(ax, 7.0)
    ax.view_init(elev=21, azim=-55)
    ax.set_title(title, loc="left", fontweight="bold", pad=0)
    ax.set_xlabel("Delta X (cm)")
    ax.set_ylabel("Delta Y (cm)")
    ax.set_zlabel("")
    ax.text2D(
        0.02,
        0.88,
        f"{note}\nerror={float(fused_row['Avg_Fusion_Error_cm']):.2f} cm; cloud radius={float(fused_row['Freq_Stability1_cm']):.2f} cm",
        transform=ax.transAxes,
        fontsize=6.7,
        color=COLORS["gray"],
        va="top",
    )


def draw_dual_case(ax, rows: pd.DataFrame, fused_row: pd.Series, title: str) -> None:
    true1 = fused_row[["True_X1", "True_Y1", "True_Z1"]].to_numpy(float)
    true2 = fused_row[["True_X2", "True_Y2", "True_Z2"]].to_numpy(float)
    p1 = rows[["Pred_X1", "Pred_Y1", "Pred_Z1"]].dropna().to_numpy(float) - true1[None, :]
    p2 = rows[["Pred_X2", "Pred_Y2", "Pred_Z2"]].dropna().to_numpy(float) - true2[None, :]
    fused1 = fused_row[["Fused_X1", "Fused_Y1", "Fused_Z1"]].to_numpy(float) - true1
    fused2 = fused_row[["Fused_X2", "Fused_Y2", "Fused_Z2"]].to_numpy(float) - true2
    # For display, separate the two local error origins. Each cloud is still
    # prediction - its own true source, but the origins are shifted so both
    # sources are visible in the same panel.
    origin1 = np.array([-3.6, 0.0, 0.0])
    origin2 = np.array([3.6, 0.0, 0.0])
    p1d, p2d = p1 + origin1[None, :], p2 + origin2[None, :]
    f1d, f2d = fused1 + origin1, fused2 + origin2
    add_cov_ellipsoid_3d(ax, p1d, COLORS["blue"], n_std=1.9, alpha=0.13)
    add_cov_ellipsoid_3d(ax, p2d, COLORS["purple"], n_std=1.9, alpha=0.13)
    ax.scatter(p1d[:, 0], p1d[:, 1], p1d[:, 2], s=20, color=COLORS["blue"], alpha=0.80, label="query 1 cloud")
    ax.scatter(p2d[:, 0], p2d[:, 1], p2d[:, 2], s=20, color=COLORS["purple"], alpha=0.80, label="query 2 cloud")
    ax.scatter([origin1[0], origin2[0]], [origin1[1], origin2[1]], [origin1[2], origin2[2]], s=90, marker="*", color=COLORS["green"], ec=COLORS["ink"], lw=0.45, label="true source origins")
    ax.scatter([f1d[0], f2d[0]], [f1d[1], f2d[1]], [f1d[2], f2d[2]], s=58, marker="D", color=COLORS["orange"], ec="white", lw=0.7, label="fused estimates")
    for origin, fused in [(origin1, f1d), (origin2, f2d)]:
        ax.plot([origin[0], fused[0]], [origin[1], fused[1]], [origin[2], fused[2]], ls="--", lw=1.0, color=COLORS["red"])
    set_dual_display_axes(ax, 8.0)
    ax.view_init(elev=21, azim=-55)
    ax.set_title(title, loc="left", fontweight="bold", pad=0)
    ax.set_xlabel("Delta X (cm)")
    ax.set_ylabel("Delta Y (cm)")
    ax.set_zlabel("")
    ax.text2D(
        0.56,
        0.05,
        f"two local origins are separated for display\nmean error={float(fused_row['Avg_Fusion_Error_cm']):.2f} cm",
        transform=ax.transAxes,
        fontsize=6.7,
        color=COLORS["gray"],
        va="bottom",
    )


def figure_spatial_coverage() -> None:
    pred = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    fused = pd.read_csv(RESULT_DIR / "frequency_fused_predictions.csv")

    single = fused[fused["N_sources"] == 1].copy()
    good_single = single.sort_values("Avg_Fusion_Error_cm").iloc[0]
    acceptable = single[single["Avg_Fusion_Error_cm"] < 2.0].sort_values("Freq_Stability1_cm", ascending=False)
    broader_single = acceptable.iloc[0] if len(acceptable) else single.sort_values("Avg_Fusion_Error_cm").iloc[1]
    representative_dual = fused[fused["N_sources"] == 2].sort_values("Avg_Fusion_Error_cm").iloc[0]

    fig = plt.figure(figsize=(9.4, 3.65), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15])

    ax0 = fig.add_subplot(gs[0, 0], projection="3d")
    draw_single_case(
        ax0,
        rows_for_case(pred, str(good_single["Scenario"])),
        good_single,
        COLORS["blue"],
        "A  compact single-source cloud",
        "best fused case; true point at origin",
    )
    ax0.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.00, 0.98), fontsize=5.7)

    ax1 = fig.add_subplot(gs[0, 1], projection="3d")
    draw_single_case(
        ax1,
        rows_for_case(pred, str(broader_single["Scenario"])),
        broader_single,
        COLORS["red"],
        "B  broader but accurate cloud",
        "same axis scale as A",
    )
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.00, 0.98), fontsize=5.7)

    ax2 = fig.add_subplot(gs[0, 2], projection="3d")
    draw_dual_case(
        ax2,
        rows_for_case(pred, str(representative_dual["Scenario"])),
        representative_dual,
        "C  dual-source local error clouds",
    )
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.00, 0.98), fontsize=5.7)

    save_figure(fig, "fig_spatial_coverage_source_distribution")


def _legacy_absolute_case_helpers_removed():
    return None


'''
Legacy absolute-coordinate case plotting is intentionally disabled below. The
main paper figure now uses true-centered local error coordinates, so ellipsoid
radii are visually comparable across cases.

def draw_single_case_absolute(...)
'''

"""

    true = fused_row[["True_X1", "True_Y1", "True_Z1"]].to_numpy(float)
    fused = fused_row[["Fused_X1", "Fused_Y1", "Fused_Z1"]].to_numpy(float)
    add_cov_ellipsoid_3d(ax, pts, color, n_std=1.25, alpha=0.17)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=22, color=color, alpha=0.82, label="frequency predictions")
    ax.scatter(*true, s=90, marker="*", color=COLORS["green"], ec=COLORS["ink"], lw=0.45, label="true source")
    ax.scatter(*fused, s=58, marker="D", color=COLORS["orange"], ec="white", lw=0.7, label="fused estimate")
    ax.plot([true[0], fused[0]], [true[1], fused[1]], [true[2], fused[2]], ls="--", lw=1.0, color=COLORS["red"])
    set_3d_equal(ax, np.vstack([pts, true, fused]), pad=0.65)
    ax.view_init(elev=21, azim=-55)
    ax.set_title(title, loc="left", fontweight="bold", pad=0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("")
    ax.text2D(
        0.02,
        0.88,
        f"{note}\nerror={float(fused_row['Avg_Fusion_Error_cm']):.2f} cm; cloud radius={float(fused_row['Freq_Stability1_cm']):.2f} cm",
        transform=ax.transAxes,
        fontsize=6.7,
        color=COLORS["gray"],
        va="top",
    )


def draw_dual_case(ax, rows: pd.DataFrame, fused_row: pd.Series, title: str) -> None:
    p1 = rows[["Pred_X1", "Pred_Y1", "Pred_Z1"]].dropna().to_numpy(float)
    p2 = rows[["Pred_X2", "Pred_Y2", "Pred_Z2"]].dropna().to_numpy(float)
    true1 = fused_row[["True_X1", "True_Y1", "True_Z1"]].to_numpy(float)
    true2 = fused_row[["True_X2", "True_Y2", "True_Z2"]].to_numpy(float)
    fused1 = fused_row[["Fused_X1", "Fused_Y1", "Fused_Z1"]].to_numpy(float)
    fused2 = fused_row[["Fused_X2", "Fused_Y2", "Fused_Z2"]].to_numpy(float)
    add_cov_ellipsoid_3d(ax, p1, COLORS["blue"], n_std=1.2, alpha=0.14)
    add_cov_ellipsoid_3d(ax, p2, COLORS["purple"], n_std=1.2, alpha=0.14)
    ax.scatter(p1[:, 0], p1[:, 1], p1[:, 2], s=20, color=COLORS["blue"], alpha=0.80, label="query 1 cloud")
    ax.scatter(p2[:, 0], p2[:, 1], p2[:, 2], s=20, color=COLORS["purple"], alpha=0.80, label="query 2 cloud")
    ax.scatter([true1[0], true2[0]], [true1[1], true2[1]], [true1[2], true2[2]], s=90, marker="*", color=COLORS["green"], ec=COLORS["ink"], lw=0.45, label="true sources")
    ax.scatter([fused1[0], fused2[0]], [fused1[1], fused2[1]], [fused1[2], fused2[2]], s=58, marker="D", color=COLORS["orange"], ec="white", lw=0.7, label="fused estimates")
    for true, fused in [(true1, fused1), (true2, fused2)]:
        ax.plot([true[0], fused[0]], [true[1], fused[1]], [true[2], fused[2]], ls="--", lw=1.0, color=COLORS["red"])
    set_3d_equal(ax, np.vstack([p1, p2, true1, true2, fused1, fused2]), pad=0.9)
    ax.view_init(elev=21, azim=-55)
    ax.set_title(title, loc="left", fontweight="bold", pad=0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("")
    ax.text2D(
        0.02,
        0.86,
        f"two ellipsoids reveal query separation\nmean error={float(fused_row['Avg_Fusion_Error_cm']):.2f} cm",
        transform=ax.transAxes,
        fontsize=6.7,
        color=COLORS["gray"],
        va="top",
    )


def figure_spatial_coverage() -> None:
    pred = pd.read_csv(RESULT_DIR / "test_predictions.csv")
    fused = pd.read_csv(RESULT_DIR / "frequency_fused_predictions.csv")

    good_single = fused[fused["N_sources"] == 1].sort_values("Avg_Fusion_Error_cm").iloc[0]
    difficult_single = fused[fused["N_sources"] == 1].sort_values("Avg_Fusion_Error_cm", ascending=False).iloc[0]
    representative_dual = fused[fused["N_sources"] == 2].sort_values("Avg_Fusion_Error_cm").iloc[1]

    fig = plt.figure(figsize=(9.4, 3.65), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15])

    ax0 = fig.add_subplot(gs[0, 0], projection="3d")
    draw_single_case(
        ax0,
        rows_for_case(pred, str(good_single["Scenario"])),
        good_single,
        COLORS["blue"],
        "A  compact frequency cloud",
        "stable in-volume case",
    )

    ax1 = fig.add_subplot(gs[0, 1], projection="3d")
    draw_single_case(
        ax1,
        rows_for_case(pred, str(difficult_single["Scenario"])),
        difficult_single,
        COLORS["red"],
        "B  biased boundary case",
        "larger offset and spread",
    )

    ax2 = fig.add_subplot(gs[0, 2], projection="3d")
    draw_dual_case(
        ax2,
        rows_for_case(pred, str(representative_dual["Scenario"])),
        representative_dual,
        "C  dual-source query clouds",
    )
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.00, 0.98), fontsize=5.7)

    save_figure(fig, "fig_spatial_coverage_source_distribution")

"""

def main() -> None:
    figure_dual_source_mechanism()
    figure_spatial_coverage()


if __name__ == "__main__":
    main()
