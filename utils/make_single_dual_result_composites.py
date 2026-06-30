from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "outputs_v2" / "domain_randomization" / "domain_randomized_no_time"
FIG_DIR = ROOT / "outputs_v2" / "latex_manuscript" / "figures"
LOCAL_RESULT_DIR = Path(r"E:\desktop\diagrams\result")
FRONT_CASE_DIR = FIG_DIR / "front_lung_cases_paper"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COL = {
    "blue": "#4E79A7",
    "blue_light": "#A8C4DD",
    "purple": "#8B6BB1",
    "orange": "#D08A2E",
    "green": "#4F9D69",
    "red": "#D55E5E",
    "gray": "#65717E",
    "light": "#E6EAEE",
    "dark": "#20242A",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.labelsize": 7,
        "axes.titlesize": 7.8,
        "legend.fontsize": 6.3,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str, default: float = np.nan) -> float:
    value = row.get(key, "")
    if value == "" or value is None:
        return default
    return float(value)


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        kwargs = {"dpi": 600} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def add_panel_label(ax, label: str) -> None:
    text_fn = ax.text2D if hasattr(ax, "text2D") else ax.text
    text_fn(
        -0.05,
        1.03,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=COL["dark"],
    )


def load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    # The localization panels are exported screenshots. Upsampling before
    # insertion avoids soft raster interpolation after the composite is scaled.
    scale = 3
    img = img.resize((img.width * scale, img.height * scale), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=3))
    return img


def show_image(ax, path: Path, title: str, label: str) -> None:
    img = load_image(path)
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=2, color=COL["dark"])
    add_panel_label(ax, label)


def fit_ellipsoid(points: np.ndarray, n_std: float = 1.45):
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 4:
        return None
    center = points.mean(axis=0)
    cov = np.cov(points.T)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-4)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    radii = n_std * np.sqrt(vals)
    return center, radii, vecs


def draw_ellipsoid(ax, points: np.ndarray, color: str, n_std: float = 1.45, alpha: float = 0.15) -> None:
    fit = fit_ellipsoid(points, n_std=n_std)
    if fit is None:
        return
    center, radii, vecs = fit
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 18)
    sphere = np.stack(
        [
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ],
        axis=0,
    )
    ellipsoid = np.einsum("ij,jkl->ikl", vecs @ np.diag(radii), sphere)
    x = ellipsoid[0] + center[0]
    y = ellipsoid[1] + center[1]
    z = ellipsoid[2] + center[2]
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0, shade=False)
    ax.plot_wireframe(x, y, z, color=color, alpha=0.35, linewidth=0.25, rstride=4, cstride=4)


def equal_3d(ax, pts: np.ndarray, pad: float = 0.8, min_span: float = 5.0) -> None:
    pts = np.asarray(pts, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = (lo + hi) / 2
    span = max(float(np.max(hi - lo)) + 2 * pad, min_span)
    half = span / 2
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))


def scenario_rows(pred_rows: list[dict[str, str]], scenario: str) -> list[dict[str, str]]:
    rows = [r for r in pred_rows if r["Scenario"] == scenario]
    return sorted(rows, key=lambda r: f(r, "Frequency"))


def choose_cases(fused_rows: list[dict[str, str]], n_sources: int, count: int = 3) -> list[dict[str, str]]:
    rows = [r for r in fused_rows if int(float(r["N_sources"])) == n_sources]
    rows = sorted(rows, key=lambda r: f(r, "Avg_Fusion_Error_cm"))
    if len(rows) <= count:
        return rows
    idxs = np.linspace(0, len(rows) - 1, count).round().astype(int)
    return [rows[i] for i in idxs]


def front_manifest_cases(fused_rows: list[dict[str, str]], n_sources: int) -> list[dict[str, str]]:
    manifest = FRONT_CASE_DIR / "manifest.csv"
    if not manifest.exists():
        return []
    scenarios = []
    for row in read_csv(manifest):
        if int(float(row.get("n_sources", 0))) == n_sources:
            scenarios.append(row.get("scenario", ""))
    by_scenario = {row["Scenario"]: row for row in fused_rows}
    return [by_scenario[name] for name in scenarios if name in by_scenario]


def draw_spatial_single(ax, fused_rows: list[dict[str, str]], label: str = "D") -> None:
    rows = [r for r in fused_rows if int(float(r["N_sources"])) == 1]
    true = np.array([[f(r, "True_X1"), f(r, "True_Y1"), f(r, "True_Z1")] for r in rows])
    pred = np.array([[f(r, "Fused_X1"), f(r, "Fused_Y1"), f(r, "Fused_Z1")] for r in rows])
    err = np.array([f(r, "Avg_Fusion_Error_cm") for r in rows])
    sc = ax.scatter(true[:, 0], true[:, 1], true[:, 2], c=err, cmap="viridis_r", s=27, marker="o", edgecolor="white", linewidth=0.35, label="true source")
    ax.scatter(pred[:, 0], pred[:, 1], pred[:, 2], c=COL["orange"], s=20, marker="^", edgecolor="white", linewidth=0.35, label="multi-frequency-fusion prediction")
    for a, b in zip(true, pred):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="#9AA3AD", lw=0.35, alpha=0.42)
    equal_3d(ax, np.vstack([true, pred]), pad=1.0, min_span=18)
    ax.view_init(elev=19, azim=-56)
    ax.set_title("Single-source spatial distribution", loc="left", fontweight="bold")
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)", labelpad=5)
    ax.tick_params(axis="both", labelsize=6, pad=0)
    ax.zaxis.set_tick_params(labelsize=6, pad=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02), frameon=False)
    cb = plt.colorbar(sc, ax=ax, fraction=0.022, pad=0.17, shrink=0.82, aspect=18)
    cb.set_label("error (cm)", labelpad=5)
    cb.ax.tick_params(labelsize=6, pad=1)
    add_panel_label(ax, label)


def draw_spatial_dual(ax, fused_rows: list[dict[str, str]], label: str = "D") -> None:
    rows = [r for r in fused_rows if int(float(r["N_sources"])) == 2]
    true_pts = []
    pred_pts = []
    errors = []
    for r in rows:
        true_pts.append([f(r, "True_X1"), f(r, "True_Y1"), f(r, "True_Z1")])
        true_pts.append([f(r, "True_X2"), f(r, "True_Y2"), f(r, "True_Z2")])
        pred_pts.append([f(r, "Fused_X1"), f(r, "Fused_Y1"), f(r, "Fused_Z1")])
        pred_pts.append([f(r, "Fused_X2"), f(r, "Fused_Y2"), f(r, "Fused_Z2")])
        errors.extend([f(r, "Fusion_Error1_cm"), f(r, "Fusion_Error2_cm")])
    true = np.array(true_pts)
    pred = np.array(pred_pts)
    err = np.array(errors)
    sc = ax.scatter(true[:, 0], true[:, 1], true[:, 2], c=err, cmap="magma_r", s=30, marker="o", edgecolor="white", linewidth=0.35, label="true source")
    ax.scatter(pred[:, 0], pred[:, 1], pred[:, 2], c=COL["orange"], s=22, marker="^", edgecolor="white", linewidth=0.35, label="multi-frequency-fusion prediction")
    for a, b in zip(true, pred):
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="#9AA3AD", lw=0.35, alpha=0.42)
    equal_3d(ax, np.vstack([true, pred]), pad=1.0, min_span=18)
    ax.view_init(elev=19, azim=-56)
    ax.set_title("Dual-source spatial distribution", loc="left", fontweight="bold")
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)", labelpad=5)
    ax.tick_params(axis="both", labelsize=6, pad=0)
    ax.zaxis.set_tick_params(labelsize=6, pad=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02), frameon=False)
    cb = plt.colorbar(sc, ax=ax, fraction=0.022, pad=0.17, shrink=0.82, aspect=18)
    cb.set_label("error (cm)", labelpad=5)
    cb.ax.tick_params(labelsize=6, pad=1)
    add_panel_label(ax, label)


def draw_stability_single(ax, fused_rows: list[dict[str, str]], label: str = "E") -> None:
    rows = [r for r in fused_rows if int(float(r["N_sources"])) == 1]
    x = np.array([f(r, "Freq_Stability1_cm") for r in rows])
    y = np.array([f(r, "Fusion_Error1_cm") for r in rows])
    ax.scatter(x, y, s=34, color=COL["blue"], alpha=0.82, edgecolor="white", linewidth=0.45)
    if len(x) > 1:
        coef = np.polyfit(x, y, 1)
        xx = np.linspace(max(0, x.min() - 0.2), x.max() + 0.25, 80)
        ax.plot(xx, coef[0] * xx + coef[1], color=COL["dark"], lw=1.0, alpha=0.65)
    ax.set_xlabel("Across-frequency stability (cm)")
    ax.set_ylabel("Fused localization error (cm)")
    ax.set_title("Single-source stability-error relation", loc="left", fontweight="bold")
    ax.grid(True, color="#D5DADF", linewidth=0.55, alpha=0.75)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    add_panel_label(ax, label)


def draw_stability_dual(ax, fused_rows: list[dict[str, str]], label: str = "E") -> None:
    rows = [r for r in fused_rows if int(float(r["N_sources"])) == 2]
    x = []
    y = []
    for r in rows:
        x.extend([f(r, "Freq_Stability1_cm"), f(r, "Freq_Stability2_cm")])
        y.extend([f(r, "Fusion_Error1_cm"), f(r, "Fusion_Error2_cm")])
    x = np.array(x)
    y = np.array(y)
    ax.scatter(x, y, s=34, color=COL["red"], alpha=0.74, edgecolor="white", linewidth=0.45)
    if len(x) > 1:
        coef = np.polyfit(x, y, 1)
        xx = np.linspace(max(0, x.min() - 0.2), x.max() + 0.25, 80)
        ax.plot(xx, coef[0] * xx + coef[1], color=COL["dark"], lw=1.0, alpha=0.65)
    ax.set_xlabel("Across-frequency stability (cm)")
    ax.set_ylabel("Fused localization error (cm)")
    ax.set_title("Dual-source stability-error relation", loc="left", fontweight="bold")
    ax.grid(True, color="#D5DADF", linewidth=0.55, alpha=0.75)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    add_panel_label(ax, label)


def draw_single_ellipsoid(ax, pred_rows: list[dict[str, str]], fused_row: dict[str, str], label: str) -> None:
    rows = scenario_rows(pred_rows, fused_row["Scenario"])
    true = np.array([f(fused_row, "True_X1"), f(fused_row, "True_Y1"), f(fused_row, "True_Z1")])
    pts = np.array([[f(r, "Pred_X1"), f(r, "Pred_Y1"), f(r, "Pred_Z1")] for r in rows]) - true
    fused = np.array([f(fused_row, "Fused_X1"), f(fused_row, "Fused_Y1"), f(fused_row, "Fused_Z1")]) - true
    draw_ellipsoid(ax, pts, COL["blue"], n_std=1.5, alpha=0.16)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=16, color=COL["blue"], alpha=0.80, label="single-frequency prediction")
    ax.scatter(0, 0, 0, marker="*", s=72, color=COL["green"], edgecolor=COL["dark"], linewidth=0.35, label="true source")
    ax.scatter(*fused, marker="D", s=38, color=COL["orange"], edgecolor="white", linewidth=0.45, label="multi-frequency-fusion prediction")
    ax.plot([0, fused[0]], [0, fused[1]], [0, fused[2]], color=COL["red"], lw=0.8, ls="--")
    lim_xy = 5.5
    lim_z = 5.5
    ax.set_xlim(-lim_xy, lim_xy)
    ax.set_ylim(-lim_xy, lim_xy)
    ax.set_zlim(-lim_z, lim_z)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=21, azim=-55)
    ax.set_title(f"{label}  error={f(fused_row, 'Avg_Fusion_Error_cm'):.2f} cm", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([-4, 0, 4])
    ax.set_zticks([-4, 0, 4])
    ax.tick_params(axis="both", labelsize=5.6, pad=0)
    ax.zaxis.set_tick_params(labelsize=5.6, pad=0)


def draw_dual_ellipsoid(ax, pred_rows: list[dict[str, str]], fused_row: dict[str, str], label: str) -> None:
    rows = scenario_rows(pred_rows, fused_row["Scenario"])
    true1 = np.array([f(fused_row, "True_X1"), f(fused_row, "True_Y1"), f(fused_row, "True_Z1")])
    true2 = np.array([f(fused_row, "True_X2"), f(fused_row, "True_Y2"), f(fused_row, "True_Z2")])
    p1 = np.array([[f(r, "Pred_X1"), f(r, "Pred_Y1"), f(r, "Pred_Z1")] for r in rows]) - true1
    p2 = np.array([[f(r, "Pred_X2"), f(r, "Pred_Y2"), f(r, "Pred_Z2")] for r in rows]) - true2
    fused1 = np.array([f(fused_row, "Fused_X1"), f(fused_row, "Fused_Y1"), f(fused_row, "Fused_Z1")]) - true1
    fused2 = np.array([f(fused_row, "Fused_X2"), f(fused_row, "Fused_Y2"), f(fused_row, "Fused_Z2")]) - true2
    offset1 = np.array([-3.7, 0.0, 0.0])
    offset2 = np.array([3.7, 0.0, 0.0])
    p1d = p1 + offset1
    p2d = p2 + offset2
    f1d = fused1 + offset1
    f2d = fused2 + offset2
    draw_ellipsoid(ax, p1d, COL["blue"], n_std=1.35, alpha=0.15)
    draw_ellipsoid(ax, p2d, COL["purple"], n_std=1.35, alpha=0.15)
    ax.scatter(p1d[:, 0], p1d[:, 1], p1d[:, 2], s=15, color=COL["blue"], alpha=0.80, label="query 1")
    ax.scatter(p2d[:, 0], p2d[:, 1], p2d[:, 2], s=15, color=COL["purple"], alpha=0.80, label="query 2")
    ax.scatter([offset1[0], offset2[0]], [0, 0], [0, 0], marker="*", s=64, color=COL["green"], edgecolor=COL["dark"], linewidth=0.35, label="true sources")
    ax.scatter([f1d[0], f2d[0]], [f1d[1], f2d[1]], [f1d[2], f2d[2]], marker="D", s=32, color=COL["orange"], edgecolor="white", linewidth=0.45, label="fusion")
    ax.plot([offset1[0], f1d[0]], [0, f1d[1]], [0, f1d[2]], color=COL["red"], lw=0.8, ls="--")
    ax.plot([offset2[0], f2d[0]], [0, f2d[1]], [0, f2d[2]], color=COL["red"], lw=0.8, ls="--")
    ax.set_xlim(-8.8, 8.8)
    ax.set_ylim(-5.8, 5.8)
    ax.set_zlim(-5.8, 5.8)
    ax.set_box_aspect((1.35, 1, 1))
    ax.view_init(elev=21, azim=-55)
    ax.set_title(f"{label}  mean error={f(fused_row, 'Avg_Fusion_Error_cm'):.2f} cm", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.set_xticks([-6, 0, 6])
    ax.set_yticks([-4, 0, 4])
    ax.set_zticks([-4, 0, 4])
    ax.tick_params(axis="both", labelsize=5.6, pad=0)
    ax.zaxis.set_tick_params(labelsize=5.6, pad=0)


def make_single_figure(pred_rows: list[dict[str, str]], fused_rows: list[dict[str, str]]) -> None:
    fig = plt.figure(figsize=(7.25, 8.9), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.78, 1.02, 1.46], hspace=0.08, wspace=0.08)
    single_imgs = [
        FRONT_CASE_DIR / "single_front_01.png",
        FRONT_CASE_DIR / "single_front_02.png",
        FRONT_CASE_DIR / "single_front_03.png",
    ]
    single_imgs = [p for p in single_imgs if p.exists()]
    for i, img in enumerate(single_imgs):
        ax = fig.add_subplot(gs[0, i])
        show_image(ax, img, f"Localization case {i + 1}", chr(ord("A") + i))
    row2 = gs[1, :].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.16)
    ax_spatial = fig.add_subplot(row2[0, 0], projection="3d")
    draw_spatial_single(ax_spatial, fused_rows, "D")
    ax_scatter = fig.add_subplot(row2[0, 1])
    draw_stability_single(ax_scatter, fused_rows, "E")
    cases = front_manifest_cases(fused_rows, 1)[:3] or choose_cases(fused_rows, 1, 3)
    for i, case in enumerate(cases):
        ax = fig.add_subplot(gs[2, i], projection="3d")
        draw_single_ellipsoid(ax, pred_rows, case, chr(ord("F") + i))
        if i == 0:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
    save(fig, "single_source_result_summary")


def make_dual_figure(pred_rows: list[dict[str, str]], fused_rows: list[dict[str, str]]) -> None:
    fig = plt.figure(figsize=(7.25, 9.02), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.78, 1.02, 1.48], hspace=0.08, wspace=0.08)
    dual_imgs = [
        FRONT_CASE_DIR / "dual_front_01.png",
        FRONT_CASE_DIR / "dual_front_02.png",
        FRONT_CASE_DIR / "dual_front_03.png",
    ]
    dual_imgs = [p for p in dual_imgs if p.exists()]
    for i, img in enumerate(dual_imgs):
        ax = fig.add_subplot(gs[0, i])
        show_image(ax, img, f"Localization case {i + 1}", chr(ord("A") + i))
    row2 = gs[1, :].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.16)
    ax_spatial = fig.add_subplot(row2[0, 0], projection="3d")
    draw_spatial_dual(ax_spatial, fused_rows, "D")
    ax_scatter = fig.add_subplot(row2[0, 1])
    draw_stability_dual(ax_scatter, fused_rows, "E")
    cases = front_manifest_cases(fused_rows, 2)[:3] or choose_cases(fused_rows, 2, 3)
    for i, case in enumerate(cases):
        ax = fig.add_subplot(gs[2, i], projection="3d")
        draw_dual_ellipsoid(ax, pred_rows, case, chr(ord("F") + i))
        if i == 0:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
    save(fig, "dual_source_result_summary")


def main() -> None:
    pred_rows = read_csv(RESULT / "test_predictions.csv")
    fused_rows = read_csv(RESULT / "frequency_fused_predictions.csv")
    make_single_figure(pred_rows, fused_rows)
    make_dual_figure(pred_rows, fused_rows)
    print("wrote", FIG_DIR / "single_source_result_summary.pdf")
    print("wrote", FIG_DIR / "dual_source_result_summary.pdf")


if __name__ == "__main__":
    main()
