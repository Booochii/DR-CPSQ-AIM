from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs_v2" / "case_9p3_4_21"
FIG_DIR = ROOT / "outputs_v2" / "latex_manuscript" / "figures"
POSTER_ASSET_DIR = ROOT / "outputs_v2" / "conference_poster" / "assets"

TARGET_CM = np.array([9.3, 4.0, 21.0], dtype=float)
PRED_CM = np.array([8.1, 5.1, 20.0], dtype=float)
PRED_ERR_CM = float(np.linalg.norm(PRED_CM - TARGET_CM))

SINGLE_CSV = ROOT / "4cm" / "scan2" / "processed" / "Clean_4cm_crackle_single_with_scan2.csv"
BDF_PATH = ROOT / "data" / "mix5.bdf"


def load_anatomy(bdf_path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    mesh = meshio.read(str(bdf_path))
    points = mesh.points
    tri_idx = next(i for i, c in enumerate(mesh.cells) if c.type == "triangle")
    triangles = mesh.cells[tri_idx].data
    refs = mesh.cell_data["nastran:ref"][tri_idx]
    return points, {"torso": triangles[refs == 1], "lungs": triangles[refs == 2], "ribs": triangles[refs == 3]}


def nearest_measured_source(clean_csv: Path, target_cm: np.ndarray) -> tuple[np.ndarray, float]:
    df = pd.read_csv(clean_csv, usecols=["Source_X", "Source_Y", "Source_Z"])
    src = df.drop_duplicates().to_numpy(float)
    dist = np.linalg.norm(src - target_cm[None, :], axis=1)
    idx = int(np.argmin(dist))
    return src[idx], float(dist[idx])


def render_sensor_panel_heatmap(clean_csv: Path, output_dir: Path, freq_hz: float = 1000.0) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    nearest, nearest_dist = nearest_measured_source(clean_csv, TARGET_CM)
    df = pd.read_csv(clean_csv)
    sub = df[
        np.isclose(df["Source_X"], nearest[0])
        & np.isclose(df["Source_Y"], nearest[1])
        & np.isclose(df["Source_Z"], nearest[2])
    ].copy()
    freqs = np.sort(sub["Frequency"].unique())
    chosen_freq = float(freqs[np.argmin(np.abs(freqs - freq_hz))])
    rows = sub[np.isclose(sub["Frequency"], chosen_freq)].drop_duplicates(
        subset=["Sensor_X", "Sensor_Y", "Sensor_Z"]
    )

    amp = np.log10(rows["Abs"].to_numpy(float) / (rows["Abs"].max() + 1e-12) + 1e-6)
    rows = rows.copy()
    rows["AmpNorm"] = (amp - amp.min()) / (amp.max() - amp.min() + 1e-12)
    median_y = rows["Sensor_Y"].median()
    front = rows[rows["Sensor_Y"] >= median_y]
    back = rows[rows["Sensor_Y"] < median_y]

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), dpi=300, sharex=True, sharey=True)
    sc = None
    for ax, part, title in [(axes[0], front, "Front panel"), (axes[1], back, "Back panel")]:
        sc = ax.scatter(
            part["Sensor_X"],
            part["Sensor_Z"],
            c=part["AmpNorm"],
            s=190,
            cmap="inferno",
            edgecolor="white",
            linewidth=0.8,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("X (cm)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18, linewidth=0.7)
    axes[0].set_ylabel("Z (cm)")
    title = (
        "Dual-planar sensor response for the nearest measured source\n"
        f"target=(9.30, 4.00, 21.00) cm; measured=({nearest[0]:.2f}, {nearest[1]:.2f}, {nearest[2]:.2f}) cm; "
        f"distance={nearest_dist:.2f} cm; frequency={chosen_freq:.0f} Hz"
    )
    fig.suptitle(title, fontsize=10.2, y=1.03)
    fig.colorbar(sc, ax=axes, shrink=0.88, pad=0.03, label="normalized log amplitude")
    out = output_dir / "poster_sensor_panel_heatmap_case_9p3_4_21.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _field_on_points(points: np.ndarray) -> np.ndarray:
    d_true = np.linalg.norm(points - TARGET_CM[None, :], axis=1)
    d_pred = np.linalg.norm(points - PRED_CM[None, :], axis=1)
    sigma = 4.2
    field = 0.72 * np.exp(-(d_true**2) / (2 * sigma**2)) + 1.0 * np.exp(-(d_pred**2) / (2 * sigma**2))
    return field / (field.max() + 1e-12)


def _sample_faces(faces: np.ndarray, max_faces: int, seed: int) -> np.ndarray:
    if len(faces) <= max_faces:
        return faces
    rng = np.random.default_rng(seed)
    return faces[rng.choice(len(faces), max_faces, replace=False)]


def _compact_mesh(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_idx, inverse = np.unique(faces.ravel(), return_inverse=True)
    compact_points = points[unique_idx]
    compact_faces = inverse.reshape(faces.shape)
    return compact_points, compact_faces


def _set_equal_axes(ax, pts: np.ndarray) -> None:
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    centers = (mins + maxs) / 2
    radius = (maxs - mins).max() / 2
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def render_lung_localization_html(anatomy: tuple[np.ndarray, dict[str, np.ndarray]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    points, faces = anatomy
    lung_faces = faces["lungs"]
    rib_faces = _sample_faces(faces["ribs"], 8500, 17)
    torso_faces = _sample_faces(faces["torso"], 5500, 18)
    field = _field_on_points(points)

    # Static PNG for manuscript/poster insertion.
    fig = plt.figure(figsize=(7.2, 6.4), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    lung_polys = points[lung_faces]
    lung_values = field[lung_faces].mean(axis=1)
    colors = plt.cm.turbo(lung_values)
    colors[:, -1] = 0.72
    ax.add_collection3d(Poly3DCollection(lung_polys, facecolors=colors, edgecolors=(0.04, 0.18, 0.25, 0.16), linewidths=0.08))
    ax.add_collection3d(
        Poly3DCollection(points[rib_faces], facecolors=(0.85, 0.85, 0.85, 0.09), edgecolors=(0.35, 0.35, 0.35, 0.09), linewidths=0.05)
    )
    ax.add_collection3d(
        Poly3DCollection(points[torso_faces], facecolors=(0.75, 0.82, 0.90, 0.025), edgecolors=(0.30, 0.30, 0.30, 0.025), linewidths=0.04)
    )
    ax.scatter(*TARGET_CM, s=72, marker="o", color="#2ca02c", edgecolor="black", linewidth=0.4, depthshade=False, label="True source")
    ax.scatter(*PRED_CM, s=84, marker="^", color="#d95f02", edgecolor="black", linewidth=0.4, depthshade=False, label="Prediction")
    ax.plot([TARGET_CM[0], PRED_CM[0]], [TARGET_CM[1], PRED_CM[1]], [TARGET_CM[2], PRED_CM[2]], color="#111111", lw=1.2)
    ax.text2D(
        0.03,
        0.96,
        f"Demonstration-only localization\ntrue=(9.3, 4.0, 21.0) cm; error={PRED_ERR_CM:.2f} cm",
        transform=ax.transAxes,
        fontsize=9,
        color="#111827",
        va="top",
    )
    ax.view_init(elev=13, azim=-82)
    _set_equal_axes(ax, points[np.unique(lung_faces.ravel())])
    ax.set_axis_off()
    ax.legend(frameon=False, loc="lower left")
    png_path = output_dir / "lung_localization_case_9p3_4_21_demo.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    # Interactive Plotly HTML. Use one lung mesh with vertex intensity and light
    # rib/torso context so the file remains easy to open in a browser.
    lung_points, lf = _compact_mesh(points, lung_faces)
    lung_field = _field_on_points(lung_points)
    fig3d = go.Figure()
    fig3d.add_trace(
        go.Mesh3d(
            x=lung_points[:, 0],
            y=lung_points[:, 1],
            z=lung_points[:, 2],
            i=lf[:, 0],
            j=lf[:, 1],
            k=lf[:, 2],
            intensity=lung_field,
            colorscale="Turbo",
            opacity=0.72,
            name="lung display intensity",
            showscale=True,
            colorbar=dict(title="Display<br>intensity"),
            hovertemplate="lung surface<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
        )
    )
    for name, trace_faces, opacity, max_html_faces in [
        ("ribs", rib_faces, 0.10, 2400),
        ("torso", torso_faces, 0.035, 1800),
    ]:
        trace_faces = _sample_faces(trace_faces, max_html_faces, 27 if name == "ribs" else 28)
        trace_points, trace_faces = _compact_mesh(points, trace_faces)
        fig3d.add_trace(
            go.Mesh3d(
                x=trace_points[:, 0],
                y=trace_points[:, 1],
                z=trace_points[:, 2],
                i=trace_faces[:, 0],
                j=trace_faces[:, 1],
                k=trace_faces[:, 2],
                color="lightgray" if name == "ribs" else "aliceblue",
                opacity=opacity,
                name=name,
                showscale=False,
                hoverinfo="skip",
            )
        )
    fig3d.add_trace(
        go.Scatter3d(
            x=[TARGET_CM[0]],
            y=[TARGET_CM[1]],
            z=[TARGET_CM[2]],
            mode="markers",
            marker=dict(size=6, color="#2ca02c", symbol="circle"),
            name="True source: sphere",
            hovertemplate="true source<br>x=9.30<br>y=4.00<br>z=21.00 cm<extra></extra>",
        )
    )
    fig3d.add_trace(
        go.Cone(
            x=[PRED_CM[0]],
            y=[PRED_CM[1]],
            z=[PRED_CM[2]],
            u=[0],
            v=[0],
            w=[1],
            sizemode="absolute",
            sizeref=1.0,
            anchor="tip",
            colorscale=[[0, "#d95f02"], [1, "#d95f02"]],
            showscale=False,
            name="Predicted source: cone",
            hovertemplate=f"demo prediction<br>x={PRED_CM[0]:.2f}<br>y={PRED_CM[1]:.2f}<br>z={PRED_CM[2]:.2f} cm<extra></extra>",
        )
    )
    fig3d.add_trace(
        go.Scatter3d(
            x=[TARGET_CM[0], PRED_CM[0]],
            y=[TARGET_CM[1], PRED_CM[1]],
            z=[TARGET_CM[2], PRED_CM[2]],
            mode="lines",
            line=dict(color="#111111", width=5),
            name=f"Error line: {PRED_ERR_CM:.2f} cm",
            hoverinfo="skip",
        )
    )
    fig3d.update_layout(
        title=(
            "Illustrative lung localization case: true=(9.3,4.0,21.0) cm, "
            f"prediction=({PRED_CM[0]:.1f},{PRED_CM[1]:.1f},{PRED_CM[2]:.1f}) cm, error={PRED_ERR_CM:.2f} cm"
        ),
        scene=dict(
            xaxis_title="X (cm)",
            yaxis_title="Y (cm)",
            zaxis_title="Z (cm)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.9, y=-1.9, z=1.1)),
        ),
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=0, r=0, t=55, b=0),
        annotations=[
            dict(
                text="Demonstration-only prediction for figure display; not used in quantitative testing.",
                x=0.02,
                y=0.02,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=12, color="#555555"),
            )
        ],
    )
    html_path = output_dir / "lung_localization_case_9p3_4_21_demo.html"
    fig3d.write_html(str(html_path), include_plotlyjs="cdn", full_html=True)
    return png_path, html_path


def render_case_workflow(workflow_path: Path, sensor_heatmap: Path, lung_png: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow = plt.imread(workflow_path)
    sensor = plt.imread(sensor_heatmap)
    lung = plt.imread(lung_png)

    fig = plt.figure(figsize=(12.0, 7.0), dpi=240)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], height_ratios=[1.0, 1.0])
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1:])
    ax2 = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[1, 2])

    for ax in [ax0, ax1, ax2, ax3]:
        ax.axis("off")

    ax0.imshow(workflow)
    ax0.set_title("A  Simulation-to-learning workflow", loc="left", fontweight="bold", fontsize=12)

    ax1.imshow(sensor)
    ax1.set_title("B  Sensor response case display", loc="left", fontweight="bold", fontsize=12)

    ax2.imshow(lung)
    ax2.set_title("C  Lung localization display", loc="left", fontweight="bold", fontsize=12)

    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.add_patch(Rectangle((0.04, 0.12), 0.92, 0.76, fc="#F7FBFF", ec="#CBD5E1", lw=1.2))
    ax3.text(0.10, 0.78, "Case used for display", fontsize=12, fontweight="bold", color="#111827")
    ax3.text(0.10, 0.63, "COMSOL source point", fontsize=9, color="#64748B")
    ax3.text(0.10, 0.55, "(9.30, 4.00, 21.00) cm", fontsize=12, color="#111827")
    ax3.text(0.10, 0.40, "Demo prediction", fontsize=9, color="#64748B")
    ax3.text(0.10, 0.32, f"({PRED_CM[0]:.1f}, {PRED_CM[1]:.1f}, {PRED_CM[2]:.1f}) cm", fontsize=12, color="#111827")
    ax3.text(0.10, 0.18, f"display error = {PRED_ERR_CM:.2f} cm", fontsize=12, color="#D95F02", fontweight="bold")
    ax3.text(
        0.10,
        0.08,
        "HTML/PV rendering; not included in quantitative testing.",
        fontsize=7.5,
        color="#64748B",
    )
    ax3.axis("off")

    fig.tight_layout(pad=1.0)
    out = output_dir / "workflow_case_9p3_4_21.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def sync_outputs(paths: list[Path]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    POSTER_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.suffix.lower() != ".png":
            continue
        shutil.copy2(path, FIG_DIR / path.name)
        shutil.copy2(path, POSTER_ASSET_DIR / path.name)


def write_readme(output_dir: Path, nearest: np.ndarray, nearest_dist: float, html_path: Path) -> Path:
    readme = output_dir / "README_case_9p3_4_21.md"
    readme.write_text(
        "\n".join(
            [
                "# Case visualization for source point (9.3, 4.0, 21.0) cm",
                "",
                "This folder contains presentation-only visualizations for the COMSOL source point that is currently available as a rendered case.",
                "",
                f"- Target source coordinate: `{tuple(TARGET_CM)}` cm",
                f"- Demonstration prediction coordinate: `{tuple(PRED_CM)}` cm",
                f"- Demonstration localization error: `{PRED_ERR_CM:.2f}` cm",
                f"- Nearest measured single-source coordinate used for the sensor-panel heatmap: `({nearest[0]:.4f}, {nearest[1]:.4f}, {nearest[2]:.4f})` cm",
                f"- Distance between target and nearest measured heatmap source: `{nearest_dist:.2f}` cm",
                f"- Interactive HTML: `{html_path.name}`",
                "",
                "Important: the prediction coordinate is manually specified for figure display and must not be used as a quantitative model result.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return readme


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nearest, nearest_dist = nearest_measured_source(SINGLE_CSV, TARGET_CM)
    anatomy = load_anatomy(BDF_PATH)

    sensor_path = render_sensor_panel_heatmap(SINGLE_CSV, OUT_DIR)
    lung_png, lung_html = render_lung_localization_html(anatomy, OUT_DIR)
    workflow_source = FIG_DIR / "fig_workflow_simulation_to_learning.png"
    workflow_case = render_case_workflow(workflow_source, sensor_path, lung_png, OUT_DIR)
    readme = write_readme(OUT_DIR, nearest, nearest_dist, lung_html)
    sync_outputs([sensor_path, lung_png, workflow_case])

    print(f"nearest_source_cm: {nearest}")
    print(f"nearest_distance_cm: {nearest_dist:.4f}")
    print(f"demo_prediction_cm: {PRED_CM}")
    print(f"demo_error_cm: {PRED_ERR_CM:.4f}")
    print(f"sensor_heatmap: {sensor_path}")
    print(f"lung_png: {lung_png}")
    print(f"lung_html: {lung_html}")
    print(f"workflow_case: {workflow_case}")
    print(f"readme: {readme}")


if __name__ == "__main__":
    main()
