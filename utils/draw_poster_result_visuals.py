import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


ROOT = Path(__file__).resolve().parents[1]


def load_bdf_surfaces(bdf_path: Path):
    mesh = meshio.read(str(bdf_path))
    points = mesh.points
    tri_idx = next(i for i, c in enumerate(mesh.cells) if c.type == "triangle")
    triangles = mesh.cells[tri_idx].data
    refs = mesh.cell_data["nastran:ref"][tri_idx]
    return points, {
        "torso": triangles[refs == 1],
        "lungs": triangles[refs == 2],
        "ribs": triangles[refs == 3],
    }


def sampled_faces(points, faces, max_faces, seed):
    if len(faces) > max_faces:
        rng = np.random.default_rng(seed)
        faces = faces[rng.choice(len(faces), max_faces, replace=False)]
    return points[faces]


def set_equal_axes(ax, points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2
    radius = (maxs - mins).max() / 2
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def render_localization(bdf_path: Path, prediction_csv: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    points, faces = load_bdf_surfaces(bdf_path)
    pred = pd.read_csv(prediction_csv)

    fig = plt.figure(figsize=(9.2, 7.2), dpi=240)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    torso = Poly3DCollection(
        sampled_faces(points, faces["torso"], 5000, 11),
        facecolors=(0.78, 0.80, 0.80, 0.08),
        edgecolors=(0.45, 0.45, 0.45, 0.07),
        linewidths=0.08,
    )
    ribs = Poly3DCollection(
        sampled_faces(points, faces["ribs"], 9000, 12),
        facecolors=(0.62, 0.62, 0.62, 0.08),
        edgecolors=(0.25, 0.25, 0.25, 0.16),
        linewidths=0.10,
    )
    lungs = Poly3DCollection(
        sampled_faces(points, faces["lungs"], 3018, 13),
        facecolors=(0.55, 0.74, 0.92, 0.18),
        edgecolors=(0.20, 0.42, 0.65, 0.20),
        linewidths=0.12,
    )
    ax.add_collection3d(torso)
    ax.add_collection3d(ribs)
    ax.add_collection3d(lungs)

    true_pts = []
    fused_pts = []
    for _, row in pred.iterrows():
        true_pts.append([row.True_X1, row.True_Y1, row.True_Z1])
        fused_pts.append([row.Fused_X1, row.Fused_Y1, row.Fused_Z1])
        if int(row.N_sources) == 2 and not pd.isna(row.Fused_X2):
            true_pts.append([row.True_X2, row.True_Y2, row.True_Z2])
            fused_pts.append([row.Fused_X2, row.Fused_Y2, row.Fused_Z2])

    true_pts = np.asarray(true_pts, dtype=float)
    fused_pts = np.asarray(fused_pts, dtype=float)
    for t, p in zip(true_pts, fused_pts):
        ax.plot([t[0], p[0]], [t[1], p[1]], [t[2], p[2]], color="#6b7280", lw=0.55, alpha=0.45)
    ax.scatter(true_pts[:, 0], true_pts[:, 1], true_pts[:, 2], s=24, c="#2563eb", depthshade=False, label="True source")
    ax.scatter(fused_pts[:, 0], fused_pts[:, 1], fused_pts[:, 2], s=24, c="#dc2626", depthshade=False, label="Fused prediction")

    err = np.linalg.norm(true_pts - fused_pts, axis=1)
    ax.text2D(
        0.03,
        0.95,
        f"Representative fused localization on mix5.bdf\nmean error = {err.mean():.2f} cm, median = {np.median(err):.2f} cm",
        transform=ax.transAxes,
        fontsize=10,
        color="#111827",
    )

    set_equal_axes(ax, points)
    ax.view_init(elev=18, azim=-58)
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)")
    ax.grid(False)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    out = output_dir / "poster_mix5_localization.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def nearest_source_rows(df, x, y, z, freq):
    src = df[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates().copy()
    dist = np.sqrt((src.Source_X - x) ** 2 + (src.Source_Y - y) ** 2 + (src.Source_Z - z) ** 2)
    best = src.iloc[int(dist.to_numpy().argmin())]
    sub = df[
        np.isclose(df.Source_X, best.Source_X)
        & np.isclose(df.Source_Y, best.Source_Y)
        & np.isclose(df.Source_Z, best.Source_Z)
    ].copy()
    freqs = np.sort(sub.Frequency.unique())
    chosen_freq = freqs[np.argmin(np.abs(freqs - freq))]
    return sub[np.isclose(sub.Frequency, chosen_freq)].copy(), best, float(chosen_freq)


def render_surface_heatmap(bdf_path: Path, clean_single_csv: Path, prediction_csv: Path, output_dir: Path, freq: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    points, faces = load_bdf_surfaces(bdf_path)
    pred = pd.read_csv(prediction_csv)
    clean = pd.read_csv(clean_single_csv)

    single = pred[pred.N_sources == 1].copy()
    example = single.iloc[int(single.Avg_Fusion_Error_cm.to_numpy().argsort()[len(single) // 2])]
    rows, source, chosen_freq = nearest_source_rows(
        clean, float(example.True_X1), float(example.True_Y1), float(example.True_Z1), freq
    )
    rows = rows.drop_duplicates(subset=["Sensor_X", "Sensor_Y", "Sensor_Z"]).copy()
    sensor_xyz = rows[["Sensor_X", "Sensor_Y", "Sensor_Z"]].to_numpy(float)
    amp = rows["Abs"].to_numpy(float)
    amp = np.log10(amp / (amp.max() + 1e-12) + 1e-6)

    torso_faces = faces["torso"]
    face_centers = points[torso_faces].mean(axis=1)
    # Restrict interpolation to the sensor-facing thoracic surface.
    d2 = ((face_centers[:, None, :] - sensor_xyz[None, :, :]) ** 2).sum(axis=2)
    weights = np.exp(-d2 / (2 * 7.5**2))
    values = (weights @ amp) / (weights.sum(axis=1) + 1e-12)
    values = (values - values.min()) / (values.max() - values.min() + 1e-12)

    if len(torso_faces) > 9500:
        rng = np.random.default_rng(21)
        idx = rng.choice(len(torso_faces), 9500, replace=False)
        torso_faces = torso_faces[idx]
        values = values[idx]

    fig = plt.figure(figsize=(8.4, 7.2), dpi=240)
    ax = fig.add_subplot(111, projection="3d")
    polys = points[torso_faces]
    colors = plt.cm.inferno(values)
    colors[:, -1] = 0.82
    coll = Poly3DCollection(polys, facecolors=colors, edgecolors=(0, 0, 0, 0.03), linewidths=0.04)
    ax.add_collection3d(coll)

    lungs = Poly3DCollection(
        sampled_faces(points, faces["lungs"], 3018, 22),
        facecolors=(0.80, 0.92, 1.0, 0.12),
        edgecolors=(0.12, 0.35, 0.55, 0.13),
        linewidths=0.10,
    )
    ax.add_collection3d(lungs)
    ax.scatter(sensor_xyz[:, 0], sensor_xyz[:, 1], sensor_xyz[:, 2], s=10, c="#38bdf8", depthshade=False)
    ax.scatter([source.Source_X], [source.Source_Y], [source.Source_Z], s=58, c="#22c55e", depthshade=False)
    ax.text2D(
        0.03,
        0.95,
        f"Body-surface acoustic response heatmap\nsource=({source.Source_X:.2f}, {source.Source_Y:.2f}, {source.Source_Z:.2f}) cm, freq={chosen_freq:.0f} Hz",
        transform=ax.transAxes,
        fontsize=10,
        color="#111827",
    )
    mappable = plt.cm.ScalarMappable(cmap="inferno")
    mappable.set_array(values)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.62, pad=0.02)
    cbar.set_label("normalized sensor-driven response")

    set_equal_axes(ax, points)
    ax.view_init(elev=15, azim=-58)
    ax.set_axis_off()
    fig.tight_layout()
    out = output_dir / "poster_body_surface_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def render_sensor_panel_heatmap(clean_single_csv: Path, prediction_csv: Path, output_dir: Path, freq: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(prediction_csv)
    clean = pd.read_csv(clean_single_csv)
    single = pred[pred.N_sources == 1].copy()
    example = single.iloc[int(single.Avg_Fusion_Error_cm.to_numpy().argsort()[len(single) // 2])]
    rows, source, chosen_freq = nearest_source_rows(
        clean, float(example.True_X1), float(example.True_Y1), float(example.True_Z1), freq
    )
    rows = rows.drop_duplicates(subset=["Sensor_X", "Sensor_Y", "Sensor_Z"]).copy()
    amp = np.log10(rows["Abs"].to_numpy(float) / (rows["Abs"].max() + 1e-12) + 1e-6)
    rows["AmpNorm"] = (amp - amp.min()) / (amp.max() - amp.min() + 1e-12)
    median_y = rows.Sensor_Y.median()
    front = rows[rows.Sensor_Y >= median_y]
    back = rows[rows.Sensor_Y < median_y]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), dpi=240, sharex=True, sharey=True)
    for ax, part, title in [(axes[0], front, "front panel"), (axes[1], back, "back panel")]:
        sc = ax.scatter(part.Sensor_X, part.Sensor_Z, c=part.AmpNorm, s=170, cmap="inferno", edgecolor="white", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("X (cm)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Z (cm)")
    fig.suptitle(
        f"48-sensor body-surface response, source=({source.Source_X:.2f}, {source.Source_Y:.2f}, {source.Source_Z:.2f}) cm, {chosen_freq:.0f} Hz",
        fontsize=10,
    )
    fig.colorbar(sc, ax=axes, shrink=0.82, label="normalized log amplitude")
    out = output_dir / "poster_sensor_panel_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bdf", default=str(ROOT / "data" / "mix5.bdf"))
    parser.add_argument("--predictions", default=str(ROOT / "outputs_v2" / "query_experiments_remote_20260601" / "frequency_fused_predictions.csv"))
    parser.add_argument("--clean-single", default=str(ROOT / "4cm" / "scan2" / "processed" / "Clean_4cm_crackle_single_with_scan2.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs_v2" / "conference_poster" / "assets"))
    parser.add_argument("--freq", type=float, default=1000.0)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    print("localization:", render_localization(Path(args.bdf), Path(args.predictions), out_dir))
    print("surface heatmap:", render_surface_heatmap(Path(args.bdf), Path(args.clean_single), Path(args.predictions), out_dir, args.freq))
    print("sensor heatmap:", render_sensor_panel_heatmap(Path(args.clean_single), Path(args.predictions), out_dir, args.freq))


if __name__ == "__main__":
    main()
