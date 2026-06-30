import argparse
from pathlib import Path

import meshio
import numpy as np
import pandas as pd
import pyvista as pv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRED = ROOT / "outputs_v2" / "query_experiments_remote_20260601" / "frequency_fused_predictions.csv"
DEFAULT_OUT = ROOT / "outputs_v2" / "conference_poster" / "lung_heatmap_html"


def build_polydata(points, faces):
    padding = np.full((faces.shape[0], 1), 3, dtype=np.int64)
    return pv.PolyData(points, np.hstack((padding, faces)).ravel())


def load_anatomy(bdf_path):
    mesh = meshio.read(str(bdf_path))
    points = mesh.points
    tri_idx = next(i for i, c in enumerate(mesh.cells) if c.type == "triangle")
    triangles = mesh.cells[tri_idx].data
    refs = mesh.cell_data["nastran:ref"][tri_idx]
    return {
        "torso": build_polydata(points, triangles[refs == 1]),
        "lungs": build_polydata(points, triangles[refs == 2]),
        "ribs": build_polydata(points, triangles[refs == 3]),
    }


def pick_representative(df, n_sources):
    subset = df[df["N_sources"] == n_sources].copy()
    subset = subset.sort_values("Avg_Fusion_Error_cm").reset_index(drop=True)
    if n_sources == 1:
        visible = subset[subset["Avg_Fusion_Error_cm"] >= 1.2]
        if len(visible):
            return visible.iloc[0]
    return subset.iloc[0]


def source_arrays(row):
    pred1 = np.array([row.Fused_X1, row.Fused_Y1, row.Fused_Z1], dtype=float)
    true1 = np.array([row.True_X1, row.True_Y1, row.True_Z1], dtype=float)
    pred2 = true2 = None
    if int(row.N_sources) == 2 and not pd.isna(row.Fused_X2):
        pred2 = np.array([row.Fused_X2, row.Fused_Y2, row.Fused_Z2], dtype=float)
        true2 = np.array([row.True_X2, row.True_Y2, row.True_Z2], dtype=float)
    return pred1, true1, pred2, true2


def render_case(anatomy, row, out_stem):
    lungs = anatomy["lungs"].copy()
    pred1, true1, pred2, true2 = source_arrays(row)

    extent = np.max(lungs.points.max(axis=0) - lungs.points.min(axis=0))
    sigma = extent * 0.08
    d1 = np.linalg.norm(lungs.points - pred1, axis=1)
    field = np.exp(-(d1**2) / (2 * sigma**2))
    if pred2 is not None:
        d2 = np.linalg.norm(lungs.points - pred2, axis=1)
        field = np.maximum(field, np.exp(-(d2**2) / (2 * sigma**2)))
    field = field / (field.max() + 1e-12)
    lungs.point_data["Acoustic Field"] = field

    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    plotter.set_background("white")
    plotter.add_mesh(
        lungs,
        scalars="Acoustic Field",
        cmap="jet",
        opacity=0.88,
        lighting=True,
        smooth_shading=True,
        clim=(0, 1),
        scalar_bar_args={"title": "Acoustic Field"},
    )
    plotter.add_mesh(anatomy["ribs"], color="white", opacity=0.06, smooth_shading=True)
    plotter.add_mesh(anatomy["torso"], color="aliceblue", opacity=0.025, smooth_shading=True)

    def add_true_marker(point, color, label=None):
        marker = pv.Sphere(radius=0.42, center=point, theta_resolution=28, phi_resolution=18)
        kwargs = {"label": label} if label else {}
        plotter.add_mesh(marker, color=color, smooth_shading=True, **kwargs)

    def add_pred_marker(point, color, label=None):
        marker = pv.Cone(center=point, direction=(0, 0, 1), height=1.15, radius=0.48, resolution=32)
        kwargs = {"label": label} if label else {}
        plotter.add_mesh(marker, color=color, smooth_shading=True, **kwargs)

    add_true_marker(true1, "limegreen", "Source: sphere")
    add_pred_marker(pred1, "black", "Prediction: cone")
    plotter.add_lines(np.vstack([true1, pred1]), color="black", width=2)
    err1 = np.linalg.norm(pred1 - true1)

    title = f"{row.Scenario} | fused err1={err1:.2f} cm"
    if pred2 is not None and true2 is not None:
        add_true_marker(true2, "limegreen")
        add_pred_marker(pred2, "black")
        plotter.add_lines(np.vstack([true2, pred2]), color="black", width=2)
        err2 = np.linalg.norm(pred2 - true2)
        title += f", err2={err2:.2f} cm"

    title += " | best display case"
    plotter.add_text(title, position="upper_left", font_size=10, color="black")
    plotter.add_legend(face=None, bcolor=None)
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.25)

    png_path = out_stem.with_suffix(".png")
    html_path = out_stem.with_suffix(".html")
    plotter.screenshot(str(png_path))
    plotter.export_html(str(html_path))
    plotter.close()
    return png_path, html_path


def safe_err_name(err):
    return f"{float(err):.2f}".replace(".", "p")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual-start", type=int, default=1, help="1-based start rank among dual-source cases sorted by fused error.")
    parser.add_argument("--dual-count", type=int, default=5, help="Number of dual-source candidates to export.")
    parser.add_argument("--skip-single", action="store_true", help="Do not regenerate the single-source display case.")
    args = parser.parse_args()

    out_dir = DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(DEFAULT_PRED)
    anatomy = load_anatomy(ROOT / "data" / "mix5.bdf")

    dual_cases = (
        pred[pred["N_sources"] == 2]
        .copy()
        .sort_values("Avg_Fusion_Error_cm")
        .reset_index(drop=True)
        .iloc[args.dual_start - 1 : args.dual_start - 1 + args.dual_count]
    )
    outputs = []
    if not args.skip_single:
        single = pick_representative(pred, 1)
        outputs.append(render_case(anatomy, single, out_dir / "poster_lung_heatmap_single"))
    for rank, row in zip(range(args.dual_start, args.dual_start + len(dual_cases)), dual_cases.itertuples(index=False)):
        err = float(row.Avg_Fusion_Error_cm)
        stem = out_dir / f"poster_lung_heatmap_dual_candidate_{rank:02d}_err_{safe_err_name(err)}cm"
        outputs.append(render_case(anatomy, row, stem))
        if rank == 1:
            outputs.append(render_case(anatomy, row, out_dir / "poster_lung_heatmap_dual"))
    for png_path, html_path in outputs:
        print(f"png:  {png_path}")
        print(f"html: {html_path}")


if __name__ == "__main__":
    main()
