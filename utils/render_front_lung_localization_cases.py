from __future__ import annotations

import argparse
import csv
from pathlib import Path

import meshio
import numpy as np
import pandas as pd
import pyvista as pv
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRED = (
    ROOT
    / "outputs_v2"
    / "domain_randomization"
    / "domain_randomized_no_time"
    / "frequency_fused_predictions.csv"
)
DEFAULT_OUT = ROOT / "outputs_v2" / "latex_manuscript" / "figures" / "front_lung_cases"


def build_polydata(points: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(points, cells)


def load_anatomy(bdf_path: Path) -> dict[str, pv.PolyData]:
    mesh = meshio.read(bdf_path)
    tri_idx = next(i for i, cell in enumerate(mesh.cells) if cell.type == "triangle")
    faces = mesh.cells[tri_idx].data
    refs = mesh.cell_data["nastran:ref"][tri_idx]
    return {
        "torso": build_polydata(mesh.points, faces[refs == 1]),
        "lungs": build_polydata(mesh.points, faces[refs == 2]),
        "ribs": build_polydata(mesh.points, faces[refs == 3]),
    }


def point(row: pd.Series, prefix: str, index: int) -> np.ndarray:
    return np.array(
        [row[f"{prefix}_X{index}"], row[f"{prefix}_Y{index}"], row[f"{prefix}_Z{index}"]],
        dtype=float,
    )


def select_cases(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n_sources in (1, 2):
        subset = df[df["N_sources"] == n_sources].sort_values("Avg_Fusion_Error_cm").reset_index(drop=True)
        if len(subset) <= 3:
            rows.append(subset)
            continue
        idx = np.linspace(0, len(subset) - 1, 3).round().astype(int)
        rows.append(subset.iloc[idx])
    return pd.concat(rows, ignore_index=True)


def parse_one_based_indices(text: str) -> list[int]:
    indices: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        indices.append(int(item))
    return indices


def add_marker_legend(plotter: pv.Plotter) -> None:
    plotter.add_legend(
        labels=[
            ["True source: sphere", "#21A65B"],
            ["Prediction: cone", "#202020"],
        ],
        bcolor="white",
        border=True,
        size=(0.22, 0.12),
        loc="upper right",
    )


def render_case(
    anatomy: dict[str, pv.PolyData],
    row: pd.Series,
    out_stem: Path,
    paper_panel: bool = False,
) -> dict[str, str | float | int]:
    lungs = anatomy["lungs"].copy()
    ribs = anatomy["ribs"]
    torso = anatomy["torso"]
    n_sources = int(row["N_sources"])
    true_points = [point(row, "True", 1)]
    pred_points = [point(row, "Fused", 1)]
    if n_sources == 2:
        true_points.append(point(row, "True", 2))
        pred_points.append(point(row, "Fused", 2))

    extent = np.max(np.ptp(lungs.points, axis=0))
    sigma = extent * 0.075
    field = np.zeros(len(lungs.points), dtype=float)
    for pred in pred_points:
        distance = np.linalg.norm(lungs.points - pred, axis=1)
        field = np.maximum(field, np.exp(-(distance**2) / (2 * sigma**2)))
    field /= field.max() + 1e-12
    lungs["Predicted field"] = field

    plotter = pv.Plotter(off_screen=True, window_size=(3600, 3120) if paper_panel else (1800, 1500))
    plotter.set_background("white")
    mesh_kwargs = {
        "scalars": "Predicted field",
        "cmap": "turbo",
        "clim": (0, 1),
        "opacity": 0.68 if paper_panel else 0.86,
        "smooth_shading": True,
    }
    if paper_panel:
        mesh_kwargs["show_scalar_bar"] = False
    else:
        mesh_kwargs["scalar_bar_args"] = {
            "title": "Normalized field",
            "vertical": True,
            "position_x": 0.84,
            "position_y": 0.22,
            "width": 0.045,
            "height": 0.48,
            "title_font_size": 15,
            "label_font_size": 13,
        }
    plotter.add_mesh(lungs, **mesh_kwargs)
    plotter.add_mesh(ribs, color="white", opacity=0.12 if paper_panel else 0.10, smooth_shading=True)
    if not paper_panel:
        plotter.add_mesh(torso, color="lightgray", opacity=0.035, smooth_shading=True)

    for i, (true, pred) in enumerate(zip(true_points, pred_points)):
        plotter.add_mesh(
            pv.Sphere(radius=0.72 if paper_panel else 0.34, center=true, theta_resolution=44, phi_resolution=28),
            color="#21A65B",
            smooth_shading=True,
        )
        plotter.add_mesh(
            pv.Cone(
                center=pred,
                direction=(0, 0, 1),
                height=1.55 if paper_panel else 0.86,
                radius=0.58 if paper_panel else 0.34,
                resolution=44,
            ),
            color="#C45116" if paper_panel else "#202020",
            smooth_shading=True,
        )
        plotter.add_lines(np.vstack([true, pred]), color="#202020", width=6 if paper_panel else 3)

    if not paper_panel:
        add_marker_legend(plotter)
        title = f"{row['Scenario']} | fused mean error={row['Avg_Fusion_Error_cm']:.2f} cm"
        plotter.add_text(title, position="upper_left", font_size=11, color="black")

    center = lungs.center
    bounds = np.array(lungs.bounds)
    span = max(bounds[1] - bounds[0], bounds[5] - bounds[4])
    distance = span * 4.0
    plotter.camera.position = (center[0], bounds[3] + distance, center[2])
    plotter.camera.focal_point = center
    plotter.camera.up = (0, 0, 1)
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = span * (0.31 if paper_panel else 0.55)
    plotter.enable_parallel_projection()

    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    html_path = out_stem.with_suffix(".html")
    plotter.screenshot(str(png_path), transparent_background=False)
    plotter.export_html(str(html_path))
    plotter.close()

    img = Image.open(png_path).convert("RGB")
    if paper_panel:
        arr = np.asarray(img)
        # Trim the white render canvas while keeping enough air for the rib cage.
        mask = np.any(arr < 248, axis=2)
        ys, xs = np.where(mask)
        if len(xs) and len(ys):
            pad = 55
            left = max(int(xs.min()) - pad, 0)
            right = min(int(xs.max()) + pad, img.width)
            top = max(int(ys.min()) - pad, 0)
            bottom = min(int(ys.max()) + pad, img.height)
            img = img.crop((left, top, right, bottom))
            img.save(png_path)
    img.save(pdf_path, "PDF", resolution=300.0)
    return {
        "stem": out_stem.name,
        "png": str(png_path),
        "pdf": str(pdf_path),
        "html": str(html_path),
        "scenario": str(row["Scenario"]),
        "n_sources": n_sources,
        "avg_fusion_error_cm": float(row["Avg_Fusion_Error_cm"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(DEFAULT_PRED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--all", action="store_true", help="Render all test scenes instead of three single and three dual representatives.")
    parser.add_argument(
        "--global-indices",
        default="",
        help="Comma-separated one-based row indices in the prediction CSV. Preserves the requested order.",
    )
    parser.add_argument(
        "--html-ranks",
        default="",
        help="Comma-separated one-based ranks matching utils/export_domain_randomization_lung_html.py sorting.",
    )
    parser.add_argument("--paper-panels", action="store_true", help="Render close, annotation-free panels for manuscript composites.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.predictions)
    if args.global_indices:
        idx = parse_one_based_indices(args.global_indices)
        bad = [i for i in idx if i < 1 or i > len(df)]
        if bad:
            raise ValueError(f"global indices out of range: {bad}; table has {len(df)} rows")
        cases = df.iloc[[i - 1 for i in idx]].reset_index(drop=True)
    elif args.html_ranks:
        ranked = df.sort_values(["N_sources", "Avg_Fusion_Error_cm"]).reset_index(drop=True)
        idx = parse_one_based_indices(args.html_ranks)
        bad = [i for i in idx if i < 1 or i > len(ranked)]
        if bad:
            raise ValueError(f"HTML ranks out of range: {bad}; table has {len(ranked)} ranked cases")
        cases = ranked.iloc[[i - 1 for i in idx]].reset_index(drop=True)
    elif args.all:
        cases = df.sort_values(["N_sources", "Avg_Fusion_Error_cm"]).reset_index(drop=True)
    else:
        cases = select_cases(df)
    anatomy = load_anatomy(ROOT / "data" / "mix5.bdf")

    manifest = []
    counters = {1: 0, 2: 0}
    for _, row in cases.iterrows():
        n_sources = int(row["N_sources"])
        counters[n_sources] += 1
        kind = "single" if n_sources == 1 else "dual"
        stem = out_dir / f"{kind}_front_{counters[n_sources]:02d}"
        print(f"rendering {stem.name}: {row['Scenario']}", flush=True)
        manifest.append(render_case(anatomy, row, stem, paper_panel=args.paper_panels))

    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"wrote {len(manifest)} front-view cases to {out_dir}")


if __name__ == "__main__":
    main()
