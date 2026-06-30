import argparse
from pathlib import Path

import meshio
import numpy as np
import pandas as pd
import pyvista as pv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRED = (
    ROOT
    / "outputs_v2"
    / "domain_randomization"
    / "domain_randomized_no_time"
    / "frequency_fused_predictions.csv"
)
DEFAULT_OUT = (
    ROOT
    / "outputs_v2"
    / "domain_randomization"
    / "lung_localization_html"
)


def build_polydata(points, faces):
    return pv.PolyData(
        points, np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    )


def load_anatomy(path):
    mesh = meshio.read(path)
    tri_idx = next(i for i, cell in enumerate(mesh.cells) if cell.type == "triangle")
    faces = mesh.cells[tri_idx].data
    refs = mesh.cell_data["nastran:ref"][tri_idx]
    return {
        "torso": build_polydata(mesh.points, faces[refs == 1]),
        "lungs": build_polydata(mesh.points, faces[refs == 2]),
        "ribs": build_polydata(mesh.points, faces[refs == 3]),
    }


def points_from_row(row):
    true = [np.array([row.True_X1, row.True_Y1, row.True_Z1])]
    pred = [np.array([row.Fused_X1, row.Fused_Y1, row.Fused_Z1])]
    if int(row.N_sources) == 2:
        true.append(np.array([row.True_X2, row.True_Y2, row.True_Z2]))
        pred.append(np.array([row.Fused_X2, row.Fused_Y2, row.Fused_Z2]))
    return true, pred


def safe_name(text):
    return "".join(ch if ch.isalnum() else "_" for ch in str(text)).strip("_")


def render(anatomy, row, output):
    lungs = anatomy["lungs"].copy()
    true, pred = points_from_row(row)
    extent = np.max(np.ptp(lungs.points, axis=0))
    sigma = extent * 0.075
    field = np.zeros(len(lungs.points))
    for point in pred:
        distance = np.linalg.norm(lungs.points - point, axis=1)
        field = np.maximum(field, np.exp(-(distance**2) / (2 * sigma**2)))
    field /= field.max() + 1e-12
    lungs["Predicted acoustic field"] = field

    plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
    plotter.set_background("white")
    plotter.add_mesh(
        lungs,
        scalars="Predicted acoustic field",
        cmap="turbo",
        clim=(0, 1),
        opacity=0.82,
        smooth_shading=True,
        scalar_bar_args={"title": "Normalized field"},
    )
    plotter.add_mesh(anatomy["ribs"], color="white", opacity=0.08)
    plotter.add_mesh(anatomy["torso"], color="lightgray", opacity=0.025)
    for index, (target, estimate) in enumerate(zip(true, pred)):
        plotter.add_mesh(
            pv.Sphere(radius=0.28, center=target),
            color="#22A447",
            smooth_shading=True,
            label="True source: sphere" if index == 0 else None,
        )
        plotter.add_mesh(
            pv.Cone(center=estimate, direction=(0, 0, 1), height=0.75, radius=0.30),
            color="#222222",
            smooth_shading=True,
            label="Prediction: cone" if index == 0 else None,
        )
        plotter.add_lines(np.vstack([target, estimate]), color="#333333", width=2)
    plotter.add_legend(bcolor="white", face="rectangle")
    plotter.add_text(
        f"{row.Scenario}\nN={int(row.N_sources)}, fused mean error={row.Avg_Fusion_Error_cm:.2f} cm",
        position="upper_left",
        font_size=11,
        color="black",
    )
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.25)
    plotter.export_html(output)
    plotter.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(DEFAULT_PRED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.predictions).sort_values(
        ["N_sources", "Avg_Fusion_Error_cm"]
    )
    anatomy = load_anatomy(ROOT / "data" / "mix5.bdf")
    manifest = []
    for rank, row in enumerate(predictions.itertuples(index=False), start=1):
        kind = "single" if int(row.N_sources) == 1 else "dual"
        filename = f"{rank:02d}_{kind}_{safe_name(row.Scenario)}.html"
        render(anatomy, row, output / filename)
        manifest.append(
            {
                "file": filename,
                "scenario": row.Scenario,
                "n_sources": int(row.N_sources),
                "fused_error_cm": float(row.Avg_Fusion_Error_cm),
            }
        )
        print(filename, flush=True)
    pd.DataFrame(manifest).to_csv(output / "manifest.csv", index=False)
    print(f"Exported {len(manifest)} HTML cases to {output}")


if __name__ == "__main__":
    main()
