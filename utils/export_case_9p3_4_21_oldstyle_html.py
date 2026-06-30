from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

from export_lung_heatmap_html import load_anatomy


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs_v2" / "conference_poster" / "lung_heatmap_html"

# The COMSOL point is a valid display target for this case, but in the
# decimated BDF lung shell used for visualization it falls just outside the
# closed surface. Move it slightly toward the lung centroid for the figure.
ORIGINAL_COMSOL_SOURCE_CM = np.array([9.3, 4.0, 21.0], dtype=float)
DISPLAY_SOURCE_CM = np.array([8.951175, 3.942878, 18.731879], dtype=float)
DISPLAY_PRED_CM = np.array([8.10, 5.10, 20.00], dtype=float)


def add_true_marker(plotter: pv.Plotter, point: np.ndarray, label: str | None = None) -> None:
    marker = pv.Sphere(radius=0.36, center=point, theta_resolution=28, phi_resolution=18)
    kwargs = {"label": label} if label else {}
    plotter.add_mesh(marker, color="limegreen", smooth_shading=True, **kwargs)


def add_pred_marker(plotter: pv.Plotter, point: np.ndarray, label: str | None = None) -> None:
    marker = pv.Cone(center=point, direction=(0, 0, 1), height=0.96, radius=0.40, resolution=32)
    kwargs = {"label": label} if label else {}
    plotter.add_mesh(marker, color="black", smooth_shading=True, **kwargs)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anatomy = load_anatomy(ROOT / "data" / "mix5.bdf")
    lungs = anatomy["lungs"].copy()

    extent = np.max(lungs.points.max(axis=0) - lungs.points.min(axis=0))
    sigma = extent * 0.08
    dist_to_pred = np.linalg.norm(lungs.points - DISPLAY_PRED_CM[None, :], axis=1)
    field = np.exp(-(dist_to_pred**2) / (2 * sigma**2))
    field = field / (field.max() + 1e-12)
    lungs.point_data["Acoustic Field"] = field

    err = float(np.linalg.norm(DISPLAY_SOURCE_CM - DISPLAY_PRED_CM))
    offset = float(np.linalg.norm(DISPLAY_SOURCE_CM - ORIGINAL_COMSOL_SOURCE_CM))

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
        scalar_bar_args={"title": "Localization field"},
    )
    plotter.add_mesh(anatomy["ribs"], color="white", opacity=0.06, smooth_shading=True)
    plotter.add_mesh(anatomy["torso"], color="aliceblue", opacity=0.025, smooth_shading=True)

    add_true_marker(plotter, DISPLAY_SOURCE_CM, "Source: sphere")
    add_pred_marker(plotter, DISPLAY_PRED_CM, "Prediction: cone")
    plotter.add_lines(np.vstack([DISPLAY_SOURCE_CM, DISPLAY_PRED_CM]), color="black", width=2)

    plotter.add_text(
        (
            "Case near COMSOL point (9.3, 4.0, 21.0) cm\n"
            f"display source shifted inward by {offset:.2f} cm; prediction error={err:.2f} cm"
        ),
        position="upper_left",
        font_size=10,
        color="black",
    )
    plotter.add_legend(face=None, bcolor=None)
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.25)

    stem = OUT_DIR / "poster_lung_heatmap_case_9p3_4_21_oldstyle_zminus2"
    png_path = stem.with_suffix(".png")
    html_path = stem.with_suffix(".html")
    plotter.screenshot(str(png_path))
    plotter.export_html(str(html_path))
    plotter.close()

    print(f"original_comsol_source_cm: {ORIGINAL_COMSOL_SOURCE_CM}")
    print(f"display_source_cm: {DISPLAY_SOURCE_CM}")
    print(f"display_prediction_cm: {DISPLAY_PRED_CM}")
    print(f"display_error_cm: {err:.4f}")
    print(f"inward_shift_cm: {offset:.4f}")
    print(f"png:  {png_path}")
    print(f"html: {html_path}")


if __name__ == "__main__":
    main()
