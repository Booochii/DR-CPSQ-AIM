import re
from pathlib import Path

import numpy as np
import pandas as pd


def _find_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            lowered = line.lower()
            if "freq" in lowered and ("x0" in lowered or "x1" in lowered):
                return i
    raise ValueError(f"Could not find COMSOL header row in {path}")


def _sensor_coord(column_name: str):
    match = re.search(r"\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)", column_name)
    if not match:
        raise ValueError(f"Could not parse sensor coordinate from column: {column_name}")
    return tuple(float(match.group(i)) for i in range(1, 4))


def _load_wide(path):
    path = Path(path)
    df = pd.read_csv(path, skiprows=_find_header_row(path))
    df = df.rename(columns={df.columns[0]: df.columns[0].replace("%", "").strip()})
    return df


def _feature_blocks(df, meta_count):
    acoustic_start = meta_count
    names = ["Real", "Imag", "Abs", "Phase"]
    blocks = {}
    for i, name in enumerate(names):
        start = acoustic_start + 48 * i
        blocks[name] = list(df.columns[start : start + 48])
        if len(blocks[name]) != 48:
            raise ValueError(f"{name} block has {len(blocks[name])} columns, expected 48")

    coords = [_sensor_coord(col) for col in blocks["Real"]]
    for name in names[1:]:
        if [_sensor_coord(col) for col in blocks[name]] != coords:
            raise ValueError(f"{name} sensor order does not match Real block")
    return coords, blocks


def _append_sensor_rows(out_rows, base, row, sensor_coords, blocks):
    for idx, (sx, sy, sz) in enumerate(sensor_coords):
        out_rows.append(
            {
                **base,
                "Sensor_X": sx,
                "Sensor_Y": sy,
                "Sensor_Z": sz,
                "Real": row[blocks["Real"][idx]],
                "Imag": row[blocks["Imag"][idx]],
                "Abs": row[blocks["Abs"][idx]],
                "Phase": row[blocks["Phase"][idx]],
            }
        )


def process_single(single_input="final_single.csv", output="data/Clean_final_single.csv"):
    df = _load_wide(single_input)
    meta = list(df.columns[:4])
    sensor_coords, blocks = _feature_blocks(df, meta_count=4)
    rows = []
    for _, row in df.iterrows():
        base = {
            "Frequency": row[meta[3]],
            "Source_X": row[meta[0]],
            "Source_Y": row[meta[1]],
            "Source_Z": row[meta[2]],
        }
        _append_sensor_rows(rows, base, row, sensor_coords, blocks)
    out = pd.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    return out


def process_double(double_input="final_double.csv", output="data/Clean_final_double.csv"):
    df = _load_wide(double_input)
    meta = list(df.columns[:7])
    sensor_coords, blocks = _feature_blocks(df, meta_count=7)
    rows = []
    for _, row in df.iterrows():
        base = {
            "Frequency": row[meta[6]],
            "Source_X": row[meta[0]],
            "Source_Y": row[meta[1]],
            "Source_Z": row[meta[2]],
            "Source_X2": row[meta[3]],
            "Source_Y2": row[meta[4]],
            "Source_Z2": row[meta[5]],
        }
        _append_sensor_rows(rows, base, row, sensor_coords, blocks)
    out = pd.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    return out


def signal_quality(clean_csv, is_double=False):
    df = pd.read_csv(clean_csv)
    group_cols = ["Frequency", "Source_X", "Source_Y", "Source_Z"]
    if is_double:
        group_cols += ["Source_X2", "Source_Y2", "Source_Z2"]
    case = (
        df.groupby(group_cols, sort=False)
        .agg(
            abs_sum=("Abs", "sum"),
            real_abs_sum=("Real", lambda s: np.abs(s).sum()),
            imag_abs_sum=("Imag", lambda s: np.abs(s).sum()),
        )
        .reset_index()
    )
    case["nonzero"] = (case["abs_sum"].abs() > 1e-12) | (
        (case["real_abs_sum"] + case["imag_abs_sum"]).abs() > 1e-12
    )
    return case


def process_all(
    single_input="final_single.csv",
    double_input="final_double.csv",
    single_output="data/Clean_final_single.csv",
    double_output="data/Clean_final_double.csv",
):
    single_df = process_single(single_input, single_output)
    double_df = process_double(double_input, double_output)
    single_quality = signal_quality(single_output, is_double=False)
    double_quality = signal_quality(double_output, is_double=True)
    return {
        "single_long_rows": len(single_df),
        "double_long_rows": len(double_df),
        "single_freq_cases": len(single_quality),
        "double_freq_cases": len(double_quality),
        "single_zero_cases": int((~single_quality["nonzero"]).sum()),
        "double_zero_cases": int((~double_quality["nonzero"]).sum()),
        "single_unique_points": len(single_quality[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates()),
        "double_unique_pairs": len(
            double_quality[
                ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
            ].drop_duplicates()
        ),
    }


if __name__ == "__main__":
    summary = process_all()
    for key, value in summary.items():
        print(f"{key}: {value}")
