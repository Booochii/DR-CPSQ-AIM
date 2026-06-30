import re
from pathlib import Path

import pandas as pd


META_COLUMNS = {
    "x0": "Source_X",
    "y0": "Source_Y",
    "z0": "Source_Z",
    "x1": "Source_X2",
    "y1": "Source_Y2",
    "z1": "Source_Z2",
    "freq": "Frequency",
}


def _find_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            lowered = line.lower()
            if "x0" in lowered and "freq" in lowered:
                return i
    raise ValueError(f"Could not find COMSOL header row in {path}")


def _sensor_coord(column_name: str):
    match = re.search(r"\(([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\)", column_name)
    if not match:
        raise ValueError(f"Could not parse sensor coordinate from column: {column_name}")
    return tuple(float(match.group(i)) for i in range(1, 4))


def process_final_origin(
    input_csv="data/final_origindata.csv",
    single_output="data/Clean_final_single.csv",
    double_output="data/Clean_final_double.csv",
):
    """Convert the mixed COMSOL wide table into V2 long-format CSV files.

    The final COMSOL export contains 48 columns for each acoustic feature in this
    order: Real, Imag, Abs, Phase, followed by repeated parameter probe columns.
    Only the first four 48-column blocks are used as model features.
    """

    input_path = Path(input_csv)
    header_row = _find_header_row(input_path)
    df = pd.read_csv(input_path, skiprows=header_row)
    df = df.rename(columns={df.columns[0]: df.columns[0].replace("%", "").strip()})

    meta = list(df.columns[:7])
    feature_blocks = {
        "Real": list(df.columns[7 : 7 + 48]),
        "Imag": list(df.columns[7 + 48 : 7 + 96]),
        "Abs": list(df.columns[7 + 96 : 7 + 144]),
        "Phase": list(df.columns[7 + 144 : 7 + 192]),
    }

    sensor_coords = [_sensor_coord(col) for col in feature_blocks["Real"]]
    for feature_name, cols in feature_blocks.items():
        if len(cols) != 48:
            raise ValueError(f"{feature_name} block has {len(cols)} columns, expected 48")
        coords = [_sensor_coord(col) for col in cols]
        if coords != sensor_coords:
            raise ValueError(f"{feature_name} sensor coordinate order does not match Real block")

    rows_single = []
    rows_double = []
    for _, row in df.iterrows():
        src = {
            "Frequency": row[meta[6]],
            "Source_X": row[meta[0]],
            "Source_Y": row[meta[1]],
            "Source_Z": row[meta[2]],
            "Source_X2": row[meta[3]],
            "Source_Y2": row[meta[4]],
            "Source_Z2": row[meta[5]],
        }
        is_single = abs(float(src["Source_X2"])) >= 900
        for sensor_idx, (sx, sy, sz) in enumerate(sensor_coords):
            out_row = {
                "Frequency": src["Frequency"],
                "Source_X": src["Source_X"],
                "Source_Y": src["Source_Y"],
                "Source_Z": src["Source_Z"],
                "Sensor_X": sx,
                "Sensor_Y": sy,
                "Sensor_Z": sz,
                "Real": row[feature_blocks["Real"][sensor_idx]],
                "Imag": row[feature_blocks["Imag"][sensor_idx]],
                "Abs": row[feature_blocks["Abs"][sensor_idx]],
                "Phase": row[feature_blocks["Phase"][sensor_idx]],
            }
            if is_single:
                rows_single.append(out_row)
            else:
                out_row = {
                    **{
                        "Frequency": src["Frequency"],
                        "Source_X": src["Source_X"],
                        "Source_Y": src["Source_Y"],
                        "Source_Z": src["Source_Z"],
                        "Source_X2": src["Source_X2"],
                        "Source_Y2": src["Source_Y2"],
                        "Source_Z2": src["Source_Z2"],
                    },
                    **{k: out_row[k] for k in ["Sensor_X", "Sensor_Y", "Sensor_Z", "Real", "Imag", "Abs", "Phase"]},
                }
                rows_double.append(out_row)

    single_df = pd.DataFrame(rows_single)
    double_df = pd.DataFrame(rows_double)

    Path(single_output).parent.mkdir(parents=True, exist_ok=True)
    single_df.to_csv(single_output, index=False)
    double_df.to_csv(double_output, index=False)

    return {
        "input_rows": len(df),
        "single_long_rows": len(single_df),
        "double_long_rows": len(double_df),
        "single_cases": len(single_df[["Frequency", "Source_X", "Source_Y", "Source_Z"]].drop_duplicates()) if not single_df.empty else 0,
        "double_cases": len(
            double_df[
                ["Frequency", "Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
            ].drop_duplicates()
        )
        if not double_df.empty
        else 0,
        "single_output": single_output,
        "double_output": double_output,
    }


if __name__ == "__main__":
    summary = process_final_origin()
    for key, value in summary.items():
        print(f"{key}: {value}")
