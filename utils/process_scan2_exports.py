from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.process_separate_exports import process_double, process_single, signal_quality


DATA_DIR = Path("4cm/scan2")
OUTPUT_DIR = DATA_DIR / "processed"

SINGLE_OUTPUT = OUTPUT_DIR / "Clean_scan2_single.csv"
DUAL_OUTPUT = OUTPUT_DIR / "Clean_scan2_dual.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "summary_scan2.csv"

BASE_SINGLE = Path("4cm/Clean_4cm_crackle_single.csv")
BASE_DUAL = Path("4cm/Clean_4cm_crackle_dual.csv")
COMBINED_SINGLE_OUTPUT = OUTPUT_DIR / "Clean_4cm_crackle_single_with_scan2.csv"
COMBINED_DUAL_OUTPUT = OUTPUT_DIR / "Clean_4cm_crackle_dual_with_scan2.csv"


def _process_many(files, processor, output):
    frames = []
    tmp_dir = OUTPUT_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(files, start=1):
        tmp = tmp_dir / f"_tmp_{output.stem}_{index}.csv"
        frames.append(processor(path, tmp))
    merged = pd.concat(frames, ignore_index=True).drop_duplicates()
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    return merged


def _quality_row(name, clean_csv, is_double):
    quality = signal_quality(clean_csv, is_double=is_double)
    group_cols = ["Source_X", "Source_Y", "Source_Z"]
    if is_double:
        group_cols += ["Source_X2", "Source_Y2", "Source_Z2"]
    return {
        "dataset": name,
        "clean_csv": str(clean_csv),
        "long_rows": int(pd.read_csv(clean_csv).shape[0]),
        "freq_cases": int(len(quality)),
        "unique_cases": int(len(quality[group_cols].drop_duplicates())),
        "zero_cases": int((~quality["nonzero"]).sum()),
        "frequencies": " ".join(str(float(x)) for x in sorted(quality["Frequency"].unique())),
    }


def _combine_with_base(base_csv, scan2_csv, output_csv):
    if not Path(base_csv).exists():
        return None
    merged = pd.concat([pd.read_csv(base_csv), pd.read_csv(scan2_csv)], ignore_index=True).drop_duplicates()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    return merged


def main():
    single_files = sorted(DATA_DIR.glob("part*.csv"))
    dual_files = sorted(DATA_DIR.glob("dual*.csv"))
    if not single_files:
        raise FileNotFoundError(f"No part*.csv files found in {DATA_DIR}")
    if not dual_files:
        raise FileNotFoundError(f"No dual*.csv files found in {DATA_DIR}")

    print("single files:")
    for path in single_files:
        print(f"  {path}")
    _process_many(single_files, process_single, SINGLE_OUTPUT)

    print("dual files:")
    for path in dual_files:
        print(f"  {path}")
    _process_many(dual_files, process_double, DUAL_OUTPUT)

    rows = [
        _quality_row("scan2_single", SINGLE_OUTPUT, is_double=False),
        _quality_row("scan2_dual", DUAL_OUTPUT, is_double=True),
    ]
    if _combine_with_base(BASE_SINGLE, SINGLE_OUTPUT, COMBINED_SINGLE_OUTPUT) is not None:
        rows.append(_quality_row("combined_single", COMBINED_SINGLE_OUTPUT, is_double=False))
    if _combine_with_base(BASE_DUAL, DUAL_OUTPUT, COMBINED_DUAL_OUTPUT) is not None:
        rows.append(_quality_row("combined_dual", COMBINED_DUAL_OUTPUT, is_double=True))
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUTPUT, index=False)
    print("summary:")
    print(summary.to_string(index=False))
    print(f"single_output: {SINGLE_OUTPUT}")
    print(f"dual_output: {DUAL_OUTPUT}")
    if COMBINED_SINGLE_OUTPUT.exists():
        print(f"combined_single_output: {COMBINED_SINGLE_OUTPUT}")
    if COMBINED_DUAL_OUTPUT.exists():
        print(f"combined_dual_output: {COMBINED_DUAL_OUTPUT}")
    print(f"summary_csv: {SUMMARY_OUTPUT}")


if __name__ == "__main__":
    main()
