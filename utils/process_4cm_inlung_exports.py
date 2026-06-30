from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.process_separate_exports import process_double, process_single, signal_quality


DATA_DIR = Path("data/4cm_inlung")
OUTPUT_DIR = DATA_DIR / "processed"

SINGLE_OUTPUT = Path("data/Clean_4cm_crackle_single.csv")
DUAL_OUTPUT = Path("data/Clean_4cm_crackle_dual.csv")
TEST_SINGLE_OUTPUT = Path("data/Clean_4cm_crackle_test_single.csv")


def _process_many(files, processor, output):
    frames = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(files, start=1):
        tmp = OUTPUT_DIR / f"_tmp_{output.stem}_{index}.csv"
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
        "frequencies": " ".join(str(x) for x in sorted(quality["Frequency"].unique())),
    }


def main():
    single_files = sorted(DATA_DIR.glob("single*.csv"))
    dual_files = sorted(DATA_DIR.glob("dual*.csv"))
    test_files = sorted(DATA_DIR.glob("test_*.csv"))
    if not single_files:
        raise FileNotFoundError(f"No single*.csv files found in {DATA_DIR}")
    if not dual_files:
        raise FileNotFoundError(f"No dual*.csv files found in {DATA_DIR}")
    if not test_files:
        raise FileNotFoundError(f"No test_*.csv files found in {DATA_DIR}")

    print("single files:")
    for path in single_files:
        print(f"  {path}")
    _process_many(single_files, process_single, SINGLE_OUTPUT)

    print("dual files:")
    for path in dual_files:
        print(f"  {path}")
    _process_many(dual_files, process_double, DUAL_OUTPUT)

    print("test single files:")
    for path in test_files:
        print(f"  {path}")
    _process_many(test_files, process_single, TEST_SINGLE_OUTPUT)

    summary = pd.DataFrame(
        [
            _quality_row("train_single", SINGLE_OUTPUT, is_double=False),
            _quality_row("train_dual", DUAL_OUTPUT, is_double=True),
            _quality_row("test_single", TEST_SINGLE_OUTPUT, is_double=False),
        ]
    )
    summary_path = OUTPUT_DIR / "summary_4cm_crackle.csv"
    summary.to_csv(summary_path, index=False)
    print("summary:")
    print(summary.to_string(index=False))
    print(f"summary_csv: {summary_path}")


if __name__ == "__main__":
    main()
