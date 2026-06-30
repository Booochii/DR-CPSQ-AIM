from __future__ import annotations

import csv
from pathlib import Path


def _find_header(lines: list[str]) -> int:
    for idx, line in enumerate(lines):
        lowered = line.lower()
        if "freq" in lowered and "x0" in lowered:
            return idx
    raise ValueError("Could not find COMSOL table header")


def _read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = _find_header(text)
    table_text = "\n".join(text[header_idx:])
    rows = list(csv.reader(table_text.splitlines()))
    if not rows:
        raise ValueError(f"No CSV rows found in {path}")
    header = rows[0]
    if header and header[0].startswith("%"):
        header[0] = header[0].lstrip("%").strip()
    data = [row for row in rows[1:] if row and any(cell.strip() for cell in row)]
    return header, data


def merge_tables(inputs: list[Path], output: Path) -> dict[str, int]:
    merged_header: list[str] | None = None
    merged_rows: list[list[str]] = []
    expected_cols = None

    for path in inputs:
        header, data = _read_table(path)
        if expected_cols is None:
            expected_cols = len(header)
            merged_header = header
        elif len(header) != expected_cols:
            raise ValueError(
                f"Column count mismatch in {path}: got {len(header)}, expected {expected_cols}"
            )

        for row in data:
            if len(row) != expected_cols:
                raise ValueError(
                    f"Data column count mismatch in {path}: got {len(row)}, expected {expected_cols}"
                )
            merged_rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(merged_header)
        writer.writerows(merged_rows)

    return {"rows": len(merged_rows), "columns": expected_cols or 0}


def main() -> None:
    root = Path(r"E:\BaiduNetdiskDownload")
    workspace = Path(r"E:\desktop\sound_vest")
    single_inputs = [
        root / "24_single.csv",
        root / "2_single.csv",
        root / "single_extra_4.csv",
    ]
    dual_inputs = [
        root / "12_dual_part1.csv",
        root / "12_dual_part2.csv",
    ]

    single_out = workspace / "data" / "porous_single_30.csv"
    dual_out = workspace / "data" / "porous_dual_24.csv"
    single_summary = merge_tables(single_inputs, single_out)
    dual_summary = merge_tables(dual_inputs, dual_out)

    print(f"single_output={single_out}")
    print(f"single_rows={single_summary['rows']}")
    print(f"single_columns={single_summary['columns']}")
    print(f"dual_output={dual_out}")
    print(f"dual_rows={dual_summary['rows']}")
    print(f"dual_columns={dual_summary['columns']}")


if __name__ == "__main__":
    main()
