import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _case_columns(is_double):
    cols = ["Source_X", "Source_Y", "Source_Z"]
    if is_double:
        cols += ["Source_X2", "Source_Y2", "Source_Z2"]
    return cols


def _frequency_weights(freqs):
    freqs = np.asarray(freqs, dtype=float)
    if len(freqs) == 1:
        return np.ones_like(freqs)
    edges = np.empty(len(freqs) + 1, dtype=float)
    edges[1:-1] = 0.5 * (freqs[:-1] + freqs[1:])
    edges[0] = freqs[0] - 0.5 * (freqs[1] - freqs[0])
    edges[-1] = freqs[-1] + 0.5 * (freqs[-1] - freqs[-2])
    widths = np.maximum(np.diff(edges), 1.0)
    return widths / widths.sum()


def _scenario_name(row, is_double):
    if not is_double:
        return f"Single ({row.Source_X:g},{row.Source_Y:g},{row.Source_Z:g})"
    return (
        f"Double ({row.Source_X:g},{row.Source_Y:g},{row.Source_Z:g})+"
        f"({row.Source_X2:g},{row.Source_Y2:g},{row.Source_Z2:g})"
    )


def _load_cases(path, is_double):
    df = pd.read_csv(path)
    case_cols = _case_columns(is_double)
    sensor_cols = ["Sensor_X", "Sensor_Y", "Sensor_Z"]
    sensor_sort_cols = ["Sensor_Z", "Sensor_Y", "Sensor_X"]
    sensor_coords = (
        df[sensor_cols]
        .drop_duplicates()
        .sort_values(sensor_sort_cols)
        .reset_index(drop=True)
        .to_numpy(dtype=float)
    )
    if sensor_coords.shape[0] != 48:
        raise ValueError(f"{path} has {sensor_coords.shape[0]} sensors, expected 48")

    cases = []
    for key, group in df.groupby(case_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        meta = dict(zip(case_cols, key))
        freqs = np.array(sorted(group["Frequency"].unique()), dtype=float)
        response = np.zeros((len(freqs), 48), dtype=np.complex64)
        for fi, freq in enumerate(freqs):
            fg = group[group["Frequency"] == freq]
            fg = fg.sort_values(sensor_sort_cols).reset_index(drop=True)
            response[fi] = fg["Real"].to_numpy(dtype=float) + 1j * fg["Imag"].to_numpy(dtype=float)
        row = pd.Series(meta)
        cases.append(
            {
                "meta": meta,
                "scenario": _scenario_name(row, is_double),
                "freqs": freqs,
                "response": response,
                "is_double": is_double,
            }
        )
    return cases, sensor_coords


def synthesize_case(case, t, event_times, sigma_s, event_jitter_s=0.0, seed=0):
    rng = np.random.default_rng(seed)
    freqs = case["freqs"]
    response = case["response"]
    weights = _frequency_weights(freqs)
    signal = np.zeros((response.shape[1], len(t)), dtype=np.float32)
    events = np.asarray(event_times, dtype=float)
    if event_jitter_s > 0:
        events = events + rng.normal(0.0, event_jitter_s, size=len(events))

    for event_t in events:
        tau = t - event_t
        envelope = np.exp(-0.5 * (tau / sigma_s) ** 2).astype(np.float32)
        oscillation = np.exp(2j * np.pi * freqs[:, None] * tau[None, :])
        # response: frequency x sensor; oscillation: frequency x time.
        burst = np.real((response * weights[:, None]).T @ oscillation).astype(np.float32)
        signal += burst * envelope[None, :]
    return signal


def main():
    parser = argparse.ArgumentParser(description="Synthesize time-domain crackle sensor waveforms from COMSOL frequency responses.")
    parser.add_argument("--output-dir", default="outputs_v2/time_domain_4cm")
    parser.add_argument("--fs", type=int, default=8000)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--events", default="0.45,0.62,0.78,0.94")
    parser.add_argument("--sigma-ms", type=float, default=8.0)
    parser.add_argument("--event-jitter-ms", type=float, default=6.0)
    parser.add_argument("--max-scenarios-per-dataset", type=int, default=6, help="Use 0 to synthesize every scenario.")
    parser.add_argument("--single-csv", default="4cm/Clean_4cm_crackle_single.csv")
    parser.add_argument("--dual-csv", default="4cm/Clean_4cm_crackle_dual.csv")
    parser.add_argument("--test-single-csv", default="4cm/Clean_4cm_crackle_test_single.csv")
    args = parser.parse_args()

    inputs = {
        "train_single": (args.single_csv, False),
        "train_dual": (args.dual_csv, True),
        "test_single": (args.test_single_csv, False),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.0, args.duration, 1.0 / args.fs, dtype=np.float32)
    event_times = [float(x) for x in args.events.split(",") if x.strip()]
    sigma_s = args.sigma_ms / 1000.0
    jitter_s = args.event_jitter_ms / 1000.0

    all_signals = []
    metadata = []
    sensor_coords_ref = None
    case_index = 0

    for dataset_name, (path, is_double) in inputs.items():
        cases, sensor_coords = _load_cases(path, is_double)
        if sensor_coords_ref is None:
            sensor_coords_ref = sensor_coords
        elif not np.allclose(sensor_coords_ref, sensor_coords):
            raise ValueError(f"Sensor coordinate order mismatch in {path}")
        if args.max_scenarios_per_dataset > 0:
            cases = cases[: args.max_scenarios_per_dataset]
        for local_index, case in enumerate(cases):
            signal = synthesize_case(
                case,
                t,
                event_times=event_times,
                sigma_s=sigma_s,
                event_jitter_s=jitter_s,
                seed=case_index + 20260519,
            )
            all_signals.append(signal)
            row = {
                "case_index": case_index,
                "dataset": dataset_name,
                "scenario": case["scenario"],
                "n_sources": 2 if case["is_double"] else 1,
                "n_freqs": len(case["freqs"]),
                "frequencies": " ".join(str(float(f)) for f in case["freqs"]),
                "event_times_s": " ".join(f"{x:.4f}" for x in event_times),
                "fs": args.fs,
                "duration_s": args.duration,
                "sigma_ms": args.sigma_ms,
            }
            row.update(case["meta"])
            metadata.append(row)
            case_index += 1

    signals = np.stack(all_signals, axis=0) if all_signals else np.empty((0, 48, len(t)), dtype=np.float32)
    metadata_df = pd.DataFrame(metadata)
    metadata_path = output_dir / "metadata.csv"
    npz_path = output_dir / "crackle_time_waveforms_preview.npz"
    metadata_df.to_csv(metadata_path, index=False)
    np.savez_compressed(npz_path, signals=signals, time=t, sensor_coords=sensor_coords_ref)

    print(f"waveform_cases: {signals.shape[0]}")
    print(f"signals_shape: {signals.shape}")
    print(f"fs: {args.fs}")
    print(f"duration_s: {args.duration}")
    print(f"metadata_csv: {metadata_path}")
    print(f"waveforms_npz: {npz_path}")


if __name__ == "__main__":
    main()
