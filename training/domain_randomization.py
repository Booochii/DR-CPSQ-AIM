import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DomainRandomizationConfig:
    probability: float = 0.90
    source_log_gain_std: float = 0.65
    source_log_gain_limit: float = 1.386294
    spectral_tilt_std: float = 0.35
    global_phase_max_deg: float = 180.0
    sensor_gain_std: float = 0.10
    sensor_phase_std_deg: float = 8.0
    snr_db_min: float = 15.0
    snr_db_max: float = 40.0
    dropout_probability: float = 0.25
    dropout_max_sensors: int = 2
    time_noise_std: float = 0.01

    def to_dict(self):
        return asdict(self)


def _env_float(name, default):
    return float(os.environ.get(name, str(default)))


def _env_int(name, default):
    return int(os.environ.get(name, str(default)))


def config_from_env():
    return DomainRandomizationConfig(
        probability=_env_float("DR_PROBABILITY", 0.90),
        source_log_gain_std=_env_float("DR_SOURCE_LOG_GAIN_STD", 0.65),
        source_log_gain_limit=_env_float("DR_SOURCE_LOG_GAIN_LIMIT", 1.386294),
        spectral_tilt_std=_env_float("DR_SPECTRAL_TILT_STD", 0.35),
        global_phase_max_deg=_env_float("DR_GLOBAL_PHASE_MAX_DEG", 180.0),
        sensor_gain_std=_env_float("DR_SENSOR_GAIN_STD", 0.10),
        sensor_phase_std_deg=_env_float("DR_SENSOR_PHASE_STD_DEG", 8.0),
        snr_db_min=_env_float("DR_SNR_DB_MIN", 15.0),
        snr_db_max=_env_float("DR_SNR_DB_MAX", 40.0),
        dropout_probability=_env_float("DR_DROPOUT_PROBABILITY", 0.25),
        dropout_max_sensors=_env_int("DR_DROPOUT_MAX_SENSORS", 2),
        time_noise_std=_env_float("DR_TIME_NOISE_STD", 0.01),
    )


def _normalize_and_standardize(x, scaler_mean, scaler_scale):
    x = x.astype(np.float32, copy=True)
    amp = np.maximum(np.abs(x[:, 5]), 1e-12)
    sample_scale = max(float(np.median(amp)), 1e-12)
    x[:, 3] = x[:, 3] / sample_scale
    x[:, 4] = x[:, 4] / sample_scale
    x[:, 5] = np.log(amp / sample_scale + 1e-6)
    x[:, 6] = np.arctan2(np.sin(x[:, 6]), np.cos(x[:, 6]))
    return ((x - scaler_mean) / scaler_scale).astype(np.float32)


def transform_raw_features(raw_x, scaler):
    mean = np.asarray(scaler.mean_, dtype=np.float32)
    scale = np.maximum(np.asarray(scaler.scale_, dtype=np.float32), 1e-12)
    return np.stack(
        [_normalize_and_standardize(sample, mean, scale) for sample in raw_x]
    ).astype(np.float32)


def randomize_complex_pressure(raw_x, frequency_hz, rng, config):
    x = raw_x.astype(np.float32, copy=True)
    pressure = x[:, 3].astype(np.float64) + 1j * x[:, 4].astype(np.float64)
    reference_rms = max(float(np.sqrt(np.mean(np.abs(pressure) ** 2))), 1e-12)

    log_gain = np.clip(
        rng.normal(0.0, config.source_log_gain_std),
        -config.source_log_gain_limit,
        config.source_log_gain_limit,
    )
    tilt = rng.normal(0.0, config.spectral_tilt_std)
    spectral_gain = np.exp(tilt * np.log(max(float(frequency_hz), 1.0) / 1000.0))
    source_gain = np.exp(log_gain) * spectral_gain

    global_phase = np.deg2rad(
        rng.uniform(-config.global_phase_max_deg, config.global_phase_max_deg)
    )
    sensor_gain = np.exp(rng.normal(0.0, config.sensor_gain_std, size=len(pressure)))
    sensor_phase = np.deg2rad(
        rng.normal(0.0, config.sensor_phase_std_deg, size=len(pressure))
    )
    pressure = (
        pressure
        * source_gain
        * np.exp(1j * global_phase)
        * sensor_gain
        * np.exp(1j * sensor_phase)
    )

    snr_db = rng.uniform(config.snr_db_min, config.snr_db_max)
    noise_sigma = reference_rms / np.sqrt(2.0 * (10.0 ** (snr_db / 10.0)))
    pressure += noise_sigma * (
        rng.normal(size=len(pressure)) + 1j * rng.normal(size=len(pressure))
    )

    dropped = np.empty(0, dtype=np.int64)
    if (
        config.dropout_max_sensors > 0
        and rng.random() < config.dropout_probability
    ):
        count = int(rng.integers(1, config.dropout_max_sensors + 1))
        dropped = rng.choice(len(pressure), size=count, replace=False)
        pressure[dropped] = 0.0

    x[:, 3] = pressure.real.astype(np.float32)
    x[:, 4] = pressure.imag.astype(np.float32)
    x[:, 5] = np.abs(pressure).astype(np.float32)
    x[:, 6] = np.angle(pressure).astype(np.float32)
    state = {
        "source_gain": float(source_gain),
        "sensor_gain": sensor_gain.astype(np.float32),
        "snr_db": float(snr_db),
        "dropped": dropped,
    }
    return x, state


def randomize_batch(raw_x, x_time, frequencies, seed, config=None):
    config = config or config_from_env()
    rng = np.random.default_rng(seed)
    randomized_x = []
    randomized_time = []
    for sample, time_signal, frequency in zip(raw_x, x_time, frequencies):
        sample, state = randomize_complex_pressure(
            sample, frequency, rng, config
        )
        time_signal = time_signal.astype(np.float32, copy=True)
        time_signal *= state["source_gain"]
        time_signal *= state["sensor_gain"][:, None]
        time_signal += rng.normal(
            0.0, config.time_noise_std, size=time_signal.shape
        ).astype(np.float32)
        if len(state["dropped"]):
            time_signal[state["dropped"]] = 0.0
        randomized_x.append(sample)
        randomized_time.append(time_signal)
    return (
        np.asarray(randomized_x, dtype=np.float32),
        np.asarray(randomized_time, dtype=np.float32),
    )


class DomainRandomizedDataset(Dataset):
    def __init__(
        self,
        raw_x,
        x_time,
        targets,
        source_counts,
        frequencies,
        scaler,
        config=None,
    ):
        self.raw_x = np.asarray(raw_x, dtype=np.float32)
        self.x_time = np.asarray(x_time, dtype=np.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.source_counts = torch.as_tensor(source_counts, dtype=torch.float32)
        self.frequencies = np.asarray(frequencies, dtype=np.float32)
        self.scaler_mean = np.asarray(scaler.mean_, dtype=np.float32)
        self.scaler_scale = np.maximum(
            np.asarray(scaler.scale_, dtype=np.float32), 1e-12
        )
        self.config = config or config_from_env()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        rng = np.random.default_rng()
        raw = self.raw_x[index]
        time_signal = self.x_time[index].copy()

        if rng.random() < self.config.probability:
            raw, state = randomize_complex_pressure(
                raw, self.frequencies[index], rng, self.config
            )
            time_signal *= state["source_gain"]
            time_signal *= state["sensor_gain"][:, None]
            time_signal += rng.normal(
                0.0, self.config.time_noise_std, size=time_signal.shape
            ).astype(np.float32)
            if len(state["dropped"]):
                time_signal[state["dropped"]] = 0.0

        x = _normalize_and_standardize(
            raw, self.scaler_mean, self.scaler_scale
        )
        return (
            torch.from_numpy(x),
            torch.from_numpy(time_signal.astype(np.float32)),
            self.targets[index],
            self.source_counts[index],
        )
