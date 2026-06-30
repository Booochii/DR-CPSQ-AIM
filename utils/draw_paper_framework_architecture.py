from __future__ import annotations

from pathlib import Path
import html
import math
import textwrap
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "paper_framework_architecture"
SAMPLE_CSV = ROOT / "4cm" / "scan2" / "processed" / "Clean_4cm_crackle_single_with_scan2.csv"
TIME_NPZ = ROOT / "4cm" / "crackle_time_waveforms_preview.npz"
TIME_VIEW = (0.0, 1.1)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.2,
        "axes.linewidth": 0.7,
    }
)


COL = {
    "ink": "#111827",
    "muted": "#667085",
    "line": "#1F2937",
    "dash": "#E03131",
    "freq": "#D9E8FF",
    "time": "#FFE7D6",
    "fusion": "#E4F4E8",
    "query": "#EEE7FF",
    "out": "#FFF1B8",
    "loss": "#F9D6DA",
    "attn": "#EAF2FF",
    "gray": "#F3F4F6",
    "blue": "#4E79A7",
    "green": "#2E7D32",
    "orange": "#F28E2B",
    "red": "#D92D20",
}


def txt(ax, x, y, s, size=7.2, weight="normal", color=None, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, weight=weight, color=color or COL["ink"], ha=ha, va=va, **kw)


def box(ax, x, y, w, h, label, fc="white", ec=None, lw=1.0, dashed=False, r=0.012, size=7.2, weight="bold"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec or COL["line"],
        linewidth=lw,
        linestyle=(0, (4, 3)) if dashed else "solid",
    )
    ax.add_patch(patch)
    lines = label.split("\n")
    if len(lines) == 1:
        ys = [y + h / 2]
    else:
        step = h / (len(lines) + 1)
        ys = [y + h - step * (i + 1) for i in range(len(lines))]
    for i, line in enumerate(lines):
        txt(ax, x + w / 2, ys[i], line, size=size if i == 0 else size - 0.8, weight=weight if i == 0 else "normal", color=COL["ink"] if i == 0 else COL["muted"])
    return patch


def rect(ax, x, y, w, h, label="", fc="white", ec=None, lw=0.9, dashed=False, size=7.0, weight="bold"):
    patch = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fc,
        edgecolor=ec or COL["line"],
        linewidth=lw,
        linestyle=(0, (5, 3)) if dashed else "solid",
    )
    ax.add_patch(patch)
    if label:
        txt(ax, x + w / 2, y + h / 2, label, size=size, weight=weight)
    return patch


def arrow(ax, x1, y1, x2, y2, label=None, color=None, lw=1.0, rad=0.0, ms=8, dashed=False):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color or COL["line"],
        linestyle=(0, (3, 2)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        txt(ax, (x1 + x2) / 2, (y1 + y2) / 2 + 0.018, label, size=6.1, color=color or COL["muted"])


def elbow_arrow(ax, points, label=None, label_xy=None, color=None, lw=1.0, ms=8, dashed=False):
    """Draw a routed connector that avoids crossing dense modules."""
    color = color or COL["line"]
    style = (0, (3, 2)) if dashed else "solid"
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, linestyle=style)
    x1, y1 = points[-2]
    x2, y2 = points[-1]
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            linestyle=style,
            connectionstyle="arc3,rad=0",
        )
    )
    if label:
        lx, ly = label_xy if label_xy is not None else points[len(points) // 2]
        txt(ax, lx, ly, label, size=6.1, color=color)


def dashed_region(ax, x, y, w, h, title, sec=None):
    rect(ax, x, y, w, h, fc="none", ec=COL["dash"], lw=1.0, dashed=True)
    txt(ax, x + 0.012, y + h - 0.018, title, size=8.0, weight="bold", color=COL["dash"], ha="left")
    if sec:
        txt(ax, x + w / 2, y - 0.024, sec, size=6.3, color=COL["ink"])


def draw_conv_stack(ax, x, y, n=5, color="#BFD7F5", label=None):
    for i in range(n):
        rect(ax, x + i * 0.008, y + i * 0.004, 0.018, 0.075, fc=color, ec="#37506B", lw=0.55)
    if label:
        txt(ax, x + 0.035, y - 0.016, label, size=5.8)


def draw_sensor_grid(ax, x, y, label):
    rect(ax, x, y, 0.065, 0.10, fc="#EFF6FF", ec="#31536F", lw=0.8)
    for r in range(6):
        for c in range(4):
            ax.add_patch(Circle((x + 0.014 + c * 0.012, y + 0.018 + r * 0.013), 0.0042, facecolor=COL["blue"], edgecolor="none", alpha=0.9))
    txt(ax, x + 0.032, y - 0.013, label, size=5.8)


def load_real_feature_panels():
    """Load one real COMSOL sample and return normalized front/back feature matrices."""
    if not SAMPLE_CSV.exists():
        return {}
    df = pd.read_csv(SAMPLE_CSV)
    freq = 1000.0 if 1000.0 in set(df["Frequency"].unique()) else float(df["Frequency"].iloc[0])
    first_source = df[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates().iloc[0]
    group = df[
        (df["Frequency"] == freq)
        & (df["Source_X"] == first_source["Source_X"])
        & (df["Source_Y"] == first_source["Source_Y"])
        & (df["Source_Z"] == first_source["Source_Z"])
    ].copy()

    out = {"freq": freq}
    for key, mask in {"fs": group["Sensor_Y"] > 0, "bs": group["Sensor_Y"] < 0}.items():
        panel = group[mask].sort_values(["Sensor_Z", "Sensor_X", "Sensor_Y"], ascending=[False, True, True])
        mat = panel[["Real", "Imag", "Abs", "Phase"]].to_numpy(dtype=float).T
        if mat.shape[1] == 0:
            continue
        norm = mat.copy()
        for i in range(norm.shape[0]):
            row = norm[i]
            lo, hi = np.nanpercentile(row, [5, 95])
            if abs(hi - lo) < 1e-12:
                norm[i] = 0.5
            else:
                norm[i] = np.clip((row - lo) / (hi - lo), 0, 1)
        out[key] = norm
    return out


REAL_FEATURES = None
REAL_SPECTRUM = None
REAL_SPECTROGRAM = None
REAL_TIME_WAVEFORM = None


def get_real_features():
    global REAL_FEATURES
    if REAL_FEATURES is None:
        REAL_FEATURES = load_real_feature_panels()
    return REAL_FEATURES


def load_real_frequency_spectrum():
    """Return front/back average Abs spectra from one real COMSOL source case."""
    if not SAMPLE_CSV.exists():
        return {}
    df = pd.read_csv(SAMPLE_CSV)
    first_source = df[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates().iloc[0]
    group = df[
        (df["Source_X"] == first_source["Source_X"])
        & (df["Source_Y"] == first_source["Source_Y"])
        & (df["Source_Z"] == first_source["Source_Z"])
    ].copy()
    out = {}
    for key, mask in {"front": group["Sensor_Y"] > 0, "back": group["Sensor_Y"] < 0}.items():
        spec = group[mask].groupby("Frequency", as_index=False)["Abs"].mean().sort_values("Frequency")
        if len(spec) == 0:
            continue
        out[key] = (spec["Frequency"].to_numpy(dtype=float), spec["Abs"].to_numpy(dtype=float))
    return out


def get_real_frequency_spectrum():
    global REAL_SPECTRUM
    if REAL_SPECTRUM is None:
        REAL_SPECTRUM = load_real_frequency_spectrum()
    return REAL_SPECTRUM


def gaussian_kernel1d(sigma, radius=None):
    radius = int(max(1, round(3 * sigma))) if radius is None else int(radius)
    xs = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(xs**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def convolve_along_axis(arr, kernel, axis):
    arr = np.asarray(arr, dtype=float)
    pad = len(kernel) // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(arr, pad_width, mode="edge")
    moved = np.moveaxis(padded, axis, 0)
    out = np.empty_like(np.moveaxis(arr, axis, 0))
    for idx in np.ndindex(moved.shape[1:]):
        out[(slice(None),) + idx] = np.convolve(moved[(slice(None),) + idx], kernel, mode="valid")
    return np.moveaxis(out, 0, axis)


def smooth_spectrogram_display(db, sigma_freq=7.5, sigma_time=2.2):
    """Smooth sparse COMSOL-frequency synthesis for paper-style spectrogram display."""
    freq_kernel = gaussian_kernel1d(sigma_freq)
    time_kernel = gaussian_kernel1d(sigma_time)
    smoothed = convolve_along_axis(db, freq_kernel, axis=0)
    smoothed = convolve_along_axis(smoothed, time_kernel, axis=1)
    return smoothed


def load_real_spectrogram():
    """Compute a real time-frequency map from one synthesized crackle-like waveform."""
    if not TIME_NPZ.exists():
        return {}
    with np.load(TIME_NPZ) as data:
        case = data["signals"][0].astype(float)
        time = data["time"].astype(float)
    sensor_idx = int(np.argmax(np.ptp(case, axis=1)))
    signal = case[sensor_idx]
    dt = float(np.median(np.diff(time)))
    fs = 1.0 / dt if dt > 0 else 8000.0
    nperseg = 256
    hop = 32
    if len(signal) < nperseg:
        return {}
    window = np.hanning(nperseg)
    frames = []
    t_centers = []
    for start in range(0, len(signal) - nperseg + 1, hop):
        frame = signal[start : start + nperseg] * window
        frames.append(np.abs(np.fft.rfft(frame)) ** 2)
        t_centers.append(time[start + nperseg // 2])
    spec = np.asarray(frames).T
    freqs = np.fft.rfftfreq(nperseg, d=dt)
    keep = freqs <= 4000
    freqs = freqs[keep]
    spec = spec[keep]
    db = 10 * np.log10(spec + 1e-18)
    db = db - np.nanmax(db)
    db = np.clip(db, -70, 0)
    db = smooth_spectrogram_display(db, sigma_freq=7.5, sigma_time=2.2)
    db = db - np.nanmax(db)
    db = np.clip(db, -70, 0)
    t_centers = np.asarray(t_centers)
    t_mask = (t_centers >= TIME_VIEW[0]) & (t_centers <= TIME_VIEW[1])
    if np.any(t_mask):
        t_centers = t_centers[t_mask]
        db = db[:, t_mask]
    return {"time": t_centers, "freq": freqs, "db": db, "sensor_idx": sensor_idx}


def get_real_spectrogram():
    global REAL_SPECTROGRAM
    if REAL_SPECTROGRAM is None:
        REAL_SPECTROGRAM = load_real_spectrogram()
    return REAL_SPECTROGRAM


def load_real_time_waveform():
    """Load a representative synthesized crackle-like sensor waveform."""
    if not TIME_NPZ.exists():
        return {}
    with np.load(TIME_NPZ) as data:
        case = data["signals"][0]
        time = data["time"].astype(float)
    sensor_idx = int(np.argmax(np.ptp(case, axis=1)))
    signal = case[sensor_idx].astype(float)
    step = max(len(signal) // 420, 1)
    time = time[::step]
    signal = signal[::step]
    t_mask = (time >= TIME_VIEW[0]) & (time <= TIME_VIEW[1])
    if np.any(t_mask):
        time = time[t_mask]
        signal = signal[t_mask]
    peak = np.nanmax(np.abs(signal))
    if peak > 1e-12:
        signal = signal / peak
    return {"time": time, "signal": signal, "sensor_idx": sensor_idx}


def get_real_time_waveform():
    global REAL_TIME_WAVEFORM
    if REAL_TIME_WAVEFORM is None:
        REAL_TIME_WAVEFORM = load_real_time_waveform()
    return REAL_TIME_WAVEFORM


def plot_normalized_line(ax, x, y, w, h, xvals, yvals, color, lw=1.0):
    xvals = np.asarray(xvals, dtype=float)
    yvals = np.asarray(yvals, dtype=float)
    if xvals.size == 0 or yvals.size == 0:
        return
    xmin, xmax = np.nanmin(xvals), np.nanmax(xvals)
    ymin, ymax = np.nanpercentile(yvals, [2, 98])
    if abs(xmax - xmin) < 1e-12:
        xp = np.full_like(xvals, x + w / 2)
    else:
        xp = x + w * (xvals - xmin) / (xmax - xmin)
    if abs(ymax - ymin) < 1e-12:
        yp = np.full_like(yvals, y + h / 2)
    else:
        yn = np.clip((yvals - ymin) / (ymax - ymin), 0, 1)
        yp = y + h * (0.12 + 0.76 * yn)
    ax.plot(xp, yp, color=color, lw=lw, solid_capstyle="round", zorder=3)


def draw_frequency_spectrum_card(ax, x, y, w, h):
    """Input-level frequency signal shown as a spectrogram-like time-frequency map."""
    txt(ax, x, y + h + 0.012, "spectrogram", size=5.6, weight="bold", color=COL["blue"], ha="left")
    px, py, pw, ph = x + 0.006, y + 0.015, w - 0.012, h - 0.022
    rect(ax, px, py, pw, ph, fc="#F8FAFC", ec="#CBD5E1", lw=0.45)
    spec = get_real_spectrogram()
    if spec:
        ax.imshow(
            spec["db"],
            extent=(px, px + pw, py, py + ph),
            origin="lower",
            aspect="auto",
            cmap="turbo",
            vmin=-70,
            vmax=0,
            interpolation="bicubic",
            zorder=2,
        )
        rect(ax, px, py, pw, ph, fc="none", ec="#CBD5E1", lw=0.45)
    txt(ax, px, py - 0.007, "0 s", size=4.4, color=COL["muted"], ha="left")
    txt(ax, px + pw, py - 0.007, f"{TIME_VIEW[1]:.1f} s", size=4.4, color=COL["muted"], ha="right")
    txt(ax, px - 0.003, py, "0", size=4.0, color=COL["muted"], ha="right")
    txt(ax, px - 0.003, py + ph, "4k", size=4.0, color=COL["muted"], ha="right")
    txt(ax, x + w - 0.004, y + 0.003, "dB", size=4.5, color=COL["muted"])


def draw_time_waveform_card(ax, x, y, w, h, title="time waveform"):
    """Input-level time-domain signal shown as a measured/synthesized waveform."""
    if title:
        txt(ax, x, y + h + 0.010, title, size=5.6, weight="bold", color=COL["orange"], ha="left")
    px, py, pw, ph = x + 0.006, y + 0.015, w - 0.012, h - 0.022
    rect(ax, px, py, pw, ph, fc="#FFF8F2", ec="#E7B98F", lw=0.45)
    wave = get_real_time_waveform()
    if wave:
        plot_normalized_line(ax, px, py, pw, ph, wave["time"], wave["signal"], COL["orange"], lw=1.05)
    txt(ax, px, py - 0.007, "0", size=4.4, color=COL["muted"], ha="left")
    txt(ax, px + pw, py - 0.007, f"{TIME_VIEW[1]:.1f} s", size=4.4, color=COL["muted"], ha="right")


def draw_signal_feature_panel(ax, x, y, label, color):
    """Frequency-branch input using actual Real/Imag/Abs/Phase values from a COMSOL sample."""
    box(ax, x, y, 0.112, 0.108, "", fc="#FFFFFF", ec="#31536F", lw=0.9, r=0.007)
    txt(ax, x + 0.018, y + 0.091, label, size=6.7, weight="bold", color=color)
    feats = get_real_features()
    freq = feats.get("freq", 1000.0)
    txt(ax, x + 0.073, y + 0.091, f"real data, {int(freq)} Hz", size=4.7, color=COL["muted"])
    mat = feats.get(label)
    if mat is None:
        mat = np.full((4, 24), 0.5)

    # Actual 4 x 24 acoustic feature heatmap: rows are Re/Im/Abs/Phase, columns are sensors.
    extent = (x + 0.027, x + 0.104, y + 0.030, y + 0.078)
    ax.imshow(
        mat,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        zorder=2,
    )
    rect(ax, extent[0], extent[2], extent[1] - extent[0], extent[3] - extent[2], fc="none", ec="#1F2937", lw=0.55)
    for i, name in enumerate(["Re", "Im", "Abs", "Ph"]):
        yy = y + 0.036 + i * 0.0115
        txt(ax, x + 0.020, yy, name, size=4.4, color=COL["muted"], ha="right")
    for c in range(0, 25, 6):
        xx = extent[0] + (extent[1] - extent[0]) * c / 24
        ax.plot([xx, xx], [extent[2], extent[3]], color="white", lw=0.25, alpha=0.50, zorder=3)
    txt(ax, x + 0.065, y + 0.014, "4 features x 24 sensors", size=4.7, color=COL["muted"])


def draw_wideconv_kernel(ax, x, y):
    """Explicitly depict the shared 4 x 3 WideConv kernel used before panel encoding."""
    box(ax, x, y, 0.080, 0.086, "", fc=COL["freq"], r=0.006, size=6.1)
    txt(ax, x + 0.040, y + 0.073, "WideConv", size=6.3, weight="bold")
    gx, gy = x + 0.016, y + 0.019
    cw, ch = 0.011, 0.010
    for rr in range(4):
        for cc in range(3):
            shade = "#FFFFFF" if (rr + cc) % 2 == 0 else "#EEF5FF"
            rect(ax, gx + cc * cw, gy + rr * ch, cw * 0.80, ch * 0.76, fc=shade, ec="#355070", lw=0.35)
    rect(ax, gx - 0.002, gy - 0.002, 3 * cw, 4 * ch, fc="none", ec=COL["red"], lw=0.7)
    txt(ax, x + 0.060, y + 0.036, "4 x 3\nkernel", size=4.8, color=COL["muted"])


def draw_waveform(ax, x, y, w, h, color=COL["blue"]):
    xs = [x + i * w / 80 for i in range(81)]
    ys = []
    for i in range(81):
        t = i / 80
        ys.append(y + h / 2 + 0.015 * math.sin(45 * t) * math.exp(-((t - 0.45) ** 2) / 0.12) + 0.006 * math.sin(210 * t))
    ax.plot(xs, ys, color=color, lw=1.0)


def draw_attention_inset(ax, x, y, w, h):
    dashed_region(ax, x, y, w, h, "Cross-panel attention inset")
    # Token bars
    for i in range(4):
        rect(ax, x + 0.018 + i * 0.009, y + 0.052 + i * 0.006, 0.006, 0.055, fc="#FFFFFF", ec=COL["line"], lw=0.5)
        rect(ax, x + 0.018 + i * 0.009, y + 0.132 - i * 0.004, 0.006, 0.055, fc="#FFFFFF", ec=COL["line"], lw=0.5)
    txt(ax, x + 0.042, y + 0.113, "F/B\ntokens", size=5.6)
    for lab, yy in [("Q", y + 0.145), ("K", y + 0.10), ("V", y + 0.055)]:
        box(ax, x + 0.095, yy, 0.045, 0.032, lab, fc=COL["attn"], r=0.003, size=7.0)
        arrow(ax, x + 0.065, yy + 0.016, x + 0.095, yy + 0.016, lw=0.7, ms=6)
    txt(ax, x + 0.155, y + 0.122, "QK^T", size=6.0)
    ax.add_patch(Circle((x + 0.185, y + 0.122), 0.013, facecolor="#FFFFFF", edgecolor=COL["line"], lw=0.7))
    txt(ax, x + 0.185, y + 0.122, "×", size=7.0)
    box(ax, x + 0.210, y + 0.105, 0.050, 0.034, "softmax\na", fc="#FFF4C7", r=0.003, size=5.8)
    arrow(ax, x + 0.198, y + 0.122, x + 0.210, y + 0.122, lw=0.7, ms=6)
    arrow(ax, x + 0.260, y + 0.122, x + 0.300, y + 0.085, lw=0.8, ms=6)
    arrow(ax, x + 0.140, y + 0.071, x + 0.300, y + 0.071, lw=0.8, ms=6)
    ax.add_patch(Circle((x + 0.316, y + 0.078), 0.013, facecolor="#FFFFFF", edgecolor=COL["line"], lw=0.7))
    txt(ax, x + 0.316, y + 0.078, "x", size=7.0)
    box(ax, x + 0.340, y + 0.060, 0.055, 0.040, "Ecp", fc=COL["fusion"], r=0.003, size=7.0)
    arrow(ax, x + 0.329, y + 0.078, x + 0.340, y + 0.078, lw=0.8, ms=6)


def draw_query_inset(ax, x, y, w, h):
    dashed_region(ax, x, y, w, h, "Source-query decoder inset")
    box(ax, x + 0.018, y + 0.110, 0.056, 0.035, "q1", fc=COL["query"], r=0.004, size=7.0)
    box(ax, x + 0.018, y + 0.060, 0.056, 0.035, "q2", fc=COL["query"], r=0.004, size=7.0)
    txt(ax, x + 0.046, y + 0.025, "learned\nqueries", size=5.7)
    box(ax, x + 0.110, y + 0.085, 0.070, 0.045, "MHCA", fc="#FFFFFF", r=0.004, size=7.0)
    box(ax, x + 0.210, y + 0.085, 0.072, 0.045, "FFN", fc="#FFFFFF", r=0.004, size=7.0)
    box(ax, x + 0.315, y + 0.115, 0.055, 0.034, "xyz", fc=COL["out"], r=0.004, size=6.4)
    box(ax, x + 0.315, y + 0.065, 0.055, 0.034, "p,n", fc=COL["out"], r=0.004, size=6.4)
    arrow(ax, x + 0.074, y + 0.128, x + 0.110, y + 0.110, lw=0.7, ms=6)
    arrow(ax, x + 0.074, y + 0.078, x + 0.110, y + 0.100, lw=0.7, ms=6)
    arrow(ax, x + 0.180, y + 0.108, x + 0.210, y + 0.108, lw=0.8, ms=6)
    arrow(ax, x + 0.282, y + 0.108, x + 0.315, y + 0.132, lw=0.8, ms=6)
    arrow(ax, x + 0.282, y + 0.108, x + 0.315, y + 0.082, lw=0.8, ms=6)
    txt(ax, x + 0.170, y + 0.142, "M attends to queries", size=5.7, color=COL["green"])


def draw_inline_attention(ax, x, y):
    """Compact cross-panel attention mechanism embedded inside the frequency branch."""
    box(ax, x, y, 0.092, 0.118, "", fc=COL["fusion"], r=0.005, size=5.8)
    txt(ax, x + 0.046, y + 0.104, "Ecp", size=6.6, weight="bold")
    for i, lab in enumerate(["Q", "K", "V"]):
        yy = y + 0.075 - i * 0.026
        rect(ax, x + 0.008, yy, 0.022, 0.017, lab, fc=COL["attn"], ec=COL["line"], lw=0.55, size=5.0)
        arrow(ax, x + 0.030, yy + 0.008, x + 0.040, yy + 0.008, lw=0.40, ms=3.5)
    rect(ax, x + 0.040, y + 0.064, 0.021, 0.018, "QK", fc="#FFFFFF", ec=COL["line"], lw=0.50, size=4.8)
    rect(ax, x + 0.066, y + 0.064, 0.020, 0.018, "a", fc="#FFF4C7", ec=COL["line"], lw=0.50, size=5.0)
    ax.add_patch(Circle((x + 0.061, y + 0.034), 0.0075, facecolor="#FFFFFF", edgecolor=COL["line"], lw=0.5))
    txt(ax, x + 0.061, y + 0.034, "x", size=4.6)
    arrow(ax, x + 0.061, y + 0.064, x + 0.061, y + 0.042, lw=0.40, ms=3.5)
    arrow(ax, x + 0.030, y + 0.031, x + 0.054, y + 0.034, lw=0.40, ms=3.5)
    txt(ax, x + 0.047, y + 0.014, "attn(fs, bs)", size=4.8, color=COL["muted"])


def draw_inline_query_decoder(ax, x, y):
    """Compact source-query decoder mechanism embedded inside the prediction module."""
    box(ax, x, y, 0.122, 0.126, "", fc=COL["query"], r=0.006, size=6.0)
    txt(ax, x + 0.061, y + 0.114, "Query decoder", size=6.5, weight="bold")
    rect(ax, x + 0.012, y + 0.075, 0.035, 0.026, "MHCA", fc="#FFFFFF", ec=COL["line"], lw=0.65, size=5.0)
    rect(ax, x + 0.058, y + 0.075, 0.026, 0.026, "Add", fc="#FFFFFF", ec=COL["line"], lw=0.60, size=4.8)
    rect(ax, x + 0.092, y + 0.075, 0.025, 0.026, "FFN", fc="#FFFFFF", ec=COL["line"], lw=0.60, size=4.8)
    rect(ax, x + 0.012, y + 0.034, 0.032, 0.024, "am", fc=COL["fusion"], ec=COL["line"], lw=0.55, size=5.0)
    rect(ax, x + 0.052, y + 0.034, 0.030, 0.024, "sq", fc=COL["query"], ec=COL["line"], lw=0.55, size=5.0)
    rect(ax, x + 0.090, y + 0.034, 0.027, 0.024, "sq*", fc=COL["query"], ec=COL["line"], lw=0.55, size=4.8)
    arrow(ax, x + 0.047, y + 0.088, x + 0.058, y + 0.088, lw=0.45, ms=3.5)
    arrow(ax, x + 0.084, y + 0.088, x + 0.092, y + 0.088, lw=0.45, ms=3.5)
    arrow(ax, x + 0.028, y + 0.058, x + 0.028, y + 0.075, lw=0.40, ms=3.5)
    arrow(ax, x + 0.067, y + 0.058, x + 0.067, y + 0.075, lw=0.40, ms=3.5)


def make_framework_figure():
    fig, ax = plt.subplots(figsize=(15.2, 8.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    txt(ax, 0.5, 0.965, "Frequency-Time Source-Query Acoustic Inverse Model for Pulmonary Crackle Localization",
        size=13.5, weight="bold", style="italic")

    # Main dashed partitions
    dashed_region(ax, 0.030, 0.150, 0.120, 0.680, "Input", "1")
    dashed_region(ax, 0.175, 0.510, 0.390, 0.320, "Frequency branch", "2")
    dashed_region(ax, 0.175, 0.150, 0.345, 0.285, "Time residual branch", "3")
    dashed_region(ax, 0.570, 0.275, 0.135, 0.355, "Feature fusion", "4")
    dashed_region(ax, 0.710, 0.220, 0.235, 0.410, "Source-query prediction", "5")

    # Input
    draw_frequency_spectrum_card(ax, 0.044, 0.645, 0.096, 0.130)
    draw_time_waveform_card(ax, 0.044, 0.505, 0.096, 0.108, "time waveform")
    txt(ax, 0.090, 0.472, "fs, bs: 24 x 7\nst: 48 x T", size=6.3)
    draw_sensor_grid(ax, 0.060, 0.350, "front")
    draw_sensor_grid(ax, 0.060, 0.225, "back")
    txt(ax, 0.090, 0.178, "dual-planar\nsensor vest", size=6.7, weight="bold")

    # Frequency branch
    draw_signal_feature_panel(ax, 0.205, 0.690, "fs", COL["blue"])
    draw_signal_feature_panel(ax, 0.205, 0.570, "bs", COL["orange"])
    draw_wideconv_kernel(ax, 0.330, 0.645)
    draw_conv_stack(ax, 0.415, 0.685, 4, "#C9DDF7", "E1")
    draw_conv_stack(ax, 0.415, 0.595, 4, "#DDE8F9", "E2")
    arrow(ax, 0.317, 0.735, 0.330, 0.704, lw=0.8, ms=6)
    arrow(ax, 0.317, 0.615, 0.330, 0.680, rad=-0.12, lw=0.8, ms=6)
    arrow(ax, 0.410, 0.690, 0.415, 0.720, label="CNN", lw=0.8, ms=6)
    arrow(ax, 0.410, 0.690, 0.415, 0.630, lw=0.8, ms=6)
    draw_inline_attention(ax, 0.465, 0.600)
    arrow(ax, 0.460, 0.720, 0.465, 0.675, lw=0.8, ms=6)
    arrow(ax, 0.460, 0.630, 0.465, 0.642, lw=0.8, ms=6)
    txt(ax, 0.338, 0.748, "shared\nweights", size=5.8, color=COL["muted"])
    txt(ax, 0.380, 0.805, "shared-weight\npanel encoder", size=6.2)

    # Time branch
    draw_time_waveform_card(ax, 0.190, 0.329, 0.105, 0.080, "")
    txt(ax, 0.240, 0.305, "time signal\nst_i(t)", size=5.9)
    for i, k in enumerate(["k=7", "k=15", "k=21"]):
        y = 0.353 - i * 0.067
        box(ax, 0.305, y, 0.052, 0.035, k, fc=COL["time"], r=0.004, size=6.2)
        draw_conv_stack(ax, 0.375, y - 0.010, 3, "#FFD6B5")
        arrow(ax, 0.295, 0.369, 0.305, y + 0.018, lw=0.7, ms=6)
        arrow(ax, 0.357, y + 0.018, 0.375, y + 0.018, lw=0.7, ms=6)
    box(ax, 0.455, 0.270, 0.045, 0.065, "Et", fc=COL["time"], r=0.005, size=7.0)
    arrow(ax, 0.425, 0.365, 0.455, 0.315, lw=0.7, ms=6)
    arrow(ax, 0.425, 0.298, 0.455, 0.305, lw=0.7, ms=6)
    arrow(ax, 0.425, 0.231, 0.455, 0.292, lw=0.7, ms=6)
    txt(ax, 0.395, 0.170, "multi-scale 1D temporal CNN", size=6.2)

    # Fusion
    box(ax, 0.588, 0.485, 0.075, 0.055, "Concat\n[Ecp, lambda Et]", fc=COL["fusion"], r=0.005, size=5.7)
    box(ax, 0.588, 0.390, 0.075, 0.055, "Linear\nprojection", fc=COL["fusion"], r=0.005, size=6.4)
    box(ax, 0.588, 0.300, 0.075, 0.055, "Memory\nM: 48 x d", fc=COL["fusion"], r=0.005, size=6.4)
    elbow_arrow(ax, [(0.557, 0.655), (0.565, 0.655), (0.565, 0.522), (0.588, 0.522)],
                label="frequency tokens", label_xy=(0.575, 0.572), lw=0.8, ms=6)
    elbow_arrow(ax, [(0.500, 0.303), (0.565, 0.303), (0.565, 0.500), (0.588, 0.500)],
                label="time residual", label_xy=(0.575, 0.405), lw=0.8, ms=6)
    arrow(ax, 0.626, 0.485, 0.626, 0.445, lw=0.8, ms=6)
    arrow(ax, 0.626, 0.390, 0.626, 0.355, lw=0.8, ms=6)

    # Prediction
    box(ax, 0.735, 0.500, 0.055, 0.055, "sq1,\nsq2", fc=COL["query"], r=0.005, size=6.6)
    draw_inline_query_decoder(ax, 0.800, 0.458)
    box(ax, 0.735, 0.350, 0.060, 0.060, "Coord\nHead", fc=COL["out"], r=0.005, size=6.4)
    box(ax, 0.815, 0.350, 0.060, 0.060, "Presence\nHead", fc=COL["out"], r=0.005, size=6.1)
    box(ax, 0.895, 0.350, 0.035, 0.060, "n", fc=COL["out"], r=0.005, size=7.0)
    elbow_arrow(ax, [(0.663, 0.328), (0.708, 0.328), (0.708, 0.600), (0.862, 0.600), (0.862, 0.584)],
                label="cross-attend", label_xy=(0.705, 0.450), color=COL["green"], lw=1.0, ms=7)
    arrow(ax, 0.790, 0.528, 0.800, 0.528, lw=0.8, ms=6)
    arrow(ax, 0.862, 0.458, 0.765, 0.410, lw=0.8, ms=6)
    arrow(ax, 0.862, 0.458, 0.845, 0.410, lw=0.8, ms=6)
    arrow(ax, 0.862, 0.458, 0.912, 0.410, lw=0.8, ms=6)
    box(ax, 0.745, 0.245, 0.090, 0.045, "y_f = {(x,y,z),p}", fc="#FFFFFF", r=0.004, size=5.8)
    box(ax, 0.855, 0.245, 0.070, 0.045, "Fusion\ncentroid", fc=COL["out"], r=0.004, size=6.1)
    arrow(ax, 0.795, 0.350, 0.790, 0.290, lw=0.7, ms=6)
    arrow(ax, 0.875, 0.350, 0.890, 0.290, lw=0.7, ms=6)
    arrow(ax, 0.835, 0.268, 0.855, 0.268, lw=0.7, ms=6)

    # Loss
    box(ax, 0.280, 0.055, 0.245, 0.065, "L = L_Hungarian + L_presence + L_count\nsingle/dual set prediction supervision", fc=COL["loss"], r=0.006, size=6.0)
    txt(ax, 0.402, 0.130, "training objective", size=6.0, color=COL["red"], weight="bold")

    # Full paper-style caption is exported separately; dashed region labels carry stage numbering.

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "framework_architecture_finegrained.svg", bbox_inches="tight")
    fig.savefig(OUT / "framework_architecture_finegrained.pdf", bbox_inches="tight")
    fig.savefig(OUT / "framework_architecture_finegrained.png", dpi=500, bbox_inches="tight")
    plt.close(fig)


def make_frequency_feature_inset():
    """Standalone zoomed view of the real fs/bs frequency-domain feature maps."""
    OUT.mkdir(parents=True, exist_ok=True)
    feats = get_real_features()
    freq = feats.get("freq", 1000.0)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    labels = [("fs: front signal", COL["blue"]), ("bs: back signal", COL["orange"])]
    im = None
    for ax, key, (title, color) in zip(axes, ["fs", "bs"], labels):
        mat = feats.get(key)
        if mat is None:
            mat = np.full((4, 24), 0.5)
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{title} feature heatmap, {int(freq)} Hz", loc="left", fontsize=9, fontweight="bold", color=color)
        ax.set_yticks(range(4), ["Real", "Imag", "Abs", "Phase"], fontsize=7)
        ax.set_xticks(range(0, 24, 3), [str(i + 1) for i in range(0, 24, 3)], fontsize=7)
        ax.set_xlabel("sensor index", fontsize=7)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#344054")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cbar.set_label("row-normalized value", fontsize=7)
    cbar.ax.tick_params(labelsize=7, length=0)
    fig.savefig(OUT / "frequency_feature_heatmap_sample.png", dpi=360, bbox_inches="tight")
    fig.savefig(OUT / "frequency_feature_heatmap_sample.svg", bbox_inches="tight")
    fig.savefig(OUT / "frequency_feature_heatmap_sample.pdf", bbox_inches="tight")
    plt.close(fig)


def make_time_waveform_inset():
    """Standalone zoomed view of one real synthesized crackle-like sensor waveform."""
    OUT.mkdir(parents=True, exist_ok=True)
    wave = get_real_time_waveform()
    fig, ax = plt.subplots(figsize=(7.2, 2.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    if wave:
        ax.plot(wave["time"], wave["signal"], color=COL["orange"], lw=1.1)
        sensor_idx = wave.get("sensor_idx", 0) + 1
        title = f"Representative sensor time-domain waveform, sensor {sensor_idx}"
    else:
        title = "Representative sensor time-domain waveform"
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=COL["orange"])
    ax.set_xlabel("time (s)", fontsize=8)
    ax.set_ylabel("normalized pressure", fontsize=8)
    ax.grid(True, color="#E5E7EB", linewidth=0.5)
    ax.tick_params(labelsize=8, length=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#344054")
    fig.savefig(OUT / "time_waveform_sample.png", dpi=360, bbox_inches="tight")
    fig.savefig(OUT / "time_waveform_sample.svg", bbox_inches="tight")
    fig.savefig(OUT / "time_waveform_sample.pdf", bbox_inches="tight")
    plt.close(fig)


def make_spectrogram_inset():
    """Standalone zoomed spectrogram matching the signal-processing visual convention."""
    OUT.mkdir(parents=True, exist_ok=True)
    spec = get_real_spectrogram()
    fig, ax = plt.subplots(figsize=(6.8, 3.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    if spec:
        im = ax.imshow(
            spec["db"],
            extent=(spec["time"][0], spec["time"][-1], spec["freq"][0], spec["freq"][-1] / 1000.0),
            origin="lower",
            aspect="auto",
            cmap="turbo",
            vmin=-70,
            vmax=0,
            interpolation="bicubic",
        )
        sensor_idx = spec.get("sensor_idx", 0) + 1
        ax.set_title(f"Representative time-frequency spectrogram, sensor {sensor_idx}", loc="left", fontsize=10, fontweight="bold", color=COL["blue"])
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.018)
        cbar.set_label("relative pressure level (dB)", fontsize=8)
        cbar.ax.tick_params(labelsize=7, length=2)
    else:
        ax.set_title("Representative time-frequency spectrogram", loc="left", fontsize=10, fontweight="bold", color=COL["blue"])
    ax.set_xlabel("time (s)", fontsize=8)
    ax.set_ylabel("frequency (kHz)", fontsize=8)
    ax.tick_params(labelsize=8, length=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#344054")
    fig.savefig(OUT / "spectrogram_sample.png", dpi=360, bbox_inches="tight")
    fig.savefig(OUT / "spectrogram_sample.svg", bbox_inches="tight")
    fig.savefig(OUT / "spectrogram_sample.pdf", bbox_inches="tight")
    plt.close(fig)


def mx_cell(parent, id_, value="", style="", vertex=False, edge=False, source=None, target=None, x=0, y=0, w=0, h=0):
    attrs = {"id": str(id_), "value": html.escape(value), "style": style, "parent": str(parent)}
    if vertex:
        attrs["vertex"] = "1"
    if edge:
        attrs["edge"] = "1"
        if source is not None:
            attrs["source"] = str(source)
        if target is not None:
            attrs["target"] = str(target)
    cell = ET.Element("mxCell", attrs)
    if vertex:
        ET.SubElement(cell, "mxGeometry", {"x": str(x), "y": str(y), "width": str(w), "height": str(h), "as": "geometry"})
    if edge:
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
    return cell


def make_drawio():
    mxfile = ET.Element("mxfile", {"host": "app.diagrams.net", "modified": "2026-06-01T00:00:00.000Z", "agent": "Codex", "version": "24.7.17"})
    diagram = ET.SubElement(mxfile, "diagram", {"name": "FTSQ-AIM architecture"})
    model = ET.SubElement(diagram, "mxGraphModel", {"dx": "1422", "dy": "794", "grid": "1", "gridSize": "10", "guides": "1", "tooltips": "1", "connect": "1", "arrows": "1", "fold": "1", "page": "1", "pageScale": "1", "pageWidth": "1500", "pageHeight": "900", "math": "0", "shadow": "0"})
    root = ET.SubElement(model, "root")
    root.append(ET.Element("mxCell", {"id": "0"}))
    root.append(ET.Element("mxCell", {"id": "1", "parent": "0"}))

    styles = {
        "region": "rounded=0;whiteSpace=wrap;html=1;dashed=1;dashPattern=8 5;strokeColor=#E03131;fillColor=none;fontStyle=1;fontColor=#E03131;",
        "freq": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#D9E8FF;",
        "time": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#FFE7D6;",
        "fusion": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#E4F4E8;",
        "query": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#EEE7FF;",
        "out": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#FFF1B8;",
        "loss": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#F9D6DA;",
        "white": "rounded=1;whiteSpace=wrap;html=1;arcSize=10;strokeWidth=2;strokeColor=#1F2937;fillColor=#FFFFFF;",
        "arrow": "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;endArrow=block;html=1;strokeWidth=2;strokeColor=#1F2937;",
        "greenarrow": "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;endArrow=block;html=1;strokeWidth=2;strokeColor=#2E7D32;",
        "redarrow": "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;endArrow=block;html=1;strokeWidth=2;strokeColor=#D92D20;",
    }

    cells = []
    cells.append(mx_cell(1, "title", "Frequency-Time Source-Query Acoustic Inverse Model", "text;html=1;fontSize=24;fontStyle=3;strokeColor=none;fillColor=none;", True, x=210, y=20, w=940, h=40))
    for id_, label, x, y, w, h in [
        ("r1", "Input", 40, 110, 160, 620),
        ("r2", "Frequency branch", 230, 110, 430, 285),
        ("r3", "Time residual branch", 230, 430, 430, 250),
        ("r4", "Feature fusion", 700, 290, 175, 290),
        ("r5", "Source-query prediction", 910, 230, 450, 350),
    ]:
        cells.append(mx_cell(1, id_, label, styles["region"], True, x=x, y=y, w=w, h=h))

    nodes = [
        ("input_tensor", "spectrogram<br>+ time waveform<br>fs/bs/st", "white", 75, 205, 100, 75),
        ("front_panel", "fs<br>real feature heatmap<br>Re/Im/Abs/Phase x 24", "white", 75, 360, 110, 80),
        ("back_panel", "bs<br>real feature heatmap<br>Re/Im/Abs/Phase x 24", "white", 75, 480, 110, 80),
        ("freq_enc", "WideConv 4 x 3<br>shared panel encoder", "freq", 270, 205, 130, 80),
        ("multi_freq", "Multi-scale<br>conv tokens", "freq", 435, 205, 130, 80),
        ("cp_attn", "Ecp: cross-panel attention<br>Q/K/V + softmax weights", "fusion", 585, 195, 120, 95),
        ("temp_enc", "Temporal CNN<br>st waveform, k=7/15/21", "time", 270, 500, 130, 80),
        ("time_tok", "Time residual<br>tokens Et", "time", 435, 500, 130, 80),
        ("concat", "Concat<br>[Ecp, lambda Et]", "fusion", 725, 360, 115, 60),
        ("memory", "Memory<br>M: 48 x d", "fusion", 725, 475, 115, 60),
        ("queries", "sq1, sq2<br>source queries", "query", 940, 330, 105, 70),
        ("decoder", "Query decoder<br>am + sq -> MHCA + Add + FFN", "query", 1080, 315, 150, 90),
        ("heads", "Coordinate +<br>presence heads", "out", 1240, 320, 105, 80),
        ("freq_fusion", "Multi-frequency<br>fusion", "out", 1240, 455, 105, 70),
        ("loss", "L = Hungarian coordinate matching<br>+ presence BCE + count loss", "loss", 1040, 575, 230, 70),
    ]
    for id_, label, st, x, y, w, h in nodes:
        cells.append(mx_cell(1, id_, label, styles[st], True, x=x, y=y, w=w, h=h))

    edges = [
        ("e1", "front_panel", "freq_enc", ""),
        ("e2", "back_panel", "freq_enc", "shared"),
        ("e3", "freq_enc", "multi_freq", ""),
        ("e4", "multi_freq", "cp_attn", ""),
        ("e5", "input_tensor", "temp_enc", "waveforms"),
        ("e6", "temp_enc", "time_tok", ""),
        ("e7", "cp_attn", "concat", "frequency tokens"),
        ("e8", "time_tok", "concat", "time residual"),
        ("e9", "concat", "memory", ""),
        ("e10", "memory", "decoder", "cross-attend", "greenarrow"),
        ("e11", "queries", "decoder", ""),
        ("e12", "decoder", "heads", ""),
        ("e13", "heads", "freq_fusion", ""),
        ("e14", "heads", "loss", "training", "redarrow"),
    ]
    for e in edges:
        id_, src, tgt, label = e[:4]
        style = styles[e[4]] if len(e) > 4 else styles["arrow"]
        cells.append(mx_cell(1, id_, label, style, edge=True, source=src, target=tgt))

    for c in cells:
        root.append(c)

    tree = ET.ElementTree(mxfile)
    OUT.mkdir(parents=True, exist_ok=True)
    tree.write(OUT / "framework_architecture_finegrained.drawio", encoding="utf-8", xml_declaration=True)


def write_caption_and_readme():
    caption = """# Figure caption draft

**Figure 1. Frequency-time source-query acoustic inverse model for pulmonary crackle localization.**
The dual-planar vest provides front and back sensor measurements with frequency-domain acoustic features and synthesized crackle-like temporal responses. The frequency branch uses shared panel convolution and cross-panel attention to model front-back acoustic correlations, while the temporal branch extracts residual waveform evidence through multi-scale 1D convolutions. Frequency and temporal tokens are concatenated and projected into a fused acoustic memory. Two learned source queries attend to this memory and predict unordered source coordinates with source-presence and source-count supervision. During inference, predictions from multiple frequencies are aggregated into a case-level source estimate. The training objective combines Hungarian coordinate matching, source-presence supervision and source-count loss.

## Drawio editing notes

- Red dashed frames are semantic regions and can be moved independently.
- Blue blocks denote frequency-domain feature extraction.
- Orange blocks denote time-domain residual encoding.
- Green blocks denote feature fusion and acoustic memory.
- Purple blocks denote source-query decoding.
- Yellow blocks denote output heads and multi-frequency fusion.
- Cross-panel attention and source-query decoding are embedded directly inside the corresponding main modules to avoid treating them as separate side branches.
"""
    (OUT / "framework_architecture_caption.md").write_text(caption, encoding="utf-8")


def main():
    make_framework_figure()
    make_frequency_feature_inset()
    make_time_waveform_inset()
    make_spectrogram_inset()
    make_drawio()
    write_caption_and_readme()
    print(f"Saved fine-grained architecture package to {OUT}")


if __name__ == "__main__":
    main()
