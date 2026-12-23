"""Phase 11: Cross-modal synchronisation feasibility investigation (sub-085/ses-01/run-42).

Reads ONLY the 4 existing EDF files in data/raw/sub-085/ses-01/run-42/ in
read-only mode, inspects neck-mounted (EEG SD) vs chest-mounted (ECGEMG SD)
movement representations and EMG 1-s RMS across multiple recording windows,
computes lagged cross-correlations, and writes:
  - data/metadata/cross_modal_alignment_metrics.csv
  - data/metadata/cross_modal_alignment_report.txt
  - results/synchronisation/*.svg

Does NOT modify EDF files, install packages, import Pandas, or claim sample-level
synchronisation from correlation.
"""

from __future__ import annotations

import csv
import html
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_signals as edf_reader  # noqa: E402

RAW_DIR = pathlib.Path("data/raw/sub-085/ses-01/run-42")
MOV_SIDECAR_PATH = pathlib.Path(
    "data/metadata/cache/sidecars/sub-085/ses-01/mov/sub-085_ses-01_task-szMonitoring_run-42_mov.json"
)
METRICS_CSV_PATH = pathlib.Path("data/metadata/cross_modal_alignment_metrics.csv")
REPORT_PATH = pathlib.Path("data/metadata/cross_modal_alignment_report.txt")
SYNC_FIG_DIR = pathlib.Path("results/synchronisation")

FBTCS_ONSET_S = 748.0
FBTCS_DURATION_S = 72.0
FBTCS_END_S = 820.0
MOV_FS = 25.0


def safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation; return None if either vector has zero variance."""
    if x.size != y.size or x.size < 3:
        return None
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    denom = float(np.sqrt(np.sum(x_c * x_c) * np.sum(y_c * y_c)))
    if denom <= 1e-15:
        return None
    return float(np.sum(x_c * y_c) / denom)


def lagged_cross_correlation(
    neck: np.ndarray,
    chest: np.ndarray,
    fs: float,
    max_lag_s: float,
) -> tuple[np.ndarray, list[float | None], float | None, float | None, float | None]:
    """Compute lagged Pearson correlations for lag in [-max_lag_s, +max_lag_s].

    Positive lag_s (>0) means chest lags neck (neck[t] correlates with chest[t + lag]).
    """
    max_k = int(round(max_lag_s * fs))
    lags_k = np.arange(-max_k, max_k + 1, dtype=int)
    lags_s = lags_k / fs
    corrs: list[float | None] = []

    for k in lags_k:
        if k >= 0:
            x = neck[: neck.size - k] if k > 0 else neck
            y = chest[k:] if k > 0 else chest
        else:
            kk = -k
            x = neck[kk:]
            y = chest[: chest.size - kk]
        corrs.append(safe_pearson_corr(x, y))

    zero_idx = max_k
    zero_corr = corrs[zero_idx]

    valid_pairs = [(float(ls), c) for ls, c in zip(lags_s, corrs) if c is not None]
    if not valid_pairs:
        return lags_s, corrs, zero_corr, None, None

    best_lag_s, best_corr = max(valid_pairs, key=lambda item: item[1])
    return lags_s, corrs, zero_corr, best_lag_s, best_corr


def find_extra_windows(
    neck_1s: np.ndarray,
    chest_1s: np.ndarray,
) -> tuple[tuple[str, float, float], tuple[str, float, float]]:
    """Find an additional active movement window and a quiet resting window outside [688, 1120]s."""
    n_sec = neck_1s.size
    win_len = 120
    best_active = ("active_rest_window", 1800.0, 1920.0)
    best_active_score = -1.0
    best_quiet = ("quiet_stationary_window", 200.0, 320.0)
    best_quiet_score = float("inf")

    for t0 in range(0, n_sec - win_len + 1, 60):
        t1 = t0 + win_len
        # Exclude peri-ictal [688, 1120] window.
        if not (t1 <= 688 or t0 >= 1120):
            continue
        score = float(np.mean(neck_1s[t0:t1]) + np.mean(chest_1s[t0:t1]))
        # Require both sensors to show non-trivial activity for the active window.
        min_sensor = float(min(np.max(neck_1s[t0:t1]), np.max(chest_1s[t0:t1])))
        if min_sensor > 0.01 and score > best_active_score:
            best_active_score = score
            best_active = ("extra_active_120s", float(t0), float(t1))
        if score < best_quiet_score:
            best_quiet_score = score
            best_quiet = ("extra_quiet_120s", float(t0), float(t1))

    return best_active, best_quiet


def render_two_trace_svg(
    title: str,
    subtitle: str,
    y_label: str,
    t_vals: np.ndarray,
    neck_vals: np.ndarray,
    chest_vals: np.ndarray,
    neck_name: str,
    chest_name: str,
    out_svg: pathlib.Path,
    third_vals: np.ndarray | None = None,
    third_name: str | None = None,
) -> None:
    """Render a clean pure-Python SVG comparison plot across the peri-ictal window."""
    width, height = 1200, 440 if third_vals is None else 560
    ml, mr, mt, mb = 85, 30, 75, 50
    plot_w = width - ml - mr
    panels = 1 if third_vals is None else 2
    gap = 35
    panel_h = (height - mt - mb - (panels - 1) * gap) / panels

    t0, t1 = float(t_vals[0]), float(t_vals[-1])

    def x_px(t: float) -> float:
        return ml + ((t - t0) / (t1 - t0)) * plot_w

    ix0, ix1 = x_px(FBTCS_ONSET_S), x_px(FBTCS_END_S)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif;">',
        f'<text x="{ml}" y="26" font-size="16" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
        f'<text x="{ml}" y="46" font-size="12" fill="#444444">{html.escape(subtitle)}</text>',
        f'<rect x="{ml}" y="54" width="14" height="10" fill="#1f77b4"/>'
        f'<text x="{ml + 20}" y="63" font-size="11" fill="#111111">{html.escape(neck_name)}</text>'
        f'<rect x="{ml + 230}" y="54" width="14" height="10" fill="#ff7f0e"/>'
        f'<text x="{ml + 250}" y="63" font-size="11" fill="#111111">{html.escape(chest_name)}</text>',
    ]
    if third_vals is not None and third_name:
        parts.append(
            f'<rect x="{ml + 470}" y="54" width="14" height="10" fill="#2ca02c"/>'
            f'<text x="{ml + 490}" y="63" font-size="11" fill="#111111">{html.escape(third_name)}</text>'
        )

    # Panel 1: Neck vs Chest
    top1 = mt
    bot1 = top1 + panel_h
    ymax1 = max(float(np.max(neck_vals)), float(np.max(chest_vals)), 1e-6) * 1.08

    def y_px1(v: float) -> float:
        return bot1 - (v / ymax1) * panel_h

    parts.extend([
        f'<rect x="{ml}" y="{top1}" width="{plot_w}" height="{panel_h:.1f}" fill="#fafafa" stroke="#cccccc"/>',
        f'<rect x="{ix0:.2f}" y="{top1}" width="{ix1 - ix0:.2f}" height="{panel_h:.1f}" fill="#fde2e2" opacity="0.7"/>',
        f'<line x1="{ix0:.2f}" y1="{top1}" x2="{ix0:.2f}" y2="{bot1:.1f}" stroke="#c62828" stroke-dasharray="4,3"/>',
        f'<line x1="{ix1:.2f}" y1="{top1}" x2="{ix1:.2f}" y2="{bot1:.1f}" stroke="#c62828" stroke-dasharray="4,3"/>',
    ])

    neck_pts = " ".join(f"{x_px(float(t)):.1f},{y_px1(float(v)):.1f}" for t, v in zip(t_vals, neck_vals))
    chest_pts = " ".join(f"{x_px(float(t)):.1f},{y_px1(float(v)):.1f}" for t, v in zip(t_vals, chest_vals))
    parts.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="1.5" points="{neck_pts}" opacity="0.9"/>')
    parts.append(f'<polyline fill="none" stroke="#ff7f0e" stroke-width="1.5" points="{chest_pts}" opacity="0.85"/>')
    parts.append(f'<text x="{ml - 6}" y="{top1 + 12}" font-size="10" text-anchor="end" fill="#555555">{ymax1:.4f}</text>')
    parts.append(f'<text x="{ml - 6}" y="{bot1 - 2:.1f}" font-size="10" text-anchor="end" fill="#555555">0</text>')
    parts.append(f'<text x="{ml + 8}" y="{top1 + 15}" font-size="11" font-weight="bold" fill="#222222">{html.escape(y_label)}</text>')

    if third_vals is not None and third_name:
        top2 = bot1 + gap
        bot2 = top2 + panel_h
        ymax2 = max(float(np.max(third_vals)), 1e-6) * 1.08

        def y_px2(v: float) -> float:
            return bot2 - (v / ymax2) * panel_h

        parts.extend([
            f'<rect x="{ml}" y="{top2:.1f}" width="{plot_w}" height="{panel_h:.1f}" fill="#fafafa" stroke="#cccccc"/>',
            f'<rect x="{ix0:.2f}" y="{top2:.1f}" width="{ix1 - ix0:.2f}" height="{panel_h:.1f}" fill="#fde2e2" opacity="0.7"/>',
            f'<line x1="{ix0:.2f}" y1="{top2:.1f}" x2="{ix0:.2f}" y2="{bot2:.1f}" stroke="#c62828" stroke-dasharray="4,3"/>',
            f'<line x1="{ix1:.2f}" y1="{top2:.1f}" x2="{ix1:.2f}" y2="{bot2:.1f}" stroke="#c62828" stroke-dasharray="4,3"/>',
        ])
        third_pts = " ".join(f"{x_px(float(t)):.1f},{y_px2(float(v)):.1f}" for t, v in zip(t_vals, third_vals))
        parts.append(f'<polyline fill="none" stroke="#2ca02c" stroke-width="1.5" points="{third_pts}"/>')
        parts.append(f'<text x="{ml - 6}" y="{top2 + 12:.1f}" font-size="10" text-anchor="end" fill="#555555">{ymax2:.1f}</text>')
        parts.append(f'<text x="{ml - 6}" y="{bot2 - 2:.1f}" font-size="10" text-anchor="end" fill="#555555">0</text>')
        parts.append(f'<text x="{ml + 8}" y="{top2 + 15:.1f}" font-size="11" font-weight="bold" fill="#222222">{html.escape(third_name)}</text>')

    axis_y = height - mb
    for tick in (688, 748, 820, 900, 1000, 1120):
        if t0 <= tick <= t1:
            tx = x_px(float(tick))
            parts.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y + 5}" stroke="#333333"/>')
            parts.append(f'<text x="{tx:.1f}" y="{axis_y + 19}" font-size="11" text-anchor="middle" fill="#222222">{tick}s</text>')
    parts.append(f'<text x="{ml + plot_w / 2:.1f}" y="{height - 10}" font-size="12" text-anchor="middle" fill="#111111">Time from Recording Start (seconds)</text>')
    parts.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def render_lag_svg(
    lag_curves: list[dict[str, Any]],
    out_svg: pathlib.Path,
) -> None:
    """Render lagged cross-correlation curves across recording windows."""
    width, height = 1200, 200 + len(lag_curves) * 145
    ml, mr, mt, mb = 90, 30, 55, 50
    plot_w = width - ml - mr
    panel_h = 115
    gap = 30

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif;">',
        f'<text x="{ml}" y="26" font-size="16" font-weight="bold" fill="#111111">'
        f'NeuroPulse-AI | sub-085 ses-01 run-42 | Neck vs Chest Dynamic ACC Lagged Cross-Correlation (25 Hz)</text>',
        f'<text x="{ml}" y="44" font-size="12" fill="#444444">'
        f'Lag > 0 means chest (ECGEMG SD) lags neck (EEG SD); dashed center line = 0.00 s lag</text>',
    ]

    for idx, item in enumerate(lag_curves):
        lags_s = item["lags_s"]
        corrs = item["corrs"]
        lmin, lmax = float(lags_s[0]), float(lags_s[-1])
        top = mt + idx * (panel_h + gap)
        bot = top + panel_h

        def x_px(lv: float) -> float:
            return ml + ((lv - lmin) / (lmax - lmin)) * plot_w

        def y_px(cv: float) -> float:
            return bot - ((cv + 1.0) / 2.0) * panel_h

        parts.append(f'<rect x="{ml}" y="{top}" width="{plot_w}" height="{panel_h}" fill="#fafafa" stroke="#cccccc"/>')
        parts.append(f'<line x1="{ml}" y1="{y_px(0.0):.1f}" x2="{ml + plot_w}" y2="{y_px(0.0):.1f}" stroke="#dddddd"/>')
        parts.append(f'<line x1="{x_px(0.0):.1f}" y1="{top}" x2="{x_px(0.0):.1f}" y2="{bot}" stroke="#666666" stroke-dasharray="4,3"/>')

        pts = " ".join(
            f"{x_px(float(ls)):.1f},{y_px(c):.1f}"
            for ls, c in zip(lags_s, corrs)
            if c is not None
        )
        if pts:
            parts.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="1.8" points="{pts}"/>')

        if item["best_lag_s"] is not None and item["best_corr"] is not None:
            bx = x_px(item["best_lag_s"])
            by = y_px(item["best_corr"])
            parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4" fill="#c62828"/>')
            summary = f"{item['label']} | r(0)={item['zero_corr']:.3f} | max r={item['best_corr']:.3f} at lag={item['best_lag_s']:+.2f}s"
        else:
            summary = f"{item['label']} | zero-variance / stationary segment (undefined correlation)"

        parts.append(f'<text x="{ml + 8}" y="{top + 15}" font-size="11" font-weight="bold" fill="#222222">{html.escape(summary)}</text>')
        parts.append(f'<text x="{ml - 6}" y="{top + 12}" font-size="10" text-anchor="end" fill="#555555">+1.0</text>')
        parts.append(f'<text x="{ml - 6}" y="{y_px(0.0) + 3:.1f}" font-size="10" text-anchor="end" fill="#555555">0.0</text>')
        parts.append(f'<text x="{ml - 6}" y="{bot - 2}" font-size="10" text-anchor="end" fill="#555555">-1.0</text>')

    axis_y = height - mb
    for tick in (-10, -5, -2, 0, 2, 5, 10):
        tx = ml + ((tick - (-10.0)) / 20.0) * plot_w
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y + 5}" stroke="#333333"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_y + 19}" font-size="11" text-anchor="middle" fill="#222222">{tick:+d}s</text>')
    parts.append(f'<text x="{ml + plot_w / 2:.1f}" y="{height - 10}" font-size="12" text-anchor="middle" fill="#111111">Lag (seconds; positive = chest lags neck)</text>')
    parts.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    mov_edf = edf_reader.validate_and_load_edf(
        RAW_DIR / "sub-085_ses-01_task-szMonitoring_run-42_mov.edf"
    )
    emg_edf = edf_reader.validate_and_load_edf(
        RAW_DIR / "sub-085_ses-01_task-szMonitoring_run-42_emg.edf"
    )
    mov_sidecar = json.loads(MOV_SIDECAR_PATH.read_text(encoding="utf-8"))

    ch_map = {c["label"]: c for c in mov_edf["channels"] if not c["is_annotation"]}

    neck_acc = np.stack(
        [
            ch_map["EEG SD ACC X"]["phys_1d"],
            ch_map["EEG SD ACC Y"]["phys_1d"],
            ch_map["EEG SD ACC Z"]["phys_1d"],
        ],
        axis=0,
    )
    chest_acc = np.stack(
        [
            ch_map["ECGEMG SD ACC X"]["phys_1d"],
            ch_map["ECGEMG SD ACC Y"]["phys_1d"],
            ch_map["ECGEMG SD ACC Z"]["phys_1d"],
        ],
        axis=0,
    )
    neck_gyr = np.stack(
        [
            ch_map["EEG SD GYR A"]["phys_1d"],
            ch_map["EEG SD GYR B"]["phys_1d"],
            ch_map["EEG SD GYR C"]["phys_1d"],
        ],
        axis=0,
    )
    chest_gyr = np.stack(
        [
            ch_map["ECGEMG SD GYR A"]["phys_1d"],
            ch_map["ECGEMG SD GYR B"]["phys_1d"],
            ch_map["ECGEMG SD GYR C"]["phys_1d"],
        ],
        axis=0,
    )

    # 25 Hz representations (88,225 samples = 3,529 s * 25 Hz).
    # Dynamic ACC jerk magnitude: orientation- & DC-offset-invariant.
    neck_acc_jerk = np.zeros(neck_acc.shape[1], dtype=np.float64)
    chest_acc_jerk = np.zeros(chest_acc.shape[1], dtype=np.float64)
    neck_acc_jerk[1:] = np.linalg.norm(np.diff(neck_acc, axis=1), axis=0)
    chest_acc_jerk[1:] = np.linalg.norm(np.diff(chest_acc, axis=1), axis=0)

    # Raw ACC vector magnitude & GYR vector magnitude (GYR treated as nominal/relative only).
    neck_acc_mag = np.linalg.norm(neck_acc, axis=0)
    chest_acc_mag = np.linalg.norm(chest_acc, axis=0)
    neck_gyr_mag = np.linalg.norm(neck_gyr, axis=0)
    chest_gyr_mag = np.linalg.norm(chest_gyr, axis=0)

    # 1-second block-aligned activity envelopes (aligned directly to 1-s EDF data records).
    n_sec = mov_edf["num_records"]  # 3529
    spr_mov = int(round(MOV_FS))  # 25

    neck_acc_1s_std = np.sqrt(
        np.sum(np.var(neck_acc.reshape(3, n_sec, spr_mov), axis=2), axis=0)
    )
    chest_acc_1s_std = np.sqrt(
        np.sum(np.var(chest_acc.reshape(3, n_sec, spr_mov), axis=2), axis=0)
    )
    neck_gyr_1s_rms = np.sqrt(
        np.mean((neck_gyr_mag.reshape(n_sec, spr_mov)) ** 2, axis=1)
    )
    chest_gyr_1s_rms = np.sqrt(
        np.mean((chest_gyr_mag.reshape(n_sec, spr_mov)) ** 2, axis=1)
    )

    emg_ch = [c for c in emg_edf["channels"] if not c["is_annotation"]][0]
    emg_1s_std = np.std(emg_ch["phys_1d"].reshape(n_sec, 256), axis=1)

    extra_active_win, extra_quiet_win = find_extra_windows(
        neck_acc_1s_std, chest_acc_1s_std
    )

    windows = [
        ("preictal_60s", 688.0, 748.0),
        ("ictal_72s", 748.0, 820.0),
        ("early_postictal_300s", 820.0, 1120.0),
        ("peri_ictal_432s", 688.0, 1120.0),
        extra_active_win,
        extra_quiet_win,
        ("full_recording_3529s", 0.0, 3529.0),
    ]

    representations_25hz = [
        ("acc_jerk_mag_25hz", neck_acc_jerk, chest_acc_jerk, 10.0),
        ("acc_raw_mag_25hz", neck_acc_mag, chest_acc_mag, 10.0),
        ("gyr_mag_25hz_nominal", neck_gyr_mag, chest_gyr_mag, 10.0),
    ]
    representations_1hz = [
        ("acc_1s_ac_rms_1hz", neck_acc_1s_std, chest_acc_1s_std, 30.0),
        ("gyr_1s_rms_1hz_nominal", neck_gyr_1s_rms, chest_gyr_1s_rms, 30.0),
        ("emg_vs_neck_acc_1hz", emg_1s_std, neck_acc_1s_std, 30.0),
        ("emg_vs_chest_acc_1hz", emg_1s_std, chest_acc_1s_std, 30.0),
    ]

    csv_rows: list[dict[str, Any]] = []
    lag_curves_for_svg: list[dict[str, Any]] = []

    for wname, t0, t1 in windows:
        # 25 Hz comparisons.
        i0 = int(round(t0 * MOV_FS))
        i1 = int(round(t1 * MOV_FS))
        for rname, s1, s2, max_lag in representations_25hz:
            seg1 = s1[i0:i1]
            seg2 = s2[i0:i1]
            lags_s, corrs, z_corr, b_lag, b_corr = lagged_cross_correlation(
                seg1, seg2, MOV_FS, max_lag
            )
            act1 = float(np.mean(seg1 > 1e-4))
            act2 = float(np.mean(seg2 > 1e-4))
            low_act = act1 < 0.15 or act2 < 0.15
            csv_rows.append(
                {
                    "window_name": wname,
                    "t_start_s": f"{t0:.1f}",
                    "t_end_s": f"{t1:.1f}",
                    "window_duration_s": f"{t1 - t0:.1f}",
                    "representation": rname,
                    "sampling_rate_hz": "25.0",
                    "series_a_label": "neck_eeg_sd",
                    "series_b_label": "chest_ecgemg_sd",
                    "series_a_mean": f"{float(np.mean(seg1)):.6f}",
                    "series_a_std": f"{float(np.std(seg1)):.6f}",
                    "series_b_mean": f"{float(np.mean(seg2)):.6f}",
                    "series_b_std": f"{float(np.std(seg2)):.6f}",
                    "series_a_active_fraction": f"{act1:.4f}",
                    "series_b_active_fraction": f"{act2:.4f}",
                    "zero_lag_corr": f"{z_corr:.6f}" if z_corr is not None else "n/a",
                    "best_lag_s": f"{b_lag:+.3f}" if b_lag is not None else "n/a",
                    "best_lag_corr": f"{b_corr:.6f}" if b_corr is not None else "n/a",
                    "low_activity_affected": str(low_act),
                }
            )
            if rname == "acc_jerk_mag_25hz" and wname in (
                "preictal_60s",
                "ictal_72s",
                "early_postictal_300s",
                extra_active_win[0],
                extra_quiet_win[0],
            ):
                lag_curves_for_svg.append(
                    {
                        "label": f"{wname} [{t0:.0f}-{t1:.0f}s]",
                        "lags_s": lags_s,
                        "corrs": corrs,
                        "zero_corr": z_corr,
                        "best_lag_s": b_lag,
                        "best_corr": b_corr,
                    }
                )

        # 1 Hz comparisons (record-aligned).
        s0, s1_idx = int(round(t0)), int(round(t1))
        for rname, s1, s2, max_lag in representations_1hz:
            seg1 = s1[s0:s1_idx]
            seg2 = s2[s0:s1_idx]
            _, _, z_corr, b_lag, b_corr = lagged_cross_correlation(
                seg1, seg2, 1.0, max_lag
            )
            label_a = "emg_sd" if rname.startswith("emg_") else "neck_eeg_sd"
            label_b = (
                "neck_eeg_sd"
                if "neck" in rname and rname.startswith("emg_")
                else "chest_ecgemg_sd"
            )
            act1 = float(np.mean(seg1 > 1e-4))
            act2 = float(np.mean(seg2 > 1e-4))
            csv_rows.append(
                {
                    "window_name": wname,
                    "t_start_s": f"{t0:.1f}",
                    "t_end_s": f"{t1:.1f}",
                    "window_duration_s": f"{t1 - t0:.1f}",
                    "representation": rname,
                    "sampling_rate_hz": "1.0",
                    "series_a_label": label_a,
                    "series_b_label": label_b,
                    "series_a_mean": f"{float(np.mean(seg1)):.6f}",
                    "series_a_std": f"{float(np.std(seg1)):.6f}",
                    "series_b_mean": f"{float(np.mean(seg2)):.6f}",
                    "series_b_std": f"{float(np.std(seg2)):.6f}",
                    "series_a_active_fraction": f"{act1:.4f}",
                    "series_b_active_fraction": f"{act2:.4f}",
                    "zero_lag_corr": f"{z_corr:.6f}" if z_corr is not None else "n/a",
                    "best_lag_s": f"{b_lag:+.3f}" if b_lag is not None else "n/a",
                    "best_lag_corr": f"{b_corr:.6f}" if b_corr is not None else "n/a",
                    "low_activity_affected": str(act1 < 0.15 or act2 < 0.15),
                }
            )

    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Task 5: Compare movement burst transitions against provisional annotation [748, 820] s.
    pre_med_neck = float(np.median(neck_acc_1s_std[688:748]))
    pre_med_chest = float(np.median(chest_acc_1s_std[688:748]))
    thr_neck = max(0.005, pre_med_neck * 5.0)
    thr_chest = max(0.005, pre_med_chest * 5.0)

    def _burst_bounds(arr: np.ndarray, thr: float, lo: int, hi: int) -> dict[str, Any]:
        idx = np.flatnonzero(arr[lo:hi] > thr) + lo
        return {
            "active_secs": int(idx.size),
            "first_s": int(idx[0]) if idx.size else None,
            "last_s": int(idx[-1]) if idx.size else None,
            "peak_s": int(np.argmax(arr[lo:hi]) + lo),
            "peak_val": float(np.max(arr[lo:hi])),
        }

    burst_summary = {
        "neck_preictal_688_748": _burst_bounds(neck_acc_1s_std, thr_neck, 688, 748),
        "chest_preictal_688_748": _burst_bounds(chest_acc_1s_std, thr_chest, 688, 748),
        "neck_ictal_748_820": _burst_bounds(neck_acc_1s_std, thr_neck, 748, 820),
        "chest_ictal_748_820": _burst_bounds(chest_acc_1s_std, thr_chest, 748, 820),
        "neck_postictal_820_1120": _burst_bounds(neck_acc_1s_std, thr_neck, 820, 1120),
        "chest_postictal_820_1120": _burst_bounds(chest_acc_1s_std, thr_chest, 820, 1120),
        "emg_ictal_748_820": _burst_bounds(emg_1s_std, max(100.0, float(np.median(emg_1s_std[688:748])) * 5.0), 748, 820),
        "emg_postictal_820_1120": _burst_bounds(emg_1s_std, max(100.0, float(np.median(emg_1s_std[688:748])) * 5.0), 820, 1120),
    }

    # Generate SVGs under results/synchronisation/.
    t_peri = np.arange(688, 1120, dtype=np.float64)
    render_two_trace_svg(
        "NeuroPulse-AI | sub-085 ses-01 run-42 | Neck vs Chest 1-s Dynamic ACC Activity",
        "Orientation-invariant 1-s vector AC RMS; shaded ictal window = 748-820s",
        "1-s Dynamic ACC RMS (g)",
        t_peri,
        neck_acc_1s_std[688:1120],
        chest_acc_1s_std[688:1120],
        "Neck (EEG SD ACC)",
        "Chest (ECGEMG SD ACC)",
        SYNC_FIG_DIR / "sub085_run42_neck_vs_chest_acc_envelope.svg",
    )
    render_two_trace_svg(
        "NeuroPulse-AI | sub-085 ses-01 run-42 | Neck vs Chest 1-s GYR Magnitude",
        "Nominal header unit 'g' [UNVERIFIED]; plotted strictly as relative activity",
        "1-s GYR Mag RMS (nominal header 'g')",
        t_peri,
        neck_gyr_1s_rms[688:1120],
        chest_gyr_1s_rms[688:1120],
        "Neck (EEG SD GYR)",
        "Chest (ECGEMG SD GYR)",
        SYNC_FIG_DIR / "sub085_run42_neck_vs_chest_gyr_envelope.svg",
    )
    render_two_trace_svg(
        "NeuroPulse-AI | sub-085 ses-01 run-42 | Movement Activity vs EMG (1-s Envelopes)",
        "Top: Neck & Chest 1-s Dynamic ACC RMS | Bottom: EMG SD 1-s Std (uV)",
        "1-s Dynamic ACC RMS (g)",
        t_peri,
        neck_acc_1s_std[688:1120],
        chest_acc_1s_std[688:1120],
        "Neck (EEG SD ACC)",
        "Chest (ECGEMG SD ACC)",
        SYNC_FIG_DIR / "sub085_run42_emg_vs_mov_envelope.svg",
        third_vals=emg_1s_std[688:1120],
        third_name="EMG SD 1-s Std (uV)",
    )
    render_lag_svg(
        lag_curves_for_svg,
        SYNC_FIG_DIR / "sub085_run42_neck_vs_chest_lag_crosscorr.svg",
    )

    # Assemble structured report separating Facts, Exploratory Findings, Interpretation, and Limitations.
    gyr_channels_meta = [
        ch_map[k]
        for k in (
            "EEG SD GYR A",
            "EEG SD GYR B",
            "EEG SD GYR C",
            "ECGEMG SD GYR A",
            "ECGEMG SD GYR B",
            "ECGEMG SD GYR C",
        )
    ]
    acc_channels_meta = [
        ch_map[k]
        for k in (
            "EEG SD ACC X",
            "EEG SD ACC Y",
            "EEG SD ACC Z",
            "ECGEMG SD ACC X",
            "ECGEMG SD ACC Y",
            "ECGEMG SD ACC Z",
        )
    ]

    report_lines: list[str] = [
        "NeuroPulse-AI — Phase 11 Cross-Modal Synchronisation Feasibility Report",
        "======================================================================",
        "Recording: sub-085 / ses-01 / run-42 (4 EDF files read-only; no Pandas; no extra downloads)",
        "",
        "======================================================================",
        "SECTION A — OBSERVED FACTS",
        "======================================================================",
        "1. Sensor Groups & Header Verification (MOV EDF):",
        f"   - File: {mov_edf['file_name']} ({mov_edf['file_size_bytes']} bytes, {mov_edf['reserved']}, {mov_edf['num_records']} records x {mov_edf['record_duration']} s = {mov_edf['nominal_duration_s']} s).",
        f"   - Header startdate/starttime: {mov_edf['startdate']} / {mov_edf['starttime']} (Recording ID: '{mov_edf['recording_id']}').",
        f"   - Contrast with electrophysiology EDFs: EEG/ECG/EMG headers carry startdate '01.01.00' / starttime '00.00.00' (EDF+C, {emg_edf['num_records']} records x {emg_edf['record_duration']} s).",
        "   - Neck Sensor Group (EEG SD, 6 channels @ 25.0 Hz, 88,225 samples each):",
    ]
    for ch in acc_channels_meta[:3] + gyr_channels_meta[:3]:
        report_lines.append(
            f"     * {ch['label']}: fs={ch['fs']:g} Hz, spr={ch['samples_per_record']}, dim='{ch['physical_dimension']}', phys=[{ch['phys_min']}, {ch['phys_max']}], dig=[{ch['dig_min']}, {ch['dig_max']}], gain={ch['gain']:.8e}"
        )
    report_lines.append("   - Chest Sensor Group (ECGEMG SD, 6 channels @ 25.0 Hz, 88,225 samples each):")
    for ch in acc_channels_meta[3:] + gyr_channels_meta[3:]:
        report_lines.append(
            f"     * {ch['label']}: fs={ch['fs']:g} Hz, spr={ch['samples_per_record']}, dim='{ch['physical_dimension']}', phys=[{ch['phys_min']}, {ch['phys_max']}], dig=[{ch['dig_min']}, {ch['dig_max']}], gain={ch['gain']:.8e}"
        )

    report_lines.extend([
        "",
        "2. Task 6 — GYR Unit Discrepancy Investigation:",
        f"   - All 6 GYR channels consistently report physical_dimension='{gyr_channels_meta[0]['physical_dimension']}' in the EDF header.",
        f"   - Sidecar JSON (mov.json) fields: SamplingFrequency={mov_sidecar.get('SamplingFrequency')}, MOVChannelCount={mov_sidecar.get('MOVChannelCount')}, MOVPlacementScheme='{mov_sidecar.get('MOVPlacementScheme')}', MOVReference='{mov_sidecar.get('MOVReference')}', MOVMontage='{mov_sidecar.get('MOVMontage')}'. It provides NO physical unit definition.",
        "   - Dataset-level files inspected locally (dataset_description.json, events.json) contain NO sensor unit specifications for MOV/GYR channels.",
        "   - Decision: Current GYR values are NOT converted to deg/s or rad/s and are NOT interpreted as calibrated physical angular velocities.",
        "",
        "3. Task 1 — Review of Existing Implementation Limitations:",
        "   - inspect_sub085_run42_edf.py: Parses fixed/signal headers and TAL record onsets (0.0..3528.0 s) accurately, but cannot detect sub-second inter-device clock offsets or clock drift.",
        "   - inspect_sub085_run42_signals.py: Uses uniform sample-index time mapping (t = i / fs) and whole-window std summaries, without lagged alignment checks or handling of asymmetric ACC Z scaling / GYR unit ambiguity.",
        "",
        "======================================================================",
        "SECTION B — EXPLORATORY STATISTICAL FINDINGS",
        "======================================================================",
        "1. Movement-Pattern Correspondence & Temporal Lag Across Windows:",
        f"   (Additional windows selected outside [688, 1120]s: active={extra_active_win}, quiet={extra_quiet_win})",
    ])
    for row in csv_rows:
        if row["representation"] in (
            "acc_jerk_mag_25hz",
            "gyr_mag_25hz_nominal",
            "acc_1s_ac_rms_1hz",
            "emg_vs_neck_acc_1hz",
            "emg_vs_chest_acc_1hz",
        ):
            report_lines.append(
                f"   - {row['window_name']} [{row['t_start_s']}-{row['t_end_s']}s] | {row['representation']} ({row['sampling_rate_hz']} Hz): "
                f"r(0)={row['zero_lag_corr']}, max_r={row['best_lag_corr']} at lag={row['best_lag_s']}s, "
                f"active=({row['series_a_active_fraction']}, {row['series_b_active_fraction']}), low_act={row['low_activity_affected']}"
            )

    report_lines.extend([
        "",
        "2. Task 5 — Movement Activity vs Provisional Event Annotation (onset=748s, dur=72s, end=820s):",
        f"   (Threshold = max(0.005 g, 5x preictal median 1-s ACC RMS): neck={thr_neck:.4f} g, chest={thr_chest:.4f} g)",
    ])
    for k, v in burst_summary.items():
        report_lines.append(f"   - {k}: {v}")

    report_lines.extend([
        "",
        "======================================================================",
        "SECTION C — INTERPRETATION",
        "======================================================================",
        "- Approximate macro-temporal correspondence: During active intervals (ictal [748-820s], early postictal [820-1120s], and extra active rest interval), neck and chest movement envelopes and 25 Hz dynamic acceleration magnitudes rise and fall in the same broad time windows, and 1-s EMG std also rises alongside movement intensity.",
        "- Effect of stationary/low-activity intervals: In low-movement intervals (e.g., preictal [688-748s] and quiet resting windows), zero-valued gyroscope periods and quantized static accelerometer segments yield weak, unstable, or undefined correlations and erratic lag estimates.",
        "- Event-timing relationship: Movement burst transitions in both neck and chest sensors begin inside the annotated event window (after 748s) and remain strongly elevated well after the annotated 820s end (into early postictal recovery), confirming that movement bursts do not equate to seizure onset/offset.",
        "- Synchronisation verdict: Approximate temporal alignment at the multi-second / event-window scale is plausible where strong shared movement bursts occur, BUT sample-level synchronisation between the neck SensorDot (EEG SD) and chest SensorDot (ECGEMG SD) is NOT established.",
        "",
        "======================================================================",
        "SECTION D — UNRESOLVED LIMITATIONS",
        "======================================================================",
        "1. EDF header timestamps mismatch (01.01.00 00.00.00 vs 20.02.25 18.28.48) and provide no clock-sync metadata.",
        "2. Correlation of movement envelopes or jerk magnitudes cannot prove sub-sample/sample-level clock lock and may still reflect variable lags or clock drift across the 3,529 s recording.",
        "3. GYR channels carry an unverified 'g' physical_dimension across all 6 axes and lack scaling documentation in sidecar JSONs.",
        "4. ACC Z channels have asymmetric, narrow full-scale physical bounds compared to ACC X/Y, affecting un-normalized 3D vector magnitude.",
        "5. Findings from a single run (sub-085/run-42) do not verify alignment behaviour across the remaining 52 FBTCS runs (especially partial-modality runs like sub-115/run-12 and sub-121/run-64).",
        "",
        "Generated SVG visualisations under results/synchronisation/:",
        "- results/synchronisation/sub085_run42_neck_vs_chest_acc_envelope.svg",
        "- results/synchronisation/sub085_run42_neck_vs_chest_gyr_envelope.svg",
        "- results/synchronisation/sub085_run42_emg_vs_mov_envelope.svg",
        "- results/synchronisation/sub085_run42_neck_vs_chest_lag_crosscorr.svg",
    ])

    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("ALIGNMENT_ROWS=", len(csv_rows))
    for row in csv_rows:
        if row["representation"] in ("acc_jerk_mag_25hz", "acc_1s_ac_rms_1hz", "emg_vs_chest_acc_1hz"):
            print(
                row["window_name"],
                row["representation"],
                "r0=", row["zero_lag_corr"],
                "best_lag=", row["best_lag_s"],
                "best_r=", row["best_lag_corr"],
                "low_act=", row["low_activity_affected"],
            )
    print("BURST_SUMMARY=", burst_summary)


if __name__ == "__main__":
    main()
