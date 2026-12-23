"""Phase 12: Cross-participant representative recording validation.

Performs controlled streaming EDF downloads for:
  - Case A: sub-115 / ses-01 / run-12 (eeg|mov)
  - Case B: sub-121 / ses-01 / run-64 (eeg|ecg|emg)
  - Case C: sub-124 / ses-01 / run-47 (eeg|ecg|emg|mov)

Compares all three new cases against the baseline recording sub-085 / ses-01 / run-42
across EDF structure, BIDS sidecars, signal quality, GYR units, and cross-modal
synchronisation feasibility.

Outputs:
  - data/metadata/phase12_download_manifest.csv
  - data/metadata/phase12_recording_validation.csv
  - data/metadata/phase12_cross_participant_report.txt
  - results/phase12_validation/*.svg

Preserves existing EDFs, opens all EDFs read-only, does not import Pandas,
does not install packages, and does not perform ML or research feature extraction.
"""

from __future__ import annotations

import csv
import html
import json
import pathlib
import sys
from typing import Any

import numpy as np
import requests

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_edf as edf_hdr  # noqa: E402
import inspect_sub085_run42_signals as edf_sig  # noqa: E402
import investigate_sub085_run42_alignment as align_mod  # noqa: E402

AVAILABILITY_CSV = pathlib.Path("data/metadata/fbtcs_multimodal_availability.csv")
INVENTORY_CSV = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")
CACHE_DIR = pathlib.Path("data/metadata/cache")
RAW_ROOT = pathlib.Path("data/raw")

MANIFEST_CSV = pathlib.Path("data/metadata/phase12_download_manifest.csv")
VALIDATION_CSV = pathlib.Path("data/metadata/phase12_recording_validation.csv")
REPORT_TXT = pathlib.Path("data/metadata/phase12_cross_participant_report.txt")
FIG_DIR = pathlib.Path("results/phase12_validation")

BASE_URL = "https://data.nemar.org/on005873/v1.0.0"
MODALITIES = ("eeg", "ecg", "emg", "mov")

CASES = [
    ("Baseline", "sub-085", "ses-01", "run-42", "Four-modality baseline from Phases 9-11"),
    ("Case_A_EEG_MOV", "sub-115", "ses-01", "run-12", "Representative run missing ECG and EMG"),
    ("Case_B_EEG_ECG_EMG", "sub-121", "ses-01", "run-64", "Representative run missing MOV"),
    (
        "Case_C_All_Four",
        "sub-124",
        "ses-01",
        "run-47",
        "Independent 4-modality participant with compact size (8.88 MiB), 12-ch MOV, and 1,610 s postictal window",
    ),
]


def load_csv_maps() -> tuple[dict[tuple[str, str, str], dict[str, str]], dict[tuple[str, str, str], dict[str, str]]]:
    with AVAILABILITY_CSV.open("r", encoding="utf-8", newline="") as f:
        avail = {(r["participant_id"], r["session"], r["run"]): r for r in csv.DictReader(f)}
    with INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        events = {(r["participant_id"], r["session"], r["run"]): r for r in csv.DictReader(f)}
    return avail, events


def download_case_edfs(
    cases: list[tuple[str, str, str, str, str]],
    avail_map: dict[tuple[str, str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """Download EDFs for Cases A, B, C without overwriting existing files."""
    manifest_rows: list[dict[str, Any]] = []

    for case_label, pid, ses, run, _reason in cases:
        if case_label == "Baseline":
            continue
        ar = avail_map[(pid, ses, run)]
        dest_dir = RAW_ROOT / pid / ses / run
        dest_dir.mkdir(parents=True, exist_ok=True)

        for mod in MODALITIES:
            if ar[f"{mod}_available"] != "True":
                continue
            rel_path = ar[f"{mod}_edf_file"]
            expected_bytes = int(ar[f"{mod}_edf_size_bytes"])
            url = f"{BASE_URL}/{rel_path}"
            local_path = dest_dir / pathlib.Path(rel_path).name

            row: dict[str, Any] = {
                "case_label": case_label,
                "participant_id": pid,
                "session": ses,
                "run": run,
                "modality": mod,
                "remote_relative_path": rel_path,
                "download_url": url,
                "local_path": local_path.as_posix(),
                "expected_size_bytes": expected_bytes,
                "actual_size_bytes": "",
                "size_match": "",
                "edf_header_size_match": "",
                "download_status": "",
                "http_status": "",
                "error_message": "",
            }

            if local_path.exists():
                actual = local_path.stat().st_size
                row["actual_size_bytes"] = actual
                row["size_match"] = str(actual == expected_bytes)
                row["http_status"] = "n/a (existing)"
                if actual == expected_bytes:
                    row["download_status"] = "existing_preserved"
                else:
                    row["download_status"] = "existing_size_mismatch"
                    row["error_message"] = (
                        f"Existing file size {actual} != expected {expected_bytes}; preserved without overwrite"
                    )
                manifest_rows.append(row)
                continue

            tmp_path = local_path.with_suffix(local_path.suffix + ".part")
            try:
                with requests.get(url, stream=True, timeout=60) as resp:
                    row["http_status"] = str(resp.status_code)
                    if resp.status_code != 200:
                        row["download_status"] = "http_error"
                        row["error_message"] = f"HTTP {resp.status_code}"
                        manifest_rows.append(row)
                        continue
                    with tmp_path.open("wb") as out_f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                out_f.write(chunk)

                actual = tmp_path.stat().st_size
                row["actual_size_bytes"] = actual
                row["size_match"] = str(actual == expected_bytes)
                if actual != expected_bytes:
                    tmp_path.unlink(missing_ok=True)
                    row["download_status"] = "size_mismatch"
                    row["error_message"] = f"Downloaded {actual} != expected {expected_bytes}"
                else:
                    tmp_path.replace(local_path)
                    row["download_status"] = "downloaded"
            except requests.RequestException as exc:
                tmp_path.unlink(missing_ok=True)
                row["download_status"] = "request_error"
                row["error_message"] = f"{type(exc).__name__}: {exc}"

            manifest_rows.append(row)

    return manifest_rows


def inspect_channel_custom_windows(
    mod: str,
    ch: dict[str, Any],
    num_records: int,
    rec_dur: float,
    onset_s: float,
    duration_s: float,
) -> dict[str, Any]:
    """Compute full-recording and case-specific preictal/ictal/postictal metrics."""
    dig = ch["dig_1d"]
    dig_2d = ch["dig_2d"]
    phys = ch["phys_1d"]
    fs = ch["fs"]
    spr = ch["samples_per_record"]
    dmin, dmax = ch["dig_min"], ch["dig_max"]

    nan_count = int(np.isnan(phys).sum())
    inf_count = int(np.isinf(phys).sum())
    zero_dig_count = int(np.sum(dig == 0))
    clip_min_count = int(np.sum(dig <= dmin))
    clip_max_count = int(np.sum(dig >= dmax))

    flat_1s = edf_sig.detect_constant_runs(dig, min_len=spr)
    flat_1s_s = sum(r["length_samples"] for r in flat_1s) / fs
    flat_1s_max_s = max((r["length_samples"] / fs for r in flat_1s), default=0.0)

    const_records_count = int(np.sum(np.all(dig_2d == dig_2d[:, :1], axis=1)))
    zero_records_count = int(np.sum(np.all(dig_2d == 0, axis=1)))

    clip_min_len = max(2, int(round(0.1 * fs)))
    clip_runs_low = [r for r in edf_sig.detect_constant_runs(dig, clip_min_len) if r["digital_value"] <= dmin]
    clip_runs_high = [r for r in edf_sig.detect_constant_runs(dig, clip_min_len) if r["digital_value"] >= dmax]

    diffs = np.abs(np.diff(phys))
    boundary_mask = np.zeros(diffs.size, dtype=bool)
    if num_records > 1:
        boundary_mask[np.arange(1, num_records) * spr - 1] = True
    bound_diffs = diffs[boundary_mask] if np.any(boundary_mask) else np.array([0.0])
    abrupt_thresh = 0.25 * (ch["phys_max"] - ch["phys_min"])

    end_s = onset_s + duration_s
    win_defs = (
        ("preictal_60s", max(0.0, onset_s - 60.0), onset_s),
        ("ictal", onset_s, end_s),
        ("postictal_300s", end_s, min(num_records * rec_dur, end_s + 300.0)),
    )
    win_stats: dict[str, dict[str, Any]] = {}
    for wname, t0, t1 in win_defs:
        i0 = int(round(t0 * fs))
        i1 = int(round(t1 * fs))
        expected_n = max(0, i1 - i0)
        seg_phys = phys[i0:i1]
        seg_dig = dig[i0:i1]
        seg_flat = edf_sig.detect_constant_runs(seg_dig, min_len=spr)
        seg_clip = int(np.sum((seg_dig <= dmin) | (seg_dig >= dmax)))
        win_stats[wname] = {
            "t_start_s": t0,
            "t_end_s": t1,
            "expected_samples": expected_n,
            "actual_samples": int(seg_phys.size),
            "complete": seg_phys.size == expected_n and expected_n > 0,
            "std_phys": float(np.std(seg_phys)) if seg_phys.size else 0.0,
            "flatline_1s_s": sum(r["length_samples"] for r in seg_flat) / fs,
            "clip_samples": seg_clip,
        }

    return {
        "modality": mod,
        "channel_index": ch["index"],
        "channel_label": ch["label"],
        "sampling_frequency_hz": fs,
        "samples_per_record": spr,
        "physical_dimension": ch["physical_dimension"],
        "phys_min": ch["phys_min"],
        "phys_max": ch["phys_max"],
        "dig_min": dmin,
        "dig_max": dmax,
        "total_samples": int(phys.size),
        "min_phys": float(np.min(phys)),
        "max_phys": float(np.max(phys)),
        "mean_phys": float(np.mean(phys)),
        "std_phys": float(np.std(phys)),
        "zero_dig_count": zero_dig_count,
        "zero_dig_pct": 100.0 * zero_dig_count / phys.size,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "flatline_1s_segments": len(flat_1s),
        "flatline_1s_total_s": flat_1s_s,
        "flatline_1s_max_s": flat_1s_max_s,
        "constant_1s_records": const_records_count,
        "zero_1s_records": zero_records_count,
        "clip_dig_min_count": clip_min_count,
        "clip_dig_max_count": clip_max_count,
        "clip_runs_ge_0p1s": len(clip_runs_low) + len(clip_runs_high),
        "max_abs_diff_phys": float(np.max(diffs)),
        "max_boundary_diff_phys": float(np.max(bound_diffs)),
        "abrupt_jumps_total": int(np.sum(diffs > abrupt_thresh)),
        "abrupt_jumps_boundary": int(np.sum(bound_diffs > abrupt_thresh)),
        "windows": win_stats,
    }


def render_multi_panel_envelope_svg(
    title: str,
    subtitle: str,
    t_vals: np.ndarray,
    panels: list[tuple[str, np.ndarray, str]],
    onset_s: float,
    end_s: float,
    out_svg: pathlib.Path,
) -> None:
    """Render stacked 1-s envelope panels around an event window in pure SVG."""
    width = 1200
    ml, mr, mt, mb = 85, 30, 60, 50
    panel_h = 125
    gap = 30
    plot_w = width - ml - mr
    height = mt + len(panels) * panel_h + (len(panels) - 1) * gap + mb
    t0, t1 = float(t_vals[0]), float(t_vals[-1])

    def x_px(t: float) -> float:
        return ml + ((t - t0) / max(1e-6, (t1 - t0))) * plot_w

    ix0, ix1 = x_px(onset_s), x_px(end_s)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif;">',
        f'<text x="{ml}" y="26" font-size="16" font-weight="bold" fill="#111111">{html.escape(title)}</text>',
        f'<text x="{ml}" y="44" font-size="12" fill="#444444">{html.escape(subtitle)}</text>',
    ]

    for idx, (label, vals, color) in enumerate(panels):
        top = mt + idx * (panel_h + gap)
        bot = top + panel_h
        ymax = max(float(np.max(vals)), 1e-6) * 1.08

        def y_px(v: float) -> float:
            return bot - (v / ymax) * panel_h

        parts.extend([
            f'<rect x="{ml}" y="{top}" width="{plot_w}" height="{panel_h}" fill="#fafafa" stroke="#cccccc"/>',
            f'<rect x="{ix0:.2f}" y="{top}" width="{ix1 - ix0:.2f}" height="{panel_h}" fill="#fde2e2" opacity="0.7"/>',
            f'<line x1="{ix0:.2f}" y1="{top}" x2="{ix0:.2f}" y2="{bot}" stroke="#c62828" stroke-dasharray="4,3"/>',
            f'<line x1="{ix1:.2f}" y1="{top}" x2="{ix1:.2f}" y2="{bot}" stroke="#c62828" stroke-dasharray="4,3"/>',
        ])
        pts = " ".join(f"{x_px(float(t)):.1f},{y_px(float(v)):.1f}" for t, v in zip(t_vals, vals))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/>')
        parts.append(f'<text x="{ml + 8}" y="{top + 15}" font-size="11" font-weight="bold" fill="#222222">{html.escape(label)}</text>')
        parts.append(f'<text x="{ml - 6}" y="{top + 12}" font-size="10" text-anchor="end" fill="#555555">{ymax:.3f}</text>')
        parts.append(f'<text x="{ml - 6}" y="{bot - 2}" font-size="10" text-anchor="end" fill="#555555">0</text>')

    axis_y = height - mb
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tick = t0 + frac * (t1 - t0)
        tx = x_px(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y + 5}" stroke="#333333"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_y + 19}" font-size="11" text-anchor="middle" fill="#222222">{tick:.0f}s</text>')
    parts.append(f'<text x="{ml + plot_w / 2:.1f}" y="{height - 10}" font-size="12" text-anchor="middle" fill="#111111">Time from Recording Start (seconds)</text>')
    parts.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def analyze_case(
    case_label: str,
    pid: str,
    ses: str,
    run: str,
    reason: str,
    avail_row: dict[str, str],
    event_row: dict[str, str],
) -> dict[str, Any]:
    """Perform full EDF structural, signal-quality, and alignment validation for one run."""
    onset_s = float(event_row["onset"])
    duration_s = float(event_row["duration"])
    end_s = onset_s + duration_s
    rec_dir = RAW_ROOT / pid / ses / run

    edf_headers: dict[str, dict[str, Any]] = {}
    edf_signals: dict[str, dict[str, Any]] = {}
    sidecars: dict[str, dict[str, Any]] = {}
    channel_metrics: list[dict[str, Any]] = []

    for mod in MODALITIES:
        if avail_row[f"{mod}_available"] != "True":
            continue
        edf_rel = avail_row[f"{mod}_edf_file"]
        edf_path = rec_dir / pathlib.Path(edf_rel).name
        sidecar_rel = avail_row[f"{mod}_sidecar_file"]
        sidecar_path = CACHE_DIR / "sidecars" / sidecar_rel

        hdr = edf_hdr.parse_edf_header(edf_path)
        sig_data = edf_sig.validate_and_load_edf(edf_path)
        sc = json.loads(sidecar_path.read_text(encoding="utf-8"))

        edf_headers[mod] = hdr
        edf_signals[mod] = sig_data
        sidecars[mod] = sc

        for ch in sig_data["channels"]:
            if ch["is_annotation"]:
                continue
            cm = inspect_channel_custom_windows(
                mod, ch, sig_data["num_records"], sig_data["record_duration"], onset_s, duration_s
            )
            channel_metrics.append(cm)

    # Cross-modal timing & MOV correlation analysis depending on available modalities.
    sync_findings: dict[str, Any] = {
        "startdates": {m: edf_headers[m]["startdate"] for m in edf_headers},
        "starttimes": {m: edf_headers[m]["starttime"] for m in edf_headers},
        "recording_ids": {m: edf_headers[m]["recording_id"] for m in edf_headers},
        "formats": {m: edf_headers[m]["format_classification"] for m in edf_headers},
        "sidecar_recording_types": {m: sidecars[m].get("RecordingType") for m in sidecars},
        "num_records": {m: edf_headers[m]["num_data_records"] for m in edf_headers},
        "nominal_durations_s": {m: edf_headers[m]["nominal_duration_s"] for m in edf_headers},
        "tal_discontinuities": {
            m: edf_headers[m]["tal_summary"].get("discontinuity_count") for m in edf_headers
        },
        "gyr_dims": [],
        "mov_sensor_groups": [],
        "correlations": [],
        "notes": [],
    }

    if "mov" in edf_signals:
        mov_chs = [c for c in edf_signals["mov"]["channels"] if not c["is_annotation"]]
        gyr_dims = sorted({c["physical_dimension"] for c in mov_chs if "GYR" in c["label"]})
        sync_findings["gyr_dims"] = gyr_dims
        mov_labels = [c["label"] for c in mov_chs]
        sync_findings["mov_sensor_groups"] = mov_labels

        has_neck = all(lbl in mov_labels for lbl in ("EEG SD ACC X", "EEG SD ACC Y", "EEG SD ACC Z"))
        has_chest = all(lbl in mov_labels for lbl in ("ECGEMG SD ACC X", "ECGEMG SD ACC Y", "ECGEMG SD ACC Z"))
        ch_map = {c["label"]: c for c in mov_chs}
        n_sec = edf_signals["mov"]["num_records"]

        if has_neck:
            neck_acc = np.stack([ch_map[f"EEG SD ACC {ax}"]["phys_1d"] for ax in ("X", "Y", "Z")], axis=0)
            neck_jerk = np.zeros(neck_acc.shape[1], dtype=np.float64)
            neck_jerk[1:] = np.linalg.norm(np.diff(neck_acc, axis=1), axis=0)
            neck_1s = np.sqrt(np.sum(np.var(neck_acc.reshape(3, n_sec, 25), axis=2), axis=0))
        else:
            neck_jerk = None
            neck_1s = None

        if has_chest:
            chest_acc = np.stack([ch_map[f"ECGEMG SD ACC {ax}"]["phys_1d"] for ax in ("X", "Y", "Z")], axis=0)
            chest_jerk = np.zeros(chest_acc.shape[1], dtype=np.float64)
            chest_jerk[1:] = np.linalg.norm(np.diff(chest_acc, axis=1), axis=0)
            chest_1s = np.sqrt(np.sum(np.var(chest_acc.reshape(3, n_sec, 25), axis=2), axis=0))
        else:
            chest_jerk = None
            chest_1s = None

        # Compare neck vs chest if both exist (Case C & Baseline).
        win_list = [
            ("preictal_60s", max(0.0, onset_s - 60.0), onset_s),
            ("ictal", onset_s, end_s),
            ("postictal_300s", end_s, min(float(n_sec), end_s + 300.0)),
            ("peri_ictal", max(0.0, onset_s - 60.0), min(float(n_sec), end_s + 300.0)),
            ("full_recording", 0.0, float(n_sec)),
        ]

        if neck_jerk is not None and chest_jerk is not None and neck_1s is not None and chest_1s is not None:
            lag_curves: list[dict[str, Any]] = []
            for wname, t0, t1 in win_list:
                i0, i1 = int(round(t0 * 25.0)), int(round(t1 * 25.0))
                lags_s, corrs, zc, bl, bc = align_mod.lagged_cross_correlation(
                    neck_jerk[i0:i1], chest_jerk[i0:i1], 25.0, 10.0
                )
                sync_findings["correlations"].append(
                    {
                        "window": wname,
                        "t0": t0,
                        "t1": t1,
                        "pair": "neck_vs_chest_acc_jerk_25hz",
                        "r0": zc,
                        "best_lag_s": bl,
                        "best_r": bc,
                    }
                )
                if wname in ("preictal_60s", "ictal", "postictal_300s", "full_recording"):
                    lag_curves.append(
                        {
                            "label": f"{wname} [{t0:.0f}-{t1:.0f}s]",
                            "lags_s": lags_s,
                            "corrs": corrs,
                            "zero_corr": zc,
                            "best_lag_s": bl,
                            "best_corr": bc,
                        }
                    )

                s0, s1_i = int(round(t0)), int(round(t1))
                _, _, zc1, bl1, bc1 = align_mod.lagged_cross_correlation(
                    neck_1s[s0:s1_i], chest_1s[s0:s1_i], 1.0, 30.0
                )
                sync_findings["correlations"].append(
                    {
                        "window": wname,
                        "t0": t0,
                        "t1": t1,
                        "pair": "neck_vs_chest_acc_1s_rms",
                        "r0": zc1,
                        "best_lag_s": bl1,
                        "best_r": bc1,
                    }
                )

            if case_label == "Case_C_All_Four":
                p0 = int(max(0, round(onset_s - 60.0)))
                p1 = int(min(n_sec, round(end_s + 300.0)))
                t_arr = np.arange(p0, p1, dtype=np.float64)
                align_mod.render_two_trace_svg(
                    f"NeuroPulse-AI | {pid} {ses} {run} | Neck vs Chest 1-s Dynamic ACC Activity",
                    f"Orientation-invariant 1-s AC RMS; shaded ictal={onset_s:.0f}-{end_s:.0f}s",
                    "1-s Dynamic ACC RMS (g)",
                    t_arr,
                    neck_1s[p0:p1],
                    chest_1s[p0:p1],
                    "Neck (EEG SD ACC)",
                    "Chest (ECGEMG SD ACC)",
                    FIG_DIR / f"{pid}_{run}_neck_vs_chest_acc_envelope.svg",
                )
                # Update lag plot title properly by calling render_lag_svg
                align_mod.render_lag_svg(
                    lag_curves,
                    FIG_DIR / f"{pid}_{run}_neck_vs_chest_lag_crosscorr.svg",
                )

        # Case A (EEG + MOV only): plot EEG 1-s std vs Neck MOV 1-s ACC RMS.
        if case_label == "Case_A_EEG_MOV" and neck_1s is not None:
            eeg_ch0 = [c for c in edf_signals["eeg"]["channels"] if not c["is_annotation"]][0]
            eeg_1s = np.std(eeg_ch0["phys_1d"].reshape(n_sec, 256), axis=1)
            for wname, t0, t1 in win_list:
                s0, s1_i = int(round(t0)), int(round(t1))
                _, _, zc1, bl1, bc1 = align_mod.lagged_cross_correlation(
                    eeg_1s[s0:s1_i], neck_1s[s0:s1_i], 1.0, 30.0
                )
                sync_findings["correlations"].append(
                    {
                        "window": wname,
                        "t0": t0,
                        "t1": t1,
                        "pair": "eeg_ac_rms_vs_neck_acc_1s",
                        "r0": zc1,
                        "best_lag_s": bl1,
                        "best_r": bc1,
                    }
                )
            p0 = int(max(0, round(onset_s - 60.0)))
            p1 = int(min(n_sec, round(end_s + 300.0)))
            t_arr = np.arange(p0, p1, dtype=np.float64)
            render_multi_panel_envelope_svg(
                f"NeuroPulse-AI | {pid} {ses} {run} | Case A (EEG + MOV Only) 1-s Envelopes",
                f"Preictal 60s | Shaded Ictal {onset_s:.0f}-{end_s:.0f}s | Early Postictal 300s (ECG/EMG absent)",
                t_arr,
                [
                    (f"EEG {eeg_ch0['label']} 1-s Std (uV)", eeg_1s[p0:p1], "#1f77b4"),
                    ("Neck (EEG SD) 1-s Dynamic ACC RMS (g)", neck_1s[p0:p1], "#ff7f0e"),
                ],
                onset_s,
                end_s,
                FIG_DIR / f"{pid}_{run}_eeg_mov_fbtcs.svg",
            )
            sync_findings["notes"].append(
                f"MOV file contains {len(mov_chs)} channels ({mov_labels}); chest ECGEMG SD channels absent, so inter-SensorDot clock alignment cannot be tested."
            )

    # Case B (EEG + ECG + EMG only, no MOV): plot EEG, ECG, EMG 1-s std and correlate EMG vs EEG 1-s std.
    if case_label == "Case_B_EEG_ECG_EMG":
        n_sec = edf_signals["eeg"]["num_records"]
        eeg_ch0 = [c for c in edf_signals["eeg"]["channels"] if not c["is_annotation"]][0]
        ecg_ch0 = [c for c in edf_signals["ecg"]["channels"] if not c["is_annotation"]][0]
        emg_ch0 = [c for c in edf_signals["emg"]["channels"] if not c["is_annotation"]][0]
        eeg_1s = np.std(eeg_ch0["phys_1d"].reshape(n_sec, 256), axis=1)
        ecg_1s = np.std(ecg_ch0["phys_1d"].reshape(n_sec, 256), axis=1)
        emg_1s = np.std(emg_ch0["phys_1d"].reshape(n_sec, 256), axis=1)

        for wname, t0, t1 in (
            ("preictal_60s", max(0.0, onset_s - 60.0), onset_s),
            ("ictal", onset_s, end_s),
            ("postictal_300s", end_s, min(float(n_sec), end_s + 300.0)),
            ("full_recording", 0.0, float(n_sec)),
        ):
            s0, s1_i = int(round(t0)), int(round(t1))
            _, _, zc1, bl1, bc1 = align_mod.lagged_cross_correlation(
                eeg_1s[s0:s1_i], emg_1s[s0:s1_i], 1.0, 30.0
            )
            sync_findings["correlations"].append(
                {
                    "window": wname,
                    "t0": t0,
                    "t1": t1,
                    "pair": "eeg_vs_emg_1s_std",
                    "r0": zc1,
                    "best_lag_s": bl1,
                    "best_r": bc1,
                }
            )
        p0 = int(max(0, round(onset_s - 60.0)))
        p1 = int(min(n_sec, round(end_s + 300.0)))
        t_arr = np.arange(p0, p1, dtype=np.float64)
        render_multi_panel_envelope_svg(
            f"NeuroPulse-AI | {pid} {ses} {run} | Case B (EEG + ECG + EMG Only) 1-s Envelopes",
            f"Preictal 60s | Shaded Ictal {onset_s:.0f}-{end_s:.0f}s | Early Postictal 300s (MOV absent)",
            t_arr,
            [
                (f"EEG {eeg_ch0['label']} 1-s Std (uV)", eeg_1s[p0:p1], "#1f77b4"),
                (f"ECG {ecg_ch0['label']} 1-s Std (uV)", ecg_1s[p0:p1], "#d62728"),
                (f"EMG {emg_ch0['label']} 1-s Std (uV)", emg_1s[p0:p1], "#2ca02c"),
            ],
            onset_s,
            end_s,
            FIG_DIR / f"{pid}_{run}_eeg_ecg_emg_fbtcs.svg",
        )
        sync_findings["notes"].append(
            "MOV modality is absent; cross-SensorDot (EEG SD vs ECGEMG SD) mechanical motion lag cannot be measured. "
            "Header timestamps are uniformly de-identified ('01.01.00' / '00.00.00'), which proves neither synchronisation nor desynchronisation."
        )

    return {
        "case_label": case_label,
        "participant_id": pid,
        "session": ses,
        "run": run,
        "reason": reason,
        "available_modalities": avail_row["available_modalities"],
        "onset_s": onset_s,
        "duration_s": duration_s,
        "end_s": end_s,
        "recording_duration_s": float(event_row["recordingDuration"]),
        "edf_headers": edf_headers,
        "sidecars": sidecars,
        "channel_metrics": channel_metrics,
        "sync_findings": sync_findings,
    }


def main() -> None:
    avail_map, event_map = load_csv_maps()

    # Step 1: Controlled downloads for Cases A, B, C.
    manifest_rows = download_case_edfs(CASES, avail_map)

    # Check EDF header sizes match downloaded files for manifest.
    for row in manifest_rows:
        lp = pathlib.Path(row["local_path"])
        if lp.exists() and row["size_match"] == "True":
            hdr = edf_hdr.parse_edf_header(lp)
            row["edf_header_size_match"] = str(hdr["file_size_matches_header"])
        else:
            row["edf_header_size_match"] = "False"

    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    failed_downloads = [r for r in manifest_rows if r["download_status"] not in ("downloaded", "existing_preserved")]
    if failed_downloads:
        print("DOWNLOAD_FAILURES=", failed_downloads)
        raise SystemExit(1)

    # Step 2: Validate all 4 recordings (Baseline + Cases A, B, C).
    case_results: list[dict[str, Any]] = []
    for case_label, pid, ses, run, reason in CASES:
        res = analyze_case(
            case_label, pid, ses, run, reason,
            avail_map[(pid, ses, run)],
            event_map[(pid, ses, run)],
        )
        case_results.append(res)

    # Write per-channel validation CSV across all 4 recordings.
    val_rows: list[dict[str, Any]] = []
    for res in case_results:
        for cm in res["channel_metrics"]:
            mod = cm["modality"]
            hdr = res["edf_headers"][mod]
            sc = res["sidecars"][mod]
            w_pre = cm["windows"]["preictal_60s"]
            w_ict = cm["windows"]["ictal"]
            w_post = cm["windows"]["postictal_300s"]
            val_rows.append(
                {
                    "case_label": res["case_label"],
                    "participant_id": res["participant_id"],
                    "session": res["session"],
                    "run": res["run"],
                    "available_modalities": res["available_modalities"],
                    "modality": mod,
                    "edf_format": hdr["format_classification"],
                    "sidecar_recording_type": sc.get("RecordingType", "n/a"),
                    "edf_startdate": hdr["startdate"],
                    "edf_starttime": hdr["starttime"],
                    "num_data_records": hdr["num_data_records"],
                    "nominal_duration_s": hdr["nominal_duration_s"],
                    "tal_discontinuities": hdr["tal_summary"].get("discontinuity_count", "n/a"),
                    "channel_label": cm["channel_label"],
                    "sampling_frequency_hz": cm["sampling_frequency_hz"],
                    "samples_per_record": cm["samples_per_record"],
                    "physical_dimension": cm["physical_dimension"],
                    "phys_min_header": cm["phys_min"],
                    "phys_max_header": cm["phys_max"],
                    "dig_min_header": cm["dig_min"],
                    "dig_max_header": cm["dig_max"],
                    "total_samples": cm["total_samples"],
                    "min_phys_observed": f"{cm['min_phys']:.6f}",
                    "max_phys_observed": f"{cm['max_phys']:.6f}",
                    "mean_phys": f"{cm['mean_phys']:.6f}",
                    "std_phys": f"{cm['std_phys']:.6f}",
                    "nan_count": cm["nan_count"],
                    "inf_count": cm["inf_count"],
                    "flatline_1s_segments": cm["flatline_1s_segments"],
                    "flatline_1s_total_s": f"{cm['flatline_1s_total_s']:.2f}",
                    "constant_1s_records": cm["constant_1s_records"],
                    "zero_1s_records": cm["zero_1s_records"],
                    "clip_dig_min_count": cm["clip_dig_min_count"],
                    "clip_dig_max_count": cm["clip_dig_max_count"],
                    "clip_runs_ge_0p1s": cm["clip_runs_ge_0p1s"],
                    "abrupt_jumps_total": cm["abrupt_jumps_total"],
                    "abrupt_jumps_boundary": cm["abrupt_jumps_boundary"],
                    "event_onset_s": f"{res['onset_s']:.2f}",
                    "event_duration_s": f"{res['duration_s']:.2f}",
                    "preictal_complete": w_pre["complete"],
                    "preictal_samples": w_pre["actual_samples"],
                    "preictal_std_phys": f"{w_pre['std_phys']:.4f}",
                    "ictal_complete": w_ict["complete"],
                    "ictal_samples": w_ict["actual_samples"],
                    "ictal_std_phys": f"{w_ict['std_phys']:.4f}",
                    "postictal_complete": w_post["complete"],
                    "postictal_samples": w_post["actual_samples"],
                    "postictal_std_phys": f"{w_post['std_phys']:.4f}",
                }
            )

    with VALIDATION_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)

    # Write comprehensive cross-participant report.
    total_dl_bytes = sum(int(r["expected_size_bytes"]) for r in manifest_rows)
    lines: list[str] = [
        "NeuroPulse-AI — Phase 12 Cross-Participant Representative Recording Validation Report",
        "===================================================================================",
        "",
        "1. Selected Representative Cases & Download Verification",
        "------------------------------------------------------",
        f"- Planned & verified new downloads (Cases A, B, C): {len(manifest_rows)} EDF files, {total_dl_bytes} bytes ({total_dl_bytes / 1048576:.4f} MiB)",
    ]
    for r in manifest_rows:
        lines.append(
            f"  * [{r['case_label']}] {r['participant_id']}/{r['run']} {r['modality'].upper()}: "
            f"{r['actual_size_bytes']} B (expected={r['expected_size_bytes']}, size_match={r['size_match']}, "
            f"edf_header_match={r['edf_header_size_match']}, status={r['download_status']}, http={r['http_status']})"
        )
    lines.append("")
    for res in case_results:
        lines.append(
            f"- {res['case_label']}: {res['participant_id']}/{res['session']}/{res['run']} | "
            f"modalities={res['available_modalities']} | onset={res['onset_s']:.1f}s, dur={res['duration_s']:.1f}s, "
            f"rec_dur={res['recording_duration_s']:.1f}s | reason: {res['reason']}"
        )

    lines.extend([
        "",
        "2. Cross-Participant Comparison Table (Recording Level)",
        "-------------------------------------------------------",
    ])
    for res in case_results:
        sf = res["sync_findings"]
        ch_counts = {
            m: len([c for c in res["channel_metrics"] if c["modality"] == m])
            for m in res["edf_headers"]
        }
        fs_map = {
            m: sorted({c["sampling_frequency_hz"] for c in res["channel_metrics"] if c["modality"] == m})
            for m in res["edf_headers"]
        }
        eeg_ecg_emg_flat = sum(
            c["flatline_1s_segments"] for c in res["channel_metrics"] if c["modality"] in ("eeg", "ecg", "emg")
        )
        eeg_ecg_emg_clip = sum(
            c["clip_runs_ge_0p1s"] for c in res["channel_metrics"] if c["modality"] in ("eeg", "ecg", "emg")
        )
        lines.extend([
            f"### {res['case_label']} — {res['participant_id']} / {res['session']} / {res['run']}",
            f"  - Available modalities: {res['available_modalities']}",
            f"  - EDF formats: {sf['formats']}",
            f"  - BIDS sidecar RecordingType: {sf['sidecar_recording_types']}",
            f"  - Recording durations (s): {sf['nominal_durations_s']} (records: {sf['num_records']})",
            f"  - Sampling frequencies (Hz): {fs_map} | Phys channel counts: {ch_counts}",
            f"  - Header startdates: {sf['startdates']} | starttimes: {sf['starttimes']}",
            f"  - EDF+ TAL discontinuities: {sf['tal_discontinuities']}",
            f"  - Electrophysiology (EEG/ECG/EMG) quality: flatlines>=1s={eeg_ecg_emg_flat}, clip_runs>=0.1s={eeg_ecg_emg_clip}",
            f"  - GYR physical_dimension in EDF header: {sf['gyr_dims'] or 'n/a (no MOV)'}",
        ])
        if sf["correlations"]:
            lines.append("  - Cross-modal correlation checks:")
            for cr in sf["correlations"]:
                r0_s = f"{cr['r0']:.4f}" if cr["r0"] is not None else "n/a"
                br_s = f"{cr['best_r']:.4f}" if cr["best_r"] is not None else "n/a"
                bl_s = f"{cr['best_lag_s']:+.3f}s" if cr["best_lag_s"] is not None else "n/a"
                lines.append(
                    f"      * {cr['window']} [{cr['t0']:.0f}-{cr['t1']:.0f}s] {cr['pair']}: r(0)={r0_s}, max_r={br_s} at lag={bl_s}"
                )
        for note in sf["notes"]:
            lines.append(f"  - Note: {note}")
        lines.append("")

    # Dynamically compute cross-participant synthesis from observed case_results.
    all_formats = sorted({fmt for r in case_results for fmt in r["sync_findings"]["formats"].values()})
    all_sidecar_types = sorted({st for r in case_results for st in r["sync_findings"]["sidecar_recording_types"].values()})
    all_tal_discs = [
        (r["participant_id"], m, d)
        for r in case_results
        for m, d in r["sync_findings"]["tal_discontinuities"].items()
    ]
    nonzero_tal = [x for x in all_tal_discs if x[2] not in (0, None)]
    mov_cases = [r for r in case_results if "mov" in r["edf_headers"]]
    all_gyr_dims = sorted({d for r in mov_cases for d in r["sync_findings"]["gyr_dims"]})
    ts_mismatches = []
    for r in case_results:
        dts = set(zip(r["sync_findings"]["startdates"].values(), r["sync_findings"]["starttimes"].values()))
        if len(dts) > 1:
            ts_mismatches.append((r["participant_id"], r["run"], r["sync_findings"]["startdates"], r["sync_findings"]["starttimes"]))

    total_phys_flatlines = [
        (r["participant_id"], c["modality"], c["channel_label"], c["flatline_1s_segments"])
        for r in case_results
        for c in r["channel_metrics"]
        if c["modality"] in ("eeg", "ecg", "emg") and c["flatline_1s_segments"] > 0
    ]
    total_phys_clips = [
        (r["participant_id"], c["modality"], c["channel_label"], c["clip_runs_ge_0p1s"])
        for r in case_results
        for c in r["channel_metrics"]
        if c["modality"] in ("eeg", "ecg", "emg") and c["clip_runs_ge_0p1s"] > 0
    ]
    total_phys_nans = sum(c["nan_count"] + c["inf_count"] for r in case_results for c in r["channel_metrics"])

    lines.extend([
        "3. Structured Cross-Participant Synthesis (Computed Dynamically)",
        "----------------------------------------------------------------",
        "A. Findings Observed in Multiple Recordings:",
        f"   - EDF container formats observed across all 13 EDF files: {all_formats} vs BIDS sidecar RecordingType: {all_sidecar_types}.",
        f"   - EDF+ TAL timestamp discontinuities across all 13 EDF files: {len(nonzero_tal)} non-zero files (details={nonzero_tal or 'none — 0 discontinuities across all files'}).",
        f"   - Header timestamp mismatches within runs (between modalities): {len(ts_mismatches)} / {len(case_results)} runs ({[(x[0], x[1]) for x in ts_mismatches]}).",
        f"   - Total NaN/Inf samples across all inspected channels: {total_phys_nans}.",
        f"   - Electrophysiology (EEG/ECG/EMG) flatlines>=1s: {total_phys_flatlines or '0 across all 4 participants'}; sustained clipping>=0.1s: {total_phys_clips or '0 across all 4 participants'}.",
        f"   - GYR physical_dimension values across all MOV-equipped runs ({[r['participant_id'] for r in mov_cases]}): {all_gyr_dims}.",
        "",
        "B. Findings Specific to One Recording:",
    ])
    for r in case_results:
        lines.append(
            f"   - {r['case_label']} ({r['participant_id']}/{r['run']}): modalities={r['available_modalities']}, "
            f"event_dur={r['duration_s']:.1f}s, MOV_channels={r['sync_findings']['mov_sensor_groups'] or 'none'}."
        )

    lines.extend([
        "",
        "C. Findings That Remain Uncertain:",
        "   - True sub-second / sample-level hardware clock alignment between neck (EEG SD) and chest (ECGEMG SD) devices cannot be proven from EDF headers or envelope correlation.",
        "   - Physical calibration units of GYR channels remain unverified without manufacturer/dataset unit documentation.",
        "   - Whether any of the remaining 49 uninspected FBTCS runs contain EDF+D discontinuities or signal dropouts.",
    ])

    REPORT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("MANIFEST_COUNT=", len(manifest_rows), "TOTAL_DL_BYTES=", total_dl_bytes)
    print("VALIDATION_CHANNEL_ROWS=", len(val_rows))
    for res in case_results:
        sf = res["sync_findings"]
        print(
            res["case_label"], res["participant_id"], res["run"],
            "formats=", set(sf["formats"].values()),
            "sidecars=", set(sf["sidecar_recording_types"].values()),
            "starttimes=", sf["starttimes"],
            "gyr_dims=", sf["gyr_dims"],
            "tal_disc=", sf["tal_discontinuities"],
        )


if __name__ == "__main__":
    main()
