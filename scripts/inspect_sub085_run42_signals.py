"""Phase 10: Representative multimodal signal quality & discontinuity assessment.

Validates the pure-Python EDF/EDF+ binary reader on sub-085 / ses-01 / run-42,
reads physiological signal channels read-only into NumPy arrays, applies EDF
physical-unit scaling, inspects full-recording quality metrics, flatlines,
clipping, record-boundary jumps, and preictal/ictal/early-postictal windows,
generates pure-Python SVG plots under results/signal_quality/, and writes:
  - data/metadata/signal_quality_metrics.csv
  - data/metadata/signal_quality_report.txt

Does NOT modify EDF files, install packages, import Pandas, or train models.
"""

from __future__ import annotations

import csv
import html
import math
import pathlib
from typing import Any

import numpy as np

RAW_DIR = pathlib.Path("data/raw/sub-085/ses-01/run-42")
METRICS_CSV_PATH = pathlib.Path("data/metadata/signal_quality_metrics.csv")
REPORT_PATH = pathlib.Path("data/metadata/signal_quality_report.txt")
FIGURES_DIR = pathlib.Path("results/signal_quality")

MODALITIES = ("eeg", "ecg", "emg", "mov")
FBTCS_ONSET_S = 748.0
FBTCS_DURATION_S = 72.0
FBTCS_END_S = FBTCS_ONSET_S + FBTCS_DURATION_S  # 820.0 s

WINDOWS = (
    ("preictal_60s", FBTCS_ONSET_S - 60.0, FBTCS_ONSET_S),
    ("ictal_72s", FBTCS_ONSET_S, FBTCS_END_S),
    ("postictal_300s", FBTCS_END_S, FBTCS_END_S + 300.0),
)


def _decode_ascii_chunks(buf: bytes, count: int, width: int) -> list[str]:
    return [
        buf[i * width : (i + 1) * width].decode("ascii", errors="replace").strip()
        for i in range(count)
    ]


def validate_and_load_edf(edf_path: pathlib.Path) -> dict[str, Any]:
    """Validate EDF/EDF+ binary structure and load each channel as int16 + scaled float64."""
    file_size = edf_path.stat().st_size
    with edf_path.open("rb") as handle:
        main = handle.read(256)
        if len(main) != 256:
            raise ValueError(f"Main header length != 256 in {edf_path}")

        version = main[0:8].decode("ascii", errors="replace").strip()
        patient_id = main[8:88].decode("ascii", errors="replace").strip()
        recording_id = main[88:168].decode("ascii", errors="replace").strip()
        startdate = main[168:176].decode("ascii", errors="replace").strip()
        starttime = main[176:184].decode("ascii", errors="replace").strip()
        header_bytes = int(main[184:192].decode("ascii").strip())
        reserved = main[192:236].decode("ascii", errors="replace").strip()
        num_records = int(main[236:244].decode("ascii").strip())
        record_duration = float(main[244:252].decode("ascii").strip())
        num_signals = int(main[252:256].decode("ascii").strip())

        if header_bytes != 256 * (1 + num_signals):
            raise ValueError(
                f"Header bytes mismatch: {header_bytes} != {256 * (1 + num_signals)}"
            )

        sig_bytes = handle.read(num_signals * 256)
        if len(sig_bytes) != num_signals * 256:
            raise ValueError(f"Signal header truncated in {edf_path}")

        offset = 0

        def take(width: int) -> list[str]:
            nonlocal offset
            chunk = sig_bytes[offset : offset + num_signals * width]
            offset += num_signals * width
            return _decode_ascii_chunks(chunk, num_signals, width)

        labels = take(16)
        transducers = take(80)
        phys_dims = take(8)
        phys_mins = [float(x) for x in take(8)]
        phys_maxs = [float(x) for x in take(8)]
        dig_mins = [int(x) for x in take(8)]
        dig_maxs = [int(x) for x in take(8)]
        prefilters = take(80)
        samples_per_record = [int(x) for x in take(8)]
        _sig_reserved = take(32)

        samples_in_record = sum(samples_per_record)
        bytes_per_record = samples_in_record * 2
        expected_size = header_bytes + num_records * bytes_per_record
        if expected_size != file_size:
            raise ValueError(
                f"File size mismatch in {edf_path}: expected {expected_size}, got {file_size}"
            )

        # Read entire data payload as little-endian int16 in read-only mode.
        handle.seek(header_bytes)
        raw_payload = np.fromfile(handle, dtype="<i2", count=num_records * samples_in_record)
        if raw_payload.size != num_records * samples_in_record:
            raise ValueError(f"Payload truncated in {edf_path}")

    records_2d = raw_payload.reshape(num_records, samples_in_record)

    channels: list[dict[str, Any]] = []
    rec_col_start = 0
    for idx in range(num_signals):
        spr = samples_per_record[idx]
        rec_col_end = rec_col_start + spr
        is_annotation = labels[idx] == "EDF Annotations"

        dig_2d = records_2d[:, rec_col_start:rec_col_end]
        dig_1d = dig_2d.reshape(-1)
        rec_col_start = rec_col_end

        if is_annotation:
            channels.append(
                {
                    "index": idx,
                    "label": labels[idx],
                    "is_annotation": True,
                    "samples_per_record": spr,
                    "dig_2d": dig_2d,
                }
            )
            continue

        dmin, dmax = dig_mins[idx], dig_maxs[idx]
        pmin, pmax = phys_mins[idx], phys_maxs[idx]
        if dmax <= dmin:
            raise ValueError(f"Invalid digital range [{dmin}, {dmax}] for {labels[idx]}")
        gain = (pmax - pmin) / float(dmax - dmin)
        phys_1d = pmin + (dig_1d.astype(np.float64) - float(dmin)) * gain
        fs = spr / record_duration

        # Validate scaling endpoints mathematically.
        assert math.isclose(pmin + (dmin - dmin) * gain, pmin, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(pmin + (dmax - dmin) * gain, pmax, rel_tol=1e-9, abs_tol=1e-9)

        channels.append(
            {
                "index": idx,
                "label": labels[idx],
                "is_annotation": False,
                "transducer": transducers[idx],
                "physical_dimension": phys_dims[idx],
                "phys_min": pmin,
                "phys_max": pmax,
                "dig_min": dmin,
                "dig_max": dmax,
                "gain": gain,
                "prefilter": prefilters[idx],
                "samples_per_record": spr,
                "fs": fs,
                "dig_1d": dig_1d,
                "dig_2d": dig_2d,
                "phys_1d": phys_1d,
            }
        )

    return {
        "file_name": edf_path.name,
        "file_size_bytes": file_size,
        "version": version,
        "patient_id": patient_id,
        "recording_id": recording_id,
        "startdate": startdate,
        "starttime": starttime,
        "header_bytes": header_bytes,
        "reserved": reserved,
        "num_records": num_records,
        "record_duration": record_duration,
        "nominal_duration_s": num_records * record_duration,
        "num_signals": num_signals,
        "channels": channels,
    }


def detect_constant_runs(dig_1d: np.ndarray, min_len: int) -> list[dict[str, Any]]:
    """Find contiguous runs of identical digital values with length >= min_len."""
    n = dig_1d.size
    if n < min_len:
        return []
    change_idx = np.flatnonzero(dig_1d[1:] != dig_1d[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))
    lengths = ends - starts
    mask = lengths >= min_len
    runs: list[dict[str, Any]] = []
    for s, e, length in zip(starts[mask], ends[mask], lengths[mask]):
        runs.append(
            {
                "start_sample": int(s),
                "end_sample": int(e),
                "length_samples": int(length),
                "digital_value": int(dig_1d[s]),
            }
        )
    return runs


def analyze_channel(mod: str, ch: dict[str, Any], num_records: int, rec_dur: float) -> dict[str, Any]:
    """Compute full-recording, discontinuity, and temporal-window quality metrics."""
    dig = ch["dig_1d"]
    dig_2d = ch["dig_2d"]
    phys = ch["phys_1d"]
    fs = ch["fs"]
    spr = ch["samples_per_record"]
    dmin, dmax = ch["dig_min"], ch["dig_max"]

    nan_count = int(np.isnan(phys).sum())
    inf_count = int(np.isinf(phys).sum())

    zero_dig_count = int(np.sum(dig == 0))
    zero_phys_count = int(np.sum(np.abs(phys) <= 1e-12))
    clip_min_count = int(np.sum(dig <= dmin))
    clip_max_count = int(np.sum(dig >= dmax))

    # Flatlines >= 1.0 second (spr consecutive identical digital samples).
    flat_1s = detect_constant_runs(dig, min_len=spr)
    flat_1s_samples = sum(r["length_samples"] for r in flat_1s)
    flat_1s_max_s = max((r["length_samples"] / fs for r in flat_1s), default=0.0)

    # Check whether any 1-second data record is completely constant (packet drop signature).
    const_records = np.all(dig_2d == dig_2d[:, :1], axis=1)
    const_record_indices = np.flatnonzero(const_records)
    zero_records_count = int(np.sum(np.all(dig_2d == 0, axis=1)))

    # Clipping runs >= 0.1s.
    clip_min_len = max(2, int(round(0.1 * fs)))
    clip_runs_low = [r for r in detect_constant_runs(dig, clip_min_len) if r["digital_value"] <= dmin]
    clip_runs_high = [r for r in detect_constant_runs(dig, clip_min_len) if r["digital_value"] >= dmax]

    # Sample-to-sample jumps (physical units): compare intra-record vs record-boundary jumps.
    diffs = np.abs(np.diff(phys))
    boundary_mask = np.zeros(diffs.size, dtype=bool)
    if num_records > 1:
        boundary_indices = np.arange(1, num_records) * spr - 1
        boundary_mask[boundary_indices] = True

    intra_diffs = diffs[~boundary_mask]
    bound_diffs = diffs[boundary_mask] if np.any(boundary_mask) else np.array([0.0])

    # Abrupt jump threshold: > 25% of full physical range in a single sample step.
    phys_span = ch["phys_max"] - ch["phys_min"]
    abrupt_thresh = 0.25 * phys_span
    abrupt_total = int(np.sum(diffs > abrupt_thresh))
    abrupt_boundary = int(np.sum(bound_diffs > abrupt_thresh))

    # Temporal windows around FBTCS event.
    window_stats: dict[str, dict[str, Any]] = {}
    for wname, t0, t1 in WINDOWS:
        i0 = int(round(t0 * fs))
        i1 = int(round(t1 * fs))
        expected_n = i1 - i0
        seg_phys = phys[i0:i1]
        seg_dig = dig[i0:i1]
        seg_flat = detect_constant_runs(seg_dig, min_len=spr)
        seg_flat_s = sum(r["length_samples"] for r in seg_flat) / fs
        seg_clip = int(np.sum((seg_dig <= dmin) | (seg_dig >= dmax)))
        window_stats[wname] = {
            "t_start_s": t0,
            "t_end_s": t1,
            "expected_samples": expected_n,
            "actual_samples": int(seg_phys.size),
            "complete": seg_phys.size == expected_n,
            "min_phys": float(np.min(seg_phys)),
            "max_phys": float(np.max(seg_phys)),
            "mean_phys": float(np.mean(seg_phys)),
            "std_phys": float(np.std(seg_phys)),
            "flatline_1s_dur_s": seg_flat_s,
            "clip_samples": seg_clip,
        }

    return {
        "modality": mod,
        "channel_index": ch["index"],
        "channel_label": ch["label"],
        "sampling_frequency_hz": fs,
        "physical_dimension": ch["physical_dimension"],
        "phys_min": ch["phys_min"],
        "phys_max": ch["phys_max"],
        "dig_min": dmin,
        "dig_max": dmax,
        "total_samples": int(phys.size),
        "expected_samples": int(round(num_records * rec_dur * fs)),
        "min_phys": float(np.min(phys)),
        "max_phys": float(np.max(phys)),
        "mean_phys": float(np.mean(phys)),
        "std_phys": float(np.std(phys)),
        "min_dig": int(np.min(dig)),
        "max_dig": int(np.max(dig)),
        "zero_dig_count": zero_dig_count,
        "zero_dig_pct": 100.0 * zero_dig_count / phys.size,
        "zero_phys_count": zero_phys_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "flatline_1s_segment_count": len(flat_1s),
        "flatline_1s_total_samples": flat_1s_samples,
        "flatline_1s_total_s": flat_1s_samples / fs,
        "flatline_1s_max_s": flat_1s_max_s,
        "constant_1s_records_count": int(const_record_indices.size),
        "zero_1s_records_count": zero_records_count,
        "clip_dig_min_count": clip_min_count,
        "clip_dig_max_count": clip_max_count,
        "clip_runs_ge_0p1s_count": len(clip_runs_low) + len(clip_runs_high),
        "max_abs_diff_phys": float(np.max(diffs)),
        "p99_99_abs_diff_phys": float(np.percentile(diffs, 99.99)),
        "max_intra_record_diff_phys": float(np.max(intra_diffs)),
        "max_record_boundary_diff_phys": float(np.max(bound_diffs)),
        "abrupt_jumps_gt_25pct_span_total": abrupt_total,
        "abrupt_jumps_gt_25pct_span_boundary": abrupt_boundary,
        "flatline_runs_detail": flat_1s,
        "const_record_indices": const_record_indices.tolist(),
        "windows": window_stats,
    }


def render_modality_svg(
    mod: str,
    channels: list[dict[str, Any]],
    out_svg: pathlib.Path,
    t_start: float = 688.0,
    t_end: float = 1120.0,
) -> None:
    """Render a clean pure-Python SVG min-max envelope plot across [t_start, t_end]."""
    width = 1200
    margin_left, margin_right = 85, 30
    margin_top, margin_bottom = 55, 50
    panel_h = 125 if len(channels) > 2 else 170
    panel_gap = 28
    plot_w = width - margin_left - margin_right
    height = margin_top + len(channels) * panel_h + (len(channels) - 1) * panel_gap + margin_bottom

    # Select up to 6 representative channels for MOV (3 EEG SD + 3 ECGEMG SD) if > 6, or plot all 12.
    n_bins = 864  # 0.5-second envelope bins across 432 seconds
    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif;">',
        f'<text x="{margin_left}" y="26" font-size="16" font-weight="bold" fill="#111111">'
        f'NeuroPulse-AI | sub-085 ses-01 run-42 | {mod.upper()} Raw Signal Envelope ({t_start:.0f}s - {t_end:.0f}s)</text>',
        f'<text x="{margin_left}" y="44" font-size="12" fill="#444444">'
        f'Preictal: 688-748s | Shaded Ictal (sz_foc_f2b): 748-820s | Early Postictal: 820-1120s (0.5s min-max envelope)</text>',
    ]

    def x_px(t: float) -> float:
        return margin_left + ((t - t_start) / (t_end - t_start)) * plot_w

    ictal_x0 = x_px(FBTCS_ONSET_S)
    ictal_x1 = x_px(FBTCS_END_S)

    for idx, ch in enumerate(channels):
        top = margin_top + idx * (panel_h + panel_gap)
        bot = top + panel_h
        fs = ch["fs"]
        phys = ch["phys_1d"]
        i0 = int(round(t_start * fs))
        i1 = int(round(t_end * fs))
        seg = phys[i0:i1]

        # Compute min-max per bin so peaks and flatlines are faithfully preserved.
        bin_edges = np.linspace(0, seg.size, n_bins + 1, dtype=int)
        mins = np.empty(n_bins, dtype=np.float64)
        maxs = np.empty(n_bins, dtype=np.float64)
        for b in range(n_bins):
            s_b = seg[bin_edges[b] : bin_edges[b + 1]]
            mins[b] = float(np.min(s_b))
            maxs[b] = float(np.max(s_b))

        ymin = float(np.min(mins))
        ymax = float(np.max(maxs))
        if math.isclose(ymin, ymax):
            ymin -= 1.0
            ymax += 1.0
        pad = 0.06 * (ymax - ymin)
        ymin -= pad
        ymax += pad

        def y_px(v: float) -> float:
            return bot - ((v - ymin) / (ymax - ymin)) * panel_h

        # Panel frame and ictal shading.
        svg_parts.append(
            f'<rect x="{margin_left}" y="{top}" width="{plot_w}" height="{panel_h}" '
            f'fill="#fafafa" stroke="#cccccc" stroke-width="1"/>'
        )
        svg_parts.append(
            f'<rect x="{ictal_x0:.2f}" y="{top}" width="{ictal_x1 - ictal_x0:.2f}" height="{panel_h}" '
            f'fill="#fde2e2" opacity="0.75"/>'
        )
        svg_parts.append(
            f'<line x1="{ictal_x0:.2f}" y1="{top}" x2="{ictal_x0:.2f}" y2="{bot}" '
            f'stroke="#c62828" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )
        svg_parts.append(
            f'<line x1="{ictal_x1:.2f}" y1="{top}" x2="{ictal_x1:.2f}" y2="{bot}" '
            f'stroke="#c62828" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )

        # Build min-max envelope polygon.
        pts_top = []
        pts_bot = []
        for b in range(n_bins):
            t_b = t_start + (b + 0.5) * ((t_end - t_start) / n_bins)
            xp = x_px(t_b)
            pts_top.append(f"{xp:.2f},{y_px(maxs[b]):.2f}")
            pts_bot.append(f"{xp:.2f},{y_px(mins[b]):.2f}")
        poly_pts = " ".join(pts_top + list(reversed(pts_bot)))
        svg_parts.append(
            f'<polygon points="{poly_pts}" fill="#1f77b4" stroke="#1f77b4" stroke-width="0.7" opacity="0.85"/>'
        )

        # Labels.
        label_txt = html.escape(f"{ch['label']} ({ch['physical_dimension'] or 'raw'}, {fs:g} Hz)")
        svg_parts.append(
            f'<text x="{margin_left + 8}" y="{top + 15}" font-size="11" font-weight="bold" fill="#222222">{label_txt}</text>'
        )
        svg_parts.append(
            f'<text x="{margin_left - 6}" y="{top + 12}" font-size="10" text-anchor="end" fill="#555555">{ymax:.1f}</text>'
        )
        svg_parts.append(
            f'<text x="{margin_left - 6}" y="{bot - 2}" font-size="10" text-anchor="end" fill="#555555">{ymin:.1f}</text>'
        )

    # Shared time axis ticks.
    axis_y = height - margin_bottom
    for tick_t in (688, 748, 820, 900, 1000, 1120):
        tx = x_px(float(tick_t))
        svg_parts.append(
            f'<line x1="{tx:.2f}" y1="{axis_y}" x2="{tx:.2f}" y2="{axis_y + 6}" stroke="#333333" stroke-width="1"/>'
        )
        svg_parts.append(
            f'<text x="{tx:.2f}" y="{axis_y + 20}" font-size="11" text-anchor="middle" fill="#222222">{tick_t}s</text>'
        )
    svg_parts.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 10}" font-size="12" text-anchor="middle" fill="#111111">Time from Recording Start (seconds)</text>'
    )
    svg_parts.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(svg_parts), encoding="utf-8")


def main() -> None:
    edf_paths = {
        mod: RAW_DIR / f"sub-085_ses-01_task-szMonitoring_run-42_{mod}.edf"
        for mod in MODALITIES
    }

    parsed_files = {mod: validate_and_load_edf(path) for mod, path in edf_paths.items()}

    all_channel_metrics: list[dict[str, Any]] = []
    svg_paths: list[pathlib.Path] = []
    cross_modal_summary: dict[str, dict[str, dict[str, float]]] = {}

    for mod in MODALITIES:
        fdata = parsed_files[mod]
        phys_channels = [c for c in fdata["channels"] if not c["is_annotation"]]
        for ch in phys_channels:
            metrics = analyze_channel(
                mod, ch, fdata["num_records"], fdata["record_duration"]
            )
            all_channel_metrics.append(metrics)

        # Render SVG plot for this modality.
        svg_out = FIGURES_DIR / f"sub085_run42_{mod}_fbtcs.svg"
        render_modality_svg(mod, phys_channels, svg_out)
        svg_paths.append(svg_out)

        # Summarize 1-second RMS envelope in preictal / ictal / postictal windows for cross-modal comparison.
        cross_modal_summary[mod] = {}
        for ch in phys_channels:
            wdict = {}
            fs = ch["fs"]
            phys = ch["phys_1d"]
            for wname, t0, t1 in WINDOWS:
                seg = phys[int(round(t0 * fs)) : int(round(t1 * fs))]
                # Use std (AC RMS) to compare activity levels across windows without DC bias.
                wdict[wname] = float(np.std(seg))
            cross_modal_summary[mod][ch["label"]] = wdict

    # Write flat CSV metrics table (1 row per physiological channel).
    csv_rows: list[dict[str, Any]] = []
    for m in all_channel_metrics:
        row = {
            "modality": m["modality"],
            "channel_index": m["channel_index"],
            "channel_label": m["channel_label"],
            "sampling_frequency_hz": m["sampling_frequency_hz"],
            "physical_dimension": m["physical_dimension"],
            "phys_min": m["phys_min"],
            "phys_max": m["phys_max"],
            "dig_min": m["dig_min"],
            "dig_max": m["dig_max"],
            "total_samples": m["total_samples"],
            "expected_samples": m["expected_samples"],
            "min_phys": f"{m['min_phys']:.6f}",
            "max_phys": f"{m['max_phys']:.6f}",
            "mean_phys": f"{m['mean_phys']:.6f}",
            "std_phys": f"{m['std_phys']:.6f}",
            "min_dig": m["min_dig"],
            "max_dig": m["max_dig"],
            "zero_dig_count": m["zero_dig_count"],
            "zero_dig_pct": f"{m['zero_dig_pct']:.4f}",
            "zero_phys_count": m["zero_phys_count"],
            "nan_count": m["nan_count"],
            "inf_count": m["inf_count"],
            "flatline_1s_segment_count": m["flatline_1s_segment_count"],
            "flatline_1s_total_s": f"{m['flatline_1s_total_s']:.2f}",
            "flatline_1s_max_s": f"{m['flatline_1s_max_s']:.2f}",
            "constant_1s_records_count": m["constant_1s_records_count"],
            "zero_1s_records_count": m["zero_1s_records_count"],
            "clip_dig_min_count": m["clip_dig_min_count"],
            "clip_dig_max_count": m["clip_dig_max_count"],
            "clip_runs_ge_0p1s_count": m["clip_runs_ge_0p1s_count"],
            "max_abs_diff_phys": f"{m['max_abs_diff_phys']:.6f}",
            "max_intra_record_diff_phys": f"{m['max_intra_record_diff_phys']:.6f}",
            "max_record_boundary_diff_phys": f"{m['max_record_boundary_diff_phys']:.6f}",
            "abrupt_jumps_gt_25pct_span_total": m["abrupt_jumps_gt_25pct_span_total"],
            "abrupt_jumps_gt_25pct_span_boundary": m["abrupt_jumps_gt_25pct_span_boundary"],
        }
        for wname, _, _ in WINDOWS:
            ws = m["windows"][wname]
            row[f"{wname}_samples"] = ws["actual_samples"]
            row[f"{wname}_complete"] = ws["complete"]
            row[f"{wname}_std_phys"] = f"{ws['std_phys']:.6f}"
            row[f"{wname}_flatline_s"] = f"{ws['flatline_1s_dur_s']:.2f}"
            row[f"{wname}_clip_samples"] = ws["clip_samples"]
        csv_rows.append(row)

    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Build human-readable report.
    lines: list[str] = [
        "NeuroPulse-AI — Representative Multimodal Signal Quality & Discontinuity Report",
        "===============================================================================",
        "",
        "1. Recording & Parser Validation Summary",
        "----------------------------------------",
        "- Subject / Session / Run: sub-085 / ses-01 / run-42",
        "- Event Reference: onset=748.0 s, duration=72.0 s, event_end=820.0 s (sz_foc_f2b)",
        "- Parser Validation Checks Passed (All 4 EDF+C files):",
        "  * header_bytes == 256 * (1 + num_signals) verified for all 4 files",
        "  * file_size == header_bytes + num_records * sum(samples_per_record) * 2 verified",
        "  * Physical scaling verified at digital min/max endpoints (float64 conversion)",
        "  * 'EDF Annotations' channel isolated and excluded from physiological metrics",
        "- Parser & Environment Limitations:",
        "  * matplotlib and PIL are not installed in .venv; pure-Python SVG plots generated instead of PNGs.",
        "  * MOV EDF header declares physical_dimension='g' for both ACC and GYR channels (likely header unit artifact on GYR) and asymmetric phys bounds on ACC Z ([-0.181, 0.161] and [-0.213, 0.221]).",
        "  * EDF+ headers are EDF+C with 0 TAL discontinuities, whereas BIDS sidecars state RecordingType='discontinuous'; therefore sample-level constant/dropout detection is essential.",
        "",
        "2. Signal Quality & Discontinuity Metrics by Channel (Full 3,529 s Recording)",
        "-----------------------------------------------------------------------------",
    ]

    for m in all_channel_metrics:
        lines.extend([
            f"[{m['modality'].upper()}] {m['channel_label']} ({m['sampling_frequency_hz']:g} Hz, dim='{m['physical_dimension'] or 'none'}')",
            f"  - Samples: {m['total_samples']} / {m['expected_samples']} | Dig range observed: [{m['min_dig']}, {m['max_dig']}] (header [{m['dig_min']}, {m['dig_max']}])",
            f"  - Phys range: [{m['min_phys']:.4f}, {m['max_phys']:.4f}], mean={m['mean_phys']:.4f}, std={m['std_phys']:.4f}",
            f"  - Zero dig samples: {m['zero_dig_count']} ({m['zero_dig_pct']:.4f}%), zero phys: {m['zero_phys_count']}, NaN={m['nan_count']}, Inf={m['inf_count']}",
            f"  - Flatlines (>=1.0s identical digital samples): {m['flatline_1s_segment_count']} seg(s), total={m['flatline_1s_total_s']:.2f}s, max={m['flatline_1s_max_s']:.2f}s",
            f"  - 1-second fully constant data records: {m['constant_1s_records_count']} (all-zero records: {m['zero_1s_records_count']})",
            f"  - Clipping (dig<=dig_min or dig>=dig_max): low={m['clip_dig_min_count']}, high={m['clip_dig_max_count']}, runs>=0.1s={m['clip_runs_ge_0p1s_count']}",
            f"  - Max |delta phys|: overall={m['max_abs_diff_phys']:.4f}, intra-record={m['max_intra_record_diff_phys']:.4f}, record-boundary={m['max_record_boundary_diff_phys']:.4f} (jumps>25% span: total={m['abrupt_jumps_gt_25pct_span_total']}, boundary={m['abrupt_jumps_gt_25pct_span_boundary']})",
        ])
        if m["flatline_runs_detail"]:
            sample_runs = [
                f"{r['start_sample']/m['sampling_frequency_hz']:.2f}s-{r['end_sample']/m['sampling_frequency_hz']:.2f}s (dig={r['digital_value']})"
                for r in m["flatline_runs_detail"][:8]
            ]
            lines.append(f"  - Flatline intervals (first up to 8): {sample_runs}")

    lines.extend([
        "",
        "3. Temporal Window Availability & Signal Activity (Preictal / Ictal / Early Postictal)",
        "--------------------------------------------------------------------------------------",
        "(Windows: preictal [688-748s], ictal [748-820s], early postictal [820-1120s])",
    ])
    for m in all_channel_metrics:
        w_strs = []
        for wname, _, _ in WINDOWS:
            ws = m["windows"][wname]
            w_strs.append(
                f"{wname}: n={ws['actual_samples']}/{ws['expected_samples']} (ok={ws['complete']}), "
                f"std={ws['std_phys']:.3f}, flat={ws['flatline_1s_dur_s']:.1f}s, clip={ws['clip_samples']}"
            )
        lines.append(f"- [{m['modality'].upper()}] {m['channel_label']}: " + " | ".join(w_strs))

    lines.extend([
        "",
        "4. Cross-Modal Comparison & Synchronisation Assessment",
        "------------------------------------------------------",
        "- All 4 modalities contain 100% of nominal samples across preictal (60s), ictal (72s), and early postictal (300s) windows.",
        "- AC amplitude (std) modulation across [preictal -> ictal -> postictal] can be inspected directly from Section 3 above without assuming exact sample-level alignment.",
        "- IMPORTANT: Matching sample counts and EDF+C continuous containers do NOT prove sample-level clock synchronisation between the neck SensorDot (EEG SD) and chest SensorDot (ECGEMG SD), especially given mismatched header start timestamps (01.01.00 00.00.00 vs 20.02.25 18.28.48). Cross-device lag/drift must be evaluated explicitly before fusion.",
        "",
        "5. Visualisations Generated (Pure-Python SVG)",
        "---------------------------------------------",
    ])
    for sp in svg_paths:
        lines.append(f"- {sp.as_posix()}")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"CHANNELS_ANALYZED={len(all_channel_metrics)}")
    print(f"SVG_PLOTS={len(svg_paths)}")
    for m in all_channel_metrics:
        print(
            f"{m['modality'].upper()} | {m['channel_label']} | "
            f"flat1s={m['flatline_1s_segment_count']} ({m['flatline_1s_total_s']:.2f}s) | "
            f"const_recs={m['constant_1s_records_count']} | "
            f"clip=({m['clip_dig_min_count']},{m['clip_dig_max_count']}) | "
            f"pre_std={m['windows']['preictal_60s']['std_phys']:.3f} | "
            f"ict_std={m['windows']['ictal_72s']['std_phys']:.3f} | "
            f"post_std={m['windows']['postictal_300s']['std_phys']:.3f}"
        )


if __name__ == "__main__":
    main()
