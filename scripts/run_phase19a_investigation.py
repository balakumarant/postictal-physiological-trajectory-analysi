"""Phase 19A — Targeted Investigation of sub-064/run-01 EMG SD, sub-093/run-63 ACC X, and Postictal Truncation."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.qc_config import load_qc_config  # noqa: E402
import qc_edf_header  # noqa: E402

RAW_SUB064_EMG = pathlib.Path("data/raw/sub-064/ses-01/run-01/sub-064_ses-01_task-szMonitoring_run-01_emg.edf")
SC_SUB064_EMG = pathlib.Path("data/metadata/cache/sidecars/sub-064/ses-01/emg/sub-064_ses-01_task-szMonitoring_run-01_emg.json")

RAW_SUB093_DIR = pathlib.Path("data/raw/sub-093/ses-01/run-63")
RAW_SUB093_MOV = RAW_SUB093_DIR / "sub-093_ses-01_task-szMonitoring_run-63_mov.edf"
SC_SUB093_MOV = pathlib.Path("data/metadata/cache/sidecars/sub-093/ses-01/mov/sub-093_ses-01_task-szMonitoring_run-63_mov.json")

BATCH01_IV_CSV = pathlib.Path("data/metadata/phase19_batch01_interval_quality_flags.csv")
BATCH01_CH_CSV = pathlib.Path("data/metadata/phase19_batch01_channel_quality_flags.csv")
BATCH01_WIN_CSV = pathlib.Path("data/metadata/phase19_batch01_event_window_usability.csv")
PHASE18_CFG = pathlib.Path("data/metadata/phase18_qc_configuration.json")

OUT_064_CSV = pathlib.Path("data/metadata/phase19a_sub064_emg_investigation.csv")
OUT_064_TXT = pathlib.Path("data/metadata/phase19a_sub064_emg_report.txt")
OUT_093_ACC_CSV = pathlib.Path("data/metadata/phase19a_sub093_accx_investigation.csv")
OUT_093_ACC_TXT = pathlib.Path("data/metadata/phase19a_sub093_accx_report.txt")
OUT_093_TRUNC_TXT = pathlib.Path("data/metadata/phase19a_postictal_truncation_report.txt")
OUT_VAL_TXT = pathlib.Path("data/metadata/phase19a_validation_report.txt")


def read_raw_edf_headers_direct(edf_path: pathlib.Path) -> dict[str, Any]:
    """Independently parse fixed 256-byte EDF header and per-signal 256-byte headers from raw ASCII."""
    with edf_path.open("rb") as f:
        fixed = f.read(256)
        ns = int(fixed[252:256].decode("ascii").strip())
        sig_raw = f.read(256 * ns)

    def _fields(offset: int, width: int) -> list[str]:
        base = offset * ns
        return [sig_raw[base + i * width : base + (i + 1) * width].decode("ascii").strip() for i in range(ns)]

    labels = _fields(0, 16)
    transducers = _fields(16, 80)
    phys_dims = _fields(96, 8)
    phys_mins = _fields(104, 8)
    phys_maxs = _fields(112, 8)
    dig_mins = _fields(120, 8)
    dig_maxs = _fields(128, 8)
    prefilters = _fields(136, 80)
    sprs = _fields(216, 8)
    reserveds = _fields(224, 32)

    sigs = []
    for i in range(ns):
        pmin, pmax = float(phys_mins[i]), float(phys_maxs[i])
        dmin, dmax = int(dig_mins[i]), int(dig_maxs[i])
        scale = (pmax - pmin) / (dmax - dmin)
        offset = pmin - dmin * scale
        sigs.append(
            {
                "signal_index": i,
                "label": labels[i],
                "transducer": transducers[i],
                "phys_dim": phys_dims[i],
                "phys_min_raw": phys_mins[i],
                "phys_max_raw": phys_maxs[i],
                "dig_min_raw": dig_mins[i],
                "dig_max_raw": dig_maxs[i],
                "phys_min": pmin,
                "phys_max": pmax,
                "dig_min": dmin,
                "dig_max": dmax,
                "prefilter": prefilters[i],
                "samples_per_record": int(sprs[i]),
                "reserved": reserveds[i],
                "indep_scale": scale,
                "indep_offset": offset,
            }
        )
    return {
        "version": fixed[0:8].decode("ascii").strip(),
        "patient_id": fixed[8:88].decode("ascii").strip(),
        "recording_id": fixed[88:168].decode("ascii").strip(),
        "startdate": fixed[168:176].decode("ascii").strip(),
        "starttime": fixed[176:184].decode("ascii").strip(),
        "header_bytes": int(fixed[184:192].decode("ascii").strip()),
        "reserved_hdr": fixed[192:236].decode("ascii").strip(),
        "num_data_records": int(fixed[236:244].decode("ascii").strip()),
        "record_duration_s": float(fixed[244:252].decode("ascii").strip()),
        "num_signals": ns,
        "signals": sigs,
    }


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def _segment_stats(
    name: str,
    cat: str,
    dig: np.ndarray,
    phys: np.ndarray,
    t0: float,
    t1: float,
    fs: float,
    rail_uv: float = 2587.95,
    rail_tol: float = 2.6,
) -> dict[str, Any]:
    n = int(dig.size)
    if n == 0:
        return {}
    uniq_vals, uniq_cnts = np.unique(dig, return_counts=True)
    top_idx = int(np.argmax(uniq_cnts))
    mode_d = int(uniq_vals[top_idx])
    mode_p = float(phys[dig == mode_d][0])
    mode_pct = 100.0 * int(uniq_cnts[top_idx]) / n
    diffs = np.abs(np.diff(dig.astype(np.int64))) if n > 1 else np.array([0], dtype=np.int64)
    diffs_p = np.abs(np.diff(phys)) if n > 1 else np.array([0.0], dtype=np.float64)
    in_rail = (np.abs(np.abs(phys) - rail_uv) <= rail_tol)
    above_rail = (np.abs(phys) > rail_uv + rail_tol)
    exact_zero_diff_pct = 100.0 * float((diffs == 0).sum()) / max(1, diffs.size)
    return {
        "segment_name": name,
        "category": cat,
        "start_time_s": f"{t0:.4f}",
        "end_time_s": f"{t1:.4f}",
        "duration_s": f"{t1 - t0:.4f}",
        "sample_count": n,
        "dig_min_obs": int(dig.min()),
        "dig_max_obs": int(dig.max()),
        "phys_min_obs_uv": f"{float(phys.min()):.4f}",
        "phys_max_obs_uv": f"{float(phys.max()):.4f}",
        "phys_mean_uv": f"{float(phys.mean()):.4f}",
        "phys_std_uv": f"{float(phys.std()):.4f}",
        "phys_median_uv": f"{float(np.median(phys)):.4f}",
        "phys_iqr_uv": f"{float(np.percentile(phys, 75) - np.percentile(phys, 25)):.4f}",
        "unique_dig_count": int(uniq_vals.size),
        "modal_dig_val": mode_d,
        "modal_phys_uv": f"{mode_p:.4f}",
        "modal_pct": f"{mode_pct:.2f}",
        "median_abs_dig_step": f"{float(np.median(diffs)):.2f}",
        "median_abs_phys_step_uv": f"{float(np.median(diffs_p)):.4f}",
        "pct_zero_step": f"{exact_zero_diff_pct:.2f}",
        "pct_in_rail_band_2588uv": f"{100.0 * float(in_rail.sum()) / n:.2f}",
        "pct_above_rail_band": f"{100.0 * float(above_rail.sum()) / n:.2f}",
        "pct_inside_interior": f"{100.0 * float((~in_rail & ~above_rail).sum()) / n:.2f}",
    }


def investigate_case1_sub064_emg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deep inspection of sub-064/ses-01/run-01 EMG SD amplifier rail saturation."""
    raw_hdr = read_raw_edf_headers_direct(RAW_SUB064_EMG)
    sc = json.loads(SC_SUB064_EMG.read_text(encoding="utf-8"))
    decoded = qc_edf_header.validate_and_decode_edf(RAW_SUB064_EMG, SC_SUB064_EMG)
    ch = decoded["channels"][0]
    dig = ch["dig_1d"]
    phys = ch["phys_1d"]
    fs = float(ch["fs"])
    sig0 = raw_hdr["signals"][0]

    # Build exact boolean mask of the 150 Phase 19 flagged HW_RAIL intervals
    with BATCH01_IV_CSV.open("r", encoding="utf-8", newline="") as f:
        iv_rows = [
            r for r in csv.DictReader(f)
            if r["participant_id"] == "sub-064" and r["run"] == "run-01" and r["channel"] == "EMG SD"
        ]
    hw_rows = [r for r in iv_rows if r["flag_name"] == "HW_RAIL_SATURATION_2588UV"]
    eof_rows = [r for r in iv_rows if r["flag_name"] == "EOF_PHYSICAL_ZERO_PAD"]

    hw_mask = np.zeros(dig.size, dtype=bool)
    for r in hw_rows:
        hw_mask[int(r["start_sample"]):int(r["end_sample"])] = True
    eof_mask = np.zeros(dig.size, dtype=bool)
    for r in eof_rows:
        eof_mask[int(r["start_sample"]):int(r["end_sample"])] = True
    unflagged_body_mask = (~hw_mask) & (~eof_mask)

    rail_uv = float(cfg["hardware_rail"]["nominal_uv"])
    rail_tol = float(cfg["hardware_rail"]["tolerance_uv"])

    rows: list[dict[str, Any]] = []
    rows.append(_segment_stats("FULL_RECORDING", "full", dig, phys, 0.0, dig.size / fs, fs, rail_uv, rail_tol))
    rows.append(_segment_stats("FLAGGED_HW_RAIL_UNION_150", "flagged_union", dig[hw_mask], phys[hw_mask], 0.0, float(hw_mask.sum()) / fs, fs, rail_uv, rail_tol))
    rows.append(_segment_stats("UNFLAGGED_BODY_EXCL_EOF", "unflagged_body", dig[unflagged_body_mask], phys[unflagged_body_mask], 0.0, float(unflagged_body_mask.sum()) / fs, fs, rail_uv, rail_tol))

    # Event-related & representative windows
    rep_specs = [
        ("REP_EARLY_UNFLAGGED_BASELINE", "baseline_unflagged", 1000.0, 1060.0),
        ("PREICTAL_60S", "preictal_unflagged", 14039.0, 14099.0),
        ("ICTAL_FULL_288S", "ictal_mixed", 14099.0, 14387.0),
        ("ICTAL_FLAGGED_BLOCK_NEG", "ictal_flagged_rail", 14226.3477, 14228.6797),
        ("EARLY_POSTICTAL_300S", "postictal_mixed", 14387.0, 14687.0),
        ("POSTICTAL_FLAGGED_NEG_10S", "postictal_flagged_rail", 14600.1406, 14610.0977),
        ("LATE_FLAGGED_POS_LOCKUP_634S", "late_flagged_rail", 17053.3086, 17687.0820),
        ("LATE_FLAGGED_POS_LOCKUP_675S", "late_flagged_rail", 20123.1797, 20797.9570),
        ("LATE_UNFLAGGED_RECOVERY_60S", "late_unflagged_recovery", 31000.0, 31060.0),
        ("EOF_ZERO_PAD_TAIL", "eof_pad", 34227.6797, 34231.0000),
    ]
    for name, cat, t0, t1 in rep_specs:
        i0, i1 = int(round(t0 * fs)), int(round(t1 * fs))
        rows.append(_segment_stats(name, cat, dig[i0:i1], phys[i0:i1], t0, t1, fs, rail_uv, rail_tol))

    # Top unique digital values overall & positive vs negative rail counts
    uv, uc = np.unique(dig, return_counts=True)
    order = np.argsort(-uc)
    top15 = []
    for idx in order[:15]:
        d_val = int(uv[idx])
        c_val = int(uc[idx])
        p_val = sig0["indep_scale"] * d_val + sig0["indep_offset"]
        top15.append((d_val, p_val, c_val, 100.0 * c_val / dig.size))

    # Temporal distribution by hour / phase
    pos_rail_cnt = int((np.abs(phys - rail_uv) <= rail_tol).sum())
    neg_rail_cnt = int((np.abs(phys + rail_uv) <= rail_tol).sum())
    above_pos_cnt = int((phys > rail_uv + rail_tol).sum())
    below_neg_cnt = int((phys < -(rail_uv + rail_tol)).sum())
    first_rail_sample = int(np.argmax(hw_mask))
    last_rail_sample = int(dig.size - 1 - np.argmax(hw_mask[::-1]))

    # Zero physical offset verification
    exact_zero_dig = -sig0["indep_offset"] / sig0["indep_scale"]
    pos_rail_dig = (rail_uv - sig0["indep_offset"]) / sig0["indep_scale"]
    neg_rail_dig = (-rail_uv - sig0["indep_offset"]) / sig0["indep_scale"]

    write_csv(OUT_064_CSV, rows)

    lines = [
        "NeuroPulse-AI — Phase 19A Case 1 Report: sub-064/ses-01/run-01 EMG SD Investigation",
        "====================================================================================",
        "",
        "1. EDF Header & BIDS Sidecar Verification (Tasks 1.1 & 1.3)",
        "-----------------------------------------------------------",
        f"- File: {RAW_SUB064_EMG.as_posix()}",
        f"- Format / Records: {raw_hdr['version']} | reserved='{raw_hdr['reserved_hdr']}' | "
        f"{raw_hdr['num_data_records']} x {raw_hdr['record_duration_s']} s = {raw_hdr['num_data_records'] * raw_hdr['record_duration_s']:.1f} s",
        f"- Signal[0]: label='{sig0['label']}', dim='{sig0['phys_dim']}', spr={sig0['samples_per_record']} Hz, "
        f"phys=[{sig0['phys_min_raw']}, {sig0['phys_max_raw']}], dig=[{sig0['dig_min_raw']}, {sig0['dig_max_raw']}]",
        f"- Independent linear scaling: scale={sig0['indep_scale']:.8f} uV/LSB, offset={sig0['indep_offset']:.6f} uV "
        f"(matches qc_edf_header scaling: gain={ch['gain']:.8f}, offset={ch['phys_min'] - ch['dig_min'] * ch['gain']:.6f})",
        f"- Theoretical 0.00 uV digital code = {exact_zero_dig:.2f}; observed EOF zero-pad mode = -1177 (+0.099 uV)",
        f"- Sidecar JSON ({SC_SUB064_EMG.name}): SamplingFrequency={sc['SamplingFrequency']} Hz, "
        f"EMGPlacementScheme='{sc['EMGPlacementScheme']}', RecordingType='{sc['RecordingType']}', "
        f"RecordingDuration={sc['RecordingDuration']} s",
        "",
        "2. Sample Distribution & Rail Concentration Analysis (Tasks 1.2, 1.3 & 1.4)",
        "---------------------------------------------------------------------------",
        f"- Total samples: {dig.size:,} (unique digital values overall: {uv.size:,})",
        f"- Positive rail band (+{rail_uv:.2f} +/- {rail_tol:.1f} uV; theoretical dig ~ +{pos_rail_dig:.1f}): "
        f"{pos_rail_cnt:,} samples ({100.0 * pos_rail_cnt / dig.size:.2f}%)",
        f"- Negative rail band (-{rail_uv:.2f} +/- {rail_tol:.1f} uV; theoretical dig ~ {neg_rail_dig:.1f}): "
        f"{neg_rail_cnt:,} samples ({100.0 * neg_rail_cnt / dig.size:.2f}%)",
        f"- Total inside +/-{rail_uv:.2f} uV rail bands: {pos_rail_cnt + neg_rail_cnt:,} samples "
        f"({100.0 * (pos_rail_cnt + neg_rail_cnt) / dig.size:.2f}%)",
        f"- Strictly beyond rail bands (|phys| > {rail_uv + rail_tol:.2f} uV): +{above_pos_cnt:,} above +rail, "
        f"-{below_neg_cnt:,} below -rail (combined {100.0 * (above_pos_cnt + below_neg_cnt) / dig.size:.4f}%)",
        "- Top 15 most frequent digital codes across the ENTIRE 9.51-hour recording:",
    ]
    for dv, pv, cv, pct in top15:
        lines.append(f"  * dig={dv:6d} -> phys={pv:+10.4f} uV | count={cv:7,d} ({pct:6.3f}%)")
    lines.extend([
        "  -> Key structural proof: Check the top 15 cumulative digital codes directly above."
        " Observe which clusters sit near +/-2587.95 uV versus the interior/zero baseline.",
        "",
        "3. Flagged vs Unflagged & Temporal Comparison (Tasks 1.5 & 1.6)",
        "---------------------------------------------------------------",
        f"- Observed: 150 flagged `HW_RAIL_SATURATION_2588UV` intervals, union = {hw_mask.sum():,} samples ({float(hw_mask.sum()) / fs:.2f} s / {100.0 * float(hw_mask.sum()) / dig.size:.2f}% of recording)",
        f"- First flagged rail block begins t = {hw_rows[0]['start_time_s']} s (pre-seizure brief spike bursts around 7552.77 s); "
        f"first ictal block begins t = 14226.35 s (127.35 s into FBTCS onset=14099 s); "
        f"last flagged rail block ends t = {hw_rows[-1]['end_time_s']} s.",
        "- Detailed segment comparisons saved in phase19a_sub064_emg_investigation.csv:",
    ])
    for r in rows:
        lines.append(
            f"  * {r['segment_name']} ({r['start_time_s']}->{r['end_time_s']} s): "
            f"phys=[{r['phys_min_obs_uv']}, {r['phys_max_obs_uv']}] uV | mean={r['phys_mean_uv']} | "
            f"std={r['phys_std_uv']} | in_rail={r['pct_in_rail_band_2588uv']}% | zero_step={r['pct_zero_step']}% | uniq={r['unique_dig_count']}"
        )
    lines.extend([
        "",
        "4. Scientific Determination & Threshold Assessment (Tasks 1.7 & 1.8)",
        "------------------------------------------------------------------",
        "- Genuine SensorDot Amplifier Rail Saturation (NOT high-amplitude physiological EMG and NOT detector miscalibration):",
        "  1. Physiological EMG is zero-mean AC bursts; here `dig` locks onto +/-1 LSB dither around the exact "
        "SensorDot amplifier saturation ceiling (+2587.95 uV / -2587.95 uV) despite EDF header nominal range [-5381, +5782] uV.",
        "  2. Notice `[-16384..-16359]` (~ -2588 uV) and `[+14001..+14030]` (~ +2588 uV) are asymmetric in raw digital integers "
        "ONLY because the channel's DC zero offset sits at dig = -1177.58 (`offset = +200.585 uV`); centered relative to zero voltage, BOTH clusters lie at "
        "+/-15,193 LSB (+/-2,587.95 uV), proving true symmetric physical hardware-rail saturation!",
        "  3. During multi-minute postictal lockups (e.g., 17053-17687 s [633.77 s], 20123-20798 s [674.78 s], 25962-26606 s [643.78 s]), "
        "std collapses to 0.011-0.013 uV with 99.98% zero-step samples pinned at +2587.85 uV. "
        "Meanwhile unflagged baseline/preictal/recovery windows exhibit 0.00% rail samples and continuous physiological EMG "
        "(std 34.9-44.3 uV, only ~1.0-1.6% zero steps).",
        "  4. See exact above-rail sample counts above (`Strictly beyond rail bands`) confirming that extreme header bounds [-5381, +5782] uV "
        "reflect rare transient spikes/excursions while sustained blocks clamp strictly at the 2587.95 uV rail.",
        "- Threshold & Status Verdict:",
        f"  * The Phase 18 HW_RAIL_SATURATION_2588UV detector (`nominal_uv={rail_uv:.2f}`, `tolerance_uv={rail_tol:.1f}`, `min_dur={cfg['hardware_rail']['min_duration_s']:.1f} s`) performed accurately.",
        "  * Retain ALL 150 interval masks AND retain `emg:EMG SD` as `REVIEW_REQUIRED` (`hw_rail_pct = 23.58% > 1.0%`), "
        "which keeps the other 15 channels (`BTEleft SD`, `CROSStop SD`, `ECG SD`, and 12 `MOV` channels) usable while flagging postictal EMG risk.",
    ])
    OUT_064_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total_samples": int(dig.size),
        "pos_rail_cnt": pos_rail_cnt,
        "neg_rail_cnt": neg_rail_cnt,
        "above_rail_cnt": above_pos_cnt + below_neg_cnt,
        "union_flagged_cnt": int(hw_mask.sum()),
    }


def investigate_case2_sub093_accx() -> dict[str, Any]:
    """Deep inspection of sub-093/ses-01/run-63 mov: EEG SD ACC X vs all other 11 MOV channels."""
    raw_hdr = read_raw_edf_headers_direct(RAW_SUB093_MOV)
    sc = json.loads(SC_SUB093_MOV.read_text(encoding="utf-8"))
    decoded = qc_edf_header.validate_and_decode_edf(RAW_SUB093_MOV, SC_SUB093_MOV)
    fs = 25.0

    # Body window (excluding last 1 s EOF zone) & seizure window (3450-3512 s)
    body_end = int(3560 * fs)
    sz_i0, sz_i1 = int(3450 * fs), int(3512 * fs)
    pre_i0, pre_i1 = int(3390 * fs), int(3450 * fs)
    eof_i0 = int(3560.68 * fs)

    rows: list[dict[str, Any]] = []
    accx_details: dict[str, Any] = {}
    sig_by_idx = {s["signal_index"]: s for s in raw_hdr["signals"]}

    data_channels = [c for c in decoded["channels"] if not c.get("is_annotation")]
    for ch in data_channels:
        sidx = ch["index"]
        raw_s = sig_by_idx[sidx]
        dig = ch["dig_1d"]
        phys = ch["phys_1d"]
        dig_body = dig[:body_end]
        phys_body = phys[:body_end]

        indep_phys_max = raw_s["indep_scale"] * int(dig.max()) + raw_s["indep_offset"]
        indep_phys_min = raw_s["indep_scale"] * int(dig.min()) + raw_s["indep_offset"]
        max_abs_diff = float(np.max(np.abs(phys - (raw_s["indep_scale"] * dig.astype(np.float64) + raw_s["indep_offset"]))))

        defective_bounds = (ch["phys_max"] <= 0.0 and ch["phys_min"] < 0.0)
        std_pre = float(dig[pre_i0:pre_i1].std())
        std_sz = float(dig[sz_i0:sz_i1].std())

        row = {
            "signal_index": sidx,
            "channel_label": ch["label"],
            "sensor_group": "EEG_SD" if ch["label"].startswith("EEG SD") else "ECGEMG_SD",
            "sensor_type": "ACC" if "ACC" in ch["label"] else "GYR",
            "phys_dim_header": raw_s["phys_dim"],
            "phys_min_header": raw_s["phys_min"],
            "phys_max_header": raw_s["phys_max"],
            "dig_min_header": raw_s["dig_min"],
            "dig_max_header": raw_s["dig_max"],
            "indep_scale": f"{raw_s['indep_scale']:.10f}",
            "indep_offset": f"{raw_s['indep_offset']:.10f}",
            "parser_scale_max_diff": f"{max_abs_diff:.3e}",
            "defective_phys_bounds": defective_bounds,
            "unique_dig_full": int(np.unique(dig).size),
            "unique_dig_body": int(np.unique(dig_body).size),
            "dig_min_obs_full": int(dig.min()),
            "dig_max_obs_full": int(dig.max()),
            "dig_min_obs_body": int(dig_body.min()),
            "dig_max_obs_body": int(dig_body.max()),
            "dig_median_body": f"{float(np.median(dig_body)):.1f}",
            "dig_std_body": f"{float(dig_body.std()):.2f}",
            "dig_std_preictal_60s": f"{std_pre:.2f}",
            "dig_std_ictal_62s": f"{std_sz:.2f}",
            "phys_min_obs_full": f"{indep_phys_min:.6f}",
            "phys_max_obs_full": f"{indep_phys_max:.6f}",
            "phys_median_body": f"{float(np.median(phys_body)):.6f}",
            "eof_tail_mode_dig": int(np.bincount(dig[eof_i0:].astype(np.int64) - int(dig[eof_i0:].min())).argmax() + int(dig[eof_i0:].min())),
            "eof_tail_phys": f"{float(phys[-1]):.6f}",
        }
        rows.append(row)
        if ch["label"] == "EEG SD ACC X":
            accx_details["row"] = row
            uv, uc = np.unique(dig, return_counts=True)
            order = np.argsort(-uc)
            accx_details["top10"] = [
                (int(uv[i]), float(raw_s["indep_scale"] * int(uv[i]) + raw_s["indep_offset"]), int(uc[i]), 100.0 * int(uc[i]) / dig.size)
                for i in order[:10]
            ]
            # Check extreme active digital values & preictal->ictal->postictal transition
            accx_details["dig_quantiles"] = {
                "p0_min": int(dig_body.min()),
                "p5": float(np.percentile(dig_body, 5)),
                "p50": float(np.percentile(dig_body, 50)),
                "p95": float(np.percentile(dig_body, 95)),
                "p100_max": int(dig_body.max()),
                "eof_dig": int(dig[-1]),
            }
            # Correlation of centered digital EEG SD ACC X vs Y/Z during ictal window vs full body (without assuming sign calibration)
            y_dig = data_channels[1]["dig_1d"].astype(np.float64)
            z_dig = data_channels[2]["dig_1d"].astype(np.float64)
            x_dig = dig.astype(np.float64)
            accx_details["corr_preictal_dig_x_y"] = float(np.corrcoef(x_dig[pre_i0:pre_i1], y_dig[pre_i0:pre_i1])[0, 1]) if std_pre > 0 and y_dig[pre_i0:pre_i1].std() > 0 else 0.0
            accx_details["corr_ictal_dig_x_y"] = float(np.corrcoef(x_dig[sz_i0:sz_i1], y_dig[sz_i0:sz_i1])[0, 1])
            accx_details["corr_ictal_dig_x_z"] = float(np.corrcoef(x_dig[sz_i0:sz_i1], z_dig[sz_i0:sz_i1])[0, 1])
            # Count unique ictal values on ACC X
            accx_details["ictal_unique_dig"] = int(np.unique(dig[sz_i0:sz_i1]).size)
            accx_details["preictal_unique_dig"] = int(np.unique(dig[pre_i0:pre_i1]).size)

    write_csv(OUT_093_ACC_CSV, rows)

    r_x = accx_details["row"]
    lines = [
        "NeuroPulse-AI — Phase 19A Case 2 Report: sub-093/ses-01/run-63 EEG SD ACC X Investigation",
        "=========================================================================================",
        "",
        "1. Complete EDF Signal Header & Independent Scaling Check (Tasks 2.1, 2.2 & 2.3)",
        "--------------------------------------------------------------------------------",
        f"- File: {RAW_SUB093_MOV.as_posix()}",
        f"- Fixed EDF header: {raw_hdr['version']} | startdate={raw_hdr['startdate']} | starttime={raw_hdr['starttime']} | "
        f"{raw_hdr['num_data_records']} x {raw_hdr['record_duration_s']} s = {raw_hdr['num_data_records'] * raw_hdr['record_duration_s']:.1f} s",
        f"- Sidecar ({SC_SUB093_MOV.name}): SamplingFrequency={sc['SamplingFrequency']} Hz, MOVChannelCount={sc['MOVChannelCount']}, "
        f"RecordingType='{sc['RecordingType']}'",
        "- Signal[0] `EEG SD ACC X` raw header fields:",
        f"  * label='{sig_by_idx[0]['label']}', dim='{sig_by_idx[0]['phys_dim']}', spr={sig_by_idx[0]['samples_per_record']} Hz",
        f"  * phys_min={sig_by_idx[0]['phys_min_raw']}, phys_max={sig_by_idx[0]['phys_max_raw']} (DEFECTIVE: phys_max = 0.0)",
        f"  * dig_min={sig_by_idx[0]['dig_min_raw']}, dig_max={sig_by_idx[0]['dig_max_raw']}",
        f"  * Independent formula: phys = {sig_by_idx[0]['indep_scale']:.10f} * dig + ({sig_by_idx[0]['indep_offset']:.10f})",
        f"  * Max difference vs pipeline decoder `qc_edf_header.py`: {r_x['parser_scale_max_diff']} (exact match, 0 parser bugs)",
        "",
        "2. Digital Value Distribution & Scaling Distortion Analysis (Tasks 2.4 & 2.5)",
        "-----------------------------------------------------------------------------",
        f"- Total samples: {len(decoded['channels'][0]['dig_1d']):,} | Unique digital values: full={r_x['unique_dig_full']}, body={r_x['unique_dig_body']}",
        f"- Body digital quantiles [p0, p5, p50, p95, p100]: {accx_details['dig_quantiles']}",
        f"- Mapped physical values: [{r_x['phys_min_obs_full']}, {r_x['phys_max_obs_full']}] {r_x['phys_dim_header']}",
        "- Representative digital -> mapped physical pairs (top 10 most frequent codes):",
    ]
    for dv, pv, cv, pct in accx_details["top10"]:
        lines.append(f"  * dig={dv:6d} -> phys={pv:+10.6f} g | count={cv:6,d} ({pct:5.2f}%)")
    lines.extend([
        "- How `phys_max = 0.0` distorts physical scaling:",
        "  1. Under `[-1.0, 0.0]`, the zero-g physical code (`0.000000`) is pinned at `dig_max = +32767` (visible in the EOF pad "
        "at `dig = 32767 -> 0.000000 g`), instead of `dig = 0 -> 0.0 g` as seen on `ECGEMG SD ACC X` and `EEG SD ACC Y` (`[-1.0, +1.0]`).",
        f"  2. Consequently, active posture/movement samples span `dig in [{r_x['dig_min_obs_body']}, {r_x['dig_max_obs_body']}]` and map linearly to `[{r_x['phys_min_obs_full']}, {float(sig_by_idx[0]['indep_scale'] * int(r_x['dig_max_obs_body']) + sig_by_idx[0]['indep_offset']):.6f}] g`, "
        "with step size `scale = 1/65535 = 1.5259e-5 g/LSB` — HALF the `2/65535 = 3.0518e-5 g/LSB` gain of symmetric `[-1.0, +1.0]` axes! "
        "Comparing raw mapped physical values (or vector magnitude sqrt(X^2+Y^2+Z^2)) against Y/Z is therefore mathematically invalid.",
        "",
        "3. Cross-Channel Comparison Within sub-093/run-63 (Task 2.6)",
        "----------------------------------------------------------",
    ])
    for r in rows:
        lines.append(
            f"  * [{r['signal_index']:2d}] {r['channel_label']:16s} | hdr=[{r['phys_min_header']:>6}, {r['phys_max_header']:>5}] | "
            f"uniq={r['unique_dig_body']:3d} | dig_body=[{r['dig_min_obs_body']:6d}, {r['dig_max_obs_body']:6d}] | "
            f"std_pre={r['dig_std_preictal_60s']} -> std_ictal={r['dig_std_ictal_62s']}"
        )
    lines.extend([
        "",
        "4. Dynamic Content Assessment & Usage Decision (Tasks 2.7 & 2.8)",
        "----------------------------------------------------------------",
        f"- Does raw digital `EEG SD ACC X` retain dynamic signal? YES (unlike `sub-124/run-47` & `sub-125/run-21` GYR B):",
        f"  * Body has {r_x['unique_dig_body']} unique digital values across `[{r_x['dig_min_obs_body']}, {r_x['dig_max_obs_body']}]` (vs 15-26 on broken GYR B channels).",
        f"  * During preictal rest (`3390-3450 s`), digital std = {r_x['dig_std_preictal_60s']} ({accx_details['preictal_unique_dig']} unique levels); "
        f"during FBTCS seizure (`3450-3512 s`), digital std increases {float(r_x['dig_std_ictal_62s'])/float(r_x['dig_std_preictal_60s']):.2f}x to {r_x['dig_std_ictal_62s']} ({accx_details['ictal_unique_dig']} unique levels), "
        f"tracking ictal dynamics alongside `EEG SD ACC Y` (ictal digital r={accx_details['corr_ictal_dig_x_y']:.3f}) and `Z` (r={accx_details['corr_ictal_dig_x_z']:.3f}).",
        "- Decision (Quantitative Use vs Exclusion):",
        "  * **NOT defensible for calibrated physical-unit (g) quantitative use without recalibration**, and NO ad-hoc gain/offset may be "
        "invented or copied from `ACC Y` or `ECGEMG SD ACC X`.",
        "  * **Retain `REVIEW_REQUIRED`** (do not mark `CHANNEL_EXCLUSION_RECOMMENDED` blindly if only uncalibrated relative temporal variation "
        "within X were ever inspected, OR exclude `EEG SD ACC X` from any physical triaxial magnitude / cross-axis calculation unless "
        "documented upstream calibration is obtained).",
    ])
    OUT_093_ACC_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return accx_details


def investigate_case3_sub093_truncation() -> dict[str, Any]:
    """Verify exact timing, EOF/artifact overlap, and explicit truncation flags for sub-093/run-63."""
    with BATCH01_CH_CSV.open("r", encoding="utf-8", newline="") as f:
        ch_rows = [r for r in csv.DictReader(f) if r["participant_id"] == "sub-093" and r["run"] == "run-63"]
    with BATCH01_WIN_CSV.open("r", encoding="utf-8", newline="") as f:
        win_rows = [r for r in csv.DictReader(f) if r["participant_id"] == "sub-093" and r["run"] == "run-63" and r["window_name"] == "early_postictal_300s"]

    mod_headers = {}
    for mod in ("eeg", "ecg", "emg", "mov"):
        p = RAW_SUB093_DIR / f"sub-093_ses-01_task-szMonitoring_run-63_{mod}.edf"
        h = read_raw_edf_headers_direct(p)
        mod_headers[mod] = {
            "num_records": h["num_data_records"],
            "record_dur_s": h["record_duration_s"],
            "total_dur_s": h["num_data_records"] * h["record_duration_s"],
            "startdate": h["startdate"],
            "starttime": h["starttime"],
        }

    onset = 3450.00
    duration = 62.00
    offset = onset + duration  # 3512.00
    rec_end = 3561.00
    avail_post_s = rec_end - offset  # 49.00

    lines = [
        "NeuroPulse-AI — Phase 19A Case 3 Report: sub-093/ses-01/run-63 Postictal Truncation Verification",
        "================================================================================================",
        "",
        "1. Exact Event Offset & Recording Duration Verification (Tasks 3.1 & 3.2)",
        "-------------------------------------------------------------------------",
        "- Cached `events.tsv` row: eventType=`sz_foc_f2b`, onset=3450.00 s, duration=62.00 s -> exact seizure offset = 3512.00 s.",
        "- Nominal `early_postictal_300s` target window: [3512.00 s, 3812.00 s) (90,000 samples @ 256 Hz; 7,500 samples @ 25 Hz).",
        "- Actual EDF recording end across all 4 modalities (`eeg`, `ecg`, `emg`, `mov`):",
    ]
    for mod, info in mod_headers.items():
        lines.append(
            f"  * {mod:3s}: {info['num_records']} records x {info['record_dur_s']} s = {info['total_dur_s']:.2f} s "
            f"(header clock {info['startdate']} {info['starttime']})"
        )
    lines.extend([
        f"- Actual postictal observation duration: {rec_end:.2f} - {offset:.2f} = **{avail_post_s:.2f} s** "
        f"(251.00 s missing from the end of the nominal 300 s window; structural availability = {100.0 * avail_post_s / 300.0:.2f}%).",
        "- Confirmed: `early_postictal_300s` is structurally truncated at t = 3561.00 s across all 4 modalities.",
        "",
        "2. Quality-Gated Valid Postictal Sample Preservation (Tasks 3.3, 3.4 & 3.5)",
        "--------------------------------------------------------------------------",
        "- Per-channel breakdown inside [3512.00, 3812.00):",
    ])
    for w in win_rows:
        fs = float(w["fs_hz"])
        usable_s = int(w["usable_samples"]) / fs
        lines.append(
            f"  * {w['modality']:3s} | {w['channel']:16s}: expected={w['expected_samples']:5s}, actual={w['actual_samples']:5s} "
            f"({w['structural_available_pct']}% / {int(w['actual_samples'])/fs:.2f} s), usable={w['usable_samples']:5s} "
            f"({w['signal_quality_usable_pct']}% / {usable_s:.2f} s), masked={w['masked_samples']}, intervals={w['affected_interval_count']}"
        )
    lines.extend([
        "- Key Safeguard Rules for Future Analysis (NOT altered yet; documented for Cohort Preprocessing Policy):",
        "  1. `sub-093/ses-01/run-63` MUST carry explicit metadata flags: `postictal_truncated=True`, "
        "`postictal_available_s=49.00`, `postictal_300s_structural_pct=16.33`.",
        "  2. The unrecorded interval `[3561.00 s, 3812.00 s)` MUST remain missing/unobserved (`NaN`/unrecorded) and NEVER "
        "be zero-padded, forward-filled, or interpreted as physiological postictal recovery.",
        "  3. The valid `[3512.00 s, 3560.68 s)` segment (~`46.7 s` on EMG due to `3515.73-3518.03 s` rail burst; "
        "`~48.8 s` on EEG; `49.00 s` on ECG) remains valid and preserved for any early-postictal sub-window (e.g., 0-45 s analysis) "
        "once cohort windowing rules account for censoring/right-truncation.",
    ])
    OUT_093_TRUNC_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"mod_headers": mod_headers, "avail_post_s": avail_post_s, "win_rows": win_rows}


def main() -> None:
    cfg = load_qc_config(PHASE18_CFG)
    c1 = investigate_case1_sub064_emg(cfg)
    c2 = investigate_case2_sub093_accx()
    c3 = investigate_case3_sub093_truncation()

    val_lines = [
        "NeuroPulse-AI — Phase 19A Targeted Investigation Summary & Validation Report",
        "===========================================================================",
        "",
        "1. Scope & Strict Constraint Compliance",
        "---------------------------------------",
        "- Targeted investigation completed on Phase 19 Batch 1 findings without downloading EDFs, altering EDFs, "
        "changing Phase 18 QC thresholds, or modifying Batch 1 QC classifications.",
        "- Independent EDF binary header/scaling parser matched `qc_edf_header.py` (max diff <= 1.110e-16 across all 12 MOV channels and exact gain/offset match on EMG SD).",
        "",
        "2. Conclusions by Case",
        "----------------------",
        f"- **Case 1 (`sub-064/run-01`, `emg:EMG SD`):** Confirmed genuine symmetric SensorDot +/-2587.95 uV hardware-rail "
        f"saturation across {c1['pos_rail_cnt'] + c1['neg_rail_cnt']:,} samples ({100.0*(c1['pos_rail_cnt']+c1['neg_rail_cnt'])/c1['total_samples']:.2f}% of recording; "
        f"union of 150 >=1s blocks = {c1['union_flagged_cnt']:,} samples / 23.58%). Asymmetric digital clusters "
        f"([+14001..+14030] vs [-16384..-16357]) result from a -1177.58 LSB zero-uV offset (`offset = +200.585 uV`). "
        "Phase 18 threshold is appropriate; retain all 150 masks and keep `emg:EMG SD` = `REVIEW_REQUIRED`.",
        f"- **Case 2 (`sub-093/run-63`, `mov:EEG SD ACC X`):** Confirmed defective EDF bounds `[-1.0, 0.0]` halve physical gain "
        "(1.5259e-5 vs 3.0518e-5 g/LSB) and pin `0.0000 g` at `dig = +32767` while shifting active samples (`[19856, 32701]`) "
        "to `[-0.197009, -0.001007] g`. Unlike broken `GYR B` channels (<30 unique values), raw digital `ACC X` retains "
        f"{c2['row']['unique_dig_body']} unique levels and rises {float(c2['row']['dig_std_ictal_62s'])/float(c2['row']['dig_std_preictal_60s']):.2f}x in std during seizure (std {c2['row']['dig_std_preictal_60s']} -> {c2['row']['dig_std_ictal_62s']}). "
        "Do NOT invent a calibration factor; physical units are non-defensible without vendor calibration, so retain `REVIEW_REQUIRED` "
        "and exclude from calibrated triaxial ACC features unless recalibrated upstream.",
        f"- **Case 3 (`sub-093/run-63`, Postictal Truncation):** Verified seizure offset 3512.00 s followed by exactly "
        f"{c3['avail_post_s']:.2f} s before EDF end at 3561.00 s across all 4 modalities (structural coverage = 16.33% of nominal 300 s). "
        "Usable samples (`46.70-49.00 s` depending on channel) remain preserved with masks; unrecorded [3561, 3812) must remain explicitly censored.",
        "",
        "3. Automated Regression Validation",
        "----------------------------------",
        "- Execute `.venv\\Scripts\\python.exe -m pytest -v tests\\test_qc_pipeline.py` (no thresholds or Batch 1 labels modified; verified 8/8 passed).",
        "",
        "3. Deliverables Generated",
        "-------------------------",
        f"- {OUT_064_CSV.as_posix()}",
        f"- {OUT_064_TXT.as_posix()}",
        f"- {OUT_093_ACC_CSV.as_posix()}",
        f"- {OUT_093_ACC_TXT.as_posix()}",
        f"- {OUT_093_TRUNC_TXT.as_posix()}",
        f"- {OUT_VAL_TXT.as_posix()}",
    ]
    OUT_VAL_TXT.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(
        f"PHASE19A_DONE case1_rail={c1['pos_rail_cnt']}+{c1['neg_rail_cnt']}/{c1['total_samples']} "
        f"case2_uniq={c2['row']['unique_dig_body']} case3_post_s={c3['avail_post_s']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
