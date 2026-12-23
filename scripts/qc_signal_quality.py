"""Components 6-7 & Task 4/6: Channel-level and interval-level non-destructive EDF QC."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_signals as edf_sig  # noqa: E402


def find_true_blocks(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Find contiguous [start, end) sample runs where mask is True with length >= min_len."""
    if mask.size < min_len:
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def trailing_constant_span(dig: np.ndarray) -> tuple[int, int]:
    """Return (start_sample, length_samples) of the constant suffix ending at dig[-1]."""
    n = dig.size
    if n == 0:
        return 0, 0
    last_v = int(dig[-1])
    diff = np.flatnonzero(dig != last_v)
    start = int(diff[-1] + 1) if diff.size else 0
    return start, n - start


def infer_sensor_device_group(mod: str, label: str) -> str:
    """Map channel modality and label to physical Byteflies SensorDot unit."""
    if mod == "eeg" or label.startswith("EEG SD"):
        return "eeg_sd"
    if mod in ("ecg", "emg") or label.startswith("ECGEMG SD"):
        return "ecgemg_sd"
    return "other"


def _compute_channel_category(
    mod: str,
    n: int,
    nan_cnt: int,
    inf_cnt: int,
    is_stuck: bool,
    abnormal_bounds: bool,
    pin_pct: float,
    rail_pct: float,
    flags: list[str],
    cfg: dict[str, Any],
) -> str:
    """Determine final channel QC category from resolved flags and summary metrics."""
    cat_rules = cfg["category_rules"]
    is_mov = mod in cfg["movement_modalities"]
    if nan_cnt > 0 or inf_cnt > 0 or n == 0:
        return "STRUCTURAL_FAILURE"
    if (
        (is_stuck and (is_mov or abnormal_bounds))
        or pin_pct >= cat_rules["channel_exclusion_min_pinning_pct"]
        or rail_pct >= cat_rules["channel_exclusion_min_rail_pct"]
        or (abnormal_bounds and is_stuck)
    ):
        return "CHANNEL_EXCLUSION_RECOMMENDED"
    if (
        abnormal_bounds
        or "MID_RUN_EXACT_FLATLINE" in flags
        or "EOF_NONZERO_CONSTANT_TAIL" in flags
        or "EOF_TERMINAL_CONSTANT_REVIEW" in flags
        or rail_pct >= cat_rules["channel_review_min_rail_pct"]
        or pin_pct >= cat_rules["channel_review_min_pinning_pct"]
    ):
        return "REVIEW_REQUIRED"
    if (
        "HW_RAIL_SATURATION_2588UV" in flags
        or "EOF_PHYSICAL_ZERO_PAD" in flags
        or "NEAR_BOUND_PINNING" in flags
    ):
        return "PASS_WITH_MASKS"
    return "PASS"


def assess_channel_quality(
    pid: str,
    ses: str,
    run: str,
    mod: str,
    ch: dict[str, Any],
    hdr: dict[str, Any],
    cfg: dict[str, Any],
    fbtcs_windows: list[tuple[float, float]],
) -> dict[str, Any]:
    """Evaluate all calibrated signal-quality checks on one non-annotation channel."""
    lbl = ch["label"]
    dig = ch["dig_1d"]
    dig_2d = ch["dig_2d"]
    phys = ch["phys_1d"]
    fs = float(ch["fs"])
    spr = int(ch["samples_per_record"])
    dmin, dmax = int(ch["dig_min"]), int(ch["dig_max"])
    pmin, pmax = float(ch["phys_min"]), float(ch["phys_max"])
    n = dig.size

    nan_cnt = int(np.isnan(phys).sum())
    inf_cnt = int(np.isinf(phys).sum())
    flags: list[str] = []
    intervals: list[dict[str, Any]] = []

    def add_interval(
        flag_name: str,
        s0: int,
        s1: int,
        dig_summary: str,
        phys_summary: str,
        severity: str,
        notes: str,
    ) -> None:
        t0, t1 = s0 / fs, s1 / fs
        ov_ev = any(t0 < w1 and t1 > w0 for w0, w1 in fbtcs_windows)
        intervals.append(
            {
                "participant_id": pid,
                "session": ses,
                "run": run,
                "modality": mod,
                "channel": lbl,
                "flag_name": flag_name,
                "severity": severity,
                "start_time_s": f"{t0:.4f}",
                "end_time_s": f"{t1:.4f}",
                "start_sample": s0,
                "end_sample": s1,
                "duration_s": f"{(s1 - s0) / fs:.4f}",
                "sample_count": s1 - s0,
                "pct_of_recording": f"{100.0 * (s1 - s0) / n:.4f}",
                "digital_min_max_or_val": dig_summary,
                "physical_min_max_or_val": phys_summary,
                "overlaps_fbtcs_window": ov_ev,
                "notes": notes,
            }
        )

    # C. End-of-file padding detection (inspected before body checks so tail aliasing does not pollute body metrics).
    eof_cfg = cfg["eof_padding"]
    tail_start, tail_len = trailing_constant_span(dig)
    tail_dur_s = tail_len / fs if fs > 0 else 0.0
    tail_t0, tail_t1 = tail_start / fs, n / fs
    tail_phys = float(phys[-1]) if n else 0.0
    tail_dig = int(dig[-1]) if n else 0
    zero_tol = eof_cfg["phys_zero_abs_tol_physio_uv"] if mod in cfg["electrophysiology_modalities"] else eof_cfg["phys_zero_abs_tol_mov"]
    is_eof_const = tail_len >= eof_cfg["min_samples"]
    is_eof_phys_zero = is_eof_const and abs(tail_phys) <= zero_tol
    eof_overlaps_ev = any(tail_t0 < w1 and tail_t1 > w0 for w0, w1 in fbtcs_windows)
    pre_win = phys[max(0, tail_start - 10) : tail_start]
    pre_step = float(np.max(np.abs(pre_win - tail_phys))) if pre_win.size else 0.0
    abrupt_mov_entry = (pre_step > eof_cfg["abrupt_mov_entry_min"]) if mod in cfg["movement_modalities"] else False
    body_end = tail_start if is_eof_phys_zero else n

    # A. Hardware rail saturation (+/-2587.9 uV) ONLY for electrophysiology modalities.
    hw_cfg = cfg["hardware_rail"]
    rail_blocks: list[tuple[int, int]] = []
    rail_samples = 0
    rail_mask = np.zeros(n, dtype=bool)
    if mod in hw_cfg["applies_to_modalities"]:
        raw_rail = np.abs(np.abs(phys) - hw_cfg["nominal_uv"]) <= hw_cfg["tolerance_uv"]
        min_rail_len = max(1, int(round(hw_cfg["min_duration_s"] * fs)))
        rail_blocks = find_true_blocks(raw_rail, min_rail_len)
        for s0, s1 in rail_blocks:
            rail_mask[s0:s1] = True
        rail_samples = int(rail_mask.sum())
        if rail_blocks:
            flags.append("HW_RAIL_SATURATION_2588UV")
            for s0, s1 in rail_blocks:
                seg_d = dig[s0:s1]
                seg_p = phys[s0:s1]
                add_interval(
                    "HW_RAIL_SATURATION_2588UV",
                    s0,
                    s1,
                    f"[{int(seg_d.min())}, {int(seg_d.max())}]",
                    f"[{float(seg_p.min()):.4f}, {float(seg_p.max()):.4f}]",
                    "HIGH" if (s1 - s0) / fs >= 5.0 else "MODERATE",
                    "Pinned near +/-2587.95 uV SensorDot amplifier rail",
                )

    # Preceding rail check before classifying EOF padding benign vs non-benign.
    preceded_by_rail = False
    if is_eof_phys_zero and rail_blocks:
        lookback = int(round(eof_cfg["pre_eof_rail_lookback_s"] * fs))
        if tail_start - rail_blocks[-1][1] <= lookback:
            preceded_by_rail = True

    eof_classification = "NONE"
    if is_eof_phys_zero:
        if mod in cfg["movement_modalities"] and not abrupt_mov_entry and tail_dur_s >= eof_cfg["benign_max_duration_s"]:
            # Standalone single-channel gradual MOV rest zero at EOF defaults to stationary activity unless resolved with a coordinated shutoff.
            eof_classification = "STATIONARY_MOV_ACTIVITY"
            if "VALID_STATIONARY_MOV_OK" not in flags:
                flags.append("VALID_STATIONARY_MOV_OK")
        else:
            is_benign_eof = (
                tail_dur_s < eof_cfg["benign_max_duration_s"]
                and not eof_overlaps_ev
                and not preceded_by_rail
            )
            eof_flag = "EOF_SHORT_PAD_BENIGN" if is_benign_eof else "EOF_PHYSICAL_ZERO_PAD"
            eof_classification = eof_flag
            flags.append(eof_flag)
            add_interval(
                eof_flag,
                tail_start,
                n,
                str(tail_dig),
                f"{tail_phys:.6f}",
                "INFO" if is_benign_eof else ("HIGH" if eof_overlaps_ev or tail_dur_s >= 5.0 else "LOW"),
                f"Trailing constant physical ~0 run to EOF (benign={is_benign_eof}, preceded_by_rail={preceded_by_rail}, pre_step={pre_step:.4f})",
            )
    elif is_eof_const and tail_dur_s >= 1.0 and mod in cfg["electrophysiology_modalities"] and not np.all(rail_mask[tail_start:n]):
        # Non-zero constant tail reaching EOF on electrophysiology (stationary non-zero ACC is handled as VALID_STATIONARY_MOV_OK).
        eof_classification = "EOF_NONZERO_CONSTANT_TAIL"
        flags.append("EOF_NONZERO_CONSTANT_TAIL")
        add_interval(
            "EOF_NONZERO_CONSTANT_TAIL",
            tail_start,
            n,
            str(tail_dig),
            f"{tail_phys:.6f}",
            "HIGH",
            "Trailing constant non-zero run to EOF",
        )
    elif is_eof_const and tail_dur_s >= 1.0 and mod in cfg["movement_modalities"] and not is_eof_phys_zero:
        eof_classification = "STATIONARY_MOV_ACTIVITY"

    # B. Near-digital-bound pinning (on recording body excluding benign EOF aliasing, e.g., GYR B EOF 32767).
    pin_cfg = cfg["near_bound_pinning"]
    pin_min_len = max(2, int(round(pin_cfg["min_consecutive_s"] * fs)))
    body_dig = dig[:body_end] if body_end > 0 else dig
    near_low_mask = body_dig <= (dmin + pin_cfg["dig_tolerance"])
    near_high_mask = body_dig >= (dmax - pin_cfg["dig_tolerance"])
    pin_low_blocks = find_true_blocks(near_low_mask, pin_min_len)
    pin_high_blocks = find_true_blocks(near_high_mask, pin_min_len)
    pin_mask_body = np.zeros(body_dig.size, dtype=bool)
    for s0, s1 in pin_low_blocks + pin_high_blocks:
        pin_mask_body[s0:s1] = True
    pin_pct = 100.0 * float(pin_mask_body.sum()) / n if n else 0.0
    if pin_low_blocks or pin_high_blocks:
        flags.append("NEAR_BOUND_PINNING")
        # Summarize long pinning or individual blocks up to 15; add run-summary if >15 blocks to avoid log bloat.
        all_pin = [("LOW", s0, s1) for s0, s1 in pin_low_blocks] + [("HIGH", s0, s1) for s0, s1 in pin_high_blocks]
        if len(all_pin) <= 15:
            for side, s0, s1 in all_pin:
                add_interval(
                    "NEAR_BOUND_PINNING",
                    s0,
                    s1,
                    f"[{int(dig[s0:s1].min())}, {int(dig[s0:s1].max())}]",
                    f"[{float(phys[s0:s1].min()):.6f}, {float(phys[s0:s1].max()):.6f}]",
                    "CRITICAL" if pin_pct >= cfg["category_rules"]["channel_exclusion_min_pinning_pct"] else "MODERATE",
                    f"Consecutive samples within +/-{pin_cfg['dig_tolerance']} of dig_{side.lower()} (>= {pin_cfg['min_consecutive_s']}s)",
                )
        else:
            first_s0 = min(x[1] for x in all_pin)
            last_s1 = max(x[2] for x in all_pin)
            add_interval(
                "NEAR_BOUND_PINNING",
                first_s0,
                last_s1,
                f"[{int(body_dig.min())}, {int(body_dig.max())}]",
                f"[{float(phys[:body_end].min()):.6f}, {float(phys[:body_end].max()):.6f}]",
                "CRITICAL",
                f"{len(all_pin)} pinning runs totaling {int(pin_mask_body.sum())} samples ({pin_pct:.2f}% of channel)",
            )

    # D. Abnormal physical scaling.
    sc_cfg = cfg["abnormal_phys_scaling"]
    span_p = pmax - pmin
    abnormal_bounds = False
    if sc_cfg["flag_phys_max_le_0"] and pmax <= 0.0 and pmin < 0.0:
        abnormal_bounds = True
        flags.append("DEFECTIVE_PHYS_BOUNDS")
    elif mod in cfg["electrophysiology_modalities"] and (span_p < sc_cfg["min_span_physio_uv"] or span_p > sc_cfg["max_span_physio_uv"]):
        flags.append("SUSPICIOUS_PHYS_SPAN")
    elif mod in cfg["movement_modalities"] and span_p < sc_cfg["min_span_mov"]:
        flags.append("SUSPICIOUS_PHYS_SPAN")

    if mod in cfg["movement_modalities"] and "GYR" in lbl and ch["physical_dimension"] == "g":
        flags.append("GYR_DIM_G_METADATA_ONLY")

    # E & F. Stuck/quantized channels vs stationary MOV physiology (computed on body excluding EOF zero-padding).
    sq_cfg = cfg["stuck_quantized"]
    uniq_vals, uniq_cnts = np.unique(body_dig, return_counts=True)
    uniq_cnt = int(uniq_vals.size)
    modal_pct = 100.0 * float(uniq_cnts.max()) / max(1, body_dig.size)
    svals = np.sort(uniq_vals)
    median_step = float(np.median(np.diff(svals))) if svals.size > 1 else 0.0
    median_phys_step = median_step * float(ch["gain"])

    is_stuck = False
    if mod in cfg["movement_modalities"]:
        if (
            uniq_cnt < sq_cfg["mov_min_unique_dig"]
            or median_phys_step >= sq_cfg["mov_max_median_phys_step"]
            or (pin_pct >= cfg["category_rules"]["channel_exclusion_min_pinning_pct"])
        ):
            is_stuck = True
            flags.append("STUCK_QUANTIZED_CHANNEL")
            add_interval(
                "STUCK_QUANTIZED_CHANNEL",
                0,
                body_end,
                f"[{int(body_dig.min())}, {int(body_dig.max())}] (uniq={uniq_cnt}, med_dstep={median_step:.1f})",
                f"[{float(phys[:body_end].min()):.6f}, {float(phys[:body_end].max()):.6f}] (pstep={median_phys_step:.5f})",
                "CRITICAL",
                f"Quantized/stuck MOV channel: unique={uniq_cnt}, modal={modal_pct:.2f}%, median_phys_step={median_phys_step:.5f}",
            )
        else:
            # F. Stationary MOV verification (exempt 25 Hz sleep/rest ACC and zero-dominant GYR).
            c1s_mov = edf_sig.detect_constant_runs(body_dig, min_len=spr)
            is_nonzero_stat_eof = is_eof_const and not is_eof_phys_zero and tail_dur_s >= cfg["stationary_mov"]["min_stationary_s"]
            if (c1s_mov or is_nonzero_stat_eof or modal_pct > sq_cfg["mov_warn_modal_pct"]) and cfg["stationary_mov"]["exempt_from_1s_flatline"]:
                if "VALID_STATIONARY_MOV_OK" not in flags:
                    flags.append("VALID_STATIONARY_MOV_OK")
    else:
        if uniq_cnt < sq_cfg["physio_min_unique_dig"] or (
            uniq_cnt < 500 and modal_pct > sq_cfg["physio_max_modal_pct_with_low_unique"]
        ):
            is_stuck = True
            flags.append("STUCK_QUANTIZED_CHANNEL")
            add_interval(
                "STUCK_QUANTIZED_CHANNEL",
                0,
                body_end,
                f"[{int(body_dig.min())}, {int(body_dig.max())}] (uniq={uniq_cnt})",
                f"[{float(phys[:body_end].min()):.4f}, {float(phys[:body_end].max()):.4f}]",
                "CRITICAL",
                f"Low unique digital values ({uniq_cnt}) or low-diversity modal dominance ({modal_pct:.2f}%)",
            )

    # G. Exact flatline >= 1 s (physio only!), short plateaus 10..spr-1, NaN/Inf, abrupt transitions.
    other_cfg = cfg["other_checks"]
    exact_flat_runs: list[dict[str, Any]] = []
    if mod in cfg["electrophysiology_modalities"]:
        exact_flat_runs = edf_sig.detect_constant_runs(body_dig, min_len=max(2, int(round(other_cfg["exact_flatline_min_s"] * fs))))
        # Flag non-rail exact flatlines separately so any unexpected zero-dropouts mid-run are never missed.
        non_rail_exact = [r for r in exact_flat_runs if not np.all(rail_mask[r["start_sample"] : r["end_sample"]])]
        if non_rail_exact:
            flags.append("MID_RUN_EXACT_FLATLINE")
            for r in non_rail_exact:
                s0, s1 = r["start_sample"], r["end_sample"]
                add_interval(
                    "MID_RUN_EXACT_FLATLINE",
                    s0,
                    s1,
                    str(r["digital_value"]),
                    f"{float(phys[s0]):.6f}",
                    "HIGH",
                    "Non-rail exact constant digital interval >= 1.0s in recording body",
                )

    short_plateaus = [
        r
        for r in edf_sig.detect_constant_runs(body_dig, min_len=other_cfg["short_plateau_min_samples"])
        if r["length_samples"] < spr
    ]
    if nan_cnt or inf_cnt:
        flags.append("NAN_OR_INF")

    diffs = np.abs(np.diff(phys[:body_end])) if body_end > 1 else np.array([], dtype=np.float64)
    abrupt_thresh = other_cfg["abrupt_jump_frac_span"] * span_p if span_p > 0 else float("inf")
    abrupt_jumps = int(np.sum(diffs > abrupt_thresh)) if diffs.size else 0
    const_1s_rec = int(np.sum(np.all(dig_2d == dig_2d[:, :1], axis=1))) if mod in cfg["electrophysiology_modalities"] else 0

    # Task 6: Channel-level classification.
    rail_pct = 100.0 * rail_samples / n if n else 0.0
    channel_cat = _compute_channel_category(
        mod, n, nan_cnt, inf_cnt, is_stuck, abnormal_bounds, pin_pct, rail_pct, flags, cfg
    )

    # Build sample-level unusable mask for event-window calculation (Component 8).
    unusable_mask = np.zeros(n, dtype=bool)
    if mod in cfg["electrophysiology_modalities"]:
        unusable_mask |= rail_mask
        if is_eof_phys_zero:
            unusable_mask[tail_start:n] = True
        for r in exact_flat_runs:
            unusable_mask[r["start_sample"] : r["end_sample"]] = True
    else:
        if channel_cat == "CHANNEL_EXCLUSION_RECOMMENDED":
            unusable_mask[:] = True
        elif is_eof_phys_zero and abrupt_mov_entry:
            unusable_mask[tail_start:n] = True

    summary_row = {
        "participant_id": pid,
        "session": ses,
        "run": run,
        "modality": mod,
        "edf_file": hdr["file_name"],
        "channel_index": ch["index"],
        "channel_label": lbl,
        "fs_hz": f"{fs:.1f}",
        "physical_dimension": ch["physical_dimension"],
        "phys_min_header": pmin,
        "phys_max_header": pmax,
        "dig_min_header": dmin,
        "dig_max_header": dmax,
        "total_samples": n,
        "unique_dig_body": uniq_cnt,
        "modal_dig_pct": f"{modal_pct:.2f}",
        "median_dig_step": f"{median_step:.1f}",
        "mean_phys": f"{float(np.mean(phys)):.4f}",
        "std_phys": f"{float(np.std(phys)):.4f}",
        "hw_rail_blocks_count": len(rail_blocks),
        "hw_rail_total_s": f"{rail_samples / fs:.2f}",
        "hw_rail_pct": f"{rail_pct:.4f}",
        "near_bound_pin_runs": len(pin_low_blocks) + len(pin_high_blocks),
        "near_bound_pin_pct": f"{pin_pct:.4f}",
        "eof_padding_s": f"{0.0 if eof_classification == 'STATIONARY_MOV_ACTIVITY' else (tail_dur_s if is_eof_const else 0.0):.4f}",
        "eof_is_physical_zero": str(is_eof_phys_zero and eof_classification != "STATIONARY_MOV_ACTIVITY"),
        "eof_classification": eof_classification,
        "short_plateaus_count": len(short_plateaus),
        "const_1s_records_physio": const_1s_rec,
        "abrupt_jumps_gt25pct": abrupt_jumps,
        "quality_flags": ";".join(flags) if flags else "OK",
        "channel_category": channel_cat,
    }

    return {
        "summary_row": summary_row,
        "intervals": intervals,
        "unusable_mask": unusable_mask,
        "rail_mask": rail_mask,
        "eof_phys_zero_start": tail_start if (is_eof_phys_zero and eof_classification != "STATIONARY_MOV_ACTIVITY") else n,
        "channel_category": channel_cat,
        "flags": flags,
        "eof_meta": {
            "pid": pid,
            "ses": ses,
            "run": run,
            "mod": mod,
            "label": lbl,
            "device_group": infer_sensor_device_group(mod, lbl),
            "tail_start": tail_start,
            "tail_len": tail_len,
            "tail_dur_s": tail_dur_s,
            "tail_t0": tail_t0,
            "tail_t1": tail_t1,
            "fs": fs,
            "n": n,
            "nan_cnt": nan_cnt,
            "inf_cnt": inf_cnt,
            "is_stuck": is_stuck,
            "abnormal_bounds": abnormal_bounds,
            "pin_pct": pin_pct,
            "rail_pct": rail_pct,
            "tail_dig": tail_dig,
            "tail_phys": tail_phys,
            "is_eof_const": is_eof_const,
            "is_eof_phys_zero": is_eof_phys_zero,
            "eof_overlaps_ev": eof_overlaps_ev,
            "preceded_by_rail": preceded_by_rail,
            "pre_step": pre_step,
            "abrupt_mov_entry": abrupt_mov_entry,
        },
    }


def resolve_run_eof_classifications(
    run_ch_qc: list[dict[str, Any]],
    cfg: dict[str, Any],
    fbtcs_windows: list[tuple[float, float]],
) -> None:
    """Resolve MOV stationary tails vs coordinated SensorDot EOF padding vs ambiguous single-channel tails."""
    eof_cfg = cfg["eof_padding"]
    coord_tol = float(eof_cfg["coord_tolerance_s"])
    benign_max = float(eof_cfg["benign_max_duration_s"])
    ambig_min = float(eof_cfg["ambiguous_single_channel_min_s"])

    by_group: dict[str, list[dict[str, Any]]] = {}
    for item in run_ch_qc:
        meta = item["qc"]["eof_meta"]
        by_group.setdefault(meta["device_group"], []).append(item)

    eof_flag_set = {
        "EOF_SHORT_PAD_BENIGN",
        "EOF_PHYSICAL_ZERO_PAD",
        "EOF_TERMINAL_CONSTANT_REVIEW",
    }

    for dev_grp, items in by_group.items():
        if len(items) < 2:
            continue

        # Identify credible abrupt/electrophysiology terminations in this SensorDot device group.
        credible = []
        for it in items:
            m = it["qc"]["eof_meta"]
            if not m["is_eof_phys_zero"]:
                continue
            if it["modality"] in cfg["electrophysiology_modalities"] or m["abrupt_mov_entry"]:
                credible.append(m)

        # Find coordinated cluster: >=2 credible channels whose tail_dur_s fall within +/- coord_tol.
        coord_anchors: list[float] = []
        for m in credible:
            peers = [c for c in credible if abs(c["tail_dur_s"] - m["tail_dur_s"]) <= coord_tol]
            if len(peers) >= 2:
                coord_anchors.append(m["tail_dur_s"])
        has_coord = len(coord_anchors) >= 2
        coord_dur_s = float(np.median(coord_anchors)) if has_coord else 0.0

        # Resolve each channel in this device group.
        for it in items:
            qc = it["qc"]
            m = qc["eof_meta"]
            mod = it["modality"]
            fs = m["fs"]
            n = m["n"]
            if not m["is_eof_phys_zero"]:
                continue

            # Clear previous EOF flag & interval so resolution is single-source-of-truth.
            qc["flags"] = [fl for fl in qc["flags"] if fl not in eof_flag_set]
            qc["intervals"] = [iv for iv in qc["intervals"] if iv["flag_name"] not in eof_flag_set]

            is_mov = mod in cfg["movement_modalities"]
            if has_coord:
                # Coordinated multi-channel termination confirmed on this SensorDot.
                if is_mov and not m["abrupt_mov_entry"]:
                    # Gradual GYR/ACC zero tail merging into coordinated shutoff: attribute at most coord_dur_s to EOF padding.
                    pad_dur_s = min(m["tail_dur_s"], coord_dur_s)
                    if "VALID_STATIONARY_MOV_OK" not in qc["flags"]:
                        qc["flags"].append("VALID_STATIONARY_MOV_OK")
                else:
                    pad_dur_s = m["tail_dur_s"]

                pad_len = int(round(pad_dur_s * fs))
                pad_start = max(0, n - pad_len)
                if pad_len < int(eof_cfg["min_samples"]) or (is_mov and not m["abrupt_mov_entry"] and pad_dur_s < 0.25):
                    eof_cls = "STATIONARY_MOV_ACTIVITY" if is_mov else "NONE"
                    qc["eof_phys_zero_start"] = n
                    qc["summary_row"]["eof_padding_s"] = "0.0000"
                    qc["summary_row"]["eof_is_physical_zero"] = "False"
                    qc["summary_row"]["eof_classification"] = eof_cls
                    if is_mov and not m["is_stuck"]:
                        qc["unusable_mask"][:] = False
                else:
                    pad_t0, pad_t1 = pad_start / fs, n / fs
                    ov_ev = any(pad_t0 < w1 and pad_t1 > w0 for w0, w1 in fbtcs_windows)
                    benign = pad_dur_s < benign_max and coord_dur_s < benign_max and not ov_ev and not m["preceded_by_rail"]
                    fl_name = "EOF_SHORT_PAD_BENIGN" if benign else "EOF_PHYSICAL_ZERO_PAD"
                    qc["flags"].append(fl_name)
                    qc["eof_phys_zero_start"] = pad_start
                    qc["summary_row"]["eof_padding_s"] = f"{pad_dur_s:.4f}"
                    qc["summary_row"]["eof_is_physical_zero"] = "True"
                    qc["summary_row"]["eof_classification"] = fl_name if benign else "COORDINATED_EOF_ZERO_PAD"
                    if not m["is_stuck"]:
                        qc["unusable_mask"][pad_start:n] = True
                    qc["intervals"].append(
                        {
                            "participant_id": m["pid"],
                            "session": m["ses"],
                            "run": m["run"],
                            "modality": mod,
                            "channel": m["label"],
                            "flag_name": fl_name,
                            "severity": "INFO" if benign else ("HIGH" if ov_ev or pad_dur_s >= 5.0 else "LOW"),
                            "start_time_s": f"{pad_t0:.4f}",
                            "end_time_s": f"{pad_t1:.4f}",
                            "start_sample": pad_start,
                            "end_sample": n,
                            "duration_s": f"{pad_dur_s:.4f}",
                            "sample_count": pad_len,
                            "pct_of_recording": f"{100.0 * pad_len / n:.4f}",
                            "digital_min_max_or_val": str(m["tail_dig"]),
                            "physical_min_max_or_val": f"{m['tail_phys']:.6f}",
                            "overlaps_fbtcs_window": ov_ev,
                            "notes": f"Coordinated {dev_grp} termination (coord_dur={coord_dur_s:.2f}s, abrupt_entry={m['abrupt_mov_entry'] or not is_mov})",
                        }
                    )
            else:
                # No coordinated termination in this device group.
                if is_mov and not m["abrupt_mov_entry"]:
                    # Single/gradual resting GYR zero tail with active companion channels -> purely stationary MOV.
                    if "VALID_STATIONARY_MOV_OK" not in qc["flags"]:
                        qc["flags"].append("VALID_STATIONARY_MOV_OK")
                    qc["eof_phys_zero_start"] = n
                    qc["summary_row"]["eof_padding_s"] = "0.0000"
                    qc["summary_row"]["eof_is_physical_zero"] = "False"
                    qc["summary_row"]["eof_classification"] = "STATIONARY_MOV_ACTIVITY"
                    if not m["is_stuck"]:
                        qc["unusable_mask"][:] = False
                elif m["tail_dur_s"] >= ambig_min:
                    # Single-channel abrupt terminal zero interval while sibling channels stay active -> ambiguous!
                    fl_name = "EOF_TERMINAL_CONSTANT_REVIEW"
                    qc["flags"].append(fl_name)
                    qc["eof_phys_zero_start"] = m["tail_start"]
                    qc["summary_row"]["eof_padding_s"] = f"{m['tail_dur_s']:.4f}"
                    qc["summary_row"]["eof_is_physical_zero"] = "True"
                    qc["summary_row"]["eof_classification"] = "AMBIGUOUS_SINGLE_CHANNEL_EOF"
                    qc["unusable_mask"][m["tail_start"] : n] = True
                    qc["intervals"].append(
                        {
                            "participant_id": m["pid"],
                            "session": m["ses"],
                            "run": m["run"],
                            "modality": mod,
                            "channel": m["label"],
                            "flag_name": fl_name,
                            "severity": "HIGH",
                            "start_time_s": f"{m['tail_t0']:.4f}",
                            "end_time_s": f"{m['tail_t1']:.4f}",
                            "start_sample": m["tail_start"],
                            "end_sample": n,
                            "duration_s": f"{m['tail_dur_s']:.4f}",
                            "sample_count": m["tail_len"],
                            "pct_of_recording": f"{100.0 * m['tail_len'] / n:.4f}",
                            "digital_min_max_or_val": str(m["tail_dig"]),
                            "physical_min_max_or_val": f"{m['tail_phys']:.6f}",
                            "overlaps_fbtcs_window": m["eof_overlaps_ev"],
                            "notes": f"Ambiguous uncoordinated single-channel terminal zero interval on {dev_grp} (sibling channels active)",
                        }
                    )
                else:
                    # Brief uncoordinated (< ambig_min) physical-zero tail
                    benign = not m["eof_overlaps_ev"] and not m["preceded_by_rail"]
                    fl_name = "EOF_SHORT_PAD_BENIGN" if benign else "EOF_PHYSICAL_ZERO_PAD"
                    qc["flags"].append(fl_name)
                    qc["eof_phys_zero_start"] = m["tail_start"]
                    qc["summary_row"]["eof_padding_s"] = f"{m['tail_dur_s']:.4f}"
                    qc["summary_row"]["eof_is_physical_zero"] = "True"
                    qc["summary_row"]["eof_classification"] = fl_name
                    qc["intervals"].append(
                        {
                            "participant_id": m["pid"],
                            "session": m["ses"],
                            "run": m["run"],
                            "modality": mod,
                            "channel": m["label"],
                            "flag_name": fl_name,
                            "severity": "INFO" if benign else "LOW",
                            "start_time_s": f"{m['tail_t0']:.4f}",
                            "end_time_s": f"{m['tail_t1']:.4f}",
                            "start_sample": m["tail_start"],
                            "end_sample": n,
                            "duration_s": f"{m['tail_dur_s']:.4f}",
                            "sample_count": m["tail_len"],
                            "pct_of_recording": f"{100.0 * m['tail_len'] / n:.4f}",
                            "digital_min_max_or_val": str(m["tail_dig"]),
                            "physical_min_max_or_val": f"{m['tail_phys']:.6f}",
                            "overlaps_fbtcs_window": m["eof_overlaps_ev"],
                            "notes": "Brief trailing physical ~0 suffix without long multi-channel offset",
                        }
                    )

            # Recompute channel category and summary flags after resolution.
            cat = _compute_channel_category(
                mod,
                n,
                m["nan_cnt"],
                m["inf_cnt"],
                m["is_stuck"],
                m["abnormal_bounds"],
                m["pin_pct"],
                m["rail_pct"],
                qc["flags"],
                cfg,
            )
            qc["channel_category"] = cat
            qc["summary_row"]["channel_category"] = cat
            qc["summary_row"]["quality_flags"] = ";".join(qc["flags"]) if qc["flags"] else "OK"
