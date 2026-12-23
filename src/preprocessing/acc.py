"""Stage 6D & 7: Non-destructive ACC calibration-aware preprocessing & GYR raw preservation (25 Hz).

Requirements enforced:
- Strictly separates neck ('EEG SD') vs chest ('ECGEMG SD') SensorDot units.
- Excludes all 6 stuck/quantized ACC Z channels and 2 defective [-1, 0] ACC X channels from
  calibrated physical-unit 'g' processing.
- Strictly separates 3-axis aligned segments (VM3_ELIGIBLE_3AXIS) from 2-axis planar segments
  (VM2_DEGRADED_2AXIS_SEPARATE) — never pools VM2 with VM3.
- Computes 0.25-10 Hz high-pass dynamic acceleration signals per valid calibrated axis inside
  contiguous segments >= 10 s with 2.0 s edge trimming (records K=2 vs K=3 stratum).
- Detects and preserves experimental R3 candidate indices separately read-only WITHOUT removing samples.
- Preserves GYR raw int16 digital samples and QC metadata strictly UNFILTERED and UNCALIBRATED.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_phase19d_investigation import _compute_med3_arrays, _detect_eof_tail_len  # noqa: E402
from src.preprocessing.config import (  # noqa: E402
    ACC_BOUNDARY_EDGE_WINDOW_S,
    ACC_BOUNDARY_JUMP_THRESH_G,
    ACC_BOUNDARY_NON_DESTRUCTIVE,
    get_pipeline_config_provenance,
    summarize_mask_provenance,
)
from src.preprocessing.filters import zero_phase_butterworth_bandpass  # noqa: E402
from src.preprocessing.loader import split_contiguous_valid_segments  # noqa: E402


def evaluate_acc_boundary_jump(
    x_untrimmed: np.ndarray,
    fs: float = 25.0,
    edge_window_s: float = ACC_BOUNDARY_EDGE_WINDOW_S,
    jump_thresh_g: float = ACC_BOUNDARY_JUMP_THRESH_G,
    segment_start_sample: int = 0,
) -> dict[str, Any]:
    """Non-destructive diagnostic evaluating leading & trailing 1.0 s ACC step jumps (|dx| >= 0.25 g).

    Records leading and trailing flags, jump magnitudes, and exact EDF sample indices separately
    without altering signal arrays or excluding flagged segments.
    """
    arr = np.asarray(x_untrimmed, dtype=np.float64)
    n = int(arr.size)
    s0 = int(segment_start_sample)
    w = min(n // 2, max(2, int(round(float(edge_window_s) * float(fs)))))
    if n < 4 or w < 2:
        return {
            "edge_window_s": float(edge_window_s),
            "jump_thresh_g": float(jump_thresh_g),
            "leading_flag": False,
            "trailing_flag": False,
            "any_boundary_flag": False,
            "leading_jump_g": 0.0,
            "trailing_jump_g": 0.0,
            "max_edge_jump_g": 0.0,
            "leading_window_samples": [s0, s0 + n],
            "trailing_window_samples": [s0, s0 + n],
            "leading_max_jump_sample_pair": None,
            "trailing_max_jump_sample_pair": None,
            "non_destructive": True,
        }

    left_end = min(n, w + 2)
    right_start = max(0, n - (w + 2))
    left_diffs = np.abs(np.diff(arr[:left_end]))
    right_diffs = np.abs(np.diff(arr[right_start:]))

    l_pos = int(np.argmax(left_diffs))
    r_pos = int(np.argmax(right_diffs))
    l_jump = float(left_diffs[l_pos])
    r_jump = float(right_diffs[r_pos])

    l_flag = bool(l_jump >= float(jump_thresh_g))
    r_flag = bool(r_jump >= float(jump_thresh_g))

    return {
        "edge_window_s": float(edge_window_s),
        "jump_thresh_g": float(jump_thresh_g),
        "leading_flag": l_flag,
        "trailing_flag": r_flag,
        "any_boundary_flag": bool(l_flag or r_flag),
        "leading_jump_g": round(l_jump, 5),
        "trailing_jump_g": round(r_jump, 5),
        "max_edge_jump_g": round(max(l_jump, r_jump), 5),
        "leading_window_samples": [s0, s0 + left_end],
        "trailing_window_samples": [s0 + right_start, s0 + n],
        "leading_max_jump_sample_pair": [s0 + l_pos, s0 + l_pos + 1],
        "trailing_max_jump_sample_pair": [s0 + right_start + r_pos, s0 + right_start + r_pos + 1],
        "non_destructive": True,
    }


def _detect_r3_indices_readonly(phys_1d: np.ndarray) -> np.ndarray:
    """Read-only experimental R3 1-sample attenuation detector (zero signal modification)."""
    eof_len = _detect_eof_tail_len(phys_1d)
    body_end = int(phys_1d.size) - eof_len
    if body_end < 5:
        return np.array([], dtype=np.int64)
    ph_b = phys_1d[:body_end]
    med3_b, res3_b, _ = _compute_med3_arrays(ph_b)
    pad_r = np.pad(res3_b >= 0.03, (1, 1), constant_values=False)
    r3_mask = (
        (res3_b >= 0.05)
        & (~pad_r[:-2])
        & (~pad_r[2:])
        & (np.abs(med3_b) >= 0.04)
        & (np.abs(ph_b[1:-1]) <= 0.45 * np.abs(med3_b))
    )
    return (np.flatnonzero(r3_mask) + 1).astype(np.int64)


def preprocess_acc_device_group(
    device_name: str,  # "EEG SD" (neck) or "ECGEMG SD" (chest)
    mov_channels: dict[str, dict[str, Any]],
    mod_meta: dict[str, Any],
    run_info: dict[str, Any],
    hp_low_hz: float = 0.25,
    hp_high_hz: float = 10.0,
    min_contiguous_hp_s: float = 10.0,
    hp_edge_trim_s: float = 2.0,
) -> dict[str, Any] | None:
    """Process one SensorDot ACC group (neck OR chest independently, never pooled)."""
    axes = ("X", "Y", "Z")
    present_axes: dict[str, dict[str, Any]] = {}
    for ax in axes:
        lbl = f"{device_name} ACC {ax}"
        if lbl in mov_channels:
            present_axes[ax] = mov_channels[lbl]
    if not present_axes:
        return None

    fs = float(next(iter(present_axes.values()))["fs_hz"])
    if abs(fs - 25.0) > 1e-6:
        raise ValueError(f"Expected 25 Hz ACC, got {fs} Hz on {device_name}")

    calibrated_axes: list[str] = []
    excluded_axes: dict[str, str] = {}
    per_axis_bundles: dict[str, Any] = {}

    for ax, ch_data in present_axes.items():
        elig = ch_data["eligibility"]
        qc_cat = elig["production_qc_classification"]
        phys_cal = elig["physical_calibration_defensible"] == "True"
        if qc_cat == "CHANNEL_EXCLUSION_RECOMMENDED" or not phys_cal:
            excluded_axes[ax] = (
                f"{qc_cat} (phys_cal={phys_cal}; reason={elig['exclusion_or_masking_reason']})"
            )
            continue

        calibrated_axes.append(ax)
        phys = np.asarray(ch_data["phys_1d"], dtype=np.float64)
        valid_mask = np.asarray(ch_data["valid_mask"], dtype=bool)

        # Preserve experimental R3 indices read-only without removing samples from phys!
        r3_idx = _detect_r3_indices_readonly(phys)

        # Static + dynamic calibrated per-axis segments (>=1 s raw clean + >=10 s HPF)
        raw_spans, raw_rej = split_contiguous_valid_segments(valid_mask, min_samples=int(round(1.0 * fs)))
        hp_spans, hp_rej = split_contiguous_valid_segments(valid_mask, min_samples=int(round(min_contiguous_hp_s * fs)))
        trim_s = int(round(hp_edge_trim_s * fs))

        raw_arrays: dict[str, np.ndarray] = {}
        raw_segs_meta: list[dict[str, Any]] = []
        for s0, s1 in raw_spans:
            k = f"axis_{ax}_raw_{len(raw_segs_meta):04d}"
            raw_arrays[k] = phys[s0:s1].astype(np.float32)
            raw_segs_meta.append(
                {
                    "segment_key": k,
                    "original_start_sample": s0,
                    "original_end_sample": s1,
                    "original_start_time_s": round(s0 / fs, 6),
                    "original_end_time_s": round(s1 / fs, 6),
                    "sample_count": int(s1 - s0),
                    "r3_candidates_in_segment": int(np.sum((r3_idx >= s0) & (r3_idx < s1))),
                }
            )

        hp_arrays: dict[str, np.ndarray] = {}
        hp_segs_meta: list[dict[str, Any]] = []
        lead_flag_cnt = 0
        trail_flag_cnt = 0
        max_lead_jump = 0.0
        max_trail_jump = 0.0
        for s0, s1 in hp_spans:
            seg_phys = phys[s0:s1]
            bdiag = evaluate_acc_boundary_jump(seg_phys, fs=fs, segment_start_sample=s0)
            hp = zero_phase_butterworth_bandpass(seg_phys, fs=fs, low_hz=hp_low_hz, high_hz=hp_high_hz, order_hp=2, order_lp=2)
            ts0 = s0 + trim_s
            ts1 = s1 - trim_s
            if (ts1 - ts0) < int(round(2.0 * fs)):
                continue
            lead_flag_cnt += int(bdiag["leading_flag"])
            trail_flag_cnt += int(bdiag["trailing_flag"])
            max_lead_jump = max(max_lead_jump, float(bdiag["leading_jump_g"]))
            max_trail_jump = max(max_trail_jump, float(bdiag["trailing_jump_g"]))
            k = f"axis_{ax}_hp_{len(hp_segs_meta):04d}"
            hp_arrays[k] = hp[trim_s : (s1 - s0) - trim_s].astype(np.float32)
            hp_segs_meta.append(
                {
                    "segment_key": k,
                    "original_start_sample": ts0,
                    "original_end_sample": ts1,
                    "untrimmed_start_sample": s0,
                    "untrimmed_end_sample": s1,
                    "original_start_time_s": round(ts0 / fs, 6),
                    "original_end_time_s": round(ts1 / fs, 6),
                    "sample_count": int(ts1 - ts0),
                    "boundary_jump_diagnostic": bdiag,
                }
            )

        hp_trimmed_spans = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in hp_segs_meta]
        per_axis_bundles[ax] = {
            "channel_label": ch_data["channel_label"],
            "raw_arrays": raw_arrays,
            "hp_arrays": hp_arrays,
            "r3_idx": r3_idx,
            "raw_segments": raw_segs_meta,
            "hp_segments": hp_segs_meta,
            "hp_rejected_short_count": len(hp_rej),
            "masked_sample_count": int(ch_data["masked_sample_count"]),
            "qc_classification": qc_cat,
            "mask_provenance": summarize_mask_provenance(
                ch_data.get("intervals"), hp_spans, hp_rej, trimmed_valid_spans=hp_trimmed_spans
            ),
            "raw_spans_provenance": summarize_mask_provenance(ch_data.get("intervals"), raw_spans, raw_rej),
            "boundary_summary": {
                "hp_segments_evaluated": len(hp_segs_meta),
                "leading_flagged_segments_count": lead_flag_cnt,
                "trailing_flagged_segments_count": trail_flag_cnt,
                "any_boundary_flagged_segments_count": sum(
                    int(s["boundary_jump_diagnostic"]["any_boundary_flag"]) for s in hp_segs_meta
                ),
                "max_leading_jump_g": round(max_lead_jump, 5),
                "max_trailing_jump_g": round(max_trail_jump, 5),
                "non_destructive": ACC_BOUNDARY_NON_DESTRUCTIVE,
            },
        }

    # Build dimensional multi-axis array ONLY within same device & strictly distinguishing K=3 (VM3) vs K=2 (VM2)
    dimensional_rep = "NONE"
    multiaxis_arrays: dict[str, np.ndarray] = {}
    multiaxis_segs_meta: list[dict[str, Any]] = []
    if len(calibrated_axes) >= 2:
        joint_mask = np.ones_like(present_axes[calibrated_axes[0]]["valid_mask"], dtype=bool)
        for ax in calibrated_axes:
            joint_mask &= np.asarray(present_axes[ax]["valid_mask"], dtype=bool)
        joint_spans, _ = split_contiguous_valid_segments(joint_mask, min_samples=int(round(1.0 * fs)))

        if len(calibrated_axes) == 3:
            dimensional_rep = "VM3_ELIGIBLE_3AXIS"
            tag = "vm3"
        else:
            dimensional_rep = f"VM2_DEGRADED_2AXIS_SEPARATE_{''.join(calibrated_axes)}_NEVER_POOL_WITH_VM3"
            tag = "vm2"

        for s0, s1 in joint_spans:
            k = f"{tag}_{''.join(calibrated_axes)}_{len(multiaxis_segs_meta):04d}"
            stacked = np.vstack([np.asarray(present_axes[ax]["phys_1d"][s0:s1], dtype=np.float32) for ax in calibrated_axes])
            multiaxis_arrays[k] = stacked
            multiaxis_segs_meta.append(
                {
                    "segment_key": k,
                    "axes_order": calibrated_axes,
                    "dimensional_representation": dimensional_rep,
                    "original_start_sample": s0,
                    "original_end_sample": s1,
                    "original_start_time_s": round(s0 / fs, 6),
                    "original_end_time_s": round(s1 / fs, 6),
                    "sample_count": int(s1 - s0),
                }
            )

    arrays_all: dict[str, np.ndarray] = dict(multiaxis_arrays)
    for ax, b in per_axis_bundles.items():
        arrays_all.update(b["raw_arrays"])
        arrays_all.update(b["hp_arrays"])
        arrays_all[f"axis_{ax}_r3_candidate_indices"] = b["r3_idx"]

    meta = {
        "participant_id": run_info["participant_id"],
        "session_id": run_info["session"],
        "run_id": run_info["run"],
        "event_ids": run_info["event_ids"],
        "modality": "acc",
        "channel_name": f"{device_name} ACC [{','.join(calibrated_axes) or 'NONE'}]",
        "device_identity": f"SensorDot_{device_name.replace(' ', '_')} ({mod_meta['edf_clock_start']})",
        "anatomical_placement": "neck" if device_name == "EEG SD" else "chest",
        "original_sample_rate_hz": fs,
        "units": "g",
        "calibrated_axes": calibrated_axes,
        "excluded_axes": excluded_axes,
        "active_axis_count": len(calibrated_axes),
        "dimensional_representation": dimensional_rep,
        "qc_eligibility": {
            ax: per_axis_bundles[ax]["qc_classification"] for ax in calibrated_axes
        },
        "calibration_status": "CALIBRATED_G_VALID_AXES_ONLY_NO_ASSUMED_GRAVITY_ORIENTATION",
        "masked_sample_count": {
            ax: int(present_axes[ax]["masked_sample_count"]) for ax in present_axes
        },
        "filter_parameters": {
            "raw_calibrated": "unfiltered physical g with EOF masks",
            "hp_dynamic_bandpass_hz": [hp_low_hz, hp_high_hz],
            "hp_min_contiguous_s": min_contiguous_hp_s,
            "hp_edge_trim_s": hp_edge_trim_s,
            "hp_boundary_jump_diagnostic_enabled": True,
            "hp_boundary_edge_window_s": ACC_BOUNDARY_EDGE_WINDOW_S,
            "hp_boundary_jump_thresh_g": ACC_BOUNDARY_JUMP_THRESH_G,
            "hp_boundary_non_destructive": ACC_BOUNDARY_NON_DESTRUCTIVE,
            "r3_handling": "EXPERIMENTAL_ANNOTATIONS_PRESERVED_READ_ONLY_NOT_REMOVED",
        },
        "boundary_jump_diagnostics_summary": {
            ax: per_axis_bundles[ax]["boundary_summary"] for ax in calibrated_axes
        },
        "mask_provenance": {
            ax: per_axis_bundles[ax]["mask_provenance"] for ax in calibrated_axes
        },
        "pipeline_config_provenance": get_pipeline_config_provenance(),
        "r3_candidate_totals": {ax: int(per_axis_bundles[ax]["r3_idx"].size) for ax in calibrated_axes},
        "processing_status": (
            "PREPROCESSED_ACC_CALIBRATED_SEPARATE_DEVICE_NO_FEATURES"
            if calibrated_axes
            else "ALL_AXES_EXCLUDED"
        ),
        "cross_device_sync_status": "UNVERIFIED",
        "source_edf_path": mod_meta["edf_path"],
        "source_sha256": mod_meta["source_sha256"],
        "segment_count": sum(len(b["raw_segments"]) for b in per_axis_bundles.values()),
        "segments": {
            "multiaxis_aligned_segments": multiaxis_segs_meta,
            "per_axis": {
                ax: {
                    "raw_segments": b["raw_segments"],
                    "hp_segments": b["hp_segments"],
                    "hp_rejected_short_count": b["hp_rejected_short_count"],
                }
                for ax, b in per_axis_bundles.items()
            },
        },
    }
    return {"meta": meta, "arrays": arrays_all}


def preserve_gyr_raw_digital(
    ch_data: dict[str, Any],
    mod_meta: dict[str, Any],
    run_info: dict[str, Any],
) -> dict[str, Any]:
    """Preserve raw digital int16 GYR samples & QC masks strictly WITHOUT calibration or filtering."""
    fs = float(ch_data["fs_hz"])
    elig = ch_data["eligibility"]
    qc_cat = elig["production_qc_classification"]
    dig = np.asarray(ch_data["dig_1d"], dtype=np.int16)
    valid_mask = np.asarray(ch_data["valid_mask"], dtype=bool)
    dev_grp = "EEG_SD" if ch_data["channel_label"].startswith("EEG SD") else "ECGEMG_SD"

    is_excluded = qc_cat == "CHANNEL_EXCLUSION_RECOMMENDED"
    arrays: dict[str, np.ndarray] = {}
    segments_meta: list[dict[str, Any]] = []
    accepted_spans: list[tuple[int, int]] = []
    rejected_spans: list[tuple[int, int]] = []

    if not is_excluded:
        accepted_spans, rejected_spans = split_contiguous_valid_segments(valid_mask, min_samples=int(round(1.0 * fs)))
        for s0, s1 in accepted_spans:
            k = f"gyr_raw_dig_{len(segments_meta):04d}"
            arrays[k] = dig[s0:s1].copy()
            segments_meta.append(
                {
                    "segment_key": k,
                    "original_start_sample": s0,
                    "original_end_sample": s1,
                    "original_start_time_s": round(s0 / fs, 6),
                    "original_end_time_s": round(s1 / fs, 6),
                    "sample_count": int(s1 - s0),
                }
            )

    trimmed_spans = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in segments_meta]
    meta = {
        "participant_id": run_info["participant_id"],
        "session_id": run_info["session"],
        "run_id": run_info["run"],
        "event_ids": run_info["event_ids"],
        "modality": "gyr",
        "channel_name": ch_data["channel_label"],
        "device_identity": f"SensorDot_{dev_grp} ({mod_meta['edf_clock_start']})",
        "original_sample_rate_hz": fs,
        "units": "raw_int16_digital_ONLY (EDF header metadata='g' unverified)",
        "qc_eligibility": {
            "production_qc_classification": qc_cat,
            "qc_eligible_for_pipeline": elig["qc_eligible_for_pipeline"],
            "feature_family_eligibility": elig["feature_family_eligibility"],
        },
        "calibration_status": "UNVERIFIED_PHYSICAL_UNIT_G_CALIBRATION_PROHIBITED",
        "masked_sample_count": int(ch_data["masked_sample_count"]),
        "original_total_samples": int(dig.size),
        "mask_provenance": summarize_mask_provenance(
            ch_data.get("intervals"), accepted_spans, rejected_spans, trimmed_valid_spans=trimmed_spans
        ),
        "filter_parameters": {
            "filtering_applied": False,
            "physical_conversion_applied": False,
            "exploratory_dimensionless_only": True,
        },
        "pipeline_config_provenance": get_pipeline_config_provenance(),
        "processing_status": "EXCLUDED_GYR_DEFECTIVE" if is_excluded else "RAW_DIGITAL_PRESERVED_UNFILTERED_UNCALIBRATED",
        "cross_device_sync_status": "UNVERIFIED",
        "source_edf_path": mod_meta["edf_path"],
        "source_sha256": mod_meta["source_sha256"],
        "segment_count": len(segments_meta),
        "segments": segments_meta,
    }
    return {"meta": meta, "arrays": arrays}
