"""Stage 6A: Non-destructive EEG preprocessing infrastructure (256 Hz, uV).

Preserves behind-the-ear/cross-head montage labels, splits at Phase 20 masks without gap
bridging, applies contiguous zero-phase bandpass + conditional 50 Hz notch with 0.5 s edge
trimming, and indexes valid 4 s / 8 s Hann Welch sub-segment spans WITHOUT calculating PSD
or spectral features.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.preprocessing.config import (
    EEG_DELTA_ATTENUATION_NOTE,
    EEG_EXPLORATORY_SUB_DELTA_HZ,
    EEG_PRIMARY_DELTA_HZ,
    NOTCH_DETECTOR_PLACEMENT,
    get_pipeline_config_provenance,
    summarize_mask_provenance,
)
from src.preprocessing.filters import (
    bandpass_with_conditional_pre_lpf_notch,
    hann_window,
)
from src.preprocessing.loader import split_contiguous_valid_segments


def _count_welch_subwindows(seg_len: int, win_samp: int, hop_samp: int) -> int:
    if seg_len < win_samp:
        return 0
    return ((seg_len - win_samp) // hop_samp) + 1


def preprocess_eeg_channel(
    ch_data: dict[str, Any],
    mod_meta: dict[str, Any],
    run_info: dict[str, Any],
    montage_label: str,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    min_contiguous_s: float = 5.0,
    edge_trim_s: float = 0.5,
    notch_ratio_thresh: float = 4.0,
    welch_periodic: bool = True,
) -> dict[str, Any]:
    """Preprocess one EEG channel strictly within unmasked contiguous blocks."""
    fs = float(ch_data["fs_hz"])
    if abs(fs - 256.0) > 1e-6:
        raise ValueError(f"Expected 256 Hz EEG, got {fs} Hz on {ch_data['channel_label']}")
    if str(ch_data["physical_dimension"]).strip() != "uV":
        raise ValueError(f"Unexpected EEG unit {ch_data['physical_dimension']}")

    elig = ch_data["eligibility"]
    qc_cat = elig["production_qc_classification"]
    if qc_cat == "CHANNEL_EXCLUSION_RECOMMENDED":
        raise ValueError(f"EEG channel unexpectedly marked excluded: {elig}")

    phys = np.asarray(ch_data["phys_1d"], dtype=np.float64)
    valid_mask = np.asarray(ch_data["valid_mask"], dtype=bool)
    min_samples = int(round(min_contiguous_s * fs))
    trim_samples = int(round(edge_trim_s * fs))

    # Materialize deterministic Hann window specs purely as filter/window config verification (no PSD calculation).
    _ = hann_window(int(round(4.0 * fs)), periodic=welch_periodic)
    _ = hann_window(int(round(8.0 * fs)), periodic=welch_periodic)

    accepted_spans, rejected_spans = split_contiguous_valid_segments(valid_mask, min_samples=min_samples)

    segments_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    notch_events = 0
    notch_max_ratio = 0.0
    total_welch_4s = 0
    total_welch_8s = 0
    dropped_after_trim = 0

    for idx, (s0, s1) in enumerate(accepted_spans):
        seg_raw = phys[s0:s1]
        bp, notch_info = bandpass_with_conditional_pre_lpf_notch(
            seg_raw,
            fs=fs,
            low_hz=low_hz,
            high_hz=high_hz,
            order_hp=2,
            order_lp=2,
            ratio_thresh=notch_ratio_thresh,
            notch_q=35.0,
            apply_100hz_harmonic=True,
        )
        notch_on = notch_info["notch_applied"]
        notch_max_ratio = max(notch_max_ratio, float(notch_info["notch_50hz_ratio"]))
        if notch_on:
            notch_events += 1

        ts0 = s0 + trim_samples
        ts1 = s1 - trim_samples
        if (ts1 - ts0) < int(round(4.0 * fs)):
            dropped_after_trim += 1
            continue

        trimmed = bp[trim_samples : (s1 - s0) - trim_samples].astype(np.float32)
        seg_key = f"seg_{len(segments_meta):04d}"
        arrays[seg_key] = trimmed
        w4 = _count_welch_subwindows(int(trimmed.size), 1024, 512)
        w8 = _count_welch_subwindows(int(trimmed.size), 2048, 1024)
        total_welch_4s += w4
        total_welch_8s += w8

        segments_meta.append(
            {
                "segment_key": seg_key,
                "original_start_sample": ts0,
                "original_end_sample": ts1,
                "untrimmed_start_sample": s0,
                "untrimmed_end_sample": s1,
                "original_start_time_s": round(ts0 / fs, 6),
                "original_end_time_s": round(ts1 / fs, 6),
                "duration_s": round((ts1 - ts0) / fs, 6),
                "sample_count": int(trimmed.size),
                "notch_applied": bool(notch_on),
                "notch_decision": bool(notch_info["notch_decision"]),
                "notch_detector_placement": notch_info["notch_detector_placement"],
                "notch_ratio_thresh": notch_info["notch_ratio_thresh"],
                "notch_50hz_ratio": notch_info["notch_50hz_ratio"],
                "eligible_welch_4s_50pct_count": w4,
                "eligible_welch_8s_50pct_count": w8,
            }
        )

    operations = [
        "1. Decode original EDF int16 -> uV read-only",
        "2. Apply Phase 20 rail/flatline/EOF boolean masks without gap interpolation or bridging",
        f"3. Partition contiguous valid segments >= {min_contiguous_s:.1f} s ({min_samples} samples)",
        f"4. Apply HPF ({low_hz} Hz) and run conditional 50 Hz detector pre-LPF (ratio>={notch_ratio_thresh:.1f}x flanking PSD)",
        f"5. Apply zero-phase Butterworth bandpass [{low_hz}, {high_hz}] Hz (order_hp=2, order_lp=2) + conditional 50 Hz notch (Q=35)",
        f"6. Trim {edge_trim_s:.2f} s ({trim_samples} samples) boundary edges per filtered segment (retain >=4.0 s)",
    ]

    trimmed_spans = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in segments_meta]
    meta = {
        "participant_id": run_info["participant_id"],
        "session_id": run_info["session"],
        "run_id": run_info["run"],
        "event_ids": run_info["event_ids"],
        "modality": "eeg",
        "channel_name": ch_data["channel_label"],
        "montage_pair": montage_label,
        "device_identity": f"SensorDot_EEG_SD ({mod_meta['edf_clock_start']})",
        "original_sample_rate_hz": fs,
        "units": "uV",
        "qc_eligibility": {
            "production_qc_classification": qc_cat,
            "qc_eligible_for_pipeline": elig["qc_eligible_for_pipeline"],
            "feature_family_eligibility": elig["feature_family_eligibility"],
        },
        "calibration_status": "CALIBRATED_UV_DEFENSIBLE",
        "masked_sample_count": int(ch_data["masked_sample_count"]),
        "original_total_samples": int(phys.size),
        "rejected_short_segments_count": len(rejected_spans) + dropped_after_trim,
        "mask_provenance": summarize_mask_provenance(
            ch_data.get("intervals"), accepted_spans, rejected_spans, trimmed_valid_spans=trimmed_spans
        ),
        "delta_band_definitions": {
            "primary_delta_hz": list(EEG_PRIMARY_DELTA_HZ),
            "exploratory_sub_delta_hz": list(EEG_EXPLORATORY_SUB_DELTA_HZ),
            "bandpass_unchanged_hz": [low_hz, high_hz],
            "sub_delta_attenuation_note": EEG_DELTA_ATTENUATION_NOTE,
        },
        "filter_parameters": {
            "bandpass_hz": [low_hz, high_hz],
            "filter_type": "zero_phase_bilinear_butterworth",
            "order_per_pass": 2,
            "notch_mode": "conditional_50hz_psd_ratio",
            "notch_detector_placement": NOTCH_DETECTOR_PLACEMENT,
            "notch_ratio_thresh": notch_ratio_thresh,
            "notch_q": 35.0,
            "notch_applied": bool(notch_events > 0),
            "notch_applied_segments_count": notch_events,
            "notch_max_measured_50hz_ratio": round(notch_max_ratio, 4),
            "edge_trim_s": edge_trim_s,
            "welch_primary_config": {
                "segment_s": 4.0,
                "segment_samples": 1024,
                "overlap_pct": 50,
                "hop_samples": 512,
                "df_hz": 0.25,
                "window": "hann",
                "periodic": bool(welch_periodic),
                "total_eligible_4s_subwindows": total_welch_4s,
            },
            "welch_exploratory_sensitivity_config": {
                "segment_s": 8.0,
                "segment_samples": 2048,
                "overlap_pct": 50,
                "hop_samples": 1024,
                "df_hz": 0.125,
                "window": "hann",
                "periodic": bool(welch_periodic),
                "total_eligible_8s_subwindows": total_welch_8s,
            },
            "primary_delta_hz": list(EEG_PRIMARY_DELTA_HZ),
            "exploratory_sub_delta_hz": list(EEG_EXPLORATORY_SUB_DELTA_HZ),
            "low_frequency_delta_note": EEG_DELTA_ATTENUATION_NOTE,
        },
        "pipeline_config_provenance": get_pipeline_config_provenance(),
        "operations_log": operations,
        "processing_status": "PREPROCESSED_SEGMENTS_READY_NO_FEATURES_COMPUTED" if segments_meta else "NO_ELIGIBLE_CONTIGUOUS_SEGMENTS",
        "cross_device_sync_status": "UNVERIFIED",
        "source_edf_path": mod_meta["edf_path"],
        "source_sha256": mod_meta["source_sha256"],
        "segment_count": len(segments_meta),
        "segments": segments_meta,
    }
    return {"meta": meta, "arrays": arrays}
