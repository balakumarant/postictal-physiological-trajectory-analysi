"""Stage 6C: Phase 21A mask-first EMG preprocessing pipeline (256 Hz, uV).

Required strict sequence:
1. Apply Phase 20 QC masks (rail saturation, flatline, EOF padding).
2. Split into contiguous unmasked segments.
3. Reject segments shorter than 3.0 seconds (768 samples).
4. Apply zero-phase 20-120 Hz Butterworth bandpass to each eligible segment.
5. Check 50 Hz interference PSD ratio and apply conditional notch only when triggered.
6. Log whether the notch was applied and measured interference ratio.
7. Trim 0.5 seconds (128 samples) from each filtered segment boundary.
8. Preserve original timing, sample indices, and segment integrity (no EMG features calculated).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.preprocessing.config import (
    NOTCH_DETECTOR_PLACEMENT,
    get_pipeline_config_provenance,
    summarize_mask_provenance,
)
from src.preprocessing.filters import bandpass_with_conditional_pre_lpf_notch
from src.preprocessing.loader import split_contiguous_valid_segments


def preprocess_emg_channel(
    ch_data: dict[str, Any],
    mod_meta: dict[str, Any],
    run_info: dict[str, Any],
    low_hz: float = 20.0,
    high_hz: float = 120.0,
    min_contiguous_s: float = 3.0,
    edge_trim_s: float = 0.5,
    notch_ratio_thresh: float = 4.0,
) -> dict[str, Any]:
    """Execute Phase 21A mask-first EMG preprocessing strictly without computing EMG features."""
    fs = float(ch_data["fs_hz"])
    if abs(fs - 256.0) > 1e-6:
        raise ValueError(f"Expected 256 Hz EMG, got {fs} Hz")
    if str(ch_data["physical_dimension"]).strip() != "uV":
        raise ValueError(f"Unexpected EMG unit {ch_data['physical_dimension']}")

    elig = ch_data["eligibility"]
    qc_cat = elig["production_qc_classification"]
    if qc_cat == "CHANNEL_EXCLUSION_RECOMMENDED":
        raise ValueError(f"EMG channel excluded unexpectedly: {elig}")

    phys = np.asarray(ch_data["phys_1d"], dtype=np.float64)
    valid_mask = np.asarray(ch_data["valid_mask"], dtype=bool)
    min_samples = int(round(min_contiguous_s * fs))  # 768 samples @ 256 Hz
    trim_samples = int(round(edge_trim_s * fs))  # 128 samples @ 256 Hz

    # Steps 1-3: Apply masks first -> split contiguous -> reject segments < 3.0 s
    accepted_spans, rejected_short_spans = split_contiguous_valid_segments(valid_mask, min_samples=min_samples)

    segments_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    notch_events = 0
    notch_max_ratio = 0.0
    dropped_after_trim = 0

    for s0, s1 in accepted_spans:
        seg_raw = phys[s0:s1]

        # Steps 4-6: Apply HPF, run conditional 50 Hz detector pre-LPF, then bandpass 20-120 Hz + conditional notch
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

        # Step 7: Trim 0.5 s from both boundaries
        ts0 = s0 + trim_samples
        ts1 = s1 - trim_samples
        if (ts1 - ts0) <= 0:
            dropped_after_trim += 1
            continue

        trimmed = bp[trim_samples : (s1 - s0) - trim_samples].astype(np.float32)
        seg_key = f"seg_{len(segments_meta):04d}"
        arrays[seg_key] = trimmed

        # Step 8: Preserve exact original timing & sample indices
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
                "notch_100hz_applied": bool(notch_info["notch_100hz_applied"]),
                "notch_60hz_diagnostic": notch_info["notch_60hz_diagnostic"],
            }
        )

    rejected_short_samples = sum(e - s for s, e in rejected_short_spans)
    trimmed_spans = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in segments_meta]
    meta = {
        "participant_id": run_info["participant_id"],
        "session_id": run_info["session"],
        "run_id": run_info["run"],
        "event_ids": run_info["event_ids"],
        "modality": "emg",
        "channel_name": ch_data["channel_label"],
        "device_identity": f"SensorDot_ECGEMG_SD ({mod_meta['edf_clock_start']})",
        "original_sample_rate_hz": fs,
        "units": "uV",
        "qc_eligibility": {
            "production_qc_classification": qc_cat,
            "qc_eligible_for_pipeline": elig["qc_eligible_for_pipeline"],
            "feature_family_eligibility": elig["feature_family_eligibility"],
        },
        "calibration_status": "CALIBRATED_UV_20_120HZ_NYQUIST_128HZ_LIMITED",
        "masked_sample_count": int(ch_data["masked_sample_count"]),
        "original_total_samples": int(phys.size),
        "rejected_short_segments_count": len(rejected_short_spans) + dropped_after_trim,
        "rejected_short_samples_count": rejected_short_samples,
        "mask_provenance": summarize_mask_provenance(
            ch_data.get("intervals"), accepted_spans, rejected_short_spans, trimmed_valid_spans=trimmed_spans
        ),
        "filter_parameters": {
            "bandpass_hz": [low_hz, high_hz],
            "filter_type": "zero_phase_bilinear_butterworth",
            "order_per_pass": 2,
            "min_contiguous_segment_s": min_contiguous_s,
            "min_contiguous_segment_samples": min_samples,
            "edge_trim_s": edge_trim_s,
            "edge_trim_samples": trim_samples,
            "notch_mode": "conditional_50hz_psd_ratio",
            "notch_detector_placement": NOTCH_DETECTOR_PLACEMENT,
            "notch_ratio_thresh": notch_ratio_thresh,
            "notch_q": 35.0,
            "notch_applied": bool(notch_events > 0),
            "notch_applied_segments_count": notch_events,
            "notch_max_measured_50hz_ratio": round(notch_max_ratio, 4),
            "passband_nyquist_note": "Fs=256 Hz caps Nyquist at 128 Hz; 20-120 Hz passband truncates true sEMG spectrum >120 Hz.",
        },
        "pipeline_config_provenance": get_pipeline_config_provenance(),
        "processing_status": "PREPROCESSED_SEGMENTS_READY_NO_FEATURES_COMPUTED" if segments_meta else "NO_ELIGIBLE_CONTIGUOUS_SEGMENTS",
        "cross_device_sync_status": "UNVERIFIED",
        "source_edf_path": mod_meta["edf_path"],
        "source_sha256": mod_meta["source_sha256"],
        "segment_count": len(segments_meta),
        "segments": segments_meta,
    }
    return {"meta": meta, "arrays": arrays}
