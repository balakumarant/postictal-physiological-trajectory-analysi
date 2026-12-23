"""Stage 6B: Non-destructive ECG signal preparation (256 Hz, uV).

Respects rail saturation, EOF padding, and mid-run flatline masks; preserves gap-separated
contiguous filtered segments without interpolating over masks or computing R-peak/HR/HRV
features.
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


def preprocess_ecg_channel(
    ch_data: dict[str, Any],
    mod_meta: dict[str, Any],
    run_info: dict[str, Any],
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    min_contiguous_s: float = 5.0,
    edge_trim_s: float = 0.5,
    mask_rr_guard_s: float = 0.25,
    notch_ratio_thresh: float = 4.0,
) -> dict[str, Any]:
    """Prepare contiguous clean ECG segments strictly without gap bridging or HRV calculation."""
    fs = float(ch_data["fs_hz"])
    if abs(fs - 256.0) > 1e-6:
        raise ValueError(f"Expected 256 Hz ECG, got {fs} Hz")
    if str(ch_data["physical_dimension"]).strip() != "uV":
        raise ValueError(f"Unexpected ECG unit {ch_data['physical_dimension']}")

    elig = ch_data["eligibility"]
    qc_cat = elig["production_qc_classification"]
    if qc_cat == "CHANNEL_EXCLUSION_RECOMMENDED":
        raise ValueError(f"ECG channel excluded unexpectedly: {elig}")

    phys = np.asarray(ch_data["phys_1d"], dtype=np.float64)
    valid_mask = np.asarray(ch_data["valid_mask"], dtype=bool)
    min_samples = int(round(min_contiguous_s * fs))
    trim_samples = int(round(edge_trim_s * fs))

    accepted_spans, rejected_spans = split_contiguous_valid_segments(valid_mask, min_samples=min_samples)

    segments_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    notch_events = 0
    notch_max_ratio = 0.0
    dropped_after_trim = 0

    for s0, s1 in accepted_spans:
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
            apply_100hz_harmonic=False,
        )
        notch_on = notch_info["notch_applied"]
        notch_max_ratio = max(notch_max_ratio, float(notch_info["notch_50hz_ratio"]))
        if notch_on:
            notch_events += 1

        ts0 = s0 + trim_samples
        ts1 = s1 - trim_samples
        if (ts1 - ts0) < int(round(2.0 * fs)):
            dropped_after_trim += 1
            continue

        trimmed = bp[trim_samples : (s1 - s0) - trim_samples].astype(np.float32)
        seg_key = f"seg_{len(segments_meta):04d}"
        arrays[seg_key] = trimmed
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
                "gap_bridging_prohibited": True,
                "downstream_rr_edge_guard_s": mask_rr_guard_s,
            }
        )

    clean_total_samples = sum(s["sample_count"] for s in segments_meta)
    trimmed_spans = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in segments_meta]
    meta = {
        "participant_id": run_info["participant_id"],
        "session_id": run_info["session"],
        "run_id": run_info["run"],
        "event_ids": run_info["event_ids"],
        "modality": "ecg",
        "channel_name": ch_data["channel_label"],
        "device_identity": f"SensorDot_ECGEMG_SD ({mod_meta['edf_clock_start']})",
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
        "clean_prepared_fraction": round(clean_total_samples / max(1, int(phys.size)), 6),
        "rejected_short_segments_count": len(rejected_spans) + dropped_after_trim,
        "mask_provenance": summarize_mask_provenance(
            ch_data.get("intervals"), accepted_spans, rejected_spans, trimmed_valid_spans=trimmed_spans
        ),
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
            "rr_mask_guard_s": mask_rr_guard_s,
        },
        "pipeline_config_provenance": get_pipeline_config_provenance(),
        "signal_quality_metadata": {
            "no_gap_interpolation": True,
            "no_rr_gap_bridging": True,
            "r_peaks_computed": False,
        },
        "processing_status": "PREPROCESSED_SEGMENTS_READY_NO_FEATURES_COMPUTED" if segments_meta else "NO_ELIGIBLE_CONTIGUOUS_SEGMENTS",
        "cross_device_sync_status": "UNVERIFIED",
        "source_edf_path": mod_meta["edf_path"],
        "source_sha256": mod_meta["source_sha256"],
        "segment_count": len(segments_meta),
        "segments": segments_meta,
    }
    return {"meta": meta, "arrays": arrays}
