"""Canonical frozen preprocessing configuration and provenance definitions (Phase 22B/22C)."""

from __future__ import annotations

from typing import Any

PIPELINE_CONFIG_VERSION = "phase22c_frozen_v1.0"

EEG_BANDPASS_HZ = [0.5, 45.0]
EEG_PRIMARY_DELTA_HZ = [1.0, 4.0]
EEG_EXPLORATORY_SUB_DELTA_HZ = [0.5, 1.0]
EEG_DELTA_ATTENUATION_NOTE = (
    "Retain 0.5-45.0 Hz zero-phase Butterworth bandpass (order_hp=2, order_lp=2, 0.5 s trim). "
    "Because 0.50 Hz HPF imposes -6.021 dB amplitude attenuation (25.00% PSD power) at 0.50 Hz vs 88.58% at 1.00 Hz "
    "and overlaps the 4 s Hann [0.00, 1.00] Hz main lobe, primary delta is explicitly [1.0, 4.0] Hz and "
    "exploratory attenuated sub-delta is [0.5, 1.0) Hz."
)

ECG_BANDPASS_HZ = [0.5, 40.0]
ECG_RR_MASK_GUARD_S = 0.25

EMG_BANDPASS_HZ = [20.0, 120.0]

NOTCH_DETECTOR_PLACEMENT = "pre_low_pass_post_high_pass"
NOTCH_RATIO_THRESH = 4.0
NOTCH_Q = 35.0
NOTCH_FREQ_HZ = 50.0

ACC_HP_BANDPASS_HZ = [0.25, 10.0]
ACC_MIN_CONTIGUOUS_HP_S = 10.0
ACC_HP_EDGE_TRIM_S = 2.0
ACC_BOUNDARY_EDGE_WINDOW_S = 1.0
ACC_BOUNDARY_JUMP_THRESH_G = 0.25
ACC_BOUNDARY_NON_DESTRUCTIVE = True


def summarize_mask_provenance(
    intervals: list[dict[str, str]] | None,
    accepted_spans: list[tuple[int, int]],
    rejected_short_spans: list[tuple[int, int]],
    trimmed_valid_spans: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Build deterministic mask & valid-segment index provenance without mutating inputs."""
    iv_list = [
        {
            "start_sample": int(iv["start_sample"]),
            "end_sample": int(iv["end_sample"]),
            "flag_name": str(iv.get("flag_name", "")),
            "severity": str(iv.get("severity", "")),
        }
        for iv in (intervals or [])
    ]
    out: dict[str, Any] = {
        "masked_intervals_count": len(iv_list),
        "masked_intervals": iv_list,
        "accepted_untrimmed_spans": [[int(s0), int(s1)] for s0, s1 in accepted_spans],
        "rejected_short_spans": [[int(s0), int(s1)] for s0, s1 in rejected_short_spans],
    }
    if trimmed_valid_spans is not None:
        out["trimmed_valid_spans"] = [[int(s0), int(s1)] for s0, s1 in trimmed_valid_spans]
    return out


def get_pipeline_config_provenance() -> dict[str, Any]:
    """Return canonical frozen preprocessing parameter provenance recorded in every processed bundle."""
    return {
        "pipeline_config_version": PIPELINE_CONFIG_VERSION,
        "eeg": {
            "bandpass_hz": list(EEG_BANDPASS_HZ),
            "order_per_pass": 2,
            "min_contiguous_s": 5.0,
            "edge_trim_s": 0.5,
            "primary_delta_hz": list(EEG_PRIMARY_DELTA_HZ),
            "exploratory_sub_delta_hz": list(EEG_EXPLORATORY_SUB_DELTA_HZ),
            "sub_delta_attenuation_note": EEG_DELTA_ATTENUATION_NOTE,
            "welch_primary_segment_s": 4.0,
            "welch_exploratory_sensitivity_segment_s": 8.0,
        },
        "ecg": {
            "bandpass_hz": list(ECG_BANDPASS_HZ),
            "order_per_pass": 2,
            "min_contiguous_s": 5.0,
            "edge_trim_s": 0.5,
            "rr_mask_guard_s": ECG_RR_MASK_GUARD_S,
        },
        "emg": {
            "bandpass_hz": list(EMG_BANDPASS_HZ),
            "order_per_pass": 2,
            "min_contiguous_s": 3.0,
            "edge_trim_s": 0.5,
        },
        "conditional_notch": {
            "mode": "conditional_50hz_psd_ratio",
            "detector_placement": NOTCH_DETECTOR_PLACEMENT,
            "ratio_thresh": NOTCH_RATIO_THRESH,
            "notch_freq_hz": NOTCH_FREQ_HZ,
            "notch_q": NOTCH_Q,
        },
        "acc": {
            "hp_dynamic_bandpass_hz": list(ACC_HP_BANDPASS_HZ),
            "min_contiguous_hp_s": ACC_MIN_CONTIGUOUS_HP_S,
            "hp_edge_trim_s": ACC_HP_EDGE_TRIM_S,
            "boundary_edge_window_s": ACC_BOUNDARY_EDGE_WINDOW_S,
            "boundary_jump_thresh_g": ACC_BOUNDARY_JUMP_THRESH_G,
            "boundary_non_destructive": ACC_BOUNDARY_NON_DESTRUCTIVE,
        },
        "cross_device_sync_status": "UNVERIFIED",
    }
