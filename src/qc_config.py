"""Configuration schema and loader for Phase 17 non-destructive EDF QC pipeline."""

from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

DEFAULT_QC_CONFIG: dict[str, Any] = {
    "version": "1.1.0",
    "description": "NeuroPulse-AI Phase 18 calibrated non-destructive EDF QC thresholds (Phases 10-18).",
    "electrophysiology_modalities": ["eeg", "ecg", "emg"],
    "movement_modalities": ["mov"],
    "hardware_rail": {
        "nominal_uv": 2587.95,
        "tolerance_uv": 2.5,
        "min_duration_s": 1.0,
        "applies_to_modalities": ["eeg", "ecg", "emg"],
    },
    "near_bound_pinning": {
        "dig_tolerance": 2,
        "min_consecutive_s": 0.1,
        "warn_pct": 1.0,
        "exclude_pct": 20.0,
    },
    "eof_padding": {
        "phys_zero_abs_tol_physio_uv": 0.25,
        "phys_zero_abs_tol_mov": 0.005,
        "min_samples": 2,
        "benign_max_duration_s": 2.5,
        "pre_eof_rail_lookback_s": 5.0,
        "abrupt_mov_entry_min": 0.015,
        "coord_tolerance_s": 2.0,
        "ambiguous_single_channel_min_s": 2.5,
    },
    "abnormal_phys_scaling": {
        "flag_phys_max_le_0": True,
        "min_span_physio_uv": 50.0,
        "max_span_physio_uv": 25000.0,
        "min_span_mov": 0.05,
        "gyr_expected_dimension_note": "g (SensorDot header convention; physical units uncertain)",
    },
    "stuck_quantized": {
        "mov_min_unique_dig": 30,
        "mov_max_modal_pct_unless_fine_step": 95.0,
        "mov_max_median_phys_step": 0.05,
        "mov_warn_modal_pct": 50.0,
        "mov_warn_median_dig_step": 100.0,
        "physio_min_unique_dig": 100,
        "physio_max_modal_pct_with_low_unique": 20.0,
    },
    "stationary_mov": {
        "exempt_from_1s_flatline": True,
        "min_stationary_s": 1.0,
    },
    "other_checks": {
        "exact_flatline_min_s": 1.0,
        "short_plateau_min_samples": 10,
        "abrupt_jump_frac_span": 0.25,
        "tal_onset_tol_s": 1e-6,
    },
    "event_windows": {
        "preictal_s": 60.0,
        "postictal_s": 300.0,
    },
    "category_rules": {
        "channel_exclusion_min_rail_pct": 50.0,
        "channel_exclusion_min_pinning_pct": 20.0,
        "channel_review_min_rail_pct": 10.0,
        "channel_review_min_pinning_pct": 1.0,
        "channel_mask_min_rail_s": 1.0,
    },
}


def get_default_qc_config() -> dict[str, Any]:
    """Return a deep copy of the default QC configuration."""
    return copy.deepcopy(DEFAULT_QC_CONFIG)


def load_qc_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    """Load QC configuration JSON if provided and present, else return defaults."""
    cfg = get_default_qc_config()
    if path is not None and path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        for key, val in loaded.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


def write_qc_config(cfg: dict[str, Any], path: pathlib.Path) -> None:
    """Persist QC configuration to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
