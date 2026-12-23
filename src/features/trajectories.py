"""Phase 25B — Frozen Trajectory Descriptor Computation Module (Read-Only Descriptive Only).

Implements verbatim the frozen Phase 25A methodology across the 3 deferred descriptors:
1. TRAJ_DELTA_PREICTAL_BASELINE (primary): unsmoothed 5-bin trajectory normalized against
   the same event-channel's 4 x 15 s preictal statistical baseline (no smoothing, no LOCF, no cross-subject scaling).
2. TRAJ_POSTICTAL_SLOPE (secondary): Theil-Sen median pairwise slope (/min) + Spearman rho
   across >=3 eligible postictal bins spanning >=120.0 s (strictly disallowed on <120 s runs).
3. TRAJ_TIME_TO_BASELINE_CENSORED (exploratory): non-clinical statistical envelope return
   confirmed ONLY by >=2 strictly adjacent eligible bins within max(1.5 * IQR_pre_sub, eps_floor).

No model training, no hypothesis testing, no clinical claims, and strictly UNVERIFIED cross-device sync.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.features.acc_features import extract_acc_hp_dynamic_variance, extract_acc_multiaxis_features
from src.features.ecg_features import extract_ecg_features
from src.features.eeg_features import extract_eeg_hjorth_and_iqr_features, extract_eeg_spectral_features
from src.features.emg_features import extract_emg_features

POSTICTAL_BINS: tuple[str, ...] = (
    "post_000_030",
    "post_030_060",
    "post_060_120",
    "post_120_180",
    "post_180_300",
)

BIN_MIDPOINTS_S: dict[str, float] = {
    "post_000_030": 15.0,
    "post_030_060": 45.0,
    "post_060_120": 90.0,
    "post_120_180": 150.0,
    "post_180_300": 240.0,
}

PREICTAL_SUBEPOCH_NAMES: tuple[str, ...] = (
    "pre_15s_sub0",
    "pre_15s_sub1",
    "pre_15s_sub2",
    "pre_15s_sub3",
)

PHASE24D_OUT_OF_FROZEN_TRAJ_SCOPE: dict[str, str] = {
    "EEG_REL_SUBDELTA_05_1": "Exploratory -6.02 dB 0.5 Hz HPF skirt descriptor; omitted from frozen 31-stratum trajectory set",
    "EEG_HJORTH_COMPLEXITY": "Ineligible alongside Hjorth Activity/Mobility (<15.0 s post-trim in 15 s subepoch)",
    "EEG_MONTAGE_INTERCH_RATIO": "Exploratory montage-stratified paired asymmetry; omitted from frozen 31-stratum trajectory set",
    "ECG_SQI_CONFIDENCE": "Signal-quality audit score (not a recovery trajectory descriptor)",
    "EMG_VAR_UV2": "Redundant squared-RMS time-domain variance; RMS/MAV/IEMG/WL/ZCR/MF retained",
    "EMG_RAIL_SATURATION_FRACTION": "Hardware rail saturation mask fraction (QC audit metric)",
    "ACC_AXIS_MEAN_STD_G": "Raw axis-orientation mean/SD; orientation-invariant VM3/ENMO/HPF retained",
    "ACC_R3_DENSITY_AND_DELTA": "Read-only R3 periodic impulse diagnostic (QC metric)",
}

MANDATORY_EXCLUSIONS: dict[str, tuple[str, str]] = {
    "ECG_HRV_RMSSD": ("DISALLOWED_15S_SUBEPOCH_LT_30S", "RMSSD requires >=30.0 s (>=15 NN pairs); 4x15s baseline structurally ineligible"),
    "EEG_HJORTH_ACTIVITY": ("DISALLOWED_15S_POST_TRIM_LT_15S", "40 Hz LPF 0.25 s/end trim leaves <=14.5 s < 15.0 s Phase 24B minimum"),
    "EEG_HJORTH_MOBILITY": ("DISALLOWED_15S_POST_TRIM_LT_15S", "40 Hz LPF 0.25 s/end trim leaves <=14.5 s < 15.0 s Phase 24B minimum"),
    "EEG_AMP_IQR_UV": ("DISALLOWED_15S_POST_TRIM_LT_15S", "40 Hz LPF 0.25 s/end trim leaves <=14.5 s < 15.0 s Phase 24B minimum"),
    "ECG_HRV_SDNN": ("DISALLOWED_LT_120S_WINDOW", "SDNN requires >=120.0 s window; disallowed in pre_60s and 15 s subepochs"),
    "ECG_HRV_FREQ_HF_LF": ("DISALLOWED_LT_180S_AND_STATIONARITY", "HF/LF requires >=180-300 s quasi-stationary HR; disallowed in pre_60s/15 s"),
    "EEG_LOW_VOLT_PGES_PROXY": ("DISALLOWED_POSTICTAL_ONLY", "No preictal baseline definition; postictal low-voltage indicator only"),
    "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS": ("DISALLOWED_UNVERIFIED_GYR_UNITS", "GYR physical units remain unverified; physical-unit trajectories prohibited"),
}


@dataclass(frozen=True)
class TrajectoryCandidateSpec:
    """Frozen normalization, tolerance, and stability parameters per (modality_device_stratum, source_feature)."""

    modality_device_stratum: str
    source_feature: str
    device_or_channel_scope: str
    normalization_mode: str
    eps_pos: float
    eps_sd: float
    eps_floor: float
    stability_kind: str  # "IQR_ABS" | "RATIO_Q75_Q25" | "EXCLUDED"
    stability_limit: float
    feasibility_tier: str


# Exact 31 frozen candidate strata matching data/metadata/phase25a_modality_feasibility.csv 1-to-1
FROZEN_CANDIDATE_SPECS: tuple[TrajectoryCandidateSpec, ...] = (
    # EEG (5 primary spectral + 4 mandatory excluded)
    TrajectoryCandidateSpec("eeg", "EEG_REL_DELTA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "IQR_ABS", 0.25, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("eeg", "EEG_REL_THETA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "IQR_ABS", 0.25, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("eeg", "EEG_REL_ALPHA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "IQR_ABS", 0.25, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("eeg", "EEG_REL_BETA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "IQR_ABS", 0.25, "PRIMARY_TRAJ_CANDIDATE_EMG_CONFOUND_WARN"),
    TrajectoryCandidateSpec("eeg", "EEG_SPECTRAL_ENTROPY", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "IQR_ABS", 0.25, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("eeg", "EEG_HJORTH_ACTIVITY", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 1e-3, 1.0, 2.0, "EXCLUDED", 0.0, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    TrajectoryCandidateSpec("eeg", "EEG_HJORTH_MOBILITY", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 0.0, 1.0, 3.0, "EXCLUDED", 0.0, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    TrajectoryCandidateSpec("eeg", "EEG_AMP_IQR_UV", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 1e-2, 0.5, 1.5, "EXCLUDED", 0.0, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    TrajectoryCandidateSpec("eeg", "EEG_LOW_VOLT_PGES_PROXY", "SensorDot_EEG_SD (montage)", "EXCLUDED_POSTICTAL_ONLY", 0.0, 0.0, 0.0, "EXCLUDED", 0.0, "INELIGIBLE_NO_PRE60_DEFINITION"),
    # ECG (2 primary HR/RR + 3 mandatory excluded)
    TrajectoryCandidateSpec("ecg", "ECG_MEAN_MEDIAN_HR", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 1.0, 4.0, "IQR_ABS", 20.0, "PRIMARY_LOW_COVERAGE_AND_BRADY_WARN"),
    TrajectoryCandidateSpec("ecg", "ECG_RR_MEAN_STD", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 10.0, 35.0, "IQR_ABS", 250.0, "PRIMARY_LOW_COVERAGE_AND_BRADY_WARN"),
    TrajectoryCandidateSpec("ecg", "ECG_HRV_RMSSD", "SensorDot_ECGEMG_SD", "EXCLUDED_15S_LT_30S_RMSSD", 0.1, 1.0, 3.0, "EXCLUDED", 0.0, "INELIGIBLE_15S_SUBEPOCH_LT_30S"),
    TrajectoryCandidateSpec("ecg", "ECG_HRV_SDNN", "SensorDot_ECGEMG_SD", "EXCLUDED_LT_120S", 0.0, 0.0, 0.0, "EXCLUDED", 0.0, "INELIGIBLE_NO_PRE60_OR_30S_SUPPORT"),
    TrajectoryCandidateSpec("ecg", "ECG_HRV_FREQ_HF_LF", "SensorDot_ECGEMG_SD", "EXCLUDED_LT_180S_POOLED_1_EVENT", 0.0, 0.0, 0.0, "EXCLUDED", 0.0, "INELIGIBLE_1_OF_55_POOLED_ONLY"),
    # EMG (5 primary + 1 secondary)
    TrajectoryCandidateSpec("emg", "EMG_RMS_AMP_UV", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "RATIO_Q75_Q25", 8.0, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("emg", "EMG_MEDIAN_ABS_UV", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "RATIO_Q75_Q25", 8.0, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("emg", "EMG_IEMG_RATE_UV_S", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "RATIO_Q75_Q25", 8.0, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("emg", "EMG_WAVEFORM_LENGTH_RATE", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 0.1, 10.0, 30.0, "RATIO_Q75_Q25", 8.0, "PRIMARY_TRAJ_CANDIDATE"),
    TrajectoryCandidateSpec("emg", "EMG_ZCR_HZ", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 1.0, 3.0, "IQR_ABS", 30.0, "PRIMARY_SCHMITT_ATONIA_FLOOR_SAFE"),
    TrajectoryCandidateSpec("emg", "EMG_MEDIAN_FREQ_HZ", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 2.0, 5.0, "IQR_ABS", 30.0, "SECONDARY_LOW_ATONIA_DROPOUT_WARN"),
    # Neck ACC (strictly isolated)
    TrajectoryCandidateSpec("acc_neck", "ACC_VM_MEAN_STD_G", "SensorDot_EEG_SD_neck (VM3)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "IQR_ABS", 0.25, "PRIMARY_NECK_VM3_SEPARATE"),
    TrajectoryCandidateSpec("acc_neck", "ACC_DYNAMIC_ENMO_G", "SensorDot_EEG_SD_neck (VM3)", "LOG10_RATIO", 1e-4, 0.005, 0.015, "RATIO_Q75_Q25", 8.0, "PRIMARY_NECK_VM3_SEPARATE"),
    TrajectoryCandidateSpec("acc_neck", "ACC_HP_DYN_VAR_G2", "SensorDot_EEG_SD_neck (K3_or_K2_strat)", "LOG10_RATIO", 1e-6, 1e-4, 1e-3, "RATIO_Q75_Q25", 64.0, "PRIMARY_NECK_ALL_AXIS_STRATIFIED"),
    TrajectoryCandidateSpec("acc_neck", "ACC_IMMOBILITY_FRACTION", "SensorDot_EEG_SD_neck (VM3_only)", "ARITHMETIC_DIFF", 0.0, 0.05, 0.15, "IQR_ABS", 0.25, "SECONDARY_VM3_ONLY_SLEEP_CONFOUND"),
    TrajectoryCandidateSpec("acc_neck", "ACC_VM2_MEAN_STD_G", "SensorDot_EEG_SD_neck (VM2_degraded)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "IQR_ABS", 0.25, "EXPLORATORY_DEGRADED_5_RUNS_ONLY"),
    # Chest ACC (strictly isolated)
    TrajectoryCandidateSpec("acc_chest", "ACC_VM_MEAN_STD_G", "SensorDot_ECGEMG_SD_chest (VM3)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "IQR_ABS", 0.25, "PRIMARY_CHEST_VM3_SEPARATE"),
    TrajectoryCandidateSpec("acc_chest", "ACC_DYNAMIC_ENMO_G", "SensorDot_ECGEMG_SD_chest (VM3)", "LOG10_RATIO", 1e-4, 0.005, 0.015, "RATIO_Q75_Q25", 8.0, "PRIMARY_CHEST_VM3_SEPARATE"),
    TrajectoryCandidateSpec("acc_chest", "ACC_HP_DYN_VAR_G2", "SensorDot_ECGEMG_SD_chest (K3_or_K2_strat)", "LOG10_RATIO", 1e-6, 1e-4, 1e-3, "RATIO_Q75_Q25", 64.0, "PRIMARY_CHEST_ALL_AXIS_STRATIFIED"),
    TrajectoryCandidateSpec("acc_chest", "ACC_IMMOBILITY_FRACTION", "SensorDot_ECGEMG_SD_chest (VM3_only)", "ARITHMETIC_DIFF", 0.0, 0.05, 0.15, "IQR_ABS", 0.25, "SECONDARY_VM3_ONLY_SLEEP_CONFOUND"),
    TrajectoryCandidateSpec("acc_chest", "ACC_VM2_MEAN_STD_G", "SensorDot_ECGEMG_SD_chest (VM2_degraded)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "IQR_ABS", 0.25, "EXPLORATORY_DEGRADED_3_RUNS_ONLY"),
    # GYR (1 mandatory excluded)
    TrajectoryCandidateSpec("mov_gyr", "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", "SensorDot_RAW_INT16_ONLY", "EXCLUDED_RATIO_ONLY", 0.0, 0.0, 0.0, "EXCLUDED", 0.0, "INELIGIBLE_UNVERIFIED_UNITS"),
)

CANDIDATE_SPEC_BY_KEY: dict[tuple[str, str], TrajectoryCandidateSpec] = {
    (c.modality_device_stratum, c.source_feature): c for c in FROZEN_CANDIDATE_SPECS
}


def compute_spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Compute tie-averaged Spearman rank correlation in pure NumPy (>=3 points)."""
    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(v.size, dtype=np.float64)
        sv = v[order]
        i = 0
        while i < sv.size:
            j = i + 1
            while j < sv.size and sv[j] == sv[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return ranks

    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def format_notch_provenance(segments_meta: list[dict[str, Any]]) -> str:
    """Reproduce Phase 24D notch provenance summary cleanly for subepoch extraction."""
    ratios = [float(s["notch_detector"]["ratio"]) for s in segments_meta if "notch_detector" in s]
    any_trig = any(bool(s.get("notch_applied", False)) for s in segments_meta)
    max_r = max(ratios) if ratios else 0.0
    return f"{'TRIGGERED' if any_trig else 'NOT_TRIGGERED'} (max_ratio={max_r:.2f})"


def compute_event_baseline(
    spec: TrajectoryCandidateSpec,
    subepoch_values: list[float | None],
    subepoch_statuses: list[str],
    *,
    aggregate_pre60_eligible: bool,
    aggregate_pre60_status: str = "ELIGIBLE",
    aggregate_pre60_reason: str = "",
) -> dict[str, Any]:
    """Evaluate 4 x 15 s preictal baseline following frozen Phase 25A gates strictly.

    Never lets aggregate pre_60s=True override 15 s subepoch eligibility or mandatory exclusions.
    """
    if len(subepoch_values) != 4 or len(subepoch_statuses) != 4:
        raise ValueError("Baseline requires exactly four 15-second preictal subepochs.")

    if spec.source_feature in MANDATORY_EXCLUSIONS:
        excl_code, excl_msg = MANDATORY_EXCLUSIONS[spec.source_feature]
        return {
            "f_pre_loc": float("nan"),
            "f_pre_mean": float("nan"),
            "sd_pre_sub": float("nan"),
            "iqr_pre_sub": float("nan"),
            "n_valid_subepochs": 0,
            "baseline_eligible": False,
            "baseline_status": "INELIGIBLE",
            "exclusion_reason": f"{excl_code}: {excl_msg}",
            "instability_metric": float("nan"),
            "floor_applied": False,
        }

    valid_vals = [
        float(v)
        for v, st in zip(subepoch_values, subepoch_statuses)
        if st == "ELIGIBLE" and v is not None and math.isfinite(float(v))
    ]

    if not aggregate_pre60_eligible:
        rsn = aggregate_pre60_reason or aggregate_pre60_status or "PRE60_INELIGIBLE"
        return {
            "f_pre_loc": float("nan"),
            "f_pre_mean": float("nan"),
            "sd_pre_sub": float("nan"),
            "iqr_pre_sub": float("nan"),
            "n_valid_subepochs": len(valid_vals),
            "baseline_eligible": False,
            "baseline_status": "BASELINE_INELIGIBLE_PRE60",
            "exclusion_reason": f"PRE60_{aggregate_pre60_status}:{rsn}",
            "instability_metric": float("nan"),
            "floor_applied": False,
        }

    if len(valid_vals) < 3:
        return {
            "f_pre_loc": float("nan"),
            "f_pre_mean": float("nan"),
            "sd_pre_sub": float("nan"),
            "iqr_pre_sub": float("nan"),
            "n_valid_subepochs": len(valid_vals),
            "baseline_eligible": False,
            "baseline_status": "BASELINE_INSUFFICIENT",
            "exclusion_reason": f"VALID_15S_SUBEPOCHS_LT_3 ({len(valid_vals)}/4)",
            "instability_metric": float("nan"),
            "floor_applied": False,
        }

    arr = np.asarray(valid_vals, dtype=np.float64)
    f_loc = float(np.median(arr))
    f_mean = float(np.mean(arr))
    sd_sub = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    iqr_sub = q75 - q25

    if spec.stability_kind == "RATIO_Q75_Q25":
        instab_metric = (max(0.0, q75) + spec.eps_pos) / (max(0.0, q25) + spec.eps_pos)
        unstable = instab_metric > spec.stability_limit
        limit_desc = f"Q75_Q25_RATIO={instab_metric:.3f}_GT_{spec.stability_limit:.1f}X"
    else:
        instab_metric = iqr_sub
        unstable = instab_metric > spec.stability_limit
        limit_desc = f"IQR_PRE_SUB={instab_metric:.4f}_GT_{spec.stability_limit:.4f}"

    if unstable:
        return {
            "f_pre_loc": float("nan"),
            "f_pre_mean": float("nan"),
            "sd_pre_sub": sd_sub,
            "iqr_pre_sub": iqr_sub,
            "n_valid_subepochs": len(valid_vals),
            "baseline_eligible": False,
            "baseline_status": "BASELINE_UNSTABLE",
            "exclusion_reason": limit_desc,
            "instability_metric": instab_metric,
            "floor_applied": False,
        }

    low_var_floored = sd_sub < spec.eps_sd
    return {
        "f_pre_loc": f_loc,
        "f_pre_mean": f_mean,
        "sd_pre_sub": sd_sub,
        "iqr_pre_sub": iqr_sub,
        "n_valid_subepochs": len(valid_vals),
        "baseline_eligible": True,
        "baseline_status": "BASELINE_STABLE_LOW_VAR_FLOORED" if low_var_floored else "BASELINE_STABLE",
        "exclusion_reason": "",
        "instability_metric": instab_metric,
        "floor_applied": low_var_floored,
    }


def compute_trajectory_delta(
    spec: TrajectoryCandidateSpec,
    baseline: dict[str, Any],
    post_raw_values: dict[str, float | None],
    post_statuses: dict[str, str],
    post_reasons: dict[str, str],
    post_censor_statuses: dict[str, str],
    post_observed_durs_s: dict[str, float],
) -> list[dict[str, Any]]:
    """Compute unsmoothed 5-bin TRAJ_DELTA_PREICTAL_BASELINE records preserving missingness & censoring."""
    base_ok = bool(baseline["baseline_eligible"])
    f_loc = float(baseline["f_pre_loc"])
    f_mean = float(baseline["f_pre_mean"])
    sd_sub = float(baseline["sd_pre_sub"])
    denom_sd = max(sd_sub, spec.eps_sd) if base_ok else float("nan")

    rows: list[dict[str, Any]] = []
    for bname in POSTICTAL_BINS:
        raw_v = post_raw_values.get(bname)
        st = post_statuses.get(bname, "INELIGIBLE")
        rsn = post_reasons.get(bname, "")
        c_st = post_censor_statuses.get(bname, "FULL_WINDOW_OBSERVED")
        obs_d = float(post_observed_durs_s.get(bname, 0.0))

        is_partial_final = bool(bname == "post_180_300" and "PARTIALLY_OBSERVED" in c_st)
        is_complete_bin = bool(c_st == "FULL_WINDOW_OBSERVED")

        if not base_ok:
            delta_v = float("nan")
            z_v = float("nan")
            t_st = "INELIGIBLE" if spec.source_feature in MANDATORY_EXCLUSIONS else baseline["baseline_status"]
            t_rsn = baseline["exclusion_reason"]
        elif st != "ELIGIBLE" or raw_v is None or not math.isfinite(float(raw_v)):
            delta_v = float("nan")
            z_v = float("nan")
            t_st = "RIGHT_CENSORED" if st == "RIGHT_CENSORED" or obs_d <= 0.0 else st
            t_rsn = rsn or t_st
        else:
            fv = float(raw_v)
            if spec.normalization_mode == "LOG10_RATIO":
                delta_v = math.log10((max(0.0, fv) + spec.eps_pos) / (max(0.0, f_loc) + spec.eps_pos))
            else:
                delta_v = fv - f_loc
            z_v = (fv - f_mean) / max(1e-12, denom_sd)
            t_st = "ELIGIBLE"
            t_rsn = ""

        rows.append({
            "bin_name": bname,
            "bin_midpoint_s": BIN_MIDPOINTS_S[bname],
            "raw_value": float(raw_v) if (raw_v is not None and math.isfinite(float(raw_v)) and st == "ELIGIBLE") else float("nan"),
            "delta_value": delta_v,
            "z_delta_sensitivity": z_v,
            "normalization_mode": spec.normalization_mode,
            "f_pre_loc": f_loc if base_ok else float("nan"),
            "f_pre_mean": f_mean if base_ok else float("nan"),
            "sd_pre_sub": baseline["sd_pre_sub"],
            "iqr_pre_sub": baseline["iqr_pre_sub"],
            "delta_eligibility_status": t_st,
            "missing_bin_reason": t_rsn,
            "bin_censoring_status": c_st,
            "bin_observed_duration_s": obs_d,
            "is_complete_bin": is_complete_bin,
            "is_partial_final_bin": is_partial_final,
        })
    return rows


def compute_trajectory_slope(
    baseline: dict[str, Any],
    delta_rows: list[dict[str, Any]],
    *,
    postictal_available_s: float,
) -> dict[str, Any]:
    """Compute TRAJ_POSTICTAL_SLOPE (Theil-Sen /min + Spearman rho) on >=3 eligible bins spanning >=120 s."""
    if not baseline["baseline_eligible"]:
        return {
            "slope_per_min": float("nan"),
            "spearman_rho": float("nan"),
            "n_eligible_bins": 0,
            "observed_span_s": 0.0,
            "slope_status": "INELIGIBLE" if baseline["baseline_status"] == "INELIGIBLE" else baseline["baseline_status"],
            "exclusion_reason": baseline["exclusion_reason"],
            "monotonicity_flag": "NOT_EVALUATED",
        }

    pts = [
        (float(r["bin_midpoint_s"]), float(r["delta_value"]))
        for r in delta_rows
        if r["delta_eligibility_status"] == "ELIGIBLE" and math.isfinite(float(r["delta_value"]))
    ]
    n_el = len(pts)
    span_s = (pts[-1][0] - pts[0][0]) if n_el >= 2 else 0.0

    if float(postictal_available_s) < 120.0:
        return {
            "slope_per_min": float("nan"),
            "spearman_rho": float("nan"),
            "n_eligible_bins": n_el,
            "observed_span_s": span_s,
            "slope_status": "RIGHT_CENSORED",
            "exclusion_reason": f"POSTICTAL_DURATION_LT_120S ({postictal_available_s:.1f}s)",
            "monotonicity_flag": "NOT_EVALUATED",
        }

    if n_el < 3:
        return {
            "slope_per_min": float("nan"),
            "spearman_rho": float("nan"),
            "n_eligible_bins": n_el,
            "observed_span_s": span_s,
            "slope_status": "INSUFFICIENT_DURATION",
            "exclusion_reason": f"ELIGIBLE_BINS_LT_3 ({n_el})",
            "monotonicity_flag": "NOT_EVALUATED",
        }

    if span_s < 120.0:
        return {
            "slope_per_min": float("nan"),
            "spearman_rho": float("nan"),
            "n_eligible_bins": n_el,
            "observed_span_s": span_s,
            "slope_status": "INSUFFICIENT_DURATION",
            "exclusion_reason": f"ELIGIBLE_TIME_SPAN_LT_120S ({span_s:.1f}s)",
            "monotonicity_flag": "NOT_EVALUATED",
        }

    pts_min = [(t_s / 60.0, dv) for t_s, dv in pts]
    pairwise = [
        (pts_min[j][1] - pts_min[i][1]) / (pts_min[j][0] - pts_min[i][0])
        for i in range(n_el)
        for j in range(i + 1, n_el)
    ]
    slope = float(np.median(np.asarray(pairwise, dtype=np.float64)))
    rho = compute_spearman_rho(
        np.asarray([p[0] for p in pts_min], dtype=np.float64),
        np.asarray([p[1] for p in pts_min], dtype=np.float64),
    )
    mono_flag = "NON_MONOTONIC_OR_REBOUND_WARN" if (not math.isfinite(rho) or abs(rho) < 0.50) else "MONOTONIC_TREND_CONSISTENT"
    return {
        "slope_per_min": slope,
        "spearman_rho": rho,
        "n_eligible_bins": n_el,
        "observed_span_s": span_s,
        "slope_status": "ELIGIBLE",
        "exclusion_reason": "",
        "monotonicity_flag": mono_flag,
    }


def compute_time_to_baseline_censored(
    spec: TrajectoryCandidateSpec,
    baseline: dict[str, Any],
    delta_rows: list[dict[str, Any]],
    *,
    postictal_available_s: float,
) -> dict[str, Any]:
    """Compute TRAJ_TIME_TO_BASELINE_CENSORED with strict >=2-adjacent-bin persistence."""
    censor_dur = min(300.0, max(0.0, float(postictal_available_s)))
    if not baseline["baseline_eligible"]:
        return {
            "return_status": "INELIGIBLE" if baseline["baseline_status"] == "INELIGIBLE" else baseline["baseline_status"],
            "first_return_bin": "NONE",
            "confirmation_bin": "NONE",
            "time_to_baseline_s": float("nan"),
            "censoring_duration_s": censor_dur,
            "censoring_indicator": 1,
            "event_observed_indicator": 0,
            "tolerance_envelope": float("nan"),
            "n_eligible_bins": 0,
            "terminal_bin_only_flag": False,
            "clinical_recovery_claim": False,
            "reason": baseline["exclusion_reason"],
        }

    f_loc = float(baseline["f_pre_loc"])
    iqr_sub = float(baseline["iqr_pre_sub"])
    tol = max(1.5 * iqr_sub, spec.eps_floor)

    in_tol: list[bool] = []
    eligible_flags: list[bool] = []
    for r in delta_rows:
        ok_bin = r["delta_eligibility_status"] == "ELIGIBLE" and math.isfinite(float(r["raw_value"]))
        eligible_flags.append(ok_bin)
        if ok_bin:
            in_tol.append(abs(float(r["raw_value"]) - f_loc) <= tol)
        else:
            in_tol.append(False)

    n_el = sum(1 for x in eligible_flags if x)
    terminal_only = bool(in_tol[4] and not any(in_tol[:4]))

    for i in range(len(POSTICTAL_BINS) - 1):
        # Strictly adjacent bins in ordered POSTICTAL_BINS (never bridge over missing bin i+1)
        if in_tol[i] and in_tol[i + 1]:
            return {
                "return_status": "STATISTICAL_RETURN_CONFIRMED",
                "first_return_bin": POSTICTAL_BINS[i],
                "confirmation_bin": POSTICTAL_BINS[i + 1],
                "time_to_baseline_s": BIN_MIDPOINTS_S[POSTICTAL_BINS[i]],
                "censoring_duration_s": censor_dur,
                "censoring_indicator": 0,
                "event_observed_indicator": 1,
                "tolerance_envelope": tol,
                "n_eligible_bins": n_el,
                "terminal_bin_only_flag": False,
                "clinical_recovery_claim": False,
                "reason": "CONFIRMED_TWO_ADJACENT_ELIGIBLE_BINS_WITHIN_STATISTICAL_ENVELOPE",
            }

    if n_el == 0:
        r_stat = "RIGHT_CENSORED_TRUNCATED" if censor_dur < 300.0 else "RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS"
        rsn = "ZERO_ELIGIBLE_POSTICTAL_BINS"
    elif censor_dur < 300.0:
        r_stat = "RIGHT_CENSORED_TRUNCATED"
        rsn = (
            "TERMINAL_PARTIAL_BIN_ONLY_TRUNCATED_UNCONFIRMED"
            if terminal_only
            else f"POSTICTAL_TRUNCATED_AT_{censor_dur:.1f}S_BEFORE_CONFIRMED_RETURN"
        )
    elif n_el < 5:
        r_stat = "RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS"
        if terminal_only:
            rsn = "TERMINAL_BIN_ONLY_UNCONFIRMED_NO_NEXT_BIN_AND_INCOMPLETE_EARLIER_BINS"
        elif any(in_tol):
            rsn = "UNCONFIRMED_MISSING_ADJACENT_BIN_OR_TRANSIENT_CROSSING_ONLY"
        else:
            rsn = "OBSERVED_BINS_OUTSIDE_TOLERANCE_WITH_MISSING_BINS"
    else:
        r_stat = "RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN"
        if terminal_only:
            rsn = "TERMINAL_BIN_180_300_ONLY_UNCONFIRMED_NO_SUBSEQUENT_BIN"
        elif any(in_tol):
            rsn = "TRANSIENT_SINGLE_BIN_CROSSING_ONLY_FAILED_2BIN_PERSISTENCE"
        else:
            rsn = "OBSERVED_NON_RETURN_ALL_5_BINS_OUTSIDE_STATISTICAL_ENVELOPE"

    return {
        "return_status": r_stat,
        "first_return_bin": "NONE",
        "confirmation_bin": "NONE",
        "time_to_baseline_s": float("nan"),
        "censoring_duration_s": censor_dur,
        "censoring_indicator": 1,
        "event_observed_indicator": 0,
        "tolerance_envelope": tol,
        "n_eligible_bins": n_el,
        "terminal_bin_only_flag": terminal_only,
        "clinical_recovery_claim": False,
        "reason": rsn,
    }


def extract_preictal_15s_subepochs_for_run(
    *,
    pre60_start_s: float,
    pre60_end_s: float,
    eeg_bundles: list[tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]]],
    ecg_bundle: tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]] | None,
    emg_bundle: tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]] | None,
    emg_rail_intervals: list[tuple[int, int]],
    acc_bundles: dict[str, tuple[dict[str, str], dict[str, Any], dict[str, Any]]],
) -> dict[tuple[str, str, str], tuple[list[float | None], list[str], list[str]]]:
    """Extract 4 x 15 s preictal subepoch values cleanly using frozen Phase 24C functions.

    Returns mapping: (modality_device_stratum, source_channel, feature_id) -> (values[4], statuses[4], reasons[4]).
    """
    out: dict[tuple[str, str, str], tuple[list[float | None], list[str], list[str]]] = {}

    def _init_key(mod_k: str, ch_k: str, fid_k: str) -> None:
        if (mod_k, ch_k, fid_k) not in out:
            out[(mod_k, ch_k, fid_k)] = ([], [], [])

    def _rec(mod_k: str, ch_k: str, res: Any) -> None:
        _init_key(mod_k, ch_k, res.feature_id)
        val = float(res.feature_value) if res.eligibility_status == "ELIGIBLE" and math.isfinite(float(res.feature_value)) else None
        out[(mod_k, ch_k, res.feature_id)][0].append(val)
        out[(mod_k, ch_k, res.feature_id)][1].append(str(res.eligibility_status))
        out[(mod_k, ch_k, res.feature_id)][2].append(str(res.missing_reason))

    for sub_idx, sub_name in enumerate(PREICTAL_SUBEPOCH_NAMES):
        s0 = float(pre60_start_s) + 15.0 * sub_idx
        s1 = min(float(pre60_end_s), s0 + 15.0)
        cens_sub = "FULL_WINDOW_OBSERVED" if (s1 - s0) >= 14.99 else "PARTIALLY_OBSERVED_SUBEPOCH"

        # 1. EEG spectral + structural Hjorth/IQR verification per channel
        for _, meta, segs in eeg_bundles:
            ch = str(meta["channel_name"])
            notch_s = format_notch_provenance(meta["segments"])
            qc_cat = str(meta["qc_eligibility"]["production_qc_classification"])
            spec4 = extract_eeg_spectral_features(
                segs, channel_name=ch, event_window=sub_name, window_start_s=s0, window_end_s=s1,
                nominal_window_duration_s=15.0, notch_decision=notch_s, qc_flags=(qc_cat,),
                censoring_status=cens_sub, win_s=4.0,
            )
            for fid in ("EEG_REL_DELTA", "EEG_REL_THETA", "EEG_REL_ALPHA", "EEG_REL_BETA", "EEG_SPECTRAL_ENTROPY"):
                _rec("eeg", ch, spec4[fid])

            hj = extract_eeg_hjorth_and_iqr_features(
                segs, channel_name=ch, event_window=sub_name, window_start_s=s0, window_end_s=s1,
                nominal_window_duration_s=15.0, notch_decision=notch_s, qc_flags=(qc_cat,),
                censoring_status=cens_sub,
            )
            for fid in ("EEG_HJORTH_ACTIVITY", "EEG_HJORTH_MOBILITY", "EEG_AMP_IQR_UV"):
                _rec("eeg", ch, hj[fid])

        # 2. ECG features (each 15 s subepoch evaluated independently; RMSSD rejected <30 s!)
        if ecg_bundle is not None:
            _, m_ecg, s_ecg = ecg_bundle
            ch_ecg = str(m_ecg["channel_name"])
            ecg_r = extract_ecg_features(
                s_ecg, channel_name=ch_ecg, event_window=sub_name, window_start_s=s0, window_end_s=s1,
                nominal_window_duration_s=15.0, notch_decision=format_notch_provenance(m_ecg["segments"]),
                qc_flags=(str(m_ecg["qc_eligibility"]["production_qc_classification"]),), censoring_status=cens_sub,
            )
            for fid in ("ECG_MEAN_MEDIAN_HR", "ECG_RR_MEAN_STD", "ECG_HRV_RMSSD", "ECG_HRV_SDNN", "ECG_HRV_FREQ_HF_LF"):
                _rec("ecg", ch_ecg, ecg_r[fid])

        # 3. EMG features
        if emg_bundle is not None:
            _, m_emg, s_emg = emg_bundle
            ch_emg = str(m_emg["channel_name"])
            emg_r = extract_emg_features(
                s_emg, channel_name=ch_emg, event_window=sub_name, window_start_s=s0, window_end_s=s1,
                nominal_window_duration_s=15.0, notch_decision=format_notch_provenance(m_emg["segments"]),
                qc_flags=(str(m_emg["qc_eligibility"]["production_qc_classification"]),),
                censoring_status=cens_sub, rail_intervals=emg_rail_intervals,
            )
            for fid in ("EMG_RMS_AMP_UV", "EMG_MEDIAN_ABS_UV", "EMG_IEMG_RATE_UV_S", "EMG_WAVEFORM_LENGTH_RATE", "EMG_ZCR_HZ", "EMG_MEDIAN_FREQ_HZ"):
                _rec("emg", ch_emg, emg_r[fid])

        # 4. ACC features (Neck and Chest strictly separate)
        for placement in ("neck", "chest"):
            if placement not in acc_bundles:
                continue
            mod_k = f"acc_{placement}"
            _, m_acc, d_acc = acc_bundles[placement]
            cal_axes = m_acc["calibrated_axes"]
            ma = extract_acc_multiaxis_features(
                d_acc["multiaxis_raw"], calibrated_axes=cal_axes, anatomical_placement=placement,
                event_window=sub_name, window_start_s=s0, window_end_s=s1,
                nominal_window_duration_s=15.0, censoring_status=cens_sub,
            )
            for fid in ("ACC_VM_MEAN_STD_G", "ACC_VM2_MEAN_STD_G", "ACC_DYNAMIC_ENMO_G", "ACC_IMMOBILITY_FRACTION"):
                _rec(mod_k, ma[fid].source_channel, ma[fid])

            lead_any = any(bool(bf.get("leading_flag", False)) for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax])
            trail_any = any(bool(bf.get("trailing_flag", False)) for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax])
            max_edge_g = max([float(bf.get("max_edge_jump_g", 0.0)) for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax]] + [0.0])
            hpv = extract_acc_hp_dynamic_variance(
                {ax: d_acc["per_axis_hp"][ax] for ax in cal_axes},
                anatomical_placement=placement, already_hpf_trimmed=True,
                event_window=sub_name, window_start_s=s0, window_end_s=s1, nominal_window_duration_s=15.0,
                boundary_flags={"leading_flag": lead_any, "trailing_flag": trail_any, "max_edge_jump_g": max_edge_g},
                censoring_status=cens_sub,
            )
            _rec(mod_k, hpv.source_channel, hpv)

    return out


def run_synthetic_trajectory_suite() -> list[dict[str, Any]]:
    """Execute all 15 required Phase 25B synthetic validation checks."""
    eeg_spec = CANDIDATE_SPEC_BY_KEY[("eeg", "EEG_REL_DELTA")]
    emg_spec = CANDIDATE_SPEC_BY_KEY[("emg", "EMG_RMS_AMP_UV")]
    rmssd_spec = CANDIDATE_SPEC_BY_KEY[("ecg", "ECG_HRV_RMSSD")]
    hjorth_spec = CANDIDATE_SPEC_BY_KEY[("eeg", "EEG_HJORTH_ACTIVITY")]

    def _run_case(
        cid: str,
        spec: TrajectoryCandidateSpec,
        subs: list[float | None],
        sub_st: list[str],
        pvals: dict[str, float | None],
        psts: dict[str, str],
        pcens: dict[str, str],
        pdurs: dict[str, float],
        post_avail_s: float,
        pre60_ok: bool = True,
    ) -> dict[str, Any]:
        bl = compute_event_baseline(spec, subs, sub_st, aggregate_pre60_eligible=pre60_ok)
        drows = compute_trajectory_delta(
            spec, bl, pvals, psts, {b: "" for b in POSTICTAL_BINS}, pcens, pdurs
        )
        sl = compute_trajectory_slope(bl, drows, postictal_available_s=post_avail_s)
        ret = compute_time_to_baseline_censored(spec, bl, drows, postictal_available_s=post_avail_s)
        return {"case_id": cid, "baseline": bl, "deltas": drows, "slope": sl, "return": ret}

    full_st = {b: "ELIGIBLE" for b in POSTICTAL_BINS}
    full_c = {b: "FULL_WINDOW_OBSERVED" for b in POSTICTAL_BINS}
    full_d = {"post_000_030": 30.0, "post_030_060": 30.0, "post_060_120": 60.0, "post_120_180": 60.0, "post_180_300": 120.0}
    ok4 = ["ELIGIBLE", "ELIGIBLE", "ELIGIBLE", "ELIGIBLE"]

    cases: list[dict[str, Any]] = []

    # 1. Complete 5-bin trajectory
    c1 = _run_case("SYN25B_01_complete_5bin", eeg_spec, [0.30, 0.32, 0.29, 0.31], ok4,
                   {"post_000_030": 0.72, "post_030_060": 0.58, "post_060_120": 0.44, "post_120_180": 0.33, "post_180_300": 0.30},
                   full_st, full_c, full_d, 300.0)
    assert c1["baseline"]["baseline_eligible"] and c1["slope"]["slope_status"] == "ELIGIBLE" and c1["return"]["event_observed_indicator"] == 1
    cases.append(c1)

    # 2. Missing middle bin (never bridged for return or interpolated)
    st2 = dict(full_st, post_060_120="INSUFFICIENT_COVERAGE")
    c2 = _run_case("SYN25B_02_missing_middle_bin", eeg_spec, [0.30, 0.31, 0.29, 0.30], ok4,
                   {"post_000_030": 0.65, "post_030_060": 0.31, "post_060_120": None, "post_120_180": 0.30, "post_180_300": 0.31},
                   st2, full_c, full_d, 300.0)
    assert c2["deltas"][2]["delta_eligibility_status"] == "INSUFFICIENT_COVERAGE" and math.isnan(c2["deltas"][2]["delta_value"])
    assert c2["return"]["first_return_bin"] == "post_120_180" and c2["return"]["time_to_baseline_s"] == 150.0
    cases.append(c2)

    # 3-5. Late partial final bins (277 s, 297 s, 299 s) -> NEVER complete 300s
    for idx, (cid, tot_s, b5_dur) in enumerate([("SYN25B_03_partial_277s", 277.0, 97.0), ("SYN25B_04_partial_297s", 297.0, 117.0), ("SYN25B_05_partial_299s", 299.0, 119.0)]):
        cc = dict(full_c, post_180_300="PARTIALLY_OBSERVED_RIGHT_CENSORED")
        dd = dict(full_d, post_180_300=b5_dur)
        cp = _run_case(cid, eeg_spec, [0.30, 0.31, 0.29, 0.30], ok4,
                       {"post_000_030": 0.72, "post_030_060": 0.68, "post_060_120": 0.65, "post_120_180": 0.61, "post_180_300": 0.59},
                       full_st, cc, dd, tot_s)
        assert cp["deltas"][4]["is_partial_final_bin"] and not cp["deltas"][4]["is_complete_bin"]
        assert cp["return"]["return_status"] == "RIGHT_CENSORED_TRUNCATED" and cp["return"]["censoring_duration_s"] == tot_s
        cases.append(cp)

    # 6-8. Severe truncations (1 s, 10 s, 49 s) -> slope RIGHT_CENSORED, return RIGHT_CENSORED_TRUNCATED
    for cid, tot_s, b1_d in [("SYN25B_06_trunc_1s", 1.0, 1.0), ("SYN25B_07_trunc_10s", 10.0, 10.0), ("SYN25B_08_trunc_49s", 49.0, 30.0)]:
        b1_ok = "ELIGIBLE" if tot_s >= 30.0 else "RIGHT_CENSORED"
        sts = {"post_000_030": b1_ok, "post_030_060": "ELIGIBLE" if tot_s >= 49.0 else "RIGHT_CENSORED", "post_060_120": "RIGHT_CENSORED", "post_120_180": "RIGHT_CENSORED", "post_180_300": "RIGHT_CENSORED"}
        cs_m = {"post_000_030": "PARTIALLY_OBSERVED_RIGHT_CENSORED" if b1_d < 30.0 else "FULL_WINDOW_OBSERVED", "post_030_060": "PARTIALLY_OBSERVED_RIGHT_CENSORED" if tot_s == 49.0 else "UNOBSERVED_RIGHT_CENSORED", "post_060_120": "UNOBSERVED_RIGHT_CENSORED", "post_120_180": "UNOBSERVED_RIGHT_CENSORED", "post_180_300": "UNOBSERVED_RIGHT_CENSORED"}
        ds_m = {"post_000_030": b1_d, "post_030_060": max(0.0, tot_s - 30.0), "post_060_120": 0.0, "post_120_180": 0.0, "post_180_300": 0.0}
        ct = _run_case(cid, eeg_spec, [0.30, 0.31, 0.29, 0.30], ok4,
                       {"post_000_030": 0.72 if b1_ok == "ELIGIBLE" else None, "post_030_060": None, "post_060_120": None, "post_120_180": None, "post_180_300": None},
                       sts, cs_m, ds_m, tot_s)
        assert ct["slope"]["slope_status"] == "RIGHT_CENSORED" and math.isnan(ct["slope"]["slope_per_min"])
        assert ct["return"]["return_status"] == "RIGHT_CENSORED_TRUNCATED" and ct["return"]["censoring_duration_s"] == tot_s
        cases.append(ct)

    # 9. Confirmed two-adjacent-bin statistical return
    c9 = _run_case("SYN25B_09_confirmed_2adj_return", eeg_spec, [0.30, 0.32, 0.31, 0.29], ok4,
                   {"post_000_030": 0.70, "post_030_060": 0.31, "post_060_120": 0.30, "post_120_180": 0.32, "post_180_300": 0.29},
                   full_st, full_c, full_d, 300.0)
    assert c9["return"]["first_return_bin"] == "post_030_060" and c9["return"]["confirmation_bin"] == "post_060_120" and c9["return"]["time_to_baseline_s"] == 45.0
    cases.append(c9)

    # 10. Terminal-bin-only apparent return -> MUST stay right-censored
    c10 = _run_case("SYN25B_10_terminal_bin_only", eeg_spec, [0.30, 0.31, 0.29, 0.30], ok4,
                    {"post_000_030": 0.70, "post_030_060": 0.65, "post_060_120": 0.60, "post_120_180": 0.55, "post_180_300": 0.30},
                    full_st, full_c, full_d, 300.0)
    assert c10["return"]["event_observed_indicator"] == 0 and c10["return"]["terminal_bin_only_flag"] is True
    cases.append(c10)

    # 11. Non-monotonic rebound (EMG log10 ratio)
    c11 = _run_case("SYN25B_11_non_monotonic_rebound", emg_spec, [20.0, 22.0, 19.0, 21.0], ok4,
                    {"post_000_030": 5.0, "post_030_060": 45.0, "post_060_120": 21.0, "post_120_180": 38.0, "post_180_300": 20.5},
                    full_st, full_c, full_d, 300.0)
    assert c11["slope"]["slope_status"] == "ELIGIBLE" and c11["slope"]["monotonicity_flag"] == "NON_MONOTONIC_OR_REBOUND_WARN"
    cases.append(c11)

    # 12. No statistical return (persistent elevation)
    c12 = _run_case("SYN25B_12_no_statistical_return", eeg_spec, [0.20, 0.22, 0.21, 0.19], ok4,
                    {"post_000_030": 0.78, "post_030_060": 0.75, "post_060_120": 0.72, "post_120_180": 0.68, "post_180_300": 0.66},
                    full_st, full_c, full_d, 300.0)
    assert c12["return"]["return_status"] == "RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN" and c12["return"]["event_observed_indicator"] == 0
    cases.append(c12)

    # 13. Invalid baseline (unstable IQR + insufficient <3 subepochs)
    c13 = _run_case("SYN25B_13_invalid_baseline", eeg_spec, [0.10, 0.65, 0.12, 0.70], ok4,
                    {"post_000_030": 0.35, "post_030_060": 0.35, "post_060_120": 0.35, "post_120_180": 0.35, "post_180_300": 0.35},
                    full_st, full_c, full_d, 300.0)
    assert c13["baseline"]["baseline_status"] == "BASELINE_UNSTABLE" and not c13["baseline"]["baseline_eligible"]
    cases.append(c13)

    # 14. RMSSD baseline rejection even when aggregate pre_60s=True
    c14 = _run_case("SYN25B_14_rmssd_rejected", rmssd_spec, [25.0, 26.0, 24.0, 25.5], ok4,
                    {"post_000_030": 15.0, "post_030_060": 18.0, "post_060_120": 24.0, "post_120_180": 25.0, "post_180_300": 25.0},
                    full_st, full_c, full_d, 300.0, pre60_ok=True)
    assert c14["baseline"]["baseline_status"] == "INELIGIBLE" and "30.0 s" in c14["baseline"]["exclusion_reason"]
    cases.append(c14)

    # 15. EEG Hjorth post-trim rejection even when aggregate pre_60s=True
    c15 = _run_case("SYN25B_15_hjorth_rejected", hjorth_spec, [50.0, 52.0, 48.0, 51.0], ["INSUFFICIENT_DURATION"] * 4,
                    {"post_000_030": 80.0, "post_030_060": 70.0, "post_060_120": 60.0, "post_120_180": 55.0, "post_180_300": 50.0},
                    full_st, full_c, full_d, 300.0, pre60_ok=True)
    assert c15["baseline"]["baseline_status"] == "INELIGIBLE" and "14.5 s" in c15["baseline"]["exclusion_reason"]
    cases.append(c15)

    return cases
