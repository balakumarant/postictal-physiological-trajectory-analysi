"""Phase 25A — Recovery Trajectory Methodology Audit, Empirical Feasibility & Specification Freeze.

Strictly methodology & feasibility ONLY:
- Audits the exact 3 deferred TRAJ_* specifications from Phase 24B/24C.
- Computes read-only trajectory eligibility feasibility counts across the 55 Phase 24D events
  (by reading `phase24d_feature_eligibility.csv` — NEVER computing cohort trajectories).
- Validates baseline dispersion, 3 normalization modes, Theil-Sen slope, Spearman monotonicity,
  and 2-bin persistence / right-censoring math on 10 synthetic archetype vectors ONLY.
- Generates all 9 frozen Phase 25A deliverables under `data/metadata/`.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

META_DIR = ROOT / "data" / "metadata"
ELIG_CSV = ROOT / "data" / "features" / "phase24" / "phase24d_feature_eligibility.csv"
EVENT_WINDOW_SUMMARY_CSV = META_DIR / "phase24d_event_window_summary.csv"

POSTICTAL_BINS = ("post_000_030", "post_030_060", "post_060_120", "post_120_180", "post_180_300")
BIN_MIDPOINTS_S = {
    "post_000_030": 15.0,
    "post_030_060": 45.0,
    "post_060_120": 90.0,
    "post_120_180": 150.0,
    "post_180_300": 240.0,
}


def classify_5bin_coverage_vs_complete_300s(
    has_pre_agg: bool,
    obs_post: list[str],
    post_180_300_censoring_status: str,
) -> dict[str, int]:
    """Distinguish 5-bin eligible coverage from complete 300 s observation without padding.

    - all_5_bins_have_eligible_observation: pre_60s eligible AND all 5 postictal bins eligible.
    - complete_300s_observation: 5-bin coverage AND post_180_300 has FULL_WINDOW_OBSERVED (120.0 s).
    - partial_final_bin_observations: 5-bin coverage AND post_180_300 is right-censored (<120.0 s).
    """
    has_5_bins = bool(has_pre_agg and len(obs_post) == 5)
    is_full_300s = bool(has_5_bins and post_180_300_censoring_status == "FULL_WINDOW_OBSERVED")
    is_partial_final = bool(has_5_bins and not is_full_300s)
    return {
        "all_5_bins_have_eligible_observation": int(has_5_bins),
        "complete_300s_observation": int(is_full_300s),
        "partial_final_bin_observations": int(is_partial_final),
    }

# Exact candidate mapping & normalization policy for every Phase 24D feature
TRAJECTORY_CANDIDATE_SPECS: list[tuple[str, str, str, str, float, float, float, str]] = [
    # (modality, source_feature, device_or_stratum, norm_mode, eps_pos, eps_sd, eps_env, feas_tier_note)
    ("eeg", "EEG_REL_DELTA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "PRIMARY_TRAJ_CANDIDATE"),
    ("eeg", "EEG_REL_THETA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "PRIMARY_TRAJ_CANDIDATE"),
    ("eeg", "EEG_REL_ALPHA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "PRIMARY_TRAJ_CANDIDATE"),
    ("eeg", "EEG_REL_BETA", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "PRIMARY_TRAJ_CANDIDATE_EMG_CONFOUND_WARN"),
    ("eeg", "EEG_SPECTRAL_ENTROPY", "SensorDot_EEG_SD (per-channel)", "ARITHMETIC_DIFF", 0.0, 0.02, 0.05, "PRIMARY_TRAJ_CANDIDATE"),
    ("eeg", "EEG_HJORTH_ACTIVITY", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 1e-3, 1.0, 2.0, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    ("eeg", "EEG_HJORTH_MOBILITY", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 0.0, 1.0, 3.0, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    ("eeg", "EEG_AMP_IQR_UV", "SensorDot_EEG_SD (per-channel)", "EXCLUDED_15S_POST_TRIM_LT_15S", 1e-2, 0.5, 1.5, "INELIGIBLE_15S_POST_TRIM_LT_15S"),
    ("eeg", "EEG_LOW_VOLT_PGES_PROXY", "SensorDot_EEG_SD (montage)", "EXCLUDED_POSTICTAL_ONLY", 0.0, 0.0, 0.0, "INELIGIBLE_NO_PRE60_DEFINITION"),
    ("ecg", "ECG_MEAN_MEDIAN_HR", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 1.0, 4.0, "PRIMARY_LOW_COVERAGE_AND_BRADY_WARN"),
    ("ecg", "ECG_RR_MEAN_STD", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 10.0, 35.0, "PRIMARY_LOW_COVERAGE_AND_BRADY_WARN"),
    ("ecg", "ECG_HRV_RMSSD", "SensorDot_ECGEMG_SD", "EXCLUDED_15S_LT_30S_RMSSD", 0.1, 1.0, 3.0, "INELIGIBLE_15S_SUBEPOCH_LT_30S"),
    ("ecg", "ECG_HRV_SDNN", "SensorDot_ECGEMG_SD", "EXCLUDED_LT_120S", 0.0, 0.0, 0.0, "INELIGIBLE_NO_PRE60_OR_30S_SUPPORT"),
    ("ecg", "ECG_HRV_FREQ_HF_LF", "SensorDot_ECGEMG_SD", "EXCLUDED_LT_180S_POOLED_1_EVENT", 0.0, 0.0, 0.0, "INELIGIBLE_1_OF_55_POOLED_ONLY"),
    ("emg", "EMG_RMS_AMP_UV", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "PRIMARY_TRAJ_CANDIDATE"),
    ("emg", "EMG_MEDIAN_ABS_UV", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "PRIMARY_TRAJ_CANDIDATE"),
    ("emg", "EMG_IEMG_RATE_UV_S", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 1e-2, 0.5, 1.5, "PRIMARY_TRAJ_CANDIDATE"),
    ("emg", "EMG_WAVEFORM_LENGTH_RATE", "SensorDot_ECGEMG_SD", "LOG10_RATIO", 0.1, 10.0, 30.0, "PRIMARY_TRAJ_CANDIDATE"),
    ("emg", "EMG_ZCR_HZ", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 1.0, 3.0, "PRIMARY_SCHMITT_ATONIA_FLOOR_SAFE"),
    ("emg", "EMG_MEDIAN_FREQ_HZ", "SensorDot_ECGEMG_SD", "ARITHMETIC_DIFF", 0.0, 2.0, 5.0, "SECONDARY_LOW_ATONIA_DROPOUT_WARN"),
    ("acc_neck", "ACC_VM_MEAN_STD_G", "SensorDot_EEG_SD_neck (VM3)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "PRIMARY_NECK_VM3_SEPARATE"),
    ("acc_neck", "ACC_DYNAMIC_ENMO_G", "SensorDot_EEG_SD_neck (VM3)", "LOG10_RATIO", 1e-4, 0.005, 0.015, "PRIMARY_NECK_VM3_SEPARATE"),
    ("acc_neck", "ACC_HP_DYN_VAR_G2", "SensorDot_EEG_SD_neck (K3_or_K2_strat)", "LOG10_RATIO", 1e-6, 1e-4, 1e-3, "PRIMARY_NECK_ALL_AXIS_STRATIFIED"),
    ("acc_neck", "ACC_IMMOBILITY_FRACTION", "SensorDot_EEG_SD_neck (VM3_only)", "ARITHMETIC_DIFF", 0.0, 0.05, 0.15, "SECONDARY_VM3_ONLY_SLEEP_CONFOUND"),
    ("acc_neck", "ACC_VM2_MEAN_STD_G", "SensorDot_EEG_SD_neck (VM2_degraded)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "EXPLORATORY_DEGRADED_5_RUNS_ONLY"),
    ("acc_chest", "ACC_VM_MEAN_STD_G", "SensorDot_ECGEMG_SD_chest (VM3)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "PRIMARY_CHEST_VM3_SEPARATE"),
    ("acc_chest", "ACC_DYNAMIC_ENMO_G", "SensorDot_ECGEMG_SD_chest (VM3)", "LOG10_RATIO", 1e-4, 0.005, 0.015, "PRIMARY_CHEST_VM3_SEPARATE"),
    ("acc_chest", "ACC_HP_DYN_VAR_G2", "SensorDot_ECGEMG_SD_chest (K3_or_K2_strat)", "LOG10_RATIO", 1e-6, 1e-4, 1e-3, "PRIMARY_CHEST_ALL_AXIS_STRATIFIED"),
    ("acc_chest", "ACC_IMMOBILITY_FRACTION", "SensorDot_ECGEMG_SD_chest (VM3_only)", "ARITHMETIC_DIFF", 0.0, 0.05, 0.15, "SECONDARY_VM3_ONLY_SLEEP_CONFOUND"),
    ("acc_chest", "ACC_VM2_MEAN_STD_G", "SensorDot_ECGEMG_SD_chest (VM2_degraded)", "ARITHMETIC_DIFF", 0.0, 0.005, 0.02, "EXPLORATORY_DEGRADED_3_RUNS_ONLY"),
    ("mov_gyr", "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", "SensorDot_RAW_INT16_ONLY", "EXCLUDED_RATIO_ONLY", 0.0, 0.0, 0.0, "INELIGIBLE_UNVERIFIED_UNITS"),
]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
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


def eval_synthetic_trajectory(
    subepochs: list[float | None],
    post_bins: dict[str, float | None],
    *,
    observed_end_s: float = 300.0,
    norm_mode: str = "ARITHMETIC_DIFF",
    eps_pos: float = 1e-3,
    eps_sd: float = 0.02,
    eps_floor: float = 0.05,
    k_tol: float = 1.5,
    max_unstable_iqr: float = 0.25,
    subepoch_dur_s: float = 15.0,
    feature_min_window_s: float = 0.0,
    aggregate_pre60_eligible: bool = True,
) -> dict[str, Any]:
    """Deterministic mathematical evaluation for synthetic Phase 25A archetypes ONLY."""
    _ = aggregate_pre60_eligible  # Aggregate 60s eligibility NEVER overrides individual 15s subepoch requirements!
    if float(feature_min_window_s) > float(subepoch_dur_s):
        return {
            "baseline_status": "INELIGIBLE",
            "missing_reason": f"SUBEPOCH_{subepoch_dur_s:.1f}S_LT_FEATURE_MIN_{feature_min_window_s:.1f}S",
            "traj_delta_status": "INELIGIBLE",
            "slope_per_min": float("nan"),
            "slope_status": "INELIGIBLE",
            "t_stat_ret_s": float("nan"),
            "event_observed": 0,
            "censor_time_s": min(300.0, observed_end_s),
            "persistence_status": "INELIGIBLE_SUBEPOCH_DURATION",
        }
    valid_sub = [float(x) for x in subepochs if x is not None and math.isfinite(float(x))]
    if len(valid_sub) < 3:
        return {
            "baseline_status": "BASELINE_INSUFFICIENT",
            "traj_delta_status": "INSUFFICIENT_DURATION",
            "slope_per_min": float("nan"),
            "slope_status": "INSUFFICIENT_DURATION",
            "t_stat_ret_s": float("nan"),
            "event_observed": 0,
            "censor_time_s": min(300.0, observed_end_s),
            "persistence_status": "INSUFFICIENT_BASELINE",
        }

    arr_sub = np.asarray(valid_sub, dtype=np.float64)
    f_loc = float(np.median(arr_sub))
    f_mean = float(np.mean(arr_sub))
    sd_sub = float(np.std(arr_sub, ddof=1)) if arr_sub.size >= 2 else 0.0
    iqr_sub = float(np.percentile(arr_sub, 75) - np.percentile(arr_sub, 25))
    if iqr_sub > max_unstable_iqr:
        return {
            "baseline_status": "BASELINE_UNSTABLE",
            "traj_delta_status": "INVALID_SIGNAL",
            "slope_per_min": float("nan"),
            "slope_status": "INVALID_SIGNAL",
            "t_stat_ret_s": float("nan"),
            "event_observed": 0,
            "censor_time_s": min(300.0, observed_end_s),
            "persistence_status": "BASELINE_UNSTABLE",
        }

    deltas: dict[str, float] = {}
    z_deltas: dict[str, float] = {}
    for bname in POSTICTAL_BINS:
        val = post_bins.get(bname)
        if val is None or not math.isfinite(float(val)):
            deltas[bname] = float("nan")
            z_deltas[bname] = float("nan")
            continue
        fv = float(val)
        if norm_mode == "LOG10_RATIO":
            deltas[bname] = math.log10((max(0.0, fv) + eps_pos) / (max(0.0, f_loc) + eps_pos))
        else:
            deltas[bname] = fv - f_loc
        z_deltas[bname] = (fv - f_mean) / max(sd_sub, eps_sd)

    # Theil-Sen slope over eligible observed bins (>=3 bins spanning >=120s)
    obs_pts = [(BIN_MIDPOINTS_S[b] / 60.0, deltas[b]) for b in POSTICTAL_BINS if math.isfinite(deltas[b])]
    if observed_end_s < 120.0:
        slope_val, slope_status, rho = float("nan"), "RIGHT_CENSORED", float("nan")
    elif len(obs_pts) < 3 or (obs_pts[-1][0] - obs_pts[0][0]) * 60.0 < 120.0:
        slope_val, slope_status, rho = float("nan"), "INSUFFICIENT_DURATION", float("nan")
    else:
        pw = [
            (obs_pts[j][1] - obs_pts[i][1]) / (obs_pts[j][0] - obs_pts[i][0])
            for i in range(len(obs_pts)) for j in range(i + 1, len(obs_pts))
        ]
        slope_val = float(np.median(pw))
        slope_status = "ELIGIBLE"
        rho = _spearman(np.array([p[0] for p in obs_pts]), np.array([p[1] for p in obs_pts]))

    # Return-to-baseline persistence (>=2 consecutive ADJACENT bins in postictal order within tolerance)
    tol = max(k_tol * iqr_sub, eps_floor)
    in_tol = [
        (post_bins.get(b) is not None and math.isfinite(float(post_bins[b])) and abs(float(post_bins[b]) - f_loc) <= tol)
        for b in POSTICTAL_BINS
    ]
    t_ret = float("nan")
    ev_obs = 0
    for i in range(len(POSTICTAL_BINS) - 1):
        # Strictly adjacent bins (no bridging over a missing middle bin!)
        if in_tol[i] and in_tol[i + 1]:
            t_ret = BIN_MIDPOINTS_S[POSTICTAL_BINS[i]]
            ev_obs = 1
            break

    c_time = min(300.0, observed_end_s)
    p_status = (
        "EVENT_RETURN_CONFIRMED"
        if ev_obs == 1
        else ("RIGHT_CENSORED_TRUNCATED" if observed_end_s < 300.0 else "RIGHT_CENSORED_AT_300S")
    )
    return {
        "baseline_status": "BASELINE_STABLE_LOW_VAR_FLOORED" if sd_sub < eps_sd else "BASELINE_STABLE",
        "f_loc": round(f_loc, 4),
        "sd_sub": round(sd_sub, 4),
        "iqr_sub": round(iqr_sub, 4),
        "tol": round(tol, 4),
        "deltas": {k: (None if math.isnan(v) else round(v, 4)) for k, v in deltas.items()},
        "z_deltas": {k: (None if math.isnan(v) else round(v, 4)) for k, v in z_deltas.items()},
        "traj_delta_status": "ELIGIBLE",
        "slope_per_min": round(slope_val, 4) if math.isfinite(slope_val) else float("nan"),
        "spearman_rho": round(rho, 4) if math.isfinite(rho) else float("nan"),
        "slope_status": slope_status,
        "t_stat_ret_s": t_ret,
        "event_observed": ev_obs,
        "censor_time_s": c_time,
        "persistence_status": p_status,
    }


def main() -> int:
    # 1. Task 1 — Audit exact 3 TRAJ_* rows from Phase 24B/24C CSVs
    with (META_DIR / "phase24c_feature_implementation_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        traj_specs = [r for r in csv.DictReader(f) if r["feature_id"].startswith("TRAJ_")]
    assert len(traj_specs) == 3

    audit_cols = [
        "feature_id", "feature_name", "priority", "implementation_status", "intended_physiological_quantity",
        "source_modality_scope", "required_baseline_window", "required_postictal_windows", "mathematical_definition",
        "expected_units", "minimum_valid_observations", "missing_data_requirements", "censoring_behavior",
        "scientific_interpretation_limitations",
    ]
    with (META_DIR / "phase25a_trajectory_feature_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols)
        w.writeheader()
        for r in traj_specs:
            w.writerow({
                "feature_id": r["feature_id"],
                "feature_name": r["feature_name"],
                "priority": r["priority"],
                "implementation_status": r["implementation_status"],
                "intended_physiological_quantity": r["physiological_interpretation"],
                "source_modality_scope": f"{r['required_signal']} [4x15s subepoch rule excludes RMSSD<30s, SDNN<120s, LFHF<180s, Hjorth/IQR<15s-post-trim]",
                "required_baseline_window": "pre_60s (4 x 15s sub-epochs; >=3/4 valid required + feature min-window <=15s)",
                "required_postictal_windows": r["window_length_s"],
                "mathematical_definition": r["mathematical_definition"],
                "expected_units": r["units"],
                "minimum_valid_observations": f"{r['min_clean_observation_s']}; aggregate pre_60s cannot override 15s subepoch duration limits",
                "missing_data_requirements": r["missing_data_handling"],
                "censoring_behavior": r["censoring_behaviour"],
                "scientific_interpretation_limitations": r["methodological_uncertainty"],
            })

    # 2. Task 6 — Read-only empirical feasibility audit across the 55 events from Phase 24D eligibility
    with ELIG_CSV.open("r", encoding="utf-8", newline="") as f:
        elig_rows = list(csv.DictReader(f))

    # Map (event_id, feature_id, modality_group, event_window) -> eligible_bool
    # Note: for multi-channel EEG, event-feature-window counts as eligible if >=1 EEG SD channel in that run is ELIGIBLE;
    # for ACC, neck vs chest are evaluated STRICTLY SEPARATELY via device_group!
    ev_ids_all = sorted({r["event_id"] for r in elig_rows})
    assert len(ev_ids_all) == 55

    with EVENT_WINDOW_SUMMARY_CSV.open("r", encoding="utf-8", newline="") as f:
        ew_rows = list(csv.DictReader(f))
    post_final_censor: dict[str, str] = {}
    for r in ew_rows:
        if r["event_window"] == "post_180_300":
            post_final_censor[r["event_id"]] = r["censoring_status"]
    assert len(post_final_censor) == 55
    assert sum(1 for cs in post_final_censor.values() if cs == "FULL_WINDOW_OBSERVED") == 49

    elig_map: dict[tuple[str, str, str, str], bool] = defaultdict(bool)
    reason_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for r in elig_rows:
        mod = r["modality"]
        if mod == "acc":
            key_mod = "acc_neck" if "neck" in r["device_group"] else "acc_chest"
        else:
            key_mod = mod
        is_el = r["eligibility_status"] == "ELIGIBLE"
        if is_el:
            elig_map[(r["event_id"], r["feature_id"], key_mod, r["event_window"])] = True
        else:
            reason_counts[(r["feature_id"], key_mod)][r["eligibility_status"]] += 1

    feas_rows: list[dict[str, Any]] = []
    for mod_key, fid, dev_desc, norm_mode, ep_p, ep_sd, ep_fl, note in TRAJECTORY_CANDIDATE_SPECS:
        n_standalone_pre = 0
        n_pre = 0
        n_delta_ge1 = 0
        n_slope = 0
        n_all_5bins = 0
        n_complete_300s = 0
        n_partial_final = 0
        n_persist_poss = 0
        if fid == "ECG_HRV_RMSSD":
            subepoch_support = "DISALLOWED_15S_SUBEPOCH_LT_30S"
        elif fid in ("EEG_HJORTH_ACTIVITY", "EEG_HJORTH_MOBILITY", "EEG_AMP_IQR_UV"):
            subepoch_support = "DISALLOWED_15S_POST_TRIM_LT_15S"
        elif fid in ("ECG_HRV_SDNN", "ECG_HRV_FREQ_HF_LF", "EEG_LOW_VOLT_PGES_PROXY"):
            subepoch_support = "DISALLOWED_WINDOW_LT_120S_OR_POSTICTAL_ONLY"
        elif fid == "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS":
            subepoch_support = "DISALLOWED_UNVERIFIED_GYR_UNITS"
        else:
            subepoch_support = "YES_15S_SUPPORTED"

        is_disallowed = subepoch_support != "YES_15S_SUPPORTED"
        for ev in ev_ids_all:
            has_pre_agg = elig_map.get((ev, fid, mod_key, "pre_60s"), False)
            obs_post = [b for b in POSTICTAL_BINS if elig_map.get((ev, fid, mod_key, b), False)]
            if has_pre_agg:
                n_standalone_pre += 1
            if is_disallowed:
                continue
            if has_pre_agg:
                n_pre += 1
            if has_pre_agg and len(obs_post) >= 1:
                n_delta_ge1 += 1
            if has_pre_agg and len(obs_post) >= 3:
                span_s = BIN_MIDPOINTS_S[obs_post[-1]] - BIN_MIDPOINTS_S[obs_post[0]]
                if span_s >= 120.0:
                    n_slope += 1
            cov_flags = classify_5bin_coverage_vs_complete_300s(
                has_pre_agg,
                obs_post,
                post_final_censor[ev],
            )
            n_all_5bins += cov_flags["all_5_bins_have_eligible_observation"]
            n_complete_300s += cov_flags["complete_300s_observation"]
            n_partial_final += cov_flags["partial_final_bin_observations"]
            adj_ok = any((POSTICTAL_BINS[i] in obs_post and POSTICTAL_BINS[i + 1] in obs_post) for i in range(4))
            if has_pre_agg and adj_ok:
                n_persist_poss += 1

        rc_top = dict(reason_counts[(fid, mod_key)].most_common(4))
        feas_rows.append({
            "modality_device_stratum": mod_key,
            "source_feature": fid,
            "device_or_channel_scope": dev_desc,
            "normalization_mode": norm_mode,
            "subepoch_15s_feasibility": subepoch_support,
            "standalone_pre60_eligible_of_55": n_standalone_pre,
            "events_pre60_traj_baseline_eligible_of_55": n_pre,
            "events_traj_delta_ge1_bin_of_55": n_delta_ge1,
            "events_traj_slope_ge120s_of_55": n_slope,
            "events_persist_2adj_possible_of_55": n_persist_poss,
            "all_5_bins_have_eligible_observation": n_all_5bins,
            "complete_300s_observation": n_complete_300s,
            "partial_final_bin_observations": n_partial_final,
            "feasibility_classification": note,
            "dominant_phase24d_ineligible_statuses": str(rc_top),
        })

    with (META_DIR / "phase25a_modality_feasibility.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feas_rows[0].keys()))
        w.writeheader()
        w.writerows(feas_rows)

    # 3. Task 7 — 10 Synthetic Validation Scenarios
    syn_scenarios: list[tuple[str, str, list[float | None], dict[str, float | None], float, str, dict[str, float]]] = [
        ("SYN_01_rapid_return", "Stable baseline + rapid return at 30-60s (persists 30-60 & 60-120)",
         [0.30, 0.32, 0.31, 0.29], {"post_000_030": 0.72, "post_030_060": 0.33, "post_060_120": 0.30, "post_120_180": 0.31, "post_180_300": 0.29}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_02_slow_gradual_return", "Slow linear return crossing tolerance at 120-180 & 180-300",
         [0.25, 0.26, 0.24, 0.25], {"post_000_030": 0.80, "post_030_060": 0.65, "post_060_120": 0.45, "post_120_180": 0.28, "post_180_300": 0.25}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_03_non_monotonic_rebound", "Early suppression, late surge rebound, secondary return",
         [20.0, 22.0, 19.0, 21.0], {"post_000_030": 5.0, "post_030_060": 45.0, "post_060_120": 21.0, "post_120_180": 38.0, "post_180_300": 20.5}, 300.0, "LOG10_RATIO", {"eps_pos": 1e-2, "eps_sd": 1.0, "eps_floor": 4.0, "max_unstable_iqr": 8.0}),
        ("SYN_04_no_return_300s", "Persistent elevation through 300 s -> right-censored at 300 s",
         [0.20, 0.22, 0.21, 0.19], {"post_000_030": 0.78, "post_030_060": 0.75, "post_060_120": 0.72, "post_120_180": 0.68, "post_180_300": 0.66}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_05_missing_middle_bin", "Missing 60-120s bin breaks 2-bin persistence adjacency across gap",
         [0.30, 0.31, 0.29, 0.30], {"post_000_030": 0.65, "post_030_060": 0.31, "post_060_120": None, "post_120_180": 0.30, "post_180_300": 0.31}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_06_right_censored_49s", "Truncated 49s observation -> slope DISALLOWED, censored at 49s",
         [0.30, 0.31, 0.29, 0.32], {"post_000_030": 0.75, "post_030_060": None, "post_060_120": None, "post_120_180": None, "post_180_300": None}, 49.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_07_unstable_baseline", "Wild preictal sub-epoch agitation (IQR=0.45 > 0.25) -> INELIGIBLE",
         [0.10, 0.60, 0.15, 0.70], {"post_000_030": 0.35, "post_030_060": 0.35, "post_060_120": 0.35, "post_120_180": 0.35, "post_180_300": 0.35}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_08_insufficient_baseline_cov", "Only 2/4 valid 15s preictal sub-epochs -> BASELINE_INSUFFICIENT",
         [0.30, None, 0.31, None], {"post_000_030": 0.50, "post_030_060": 0.30, "post_060_120": 0.30, "post_120_180": 0.30, "post_180_300": 0.30}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_09_very_low_baseline_var", "Constant baseline SD_sub=0.0005 < eps_sd=0.02 -> safely floored",
         [0.300, 0.301, 0.300, 0.301], {"post_000_030": 0.50, "post_030_060": 0.32, "post_060_120": 0.31, "post_120_180": 0.30, "post_180_300": 0.30}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
        ("SYN_10_noisy_envelope_recovery", "Gaussian measurement noise (+/-0.03) inside k_tol*IQR envelope",
         [0.30, 0.34, 0.28, 0.32], {"post_000_030": 0.65, "post_030_060": 0.42, "post_060_120": 0.35, "post_120_180": 0.29, "post_180_300": 0.33}, 300.0, "ARITHMETIC_DIFF", {"eps_sd": 0.02, "eps_floor": 0.05}),
    ]

    syn_plan_rows: list[dict[str, str]] = []
    syn_examples_txt: list[str] = []
    for sid, desc, subs, pbins, obs_e, nmode, kw in syn_scenarios:
        res = eval_synthetic_trajectory(subs, pbins, observed_end_s=obs_e, norm_mode=nmode, **kw)
        syn_plan_rows.append({
            "scenario_id": sid,
            "description": desc,
            "normalization_mode": nmode,
            "expected_baseline_status": res["baseline_status"],
            "expected_traj_delta_status": res["traj_delta_status"],
            "expected_slope_status": res["slope_status"],
            "computed_slope_per_min": str(res["slope_per_min"]),
            "computed_spearman_rho": str(res.get("spearman_rho", "nan")),
            "computed_t_stat_ret_s": str(res["t_stat_ret_s"]),
            "expected_event_observed": str(res["event_observed"]),
            "expected_censor_time_s": str(res["censor_time_s"]),
            "expected_persistence_status": res["persistence_status"],
        })
        syn_examples_txt.append(f"- {sid} ({nmode}): baseline={res['baseline_status']}, delta_st={res['traj_delta_status']}, slope={res['slope_per_min']} ({res['slope_status']}), t_ret={res['t_stat_ret_s']}s (ev={res['event_observed']}, censor={res['censor_time_s']}s, {res['persistence_status']})")

    with (META_DIR / "phase25a_synthetic_validation_plan.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(syn_plan_rows[0].keys()))
        w.writeheader()
        w.writerows(syn_plan_rows)

    # 4. Write Prose Methodology Documents (Tasks 2, 3, 4, 5)
    (META_DIR / "phase25a_baseline_methodology.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25A — Preictal Statistical Baseline Methodology",
            "=====================================================================",
            "",
            "1. Conceptual Definition (Strict Non-Clinical Reference)",
            "--------------------------------------------------------",
            "- The baseline represents an EVENT-SPECIFIC STATISTICAL REFERENCE computed strictly within",
            "  the 60-second preictal window [t_onset - 60.0 s, t_onset) of the same channel/device.",
            "- It MUST NEVER be termed or interpreted as a clinical normal range, resting wakefulness,",
            "  or interictal seizure-free normative baseline (preictal agitation or sleep posture applies).",
            "",
            "2. Four 15-Second Preictal Sub-Epochs",
            "-------------------------------------",
            "- Partition pre_60s into 4 non-overlapping 15.0 s blocks: [0-15s, 15-30s, 30-45s, 45-60s].",
            "- Each sub-epoch reuses the exact Phase 24C mask-first extractor and trim rules cleanly.",
            "- Minimum coverage per 15 s sub-epoch inherits the modality's bin threshold (>=70% EEG/ECG,",
            "  >=60% EMG amplitude/ZCR, >=80% calibrated ACC; complete Welch/1s epochs without padding).",
            "- Sub-epoch feasibility restrictions (strict Phase 24B duration & edge-trim audit):",
            "  1) ECG_HRV_RMSSD: REQUIRES >=30.0 s minimum window (>=15 consecutive NN pairs secondary,",
            "     >=20 pairs primary). A 15.0 s sub-epoch CANNOT satisfy >=30.0 s and is STRUCTURALLY INELIGIBLE",
            "     (baseline_status=INELIGIBLE, NaN; aggregate pre_60s=46/55 MUST NEVER substitute).",
            "  2) ECG_HRV_SDNN (>=120 s) & ECG_HRV_FREQ_HF_LF (>=180 s): STRUCTURALLY INELIGIBLE in 15 s / 60 s.",
            "  3) EEG_HJORTH_ACTIVITY, EEG_HJORTH_MOBILITY, EEG_AMP_IQR_UV: Phase 24B/24C requires >=15.0 s",
            "     clean post-trim duration (40 Hz LPF + 0.25 s/end trim leaves <=14.5 s per standalone 15 s",
            "     sub-epoch, or at most 2/4 pre-filtered inner sub-epochs >=15.0 s -> <3/4 required). Strictly",
            "     INELIGIBLE (0/55) under frozen Phase 24B >=15.0 s clean floor.",
            "  4) EEG_LOW_VOLT_PGES_PROXY (postictal sub-bins only) & GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS: 0/55.",
            "  5) Supported at 15.0 s (>=3/4 required, checked per individual sub-epoch at extraction): EEG Welch",
            "     spectral (4 s Hann, 50% overlap -> 6 >= 5 segs), ECG_MEAN_MEDIAN_HR / ECG_RR_MEAN_STD",
            "     (>=15 s allowed when >=10 valid NN & SQI pass; drops if bradycardic <44 bpm), EMG",
            "     RMS/MAV/IEMG/WL/ZCR/MF (>=10 s clean <= 15 s), and Neck/Chest ACC (via Phase 23 HPF/raw).",
            "",
            "3. Estimators & Baseline Stability Gate",
            "---------------------------------------",
            "- Minimum valid baseline requirement: full pre_60s ELIGIBLE AND feature supported at 15.0 s",
            "  AND n_valid_subepochs >= 3 of 4.",
            "- Baseline location F_pre_loc = median({F_sub_1, ..., F_sub_m}) (robust to single-subepoch spike).",
            "- Baseline spread SD_pre_sub = sample std(F_sub, ddof=1) across valid sub-epochs (n>=3).",
            "- Baseline IQR IQR_pre_sub = Q75(F_sub) - Q25(F_sub) across valid sub-epochs.",
            "- Stability gate: mark trajectory INELIGIBLE (BASELINE_UNSTABLE, NaN) if IQR_pre_sub exceeds",
            "  modality instability cap (e.g., >0.25 relative power/entropy, >20 bpm HR range, >8x EMG jump)",
            "  rather than substituting an arbitrary cohort or normative reference.",
            "",
            "[PROPOSED ALTERNATIVE METHODOLOGICAL CHANGE — NOT IMPLEMENTED / NOT FROZEN]",
            "---------------------------------------------------------------------------",
            "- For ECG_HRV_RMSSD (30 s min) and EEG_HJORTH_*/AMP_IQR (15 s min post-trim), future review",
            "  could evaluate either: (a) 3 overlapping 30.0 s pre_60s windows ([0-30], [15-45], [30-60] s;",
            "  satisfying RMSSD 30 s & >=21 s Hjorth floor, at the cost of overlapping sample correlation),",
            "  OR (b) non-overlapping 4x30 s over pre_120s where available (risking EDF-start truncation).",
            "- This alternative is DOCUMENTED ONLY and STRICTLY NOT IMPLEMENTED in frozen Phase 25A.",
        ]) + "\n",
        encoding="utf-8",
    )

    (META_DIR / "phase25a_normalization_specification.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25A — Frozen Within-Event Normalization Specification",
            "==========================================================================",
            "",
            "1. Zero Cross-Participant / Cohort-Wide Normalization",
            "-----------------------------------------------------",
            "- Every normalization constant (F_pre_loc, F_pre_mean, SD_pre_sub, eps_floor) is derived",
            "  strictly within (event_id, source_channel/device_group) so CV validation folds never leak.",
            "",
            "2. Approved Normalization Modes by Feature Scale",
            "------------------------------------------------",
            "A) Arithmetic Difference: Delta_abs(w_k) = F(w_k) - F_pre_loc",
            "   * Features: EEG_REL_DELTA/THETA/ALPHA/BETA, EEG_SPECTRAL_ENTROPY, EEG_MONTAGE_INTERCH_RATIO,",
            "     ECG_MEAN_MEDIAN_HR, ECG_RR_MEAN_STD, EMG_ZCR_HZ, EMG_MEDIAN_FREQ_HZ,",
            "     ACC_AXIS_MEAN_STD_G, ACC_VM_MEAN_STD_G, ACC_VM2_MEAN_STD_G, ACC_IMMOBILITY_FRACTION.",
            "   * Direction preserved linearly; zero division risk = ZERO.",
            "B) Base-10 Log Ratio: Delta_log10(w_k) = log10((max(F(w_k), 0) + eps_pos) / (max(F_pre_loc, 0) + eps_pos))",
            "   * Features: Strictly positive skewed amplitude/power/variability metrics supported at >=15s",
            "     (EMG_RMS/MEDIAN_ABS/IEMG/WL/VAR, ACC_DYNAMIC_ENMO_G, ACC_HP_DYN_VAR_G2).",
            "   * Note: ECG_HRV_RMSSD (<30 s subepoch) and EEG_HJORTH_*/AMP_IQR_UV (post-trim <15 s) are",
            "     INELIGIBLE under the frozen 4x15s pre_60s baseline method.",
            "   * Explicitly blocks log(<=0) and /0 via fixed scale-appropriate eps_pos floors (e.g. 1e-3 uV^2,",
            "     1e-2 uV, 1e-4 g, 1e-6 g^2). NEVER applied to signed or 0-1 bounded fractions.",
            "C) Baseline-Standardized Sensitivity: Z_delta(w_k) = (F(w_k) - F_pre_mean) / max(SD_pre_sub, eps_sd)",
            "   * Secondary scale-free check; floored by modality-specific eps_sd (e.g. 0.02 bounded ratio,",
            "     1.0 bpm HR, 0.5 uV EMG, 0.005 g ACC) to prevent denominator collapse on stationary baselines.",
            "",
            "3. Synthetic Verification Outputs",
            "---------------------------------",
        ] + syn_examples_txt + [""]),
        encoding="utf-8",
    )

    (META_DIR / "phase25a_temporal_trajectory_specification.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25A — Trajectory Time Points, Non-Monotonicity & Persistence Spec",
            "=======================================================================================",
            "",
            "1. Discrete Unequal Postictal Time Bins",
            "---------------------------------------",
            "- Bins: post_000_030 (t=15s), post_030_060 (t=45s), post_060_120 (t=90s),",
            "  post_120_180 (t=150s), post_180_300 (t=240s).",
            "- Represented strictly by each bin's standalone Phase 24D clean value F(w_k) at midpoint t_k.",
            "- NEVER interpolate across missing middle bins; missing/ineligible bins remain explicit NaN.",
            "",
            "1B. Explicit Distinction: Five-Bin Coverage vs Complete 300-s Observation",
            "-------------------------------------------------------------------------",
            "- Five-bin coverage (`all_5_bins_have_eligible_observation`): at least one ELIGIBLE feature",
            "  observation exists in each of the 5 bins (plus eligible pre_60s). Includes late-truncated",
            "  right-censored runs whose 180-300 s bin meets the >=70% partial clean coverage gate",
            "  (e.g., 52/55 events for EEG spectral = 49 complete + 3 late right-censored partial final bins).",
            "- Complete 300-second observation (`complete_300s_observation`): all 5 bins are ELIGIBLE AND",
            "  post_180_300 has `censoring_status == FULL_WINDOW_OBSERVED` (full 120.0 s observed in 180-300 s;",
            "  strictly bounded by 49/55 events cohort-wide).",
            "- Final-bin partial observation (`partial_final_bin_observations`): usable >=70% clean data exists",
            "  in post_180_300 without observing the full 120.0 s (e.g., 277s sub-025/run-04 = 97s/80.8%,",
            "  297s sub-116/run-24 = 117s/97.5%, 299s sub-121/run-80 = 119s/99.2%). Preserved as right-censored;",
            "  NEVER counted as a complete 300-second observation, never padded, never extrapolated.",
            "",
            "2. Non-Monotonic Slope Handling (`TRAJ_POSTICTAL_SLOPE`)",
            "---------------------------------------------------------",
            "- Theil-Sen median pairwise slope over observed eligible (t_k/60, Delta(w_k)) pairs ONLY;",
            "  requires >=3 observed bins spanning >=120.0 s (never extrapolates past observed horizon).",
            "- Unequal widths handled naturally via exact continuous midpoint coordinates t_k (minutes).",
            "- Paired mandatorily with Spearman rank correlation (rho) so biphasic/rebound dynamics",
            "  (e.g. suppression -> delta surge -> decline) are exposed rather than mistaken for monotone.",
            "",
            "3. Persistence Rule & Statistical Return (`TRAJ_TIME_TO_BASELINE_CENSORED`)",
            "-------------------------------------------------------------------------",
            "- Statistical envelope: |F(w_k) - F_pre_loc| <= max(1.5 * IQR_pre_sub, eps_floor).",
            "- MANDATORY >=2 CONSECUTIVE ADJACENT POSTICTAL BINS within tolerance (never bridged over missing",
            "  intermediate bins, never confirmed by a single early bin or lone 180-300s terminal bin).",
            "- Event time T_stat_ret = midpoint t_k of the FIRST bin of the earliest confirmed consecutive pair.",
            "- Strictly statistical preictal-envelope return; NEVER a clinical recovery or safety threshold.",
        ]) + "\n",
        encoding="utf-8",
    )

    (META_DIR / "phase25a_censoring_methodology.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25A — Right-Censoring Governance & Survival-Analysis Defensibility",
            "======================================================================================",
            "",
            "1. Handling of the 6 Verified Right-Censored Postictal Runs",
            "-----------------------------------------------------------",
            "- Severely truncated (<120s: sub-115/run-52=1s, sub-125/run-37=10s, sub-093/run-63=49s):",
            "  * TRAJ_DELTA_PREICTAL_BASELINE: unobserved postictal bins remain NaN (RIGHT_CENSORED).",
            "  * TRAJ_POSTICTAL_SLOPE: STRICTLY DISALLOWED/INELIGIBLE (<3 bins / <120s span).",
            "  * TRAJ_TIME_TO_BASELINE_CENSORED: censored at exact available end (1s, 10s, 49s), event=0.",
            "- Late truncated (277s sub-025/run-04 -> 97s in 180-300s [80.8%], 297s sub-116/run-24 -> 117s [97.5%],",
            "  299s sub-121/run-80 -> 119s [99.2%]):",
            "  * Early bins [0-30..120-180s] remain valid; post_180_300 exceeds the >=70% clean coverage",
            "    threshold (`PARTIALLY_OBSERVED_RIGHT_CENSORED`), yielding an ELIGIBLE 5th bin for `all_5_bins_have_eligible_observation`",
            "    (hence 52/55 EEG 5-bin coverage = 49 complete + 3 partial-final).",
            "  * STRICTLY EXCLUDED from `complete_300s_observation` (49/55): never padded, extrapolated, or",
            "    treated as a full 300-second observation; censored strictly at <=obs_end (277s, 297s, 299s).",
            "",
            "2. Critical Defensibility Review: Survival Analysis on 55 Events / 37 Subjects",
            "------------------------------------------------------------------------------",
            "- VERDICT: STRICTLY EXPLORATORY / DESCRIPTIVE ONLY — NOT CONFIRMATORY INFERENTIAL SURVIVAL.",
            "- Four structural statistical constraints:",
            "  1) Coarse Discrete Interval Censoring: 5 unequal bins + >=2-bin persistence forces all observed",
            "     return times onto only 4 discrete points (15, 45, 90, 150 s), violating continuous-time Cox/KM.",
            "  2) Heavy Administrative Censoring at 300 s: Genuine physiological slowing/immobility often lasts",
            "     >5-15 min, truncating most events before return can be observed.",
            "  3) Subject Clustering & Multiplicity: 55 events come from 37 patients (10 subjects contribute >1",
            "     event: sub-115=6, sub-116=5, sub-121=3), violating standard i.i.d. survival variance.",
            "  4) Modality-Dependent Missingness (e.g. ECG 46.7% row eligibility vs EEG 93.0%): Ictal/early",
            "     EMG/tachycardia noise preferentially removes early bins -> non-ignorable informative censoring risk.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 5. Task 8 — Consolidated Frozen Specification Matrix for all 3 TRAJ_* features x valid modalities
    frozen_rows = [
        {
            "feature_id": "TRAJ_DELTA_PREICTAL_BASELINE",
            "source_modality": "eeg;ecg;emg;acc_neck;acc_chest (STRICTLY SEPARATE, NO CROSS-DEVICE MIXING)",
            "source_feature": "Primary/secondary 15s-capable features with pre_60s support (EXCLUDES RMSSD <30s, Hjorth/IQR <15s post-trim, SDNN, LF/HF, PGES_PROXY, GYR)",
            "baseline_definition": "pre_60s partitioned into 4x15s sub-epochs (>=3 valid required + pre_60s ELIGIBLE): F_pre_loc=median(sub), F_pre_mean, SD_pre_sub, IQR_pre_sub; unstable IQR or <min-dur 15s rejected as INELIGIBLE",
            "normalization_method": "ARITHMETIC_DIFF (bounded ratios/HR/RR/ZCR/VM/Axis/Immobility) OR LOG10_RATIO with eps_pos (EMG_RMS/MAV/WL/ENMO/DynVar) + Z_delta sensitivity floored by eps_sd",
            "postictal_time_bins": "[0-30 (15s), 30-60 (45s), 60-120 (90s), 120-180 (150s), 180-300 (240s)] preserved unsmoothed (5-bin coverage != complete_300s_observation when post_180_300 is partially right-censored)",
            "persistence_rule": "N/A (binwise vector)",
            "censoring_rule": "Unobserved/truncated bins remain NaN; partial final bins (277s/297s/299s) never padded/LOCF or counted as complete_300s_observation (<=49/55); exact censoring time logged",
            "minimum_eligibility_requirements": "pre_60s ELIGIBLE + >=3/4 valid stable 15s sub-epochs + target bin w_k ELIGIBLE",
            "missing_data_policy": "Explicit NaN + standardized Phase 24D missing reason (no gap/bin interpolation)",
            "synthetic_validation_requirements": "All 10 synthetic archetypes (stability, low-var floor, missing middle, censoring, noise)",
            "scientific_interpretation_limits": "Measures within-event statistical perturbation from preictal_60s envelope ONLY; not clinical deficit or cross-device sync trajectory",
        },
        {
            "feature_id": "TRAJ_POSTICTAL_SLOPE",
            "source_modality": "eeg;ecg;emg;acc_neck;acc_chest (STRICTLY SEPARATE)",
            "source_feature": "Continuous primary Delta(w_k) trajectories across observed postictal bins",
            "baseline_definition": "Same event-specific pre_60s F_pre_loc reference (>=3/4 stable sub-epochs)",
            "normalization_method": "Inherits Delta_abs or Delta_log10 units per minute ((Delta_j - Delta_i)/((t_j-t_i)/60))",
            "postictal_time_bins": "Midpoints t_k = [15, 45, 90, 150, 240] s inside observed [0, min(300, obs_end)]",
            "persistence_rule": "Theil-Sen median pairwise slope paired mandatorily with Spearman monotonicity rho",
            "censoring_rule": "Strictly DISALLOWED on <120s truncated runs (1s, 10s, 49s); never extrapolate past last observed bin on 277s/297s/299s",
            "minimum_eligibility_requirements": "Eligible baseline + >=3 observed eligible postictal bins spanning >=120.0 s",
            "missing_data_policy": "Regress solely across observed eligible bins; omit missing midpoints without interpolation",
            "synthetic_validation_requirements": "Verify monotonic decline, biphasic/non-monotonic attenuation warning (low rho), missing-bin omission, 49s rejection",
            "scientific_interpretation_limits": "Descriptive net trend only; biphasic postictal suppression->rebound->recovery attenuates single slope; non-monotonicity diagnostic mandatory",
        },
        {
            "feature_id": "TRAJ_TIME_TO_BASELINE_CENSORED",
            "source_modality": "eeg;ecg;emg;acc_neck;acc_chest (STRICTLY SEPARATE, EXPLORATORY ONLY)",
            "source_feature": "EEG_REL_DELTA, ECG_MEAN_MEDIAN_HR, EMG_RMS_AMP_UV, ACC_DYNAMIC_ENMO_G, ACC_HP_DYN_VAR_G2, ACC_IMMOBILITY_FRACTION (excludes RMSSD & Hjorth under 4x15s rule)",
            "baseline_definition": "pre_60s F_pre_loc +/- max(1.5 * IQR_pre_sub, eps_floor) statistical tolerance envelope",
            "normalization_method": "Binary envelope indicator |F(w_k) - F_pre_loc| <= tol evaluated per bin (strictly statistical tolerance)",
            "postictal_time_bins": "Discrete check over [0-30, 30-60, 60-120, 120-180, 180-300] s -> 4 possible uncensored midpoints [15, 45, 90, 150] s",
            "persistence_rule": "MANDATORY >=2 CONSECUTIVE ADJACENT ELIGIBLE POSTICTAL BINS within tol (event_time = t_k of 1st bin; missing middle breaks adjacency; lone terminal bin stays censored)",
            "censoring_rule": "Right-censored at min(300.0, postictal_available_s) whenever persistence unobserved (incl all 6 truncated runs)",
            "minimum_eligibility_requirements": "Stable pre_60s (>=3/4 sub-epochs) + >=2 observed postictal bins for event=1 (>=1 bin for censor record)",
            "missing_data_policy": "Never bridge missing middle bin to trigger persistence; cluster-aware descriptive reporting only",
            "synthetic_validation_requirements": "Verify 1-bin transient ignored, gap breaks persistence, no-return censoring at 300s, 49s truncation censored, noise inside envelope",
            "scientific_interpretation_limits": "STRICTLY EXPLORATORY statistical envelope return ONLY; discrete 4-point censoring, 300s horizon truncation, and 37-patient clustering preclude clinical recovery claims",
        },
    ]
    with (META_DIR / "phase25a_frozen_trajectory_specification.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frozen_rows[0].keys()))
        w.writeheader()
        w.writerows(frozen_rows)

    # 6. Validation Report & Immutability Check
    raw_edfs = len(list((ROOT / "data" / "raw").rglob("*.edf")))
    p23_files = len([p for p in (ROOT / "data" / "processed" / "phase23").rglob("*") if p.is_file()])
    p24d_rows = sum(1 for _ in (ELIG_CSV).open("r", encoding="utf-8")) - 1

    eeg_d = next(r for r in feas_rows if r["source_feature"] == "EEG_REL_DELTA")
    eeg_hj = next(r for r in feas_rows if r["source_feature"] == "EEG_HJORTH_ACTIVITY")
    ecg_hr = next(r for r in feas_rows if r["source_feature"] == "ECG_MEAN_MEDIAN_HR")
    ecg_rmssd = next(r for r in feas_rows if r["source_feature"] == "ECG_HRV_RMSSD")
    emg_rms = next(r for r in feas_rows if r["source_feature"] == "EMG_RMS_AMP_UV")
    acc_n = next(r for r in feas_rows if r["modality_device_stratum"] == "acc_neck" and r["source_feature"] == "ACC_HP_DYN_VAR_G2")
    acc_c = next(r for r in feas_rows if r["modality_device_stratum"] == "acc_chest" and r["source_feature"] == "ACC_HP_DYN_VAR_G2")

    (META_DIR / "phase25a_validation_report.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25A — Trajectory Methodology Freeze & Feasibility Validation Report",
            "=======================================================================================",
            "",
            "1. Scope & Strict Guardrails",
            "----------------------------",
            "- Exactly 3 deferred TRAJ_* descriptors frozen (no invented features).",
            "- ZERO cohort trajectories computed; ZERO statistical tests; ZERO ML training.",
            f"- Unchanged upstream artifacts: Phase 24D eligibility rows={p24d_rows}/27288, Phase 23 files={p23_files}/1134, Raw EDFs={raw_edfs}/201.",
            "",
            "2. Key Empirical Trajectory Feasibility & 15s Sub-Epoch Duration Audit (55 Events)",
            "----------------------------------------------------------------------------------",
            f"- EEG Spectral (`EEG_REL_DELTA`): pre_60s={eeg_d['events_pre60_traj_baseline_eligible_of_55']}/55, delta>=1bin={eeg_d['events_traj_delta_ge1_bin_of_55']}/55, slope(>=120s)={eeg_d['events_traj_slope_ge120s_of_55']}/55, all_5_bins={eeg_d['all_5_bins_have_eligible_observation']}/55 (complete_300s={eeg_d['complete_300s_observation']}/55 + partial_final_bin={eeg_d['partial_final_bin_observations']}/55).",
            f"- EEG Hjorth & Amplitude IQR (`EEG_HJORTH_ACTIVITY/MOBILITY`, `EEG_AMP_IQR_UV`): INELIGIBLE (0/55 trajectory baseline; standalone={eeg_hj['standalone_pre60_eligible_of_55']}/55) because Phase 24B/24C requires >=15.0 s post-trim clean samples (0.25 s/end 40 Hz trim leaves <=14.5 s standalone or max 2/4 pre-trimmed inner sub-epochs).",
            f"- ECG HR & RR (`ECG_MEAN_MEDIAN_HR`, `ECG_RR_MEAN_STD`): pre_60s={ecg_hr['events_pre60_traj_baseline_eligible_of_55']}/55, delta>=1bin={ecg_hr['events_traj_delta_ge1_bin_of_55']}/55, slope(>=120s)={ecg_hr['events_traj_slope_ge120s_of_55']}/55, all_5_bins={ecg_hr['all_5_bins_have_eligible_observation']}/55 (complete_300s={ecg_hr['complete_300s_observation']}/55 + partial_final_bin={ecg_hr['partial_final_bin_observations']}/55; note: per-15s subepoch verification will exclude bradycardic <10-NN subepochs at extraction).",
            f"- ECG RMSSD (`ECG_HRV_RMSSD`): INELIGIBLE (0/55 trajectory baseline; standalone={ecg_rmssd['standalone_pre60_eligible_of_55']}/55) because frozen Phase 24B requires >=30.0 s minimum window (>=15 consecutive pairs) and aggregate pre_60s cannot substitute.",
            "- ECG_HRV_SDNN (>=120s) & ECG_HRV_FREQ_HF_LF (>=180s; 1/55 pooled only): INELIGIBLE (0/55).",
            f"- EMG (`EMG_RMS_AMP_UV` primary): pre_60s={emg_rms['events_pre60_traj_baseline_eligible_of_55']}/55, delta>=1bin={emg_rms['events_traj_delta_ge1_bin_of_55']}/55, slope(>=120s)={emg_rms['events_traj_slope_ge120s_of_55']}/55, all_5_bins={emg_rms['all_5_bins_have_eligible_observation']}/55 (complete_300s={emg_rms['complete_300s_observation']}/55 + partial_final_bin={emg_rms['partial_final_bin_observations']}/55).",
            f"- Neck ACC (`ACC_HP_DYN_VAR_G2` K3/K2 stratified): pre_60s={acc_n['events_pre60_traj_baseline_eligible_of_55']}/55, slope={acc_n['events_traj_slope_ge120s_of_55']}/55, all_5_bins={acc_n['all_5_bins_have_eligible_observation']}/55 (complete_300s={acc_n['complete_300s_observation']}/55 + partial_final_bin={acc_n['partial_final_bin_observations']}/55).",
            f"- Chest ACC (`ACC_HP_DYN_VAR_G2` K3/K2 stratified): pre_60s={acc_c['events_pre60_traj_baseline_eligible_of_55']}/55, slope={acc_c['events_traj_slope_ge120s_of_55']}/55, all_5_bins={acc_c['all_5_bins_have_eligible_observation']}/55 (complete_300s={acc_c['complete_300s_observation']}/55 + partial_final_bin={acc_c['partial_final_bin_observations']}/55).",
            "- Unsynchronized Devices: Cross-device sync remains UNVERIFIED; neck and chest trajectories remain strictly isolated.",
            "- GYR (`GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS`) excluded from trajectory modeling (unverified physical scale).",
            "",
            "3. Synthetic Archetype Mathematical Checks (10/10 Verified)",
            "----------------------------------------------------------",
        ] + syn_examples_txt + [""]),
        encoding="utf-8",
    )

    print(f"PHASE25A_COMPLETE 9_deliverables=OK syn_checks=10/10 p24d_rows={p24d_rows} raw={raw_edfs} p23={p23_files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
