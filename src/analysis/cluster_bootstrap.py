"""Phase 27C — Participant-Cluster Bootstrap Uncertainty Estimation Engine.

Implements the frozen Phase 26 & Phase 27A participant-cluster bootstrap:
- Sampling unit: participant_id (N_total = 37, ordered deterministically)
- Bootstrap replicates: B = 2,000
- RNG: numpy.random.Generator(numpy.random.PCG64(seed=20261212))
- Resampling: uniform draw of 37 participant IDs with replacement per replicate,
  retaining all eligible observations per drawn copy (multiplicity preserved).
- Confidence intervals: equal-tailed empirical 2.5th and 97.5th percentiles
  across valid replicates (requires >= 2 distinct eligible participants drawn and
  non-zero observed variance; omits CIs when N_p < 5, variance == 0, or Tier 4).

Strictly exploratory uncertainty quantification:
- ZERO hypothesis tests, ZERO p-values, ZERO multiple-testing corrections.
- ZERO modification of Phase 25B, Phase 26, Phase 27A, or Phase 27B files.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261212
N_TOTAL_PARTICIPANTS = 37
MIN_PARTICIPANTS_FOR_CI = 5
SMALL_CLUSTER_WARN_THRESHOLD = 25
MIN_DRAWN_UNIQUE_ELIGIBLE = 2
VARIANCE_FLOOR_EPS = 1e-12

EEG_SENSITIVITY_CHANNELS = ("BTEleft SD", "BTEright SD", "CROSStop SD")


def generate_participant_bootstrap_indices(
    participant_ids: list[str],
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate deterministic (B, N) participant cluster indices using PCG64."""
    ordered_pids = sorted(participant_ids)
    n_total = len(ordered_pids)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot_idx = rng.integers(0, n_total, size=(n_replicates, n_total), dtype=np.int64)

    coverage_rows: list[dict[str, Any]] = []
    for b in range(n_replicates):
        row = boot_idx[b]
        counts = np.bincount(row, minlength=n_total)
        n_unique = int(np.sum(counts > 0))
        max_mult = int(np.max(counts))
        repeated_pids = int(np.sum(counts >= 2))
        coverage_rows.append({
            "replicate_idx": b,
            "seed": seed,
            "n_total_participants": n_total,
            "total_drawn_slots": int(len(row)),
            "n_unique_participants_drawn": n_unique,
            "n_omitted_participants": n_total - n_unique,
            "n_repeated_participants": repeated_pids,
            "max_cluster_multiplicity": max_mult,
            "multiplicity_vector": ";".join(str(int(c)) for c in counts),
        })
    return boot_idx, coverage_rows


def _build_participant_estimand_vectors(
    tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    ordered_pids: list[str],
) -> list[dict[str, Any]]:
    """Build exact 37-element participant vectors S_p matching Phase 27B aggregation."""
    bl_rows = tables["bl"]
    dl_rows = tables["dl"]
    sl_rows = tables["sl"]
    ev_rows = tables["ev"]

    ev_complete_map = {r["event_id"]: (r["complete_300s_observation"] == "True") for r in ev_rows}
    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for p in evs_by_pid:
        evs_by_pid[p].sort()

    bl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        bl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in sl_rows:
        sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    estimands: list[dict[str, Any]] = []

    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        sk = (mod, fid)
        tier = tier_lookup[sk]
        is_excluded = sk in EXCLUDED_STRATA_KEYS

        # Vectors stored in exact ordered_pids alignment (NaN where ineligible)
        vec_bl = np.full(len(ordered_pids), np.nan, dtype=np.float64)
        vec_bins = {b: np.full(len(ordered_pids), np.nan, dtype=np.float64) for b in POSTICTAL_BINS}
        vec_bins_c300 = {b: np.full(len(ordered_pids), np.nan, dtype=np.float64) for b in POSTICTAL_BINS}
        vec_slope = np.full(len(ordered_pids), np.nan, dtype=np.float64)
        vec_slope_c300 = np.full(len(ordered_pids), np.nan, dtype=np.float64)

        ch_vec_bins = {
            ch: {b: np.full(len(ordered_pids), np.nan, dtype=np.float64) for b in POSTICTAL_BINS}
            for ch in EEG_SENSITIVITY_CHANNELS
        }
        ch_vec_slope = {ch: np.full(len(ordered_pids), np.nan, dtype=np.float64) for ch in EEG_SENSITIVITY_CHANNELS}

        ev_bl_cnt = 0
        ev_bin_cnt = {b: 0 for b in POSTICTAL_BINS}
        ev_bin_c300_cnt = {b: 0 for b in POSTICTAL_BINS}
        ev_sl_cnt = 0
        ev_sl_c300_cnt = 0

        if not is_excluded:
            for p_idx, pid in enumerate(ordered_pids):
                p_bl: list[float] = []
                p_sl: list[float] = []
                p_sl_c300: list[float] = []
                p_bins: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
                p_bins_c300: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
                p_ch_bins: dict[str, dict[str, list[float]]] = {
                    ch: {b: [] for b in POSTICTAL_BINS} for ch in EEG_SENSITIVITY_CHANNELS
                }
                p_ch_slope: dict[str, list[float]] = {ch: [] for ch in EEG_SENSITIVITY_CHANNELS}

                for ev_id in evs_by_pid[pid]:
                    bl_u = [u for u in bl_by_sk_ev[(mod, fid, ev_id)] if u["baseline_eligible"] == "True"]
                    if bl_u:
                        ev_bl_cnt += 1
                        p_bl.append(float(np.median([float(u["f_pre_loc"]) for u in bl_u])))

                    for b in POSTICTAL_BINS:
                        dl_u = [
                            u for u in dl_by_sk_ev_bin[(mod, fid, ev_id, b)]
                            if u["delta_eligibility_status"] == "ELIGIBLE"
                        ]
                        if dl_u:
                            ev_bin_cnt[b] += 1
                            dv = float(np.median([float(u["delta_value"]) for u in dl_u]))
                            p_bins[b].append(dv)
                            if ev_complete_map[ev_id]:
                                ev_bin_c300_cnt[b] += 1
                                p_bins_c300[b].append(dv)
                            if mod == "eeg":
                                for u in dl_u:
                                    ch_lbl = u["source_channel"]
                                    if ch_lbl in p_ch_bins:
                                        p_ch_bins[ch_lbl][b].append(float(u["delta_value"]))

                    sl_u = [u for u in sl_by_sk_ev[(mod, fid, ev_id)] if u["slope_status"] == "ELIGIBLE"]
                    if sl_u:
                        ev_sl_cnt += 1
                        sv = float(np.median([float(u["slope_per_min"]) for u in sl_u]))
                        p_sl.append(sv)
                        if ev_complete_map[ev_id]:
                            ev_sl_c300_cnt += 1
                            p_sl_c300.append(sv)
                        if mod == "eeg":
                            for u in sl_u:
                                ch_lbl = u["source_channel"]
                                if ch_lbl in p_ch_slope:
                                    p_ch_slope[ch_lbl].append(float(u["slope_per_min"]))

                if p_bl:
                    vec_bl[p_idx] = float(np.median(p_bl))
                for b in POSTICTAL_BINS:
                    if p_bins[b]:
                        vec_bins[b][p_idx] = float(np.median(p_bins[b]))
                    if p_bins_c300[b]:
                        vec_bins_c300[b][p_idx] = float(np.median(p_bins_c300[b]))
                if p_sl:
                    vec_slope[p_idx] = float(np.median(p_sl))
                if p_sl_c300:
                    vec_slope_c300[p_idx] = float(np.median(p_sl_c300))

                if mod == "eeg":
                    for ch in EEG_SENSITIVITY_CHANNELS:
                        for b in POSTICTAL_BINS:
                            if p_ch_bins[ch][b]:
                                ch_vec_bins[ch][b][p_idx] = float(np.median(p_ch_bins[ch][b]))
                        if p_ch_slope[ch]:
                            ch_vec_slope[ch][p_idx] = float(np.median(p_ch_slope[ch]))

        def _add_est(
            scope: str,
            wdesc: str,
            efamily: str,
            vec: np.ndarray,
            n_ev: int,
            emit_reps: bool,
        ) -> None:
            estimands.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": spec.normalization_mode,
                "aggregation_scope": scope,
                "window_or_descriptor": wdesc,
                "estimand_family": efamily,
                "is_excluded_tier4": is_excluded,
                "participant_vector": vec,
                "contributing_events": n_ev,
                "emit_replicates": emit_reps,
            })

        _add_est("PARTICIPANT_EQUAL_WEIGHT", "baseline_f_loc", "BASELINE_LOCATION", vec_bl, ev_bl_cnt, False)
        for b in POSTICTAL_BINS:
            _add_est("PARTICIPANT_EQUAL_WEIGHT", b, "TRAJECTORY_DELTA", vec_bins[b], ev_bin_cnt[b], not is_excluded)
        _add_est("PARTICIPANT_EQUAL_WEIGHT", "slope_per_min", "THEIL_SEN_SLOPE", vec_slope, ev_sl_cnt, not is_excluded)

        # Sensitivity scopes for active (non-Tier-4) strata
        if not is_excluded:
            _add_est(
                "COMPLETE_300S_SENSITIVITY",
                "post_180_300",
                "TRAJECTORY_DELTA_COMPLETE_300S",
                vec_bins_c300["post_180_300"],
                ev_bin_c300_cnt["post_180_300"],
                True,
            )
            _add_est(
                "COMPLETE_300S_SENSITIVITY",
                "slope_per_min",
                "THEIL_SEN_SLOPE_COMPLETE_300S",
                vec_slope_c300,
                ev_sl_c300_cnt,
                True,
            )
            if mod == "eeg":
                for ch in EEG_SENSITIVITY_CHANNELS:
                    scope_lbl = f"SEN06_CH_{ch.replace(' ', '_')}"
                    for b in POSTICTAL_BINS:
                        _add_est(scope_lbl, b, "SEN06_TRAJECTORY_DELTA", ch_vec_bins[ch][b], 0, True)
                    _add_est(scope_lbl, "slope_per_min", "SEN06_THEIL_SEN_SLOPE", ch_vec_slope[ch], 0, True)

    return estimands


def _evaluate_single_estimand(
    est: dict[str, Any],
    boot_idx: np.ndarray,
    multiplicity_matrix: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one estimand across all B bootstrap cluster draws."""
    vec: np.ndarray = est["participant_vector"]
    elig_mask = np.isfinite(vec)
    obs_vals = vec[elig_mask]
    n_p = int(obs_vals.size)
    n_reps = int(boot_idx.shape[0])

    is_excluded = bool(est["is_excluded_tier4"])
    obs_med = float(np.median(obs_vals)) if n_p > 0 else float("nan")
    obs_mean = float(np.mean(obs_vals)) if n_p > 0 else float("nan")
    obs_sd = float(np.std(obs_vals, ddof=1)) if n_p >= 2 else float("nan")
    obs_iqr = float(np.percentile(obs_vals, 75) - np.percentile(obs_vals, 25)) if n_p > 0 else float("nan")
    obs_span = float(np.ptp(obs_vals)) if n_p > 0 else float("nan")

    # Classify structural omission vs evaluable variance
    zero_var = (n_p >= 2) and (obs_span <= VARIANCE_FLOOR_EPS or (math.isfinite(obs_sd) and obs_sd <= VARIANCE_FLOOR_EPS))
    too_sparse = (not is_excluded) and (n_p < MIN_PARTICIPANTS_FOR_CI)
    small_cluster_warn = (not is_excluded) and (MIN_PARTICIPANTS_FOR_CI <= n_p < SMALL_CLUSTER_WARN_THRESHOLD)

    if is_excluded:
        omission_reason = "TIER_4_EXCLUDED_BY_PHASE25A_26"
    elif n_p == 0:
        omission_reason = "NO_ELIGIBLE_PARTICIPANTS"
    elif zero_var:
        omission_reason = "ZERO_VARIANCE_FLAT_FLOOR_OR_CEILING"
    elif too_sparse:
        omission_reason = "INSUFFICIENT_OBSERVED_SUPPORT_NP_LT_5"
    else:
        omission_reason = "NONE"

    # Compute exact replicate availability regardless of sparsity (unless Tier 4)
    n_unique_elig_b = np.sum(multiplicity_matrix[:, elig_mask] > 0, axis=1)
    sampled_vals = vec[boot_idx]
    n_copies_elig_b = np.sum(np.isfinite(sampled_vals), axis=1)

    drawn_ok_mask = (n_unique_elig_b >= MIN_DRAWN_UNIQUE_ELIGIBLE) & (n_copies_elig_b >= MIN_DRAWN_UNIQUE_ELIGIBLE)
    boot_meds = np.full(n_reps, np.nan, dtype=np.float64)
    boot_means = np.full(n_reps, np.nan, dtype=np.float64)

    if (not is_excluded) and np.any(drawn_ok_mask):
        sub_mat = sampled_vals[drawn_ok_mask]
        boot_meds[drawn_ok_mask] = np.nanmedian(sub_mat, axis=1)
        boot_means[drawn_ok_mask] = np.nanmean(sub_mat, axis=1)

    # Strict validity mask for confidence-interval construction
    if is_excluded or zero_var or too_sparse:
        valid_ci_mask = np.zeros(n_reps, dtype=bool)
    else:
        valid_ci_mask = drawn_ok_mask & np.isfinite(boot_meds) & np.isfinite(boot_means)

    n_valid = int(np.sum(valid_ci_mask))
    n_invalid = n_reps - n_valid
    n_degen_draw = int(np.sum(~drawn_ok_mask))
    n_unique_lt1 = int(np.sum(n_unique_elig_b == 0))
    n_unique_eq1 = int(np.sum(n_unique_elig_b == 1))

    if omission_reason == "TIER_4_EXCLUDED_BY_PHASE25A_26":
        ci_status = "EXCLUDED_TIER4_NO_ANALYSIS_PRESERVE_NAN"
    elif omission_reason == "ZERO_VARIANCE_FLAT_FLOOR_OR_CEILING":
        ci_status = "UNDEFINED_ZERO_VARIANCE_FLOOR_OR_CEILING"
    elif omission_reason == "INSUFFICIENT_OBSERVED_SUPPORT_NP_LT_5":
        ci_status = "DESCRIPTIVE_TOO_SPARSE_FOR_BOOTSTRAP"
    elif n_valid < 2:
        ci_status = "OMITTED_INSUFFICIENT_VALID_REPLICATES"
    elif small_cluster_warn:
        ci_status = "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN"
    else:
        ci_status = "VALID"

    if ci_status in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN"):
        v_meds = boot_meds[valid_ci_mask]
        v_means = boot_means[valid_ci_mask]
        med_ci_low, med_ci_high = (float(x) for x in np.percentile(v_meds, [2.5, 97.5]))
        mean_ci_low, mean_ci_high = (float(x) for x in np.percentile(v_means, [2.5, 97.5]))
        med_boot_mean = float(np.mean(v_meds))
        med_boot_se = float(np.std(v_meds, ddof=1))
        med_boot_bias = med_boot_mean - obs_med
        med_ci_width = med_ci_high - med_ci_low
        mean_ci_width = mean_ci_high - mean_ci_low
        med_crosses_zero = bool(med_ci_low <= 0.0 <= med_ci_high)
    else:
        med_ci_low = med_ci_high = mean_ci_low = mean_ci_high = float("nan")
        med_boot_mean = med_boot_se = med_boot_bias = med_ci_width = mean_ci_width = float("nan")
        med_crosses_zero = False

    est_row = {
        "modality_device_stratum": est["modality_device_stratum"],
        "source_feature": est["source_feature"],
        "outcome_tier": est["outcome_tier"],
        "normalization_mode": est["normalization_mode"],
        "aggregation_scope": est["aggregation_scope"],
        "window_or_descriptor": est["window_or_descriptor"],
        "estimand_family": est["estimand_family"],
        "eligible_participants": n_p,
        "missing_participants_of_37": N_TOTAL_PARTICIPANTS - n_p,
        "contributing_events": est["contributing_events"],
        "observed_participant_median": fmt_val(obs_med),
        "observed_participant_iqr": fmt_val(obs_iqr),
        "observed_participant_mean": fmt_val(obs_mean),
        "observed_participant_sd": fmt_val(obs_sd),
        "bootstrap_replicates_total": n_reps,
        "valid_replicates": n_valid,
        "invalid_replicates": n_invalid,
        "invalid_replicate_pct": fmt_val(100.0 * n_invalid / n_reps, 6),
        "degenerate_draw_replicates_np_lt_2": n_degen_draw,
        "median_ci95_low": fmt_val(med_ci_low),
        "median_ci95_high": fmt_val(med_ci_high),
        "median_ci95_width": fmt_val(med_ci_width),
        "median_boot_se": fmt_val(med_boot_se),
        "median_boot_bias": fmt_val(med_boot_bias),
        "median_ci_crosses_zero": str(med_crosses_zero) if math.isfinite(med_ci_low) else "NA",
        "mean_ci95_low": fmt_val(mean_ci_low),
        "mean_ci95_high": fmt_val(mean_ci_high),
        "mean_ci95_width": fmt_val(mean_ci_width),
        "small_cluster_warning_np_lt_25": str(small_cluster_warn),
        "bootstrap_ci_status": ci_status,
        "omission_or_failure_reason": omission_reason,
        "cross_device_sync_status": "UNVERIFIED",
    }

    val_row = {
        "modality_device_stratum": est["modality_device_stratum"],
        "source_feature": est["source_feature"],
        "outcome_tier": est["outcome_tier"],
        "aggregation_scope": est["aggregation_scope"],
        "window_or_descriptor": est["window_or_descriptor"],
        "eligible_participants": n_p,
        "observed_variance_is_zero": str(zero_var),
        "total_replicates": n_reps,
        "valid_replicates": n_valid,
        "invalid_replicates": n_invalid,
        "invalid_replicate_pct": fmt_val(100.0 * n_invalid / n_reps, 6),
        "draw_zero_eligible_replicates": n_unique_lt1,
        "draw_one_eligible_replicates": n_unique_eq1,
        "mean_drawn_unique_eligible": fmt_val(float(np.mean(n_unique_elig_b)), 5),
        "min_drawn_unique_eligible": int(np.min(n_unique_elig_b)),
        "max_drawn_unique_eligible": int(np.max(n_unique_elig_b)),
        "mean_drawn_eligible_copies": fmt_val(float(np.mean(n_copies_elig_b)), 5),
        "bootstrap_ci_status": ci_status,
        "omission_or_failure_reason": omission_reason,
    }

    rep_rows: list[dict[str, Any]] = []
    if est["emit_replicates"]:
        for b in range(n_reps):
            is_v = bool(valid_ci_mask[b])
            if is_v:
                fail_r = "NONE"
            elif omission_reason != "NONE":
                fail_r = omission_reason
            else:
                fail_r = "DRAWN_UNIQUE_ELIGIBLE_LT_2"
            rep_rows.append({
                "replicate_idx": b,
                "modality_device_stratum": est["modality_device_stratum"],
                "source_feature": est["source_feature"],
                "aggregation_scope": est["aggregation_scope"],
                "window_or_descriptor": est["window_or_descriptor"],
                "n_unique_eligible_drawn": int(n_unique_elig_b[b]),
                "n_eligible_copies_drawn": int(n_copies_elig_b[b]),
                "boot_cohort_median": fmt_val(float(boot_meds[b])) if bool(drawn_ok_mask[b]) else "NaN",
                "boot_cohort_mean": fmt_val(float(boot_means[b])) if bool(drawn_ok_mask[b]) else "NaN",
                "is_valid_for_ci": str(is_v),
                "invalid_reason": fail_r,
            })

    return est_row, val_row, rep_rows


def run_participant_cluster_bootstrap(
    tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    include_replicates: bool = True,
) -> dict[str, Any]:
    """Execute deterministic participant-cluster bootstrap across all Phase 27B estimands."""
    ordered_pids = sorted({r["participant_id"] for r in tables["bl"]})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, found {len(ordered_pids)}")

    boot_idx, coverage_rows = generate_participant_bootstrap_indices(
        ordered_pids,
        n_replicates=n_replicates,
        seed=seed,
    )

    # Precompute (B, 37) participant multiplicity matrix for fast degenerate-draw counting
    n_total = len(ordered_pids)
    multiplicity_matrix = np.zeros((n_replicates, n_total), dtype=np.int16)
    for b in range(n_replicates):
        multiplicity_matrix[b] = np.bincount(boot_idx[b], minlength=n_total)

    estimands = _build_participant_estimand_vectors(tables, tier_lookup, ordered_pids)

    estimate_rows: list[dict[str, Any]] = []
    validity_rows: list[dict[str, Any]] = []
    replicate_rows: list[dict[str, Any]] = []

    for est in estimands:
        e_row, v_row, r_rows = _evaluate_single_estimand(est, boot_idx, multiplicity_matrix)
        estimate_rows.append(e_row)
        validity_rows.append(v_row)
        if include_replicates and r_rows:
            replicate_rows.extend(r_rows)

    return {
        "ordered_pids": ordered_pids,
        "boot_idx": boot_idx,
        "multiplicity_matrix": multiplicity_matrix,
        "estimate_rows": estimate_rows,
        "validity_rows": validity_rows,
        "replicate_rows": replicate_rows,
        "coverage_rows": coverage_rows,
    }
