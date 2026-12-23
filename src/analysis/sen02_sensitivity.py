"""Phase 28C — SEN_02: Exclude Partially Observed Final Bins Sensitivity Analysis.

Evaluates strictly registered SEN_02 (`Exclude Partially Observed Final Bins`):
Compares all observed trajectories (including partial final-bin events:
`sub-025_ses-01_run-04_ev01` [277s], `sub-116_ses-01_run-24_ev01` [297s],
`sub-121_ses-01_run-80_ev01` [299s]) against the same trajectories after
excluding ONLY those 3 registered partial-final-bin events across:
- `post_180_300` postictal delta
- `slope_per_min` Theil-Sen postictal slope
- 5-bin trajectory event & participant availability (`all_5_bins` -> `complete_300s`)

Preserves Channel -> Event -> Participant (1/N_p) -> Cohort hierarchy, exact
variance-floor / sparsity / Tier-4 guards, deterministic B=2,000 PCG64 bootstrap
95% CIs, UNVERIFIED cross-device sync, zero p-values, and zero FDR changes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from src.analysis.cluster_bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    MIN_DRAWN_UNIQUE_ELIGIBLE,
    MIN_PARTICIPANTS_FOR_CI,
    N_TOTAL_PARTICIPANTS,
    SMALL_CLUSTER_WARN_THRESHOLD,
    VARIANCE_FLOOR_EPS,
    generate_participant_bootstrap_indices,
)
from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val, summarize_numeric
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

REGISTERED_PARTIAL_FINAL_EVENTS: tuple[tuple[str, str, float], ...] = (
    ("sub-025_ses-01_run-04_ev01", "sub-025", 277.0),
    ("sub-116_ses-01_run-24_ev01", "sub-116", 297.0),
    ("sub-121_ses-01_run-80_ev01", "sub-121", 299.0),
)
PARTIAL_EVENT_ID_SET = frozenset(eid for eid, _, _ in REGISTERED_PARTIAL_FINAL_EVENTS)

MODALITY_TITLES: dict[str, str] = {
    "eeg": "EEG Spectral Features (Tier 1 & Tier 2)",
    "ecg": "ECG Heart Rate & RR Features (Tier 1 & Tier 2)",
    "emg": "EMG Amplitude, ZCR & Median Frequency Features (Tier 1-3)",
    "acc_neck": "Neck Accelerometer Features (EEG SensorDot; Tier 1-3)",
    "acc_chest": "Chest Accelerometer Features (ECGEMG SensorDot; Tier 1-3)",
}


def _bootstrap_with_zero_var_guard(
    vec: np.ndarray,
    boot_idx: np.ndarray,
    multiplicity_matrix: np.ndarray,
) -> dict[str, Any]:
    """Compute B=2,000 PCG64 participant-cluster CIs with Phase 27C zero-var & sparsity rules."""
    elig_mask = np.isfinite(vec)
    obs_vals = vec[elig_mask]
    n_p = int(obs_vals.size)
    n_reps = int(boot_idx.shape[0])

    obs_med = float(np.median(obs_vals)) if n_p > 0 else float("nan")
    obs_mean = float(np.mean(obs_vals)) if n_p > 0 else float("nan")
    obs_sd = float(np.std(obs_vals, ddof=1)) if n_p >= 2 else float("nan")
    obs_span = float(np.ptp(obs_vals)) if n_p > 0 else float("nan")
    zero_var = (n_p >= 2) and (obs_span <= VARIANCE_FLOOR_EPS or (math.isfinite(obs_sd) and obs_sd <= VARIANCE_FLOOR_EPS))

    if n_p == 0 or zero_var or n_p < MIN_PARTICIPANTS_FOR_CI:
        status = (
            "UNDEFINED_ZERO_VARIANCE_FLOOR_OR_CEILING"
            if zero_var
            else ("DESCRIPTIVE_TOO_SPARSE_FOR_BOOTSTRAP" if 0 < n_p < MIN_PARTICIPANTS_FOR_CI else "NO_ELIGIBLE_PARTICIPANTS")
        )
        return {
            "eligible_participants": n_p,
            "obs_med": obs_med,
            "obs_mean": obs_mean,
            "med_ci_low": float("nan"),
            "med_ci_high": float("nan"),
            "mean_ci_low": float("nan"),
            "mean_ci_high": float("nan"),
            "boot_se": float("nan"),
            "valid_replicates": 0,
            "invalid_replicates": n_reps,
            "status": status,
        }

    n_unique_elig_b = np.sum(multiplicity_matrix[:, elig_mask] > 0, axis=1)
    sampled_vals = vec[boot_idx]
    n_copies_elig_b = np.sum(np.isfinite(sampled_vals), axis=1)
    drawn_ok_mask = (n_unique_elig_b >= MIN_DRAWN_UNIQUE_ELIGIBLE) & (n_copies_elig_b >= MIN_DRAWN_UNIQUE_ELIGIBLE)

    boot_meds = np.full(n_reps, np.nan, dtype=np.float64)
    boot_means = np.full(n_reps, np.nan, dtype=np.float64)
    if np.any(drawn_ok_mask):
        sub_mat = sampled_vals[drawn_ok_mask]
        boot_meds[drawn_ok_mask] = np.nanmedian(sub_mat, axis=1)
        boot_means[drawn_ok_mask] = np.nanmean(sub_mat, axis=1)

    valid_mask = drawn_ok_mask & np.isfinite(boot_meds) & np.isfinite(boot_means)
    n_valid = int(np.sum(valid_mask))
    v_meds = boot_meds[valid_mask]
    v_means = boot_means[valid_mask]
    m_lo, m_hi = (float(x) for x in np.percentile(v_meds, [2.5, 97.5]))
    mn_lo, mn_hi = (float(x) for x in np.percentile(v_means, [2.5, 97.5]))
    status = "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN" if n_p < SMALL_CLUSTER_WARN_THRESHOLD else "VALID"
    return {
        "eligible_participants": n_p,
        "obs_med": obs_med,
        "obs_mean": obs_mean,
        "med_ci_low": m_lo,
        "med_ci_high": m_hi,
        "mean_ci_low": mn_lo,
        "mean_ci_high": mn_hi,
        "boot_se": float(np.std(v_meds, ddof=1)),
        "valid_replicates": n_valid,
        "invalid_replicates": n_reps - n_valid,
        "status": status,
    }


def run_sen02_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27c_est_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Execute controlled SEN_02 sensitivity excluding only the 3 partial final-bin runs."""
    bl_rows = p25b_tables["bl"]
    dl_rows = p25b_tables["dl"]
    sl_rows = p25b_tables["sl"]
    ev_rows = p25b_tables["ev"]

    # Verify the exact 3 partial final bin events exist with expected durations & flags
    ev_by_id = {r["event_id"]: r for r in ev_rows}
    for eid, pid, exp_dur in REGISTERED_PARTIAL_FINAL_EVENTS:
        er = ev_by_id.get(eid)
        if not er:
            raise RuntimeError(f"Registered SEN_02 partial event missing: {eid}")
        if er["participant_id"] != pid or abs(float(er["postictal_available_s"]) - exp_dur) > 1e-6:
            raise RuntimeError(f"SEN_02 event metadata mismatch on {eid}")
        if er["partial_final_bin_observation"] != "True" or er["complete_300s_observation"] != "False":
            raise RuntimeError(f"SEN_02 censoring flag mismatch on {eid}")

    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, got {len(ordered_pids)}")

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for p in evs_by_pid:
        evs_by_pid[p].sort()

    boot_idx, _ = generate_participant_bootstrap_indices(
        ordered_pids, n_replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED
    )
    multiplicity_matrix = np.zeros((BOOTSTRAP_REPLICATES, N_TOTAL_PARTICIPANTS), dtype=np.int16)
    for b in range(BOOTSTRAP_REPLICATES):
        multiplicity_matrix[b] = np.bincount(boot_idx[b], minlength=N_TOTAL_PARTICIPANTS)

    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27c_est_rows
    }

    bl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        bl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in sl_rows:
        sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    avail_rows: list[dict[str, Any]] = []
    excl_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    attr_rows: list[dict[str, Any]] = []
    uncert_rows: list[dict[str, Any]] = []
    plot_items: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Participant attrition rows covering the 37 participants cleanly
    for pid in ordered_pids:
        pevs = evs_by_pid[pid]
        p_c300 = [eid for eid in pevs if ev_by_id[eid]["complete_300s_observation"] == "True"]
        p_pfb = [eid for eid in pevs if eid in PARTIAL_EVENT_ID_SET]
        p_sev = [eid for eid in pevs if ev_by_id[eid]["right_censoring_classification"] == "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"]
        n_non_sev_after = len(pevs) - len(p_sev) - len(p_pfb)
        if p_pfb and n_non_sev_after == 0:
            impact = "COMPLETE_PARTICIPANT_LOSS_FROM_BIN5_AND_SLOPE"
        elif p_pfb:
            impact = "PARTIAL_EVENT_LOSS_PARTICIPANT_RETAINED_VIA_OTHER_COMPLETE_EVENTS"
        elif p_sev and n_non_sev_after == 0:
            impact = "UNAFFECTED_BY_SEN02_ALREADY_EXCLUDED_LT_120S"
        else:
            impact = "UNAFFECTED_BY_SEN02"
        attr_rows.append({
            "participant_id": pid,
            "total_events": len(pevs),
            "complete_300s_events": len(p_c300),
            "registered_partial_final_bin_events": len(p_pfb),
            "severe_lt120s_events_untouched": len(p_sev),
            "partial_event_ids": ";".join(p_pfb) if p_pfb else "NONE",
            "partial_event_postictal_s": ";".join(ev_by_id[eid]["postictal_available_s"] for eid in p_pfb) if p_pfb else "NONE",
            "sen02_participant_impact": impact,
        })

    active_specs = [s for s in FROZEN_CANDIDATE_SPECS if (s.modality_device_stratum, s.source_feature) not in EXCLUDED_STRATA_KEYS]
    for spec in active_specs:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        tier = tier_lookup[(mod, fid)]
        p26_scope = "PRIMARY_SEN02_TIER1_OR_2" if tier in ("TIER_1_PRIMARY_EXPLORATORY", "TIER_2_SECONDARY_EXPLORATORY") else "DESCRIPTIVE_EXTENSION_TIER3_SPARSE"

        # Precompute 5-bin event eligibility & baseline-eligible event sets
        bl_ev_set: set[str] = set()
        fivebin_ev_avail: set[str] = set()
        fivebin_ev_excl: set[str] = set()
        for eid in ev_by_id:
            if any(u["baseline_eligible"] == "True" for u in bl_by_sk_ev[(mod, fid, eid)]):
                bl_ev_set.add(eid)
            all5 = all(
                any(u["delta_eligibility_status"] == "ELIGIBLE" for u in dl_by_sk_ev_bin[(mod, fid, eid, b)])
                for b in POSTICTAL_BINS
            )
            if all5:
                fivebin_ev_avail.add(eid)
                if eid not in PARTIAL_EVENT_ID_SET:
                    fivebin_ev_excl.add(eid)

        n_bl_ev = len(bl_ev_set)
        n5_av, n5_ex = len(fivebin_ev_avail), len(fivebin_ev_excl)
        p5_av = len({ev_by_id[eid]["participant_id"] for eid in fivebin_ev_avail})
        p5_ex = len({ev_by_id[eid]["participant_id"] for eid in fivebin_ev_excl})

        # Evaluate BOTH required descriptors: `post_180_300` and `slope_per_min`
        for target_desc in ("post_180_300", "slope_per_min"):
            vec_av = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            vec_ex = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            ev_av_set: set[str] = set()
            ev_ex_set: set[str] = set()
            ev_partial_dropped: list[str] = []

            for p_idx, pid in enumerate(ordered_pids):
                p_av: list[float] = []
                p_ex: list[float] = []
                for eid in evs_by_pid[pid]:
                    if target_desc == "post_180_300":
                        units = [u for u in dl_by_sk_ev_bin[(mod, fid, eid, "post_180_300")] if u["delta_eligibility_status"] == "ELIGIBLE"]
                        val = float(np.median([float(u["delta_value"]) for u in units])) if units else float("nan")
                    else:
                        units = [u for u in sl_by_sk_ev[(mod, fid, eid)] if u["slope_status"] == "ELIGIBLE"]
                        val = float(np.median([float(u["slope_per_min"]) for u in units])) if units else float("nan")
                    if math.isfinite(val):
                        p_av.append(val)
                        ev_av_set.add(eid)
                        if eid not in PARTIAL_EVENT_ID_SET:
                            p_ex.append(val)
                            ev_ex_set.add(eid)
                        else:
                            ev_partial_dropped.append(eid)
                if p_av:
                    vec_av[p_idx] = float(np.median(p_av))
                if p_ex:
                    vec_ex[p_idx] = float(np.median(p_ex))

            st_av = summarize_numeric([float(x) for x in vec_av if math.isfinite(float(x))])
            st_ex = summarize_numeric([float(x) for x in vec_ex if math.isfinite(float(x))])
            boot_av = _bootstrap_with_zero_var_guard(vec_av, boot_idx, multiplicity_matrix)
            boot_ex = _bootstrap_with_zero_var_guard(vec_ex, boot_idx, multiplicity_matrix)

            # Verify exact correspondence against Phase 27C ALL & COMPLETE_300S_SENSITIVITY
            ref_av = p27c_idx[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", target_desc)]
            ref_c3 = p27c_idx[(mod, fid, "COMPLETE_300S_SENSITIVITY", target_desc)]
            if int(ref_av["eligible_participants"]) != st_av["n"] or int(ref_c3["eligible_participants"]) != st_ex["n"]:
                raise RuntimeError(f"SEN_02 N_p mismatch vs Phase 27C for {(mod, fid, target_desc)}")
            if math.isfinite(st_av["median"]) and not math.isclose(float(ref_av["observed_participant_median"]), st_av["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_02 avail median mismatch vs Phase 27C for {(mod, fid, target_desc)}")
            if math.isfinite(st_ex["median"]) and not math.isclose(float(ref_c3["observed_participant_median"]), st_ex["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_02 excl median mismatch vs Phase 27C COMPLETE_300S for {(mod, fid, target_desc)}")

            avail_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen02_scope": p26_scope,
                "normalization_mode": spec.normalization_mode,
                "descriptor": target_desc,
                "baseline_eligible_events": n_bl_ev,
                "all_5_bins_events": n5_av,
                "all_5_bins_pct_of_baseline": fmt_val(100.0 * n5_av / n_bl_ev, 4) if n_bl_ev else "NaN",
                "all_5_bins_pct_of_55": fmt_val(100.0 * n5_av / 55.0, 4),
                "all_5_bins_participants": p5_av,
                "eligible_events": len(ev_av_set),
                "eligible_participants": st_av["n"],
                "participant_median": fmt_val(st_av["median"]),
                "q25": fmt_val(st_av["q25"]),
                "q75": fmt_val(st_av["q75"]),
                "iqr": fmt_val(st_av["iqr"]),
                "mean": fmt_val(st_av["mean"]),
                "sd": fmt_val(st_av["sd"]),
                "cross_device_sync_status": "UNVERIFIED",
            })
            excl_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen02_scope": p26_scope,
                "normalization_mode": spec.normalization_mode,
                "descriptor": target_desc,
                "baseline_eligible_events": n_bl_ev,
                "complete_300s_5bin_events": n5_ex,
                "complete_300s_5bin_pct_of_baseline": fmt_val(100.0 * n5_ex / n_bl_ev, 4) if n_bl_ev else "NaN",
                "complete_300s_5bin_pct_of_55": fmt_val(100.0 * n5_ex / 55.0, 4),
                "complete_300s_5bin_participants": p5_ex,
                "excluded_partial_events_count": len(ev_partial_dropped),
                "excluded_partial_event_ids": ";".join(sorted(ev_partial_dropped)) if ev_partial_dropped else "NONE",
                "eligible_events": len(ev_ex_set),
                "eligible_participants": st_ex["n"],
                "participant_median": fmt_val(st_ex["median"]),
                "q25": fmt_val(st_ex["q25"]),
                "q75": fmt_val(st_ex["q75"]),
                "iqr": fmt_val(st_ex["iqr"]),
                "mean": fmt_val(st_ex["mean"]),
                "sd": fmt_val(st_ex["sd"]),
                "cross_device_sync_status": "UNVERIFIED",
            })

            abs_shift = st_ex["median"] - st_av["median"]
            rel_shift = fmt_val(100.0 * abs_shift / abs(st_av["median"]), 4) if (math.isfinite(abs_shift) and abs(st_av["median"]) > 1e-4) else ("0" if st_av["median"] == st_ex["median"] == 0.0 else "NA_NEAR_ZERO_DENOM")
            comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen02_scope": p26_scope,
                "descriptor": target_desc,
                "avail_5bin_events": n5_av,
                "excl_partial_5bin_events": n5_ex,
                "avail_events": len(ev_av_set),
                "excl_partial_events": len(ev_ex_set),
                "partial_events_dropped": len(ev_partial_dropped),
                "avail_participants": st_av["n"],
                "excl_partial_participants": st_ex["n"],
                "participants_lost": st_av["n"] - st_ex["n"],
                "avail_participant_median": fmt_val(st_av["median"]),
                "excl_partial_participant_median": fmt_val(st_ex["median"]),
                "abs_shift_excl_minus_avail": fmt_val(abs_shift),
                "rel_pct_shift_vs_abs_avail": rel_shift,
                "avail_iqr": fmt_val(st_av["iqr"]),
                "excl_partial_iqr": fmt_val(st_ex["iqr"]),
                "matches_phase27c_complete_300s": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            for s_lbl, b_res, n_e in (
                ("ALL_OBSERVED", boot_av, len(ev_av_set)),
                ("EXCLUDING_PARTIAL_FINAL_BINS", boot_ex, len(ev_ex_set)),
            ):
                uncert_rows.append({
                    "modality_device_stratum": mod,
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "phase26_sen02_scope": p26_scope,
                    "descriptor": target_desc,
                    "analysis_subset": s_lbl,
                    "eligible_events": n_e,
                    "eligible_participants": b_res["eligible_participants"],
                    "observed_participant_median": fmt_val(b_res["obs_med"]),
                    "median_ci95_low": fmt_val(b_res["med_ci_low"]),
                    "median_ci95_high": fmt_val(b_res["med_ci_high"]),
                    "median_ci95_width": fmt_val(b_res["med_ci_high"] - b_res["med_ci_low"]) if math.isfinite(b_res["med_ci_low"]) else "NaN",
                    "boot_se": fmt_val(b_res["boot_se"]),
                    "bootstrap_replicates_total": BOOTSTRAP_REPLICATES,
                    "valid_replicates": b_res["valid_replicates"],
                    "invalid_replicates": b_res["invalid_replicates"],
                    "small_cluster_warning_np_lt_25": str(b_res["eligible_participants"] < SMALL_CLUSTER_WARN_THRESHOLD),
                    "bootstrap_ci_status": b_res["status"],
                })

            if target_desc in ("post_180_300", "slope_per_min"):
                plot_items[mod].append({
                    "feature": fid,
                    "tier": tier,
                    "descriptor": target_desc,
                    "av_med": st_av["median"],
                    "av_lo": boot_av["med_ci_low"],
                    "av_hi": boot_av["med_ci_high"],
                    "av_np": st_av["n"],
                    "av_ne": len(ev_av_set),
                    "ex_med": st_ex["median"],
                    "ex_lo": boot_ex["med_ci_low"],
                    "ex_hi": boot_ex["med_ci_high"],
                    "ex_np": st_ex["n"],
                    "ex_ne": len(ev_ex_set),
                    "ci_valid": boot_av["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN") and boot_ex["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN"),
                })

    return {
        "available_rows": avail_rows,
        "exclusion_rows": excl_rows,
        "comparison_rows": comp_rows,
        "attrition_rows": attr_rows,
        "uncertainty_rows": uncert_rows,
        "plot_items": dict(plot_items),
        "boot_idx": boot_idx,
    }


def render_sen02_modality_svg(mod: str, items: list[dict[str, Any]]) -> str:
    """Render standalone per-modality SVG comparing All-Observed vs Excluding-Partial-Final-Bin CIs."""
    features = []
    seen = set()
    for it in items:
        if it["feature"] not in seen:
            seen.add(it["feature"])
            features.append(it["feature"])

    by_fd = {(it["feature"], it["descriptor"]): it for it in items}
    row_h = 44
    top_pad, bot_pad = 78, 54
    w = 900
    h = top_pad + len(features) * row_h + bot_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_02 Partial Final-Bin Exclusion: {MODALITY_TITLES.get(mod, mod.upper())}</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">All observed vs excluding sub-025 (277s), sub-116 (297s), sub-121 (299s) | Participant median &amp; 95% PCG64 CI | sync=UNVERIFIED</text>',
        '<rect x="235" y="54" width="10" height="4" fill="#1d4ed8"/><text x="250" y="59" font-family="Arial, sans-serif" font-size="10" fill="#111827">All Observed</text>',
        '<rect x="345" y="54" width="10" height="4" fill="#dc2626"/><text x="360" y="59" font-family="Arial, sans-serif" font-size="10" fill="#111827">Excl Partial Final Bins</text>',
        '<text x="370" y="72" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#111827">post_180_300 Delta</text>',
        '<text x="720" y="72" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#111827">Theil-Sen Slope (/min)</text>',
    ]

    # Separate panel scaling per (panel, feature) would lose cross-panel alignment; normalize each feature row cleanly
    panels = [("post_180_300", 230, 510), ("slope_per_min", 575, 865)]
    for idx, feat in enumerate(features):
        yc = top_pad + idx * row_h + row_h * 0.5
        parts.append(f'<line x1="16" y1="{top_pad + idx*row_h:.1f}" x2="{w-16}" y2="{top_pad + idx*row_h:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="20" y="{yc+4:.1f}" font-family="Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#111827">{feat}</text>')

        for desc, x0, x1 in panels:
            it = by_fd[(feat, desc)]
            vals = [0.0]
            for k in ("av_med", "ex_med", "av_lo", "av_hi", "ex_lo", "ex_hi"):
                if math.isfinite(it[k]):
                    vals.append(it[k])
            lo_v, hi_v = min(vals), max(vals)
            sp = max(1e-6, hi_v - lo_v)
            lo_v -= 0.15 * sp
            hi_v += 0.15 * sp

            def px(v: float) -> float:
                return x0 + (v - lo_v) / (hi_v - lo_v) * (x1 - x0)

            z_x = px(0.0)
            parts.append(f'<line x1="{z_x:.1f}" y1="{yc-14:.1f}" x2="{z_x:.1f}" y2="{yc+14:.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
            if it["ci_valid"]:
                parts.append(f'<line x1="{px(it["av_lo"]):.1f}" y1="{yc-6:.1f}" x2="{px(it["av_hi"]):.1f}" y2="{yc-6:.1f}" stroke="#1d4ed8" stroke-width="2"/>')
                parts.append(f'<line x1="{px(it["ex_lo"]):.1f}" y1="{yc+6:.1f}" x2="{px(it["ex_hi"]):.1f}" y2="{yc+6:.1f}" stroke="#dc2626" stroke-width="2"/>')
            if math.isfinite(it["av_med"]):
                parts.append(f'<circle cx="{px(it["av_med"]):.1f}" cy="{yc-6:.1f}" r="3.8" fill="#1d4ed8"/>')
            if math.isfinite(it["ex_med"]):
                parts.append(f'<rect x="{px(it["ex_med"])-3.2:.1f}" y="{yc+6-3.2:.1f}" width="6.4" height="6.4" fill="#dc2626"/>')
            note = f'{it["av_ne"]}->{it["ex_ne"]} ev ({it["av_np"]}->{it["ex_np"]} Np)'
            parts.append(f'<text x="{x1+6}" y="{yc+4:.1f}" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{note}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h-14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Descriptive SEN_02 comparison (rows self-scaled with dashed 0 reference; sparse/zero-variance CIs omitted intentionally)</text>')
    parts.append("</svg>")
    return "\n".join(parts)
