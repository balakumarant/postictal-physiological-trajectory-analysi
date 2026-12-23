"""Phase 28B — SEN_08: Informative Artifact Missingness Sensitivity Analysis.

Evaluates strictly the three Phase 26 registered SEN_08 features:
1. `ecg/ECG_MEAN_MEDIAN_HR` (Tier 1 exploratory, bpm difference vs baseline)
2. `ecg/ECG_RR_MEAN_STD` (Tier 2 descriptive, ms difference vs baseline)
3. `emg/EMG_MEDIAN_FREQ_HZ` (Tier 3 sparse descriptive, Hz difference vs baseline)

Compares available-case trajectories against balanced complete-5-bin subsets under
the frozen participant-weighted hierarchy (`Event -> Participant (1/N_p) -> Cohort`)
and deterministic 2,000-replicate PCG64 participant-cluster bootstrap CIs (`N_p < 25`
flagged `VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN`). Zero p-values, zero FDR, zero imputation.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.analysis.cluster_bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    MIN_DRAWN_UNIQUE_ELIGIBLE,
    MIN_PARTICIPANTS_FOR_CI,
    N_TOTAL_PARTICIPANTS,
    SMALL_CLUSTER_WARN_THRESHOLD,
    generate_participant_bootstrap_indices,
)
from src.analysis.descriptive_stats import fmt_val, summarize_numeric
from src.features.trajectories import POSTICTAL_BINS

SEN08_FEATURES: tuple[tuple[str, str, str, str, int, int], ...] = (
    ("ecg", "ECG_MEAN_MEDIAN_HR", "TIER_1_PRIMARY_EXPLORATORY", "bpm", 20, 17),
    ("ecg", "ECG_RR_MEAN_STD", "TIER_2_SECONDARY_EXPLORATORY", "ms", 20, 17),
    ("emg", "EMG_MEDIAN_FREQ_HZ", "TIER_3_SPARSE_DESCRIPTIVE_ONLY", "Hz", 12, 11),
)

BIN_MIDPOINTS_S: dict[str, float] = {
    "post_000_030": 15.0,
    "post_030_060": 45.0,
    "post_060_120": 90.0,
    "post_120_180": 150.0,
    "post_180_300": 240.0,
}

BIN_DISPLAY: dict[str, str] = {
    "post_000_030": "0-30s",
    "post_030_060": "30-60s",
    "post_060_120": "60-120s",
    "post_120_180": "120-180s",
    "post_180_300": "180-300s",
}


def _categorize_missing_reason(reason: str) -> str:
    if not reason:
        return "UNKNOWN"
    if "CHANNEL_ABSENT" in reason or "MISSING_CHANNEL" in reason:
        return "CHANNEL_ABSENT"
    if "UNOBSERVED_RIGHT_CENSORED_WINDOW" in reason:
        return "RIGHT_CENSORED_WINDOW"
    if "BELOW_THERMAL_RMS_FLOOR" in reason:
        return "BELOW_NOISE_FLOOR"
    if "PRE60_INVALID_SIGNAL" in reason or "VALID_15S_SUBEPOCHS_LT_3" in reason or "IQR_PRE_SUB" in reason:
        return "PREICTAL_ARTIFACT_OR_UNSTABLE"
    if "SQI_FAILED" in reason or "COVERAGE_LT" in reason:
        return "POSTICTAL_ARTIFACT_OR_LOW_COVERAGE"
    return reason


def _bootstrap_vector(
    vec: np.ndarray,
    boot_idx: np.ndarray,
    multiplicity_matrix: np.ndarray,
) -> dict[str, Any]:
    """Evaluate 2,000-rep PCG64 participant-cluster percentiles on a 37-element vector."""
    elig_mask = np.isfinite(vec)
    obs_vals = vec[elig_mask]
    n_p = int(obs_vals.size)
    n_reps = int(boot_idx.shape[0])

    obs_med = float(np.median(obs_vals)) if n_p > 0 else float("nan")
    obs_mean = float(np.mean(obs_vals)) if n_p > 0 else float("nan")
    obs_iqr = float(np.percentile(obs_vals, 75) - np.percentile(obs_vals, 25)) if n_p > 0 else float("nan")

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
    n_invalid = n_reps - n_valid

    if n_p < MIN_PARTICIPANTS_FOR_CI or n_valid < 2:
        return {
            "eligible_participants": n_p,
            "valid_replicates": 0 if n_p < MIN_PARTICIPANTS_FOR_CI else n_valid,
            "invalid_replicates": n_reps if n_p < MIN_PARTICIPANTS_FOR_CI else n_invalid,
            "obs_med": obs_med,
            "obs_mean": obs_mean,
            "obs_iqr": obs_iqr,
            "med_ci_low": float("nan"),
            "med_ci_high": float("nan"),
            "mean_ci_low": float("nan"),
            "mean_ci_high": float("nan"),
            "boot_se": float("nan"),
            "status": "DESCRIPTIVE_TOO_SPARSE_FOR_BOOTSTRAP",
        }

    v_meds = boot_meds[valid_mask]
    v_means = boot_means[valid_mask]
    m_lo, m_hi = (float(x) for x in np.percentile(v_meds, [2.5, 97.5]))
    mn_lo, mn_hi = (float(x) for x in np.percentile(v_means, [2.5, 97.5]))
    status = "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN" if n_p < SMALL_CLUSTER_WARN_THRESHOLD else "VALID"
    return {
        "eligible_participants": n_p,
        "valid_replicates": n_valid,
        "invalid_replicates": n_invalid,
        "obs_med": obs_med,
        "obs_mean": obs_mean,
        "obs_iqr": obs_iqr,
        "med_ci_low": m_lo,
        "med_ci_high": m_hi,
        "mean_ci_low": mn_lo,
        "mean_ci_high": mn_hi,
        "boot_se": float(np.std(v_meds, ddof=1)),
        "status": status,
    }


def run_sen08_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    p27b_traj_rows: list[dict[str, str]],
    p27c_est_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Run SEN_08 available-case vs balanced 5-bin sensitivity across the 3 target features."""
    bl_rows = p25b_tables["bl"]
    dl_rows = p25b_tables["dl"]
    ev_rows = p25b_tables["ev"]

    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, got {len(ordered_pids)}")

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for pid in evs_by_pid:
        evs_by_pid[pid].sort()

    boot_idx, _ = generate_participant_bootstrap_indices(
        ordered_pids, n_replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED
    )
    multiplicity_matrix = np.zeros((BOOTSTRAP_REPLICATES, N_TOTAL_PARTICIPANTS), dtype=np.int16)
    for b in range(BOOTSTRAP_REPLICATES):
        multiplicity_matrix[b] = np.bincount(boot_idx[b], minlength=N_TOTAL_PARTICIPANTS)

    p27b_traj_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r
        for r in p27b_traj_rows
    }
    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27c_est_rows
    }

    avail_rows: list[dict[str, Any]] = []
    bal_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    attr_rows: list[dict[str, Any]] = []
    uncert_rows: list[dict[str, Any]] = []
    feature_plot_data: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for mod, fid, tier, unit_lbl, exp_bal_ev, exp_bal_pid in SEN08_FEATURES:
        # Index baseline & delta unit rows for this single feature
        bl_ev_ok = {
            r["event_id"]: (r["baseline_eligible"] == "True")
            for r in bl_rows
            if r["modality_device_stratum"] == mod and r["source_feature"] == fid
        }
        dl_by_ev_bin: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
        for r in dl_rows:
            if r["modality_device_stratum"] == mod and r["source_feature"] == fid:
                dl_by_ev_bin[r["event_id"]][r["bin_name"]] = r

        # Identify balanced complete-5-bin events dynamically and verify registered counts
        balanced_events: set[str] = {
            ev_id
            for ev_id, bmap in dl_by_ev_bin.items()
            if len(bmap) == len(POSTICTAL_BINS)
            and all(bmap[b]["delta_eligibility_status"] == "ELIGIBLE" for b in POSTICTAL_BINS)
        }
        balanced_pids = {
            pid for pid in ordered_pids if any(ev_id in balanced_events for ev_id in evs_by_pid[pid])
        }
        if len(balanced_events) != exp_bal_ev or len(balanced_pids) != exp_bal_pid:
            raise RuntimeError(
                f"SEN_08 verification mismatch for {mod}/{fid}: "
                f"expected ({exp_bal_ev} ev, {exp_bal_pid} pid), "
                f"found ({len(balanced_events)} ev, {len(balanced_pids)} pid)"
            )

        # Participant attrition table (one row per participant x feature = 37 rows)
        for pid in ordered_pids:
            pevs = evs_by_pid[pid]
            n_bl = sum(1 for eid in pevs if bl_ev_ok.get(eid, False))
            bin_ev_cnts = {
                b: sum(
                    1
                    for eid in pevs
                    if dl_by_ev_bin.get(eid, {}).get(b, {}).get("delta_eligibility_status") == "ELIGIBLE"
                )
                for b in POSTICTAL_BINS
            }
            n_bal = sum(1 for eid in pevs if eid in balanced_events)
            reason_counts: Counter[str] = Counter()
            for eid in pevs:
                if eid not in balanced_events:
                    for b in POSTICTAL_BINS:
                        dr = dl_by_ev_bin.get(eid, {}).get(b)
                        if dr and dr["delta_eligibility_status"] != "ELIGIBLE":
                            reason_counts[_categorize_missing_reason(dr["missing_bin_reason"] or dr["delta_eligibility_status"])] += 1

            if n_bal > 0:
                attr_status = "INCLUDED_BALANCED_5BIN"
            elif n_bl > 0 or any(bin_ev_cnts.values()):
                attr_status = "ATTRITED_INCOMPLETE_5BIN_ARTIFACT_OR_CENSORED"
            else:
                attr_status = "MISSING_OR_INELIGIBLE_BASELINE"

            attr_rows.append({
                "participant_id": pid,
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "total_participant_events": len(pevs),
                "baseline_eligible_events": n_bl,
                "w1_eligible_events": bin_ev_cnts["post_000_030"],
                "w2_eligible_events": bin_ev_cnts["post_030_060"],
                "w3_eligible_events": bin_ev_cnts["post_060_120"],
                "w4_eligible_events": bin_ev_cnts["post_120_180"],
                "w5_eligible_events": bin_ev_cnts["post_180_300"],
                "balanced_5bin_events": n_bal,
                "balanced_eligibility_status": attr_status,
                "attrition_missing_bin_reasons": "; ".join(f"{k}:{v}" for k, v in sorted(reason_counts.items())) if reason_counts else "NONE",
            })

        # Bin-by-bin Available-Case vs Balanced Complete-5-Bin Summaries & Cluster Bootstrap
        for b in POSTICTAL_BINS:
            vec_avail = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            vec_bal = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            n_ev_avail = 0
            n_ev_bal = 0
            inel_reasons: Counter[str] = Counter()

            for p_idx, pid in enumerate(ordered_pids):
                p_av_vals: list[float] = []
                p_bl_vals: list[float] = []
                for eid in evs_by_pid[pid]:
                    dr = dl_by_ev_bin.get(eid, {}).get(b)
                    if dr and dr["delta_eligibility_status"] == "ELIGIBLE":
                        dv = float(dr["delta_value"])
                        p_av_vals.append(dv)
                        n_ev_avail += 1
                        if eid in balanced_events:
                            p_bl_vals.append(dv)
                            n_ev_bal += 1
                    elif dr:
                        inel_reasons[_categorize_missing_reason(dr["missing_bin_reason"] or dr["delta_eligibility_status"])] += 1
                if p_av_vals:
                    vec_avail[p_idx] = float(np.median(p_av_vals))
                if p_bl_vals:
                    vec_bal[p_idx] = float(np.median(p_bl_vals))

            av_st = summarize_numeric([float(x) for x in vec_avail if math.isfinite(float(x))])
            bl_st = summarize_numeric([float(x) for x in vec_bal if math.isfinite(float(x))])

            # Verify available-case exact agreement against Phase 27B
            ref_27b = p27b_traj_idx[(mod, fid, b)]
            if int(ref_27b["eligible_participants"]) != av_st["n"] or int(ref_27b["contributing_events"]) != n_ev_avail:
                raise RuntimeError(f"Available-case N mismatch vs Phase 27B for {(mod, fid, b)}")
            if not math.isclose(float(ref_27b["delta_median"]), av_st["median"], rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"Available-case median mismatch vs Phase 27B for {(mod, fid, b)}")

            boot_av = _bootstrap_vector(vec_avail, boot_idx, multiplicity_matrix)
            boot_bl = _bootstrap_vector(vec_bal, boot_idx, multiplicity_matrix)

            # Verify available-case bootstrap exact agreement against Phase 27C
            ref_27c = p27c_idx[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", b)]
            if not math.isclose(float(ref_27c["median_ci95_low"]), boot_av["med_ci_low"], rel_tol=1e-7, abs_tol=1e-9) or not math.isclose(float(ref_27c["median_ci95_high"]), boot_av["med_ci_high"], rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"Available-case CI mismatch vs Phase 27C for {(mod, fid, b)}")

            reason_str = "; ".join(f"{k}:{v}" for k, v in sorted(inel_reasons.items())) if inel_reasons else "NONE"
            avail_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "units": unit_lbl,
                "bin_name": b,
                "bin_midpoint_s": BIN_MIDPOINTS_S[b],
                "eligible_events": n_ev_avail,
                "eligible_participants": av_st["n"],
                "missing_events_of_55": 55 - n_ev_avail,
                "participant_median": fmt_val(av_st["median"]),
                "q25": fmt_val(av_st["q25"]),
                "q75": fmt_val(av_st["q75"]),
                "iqr": fmt_val(av_st["iqr"]),
                "mean": fmt_val(av_st["mean"]),
                "sd": fmt_val(av_st["sd"]),
                "min": fmt_val(av_st["min"]),
                "max": fmt_val(av_st["max"]),
                "missingness_reasons_summary": reason_str,
                "cross_device_sync_status": "UNVERIFIED",
            })
            bal_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "units": unit_lbl,
                "bin_name": b,
                "bin_midpoint_s": BIN_MIDPOINTS_S[b],
                "balanced_eligible_events": n_ev_bal,
                "balanced_eligible_participants": bl_st["n"],
                "participant_median": fmt_val(bl_st["median"]),
                "q25": fmt_val(bl_st["q25"]),
                "q75": fmt_val(bl_st["q75"]),
                "iqr": fmt_val(bl_st["iqr"]),
                "mean": fmt_val(bl_st["mean"]),
                "sd": fmt_val(bl_st["sd"]),
                "min": fmt_val(bl_st["min"]),
                "max": fmt_val(bl_st["max"]),
                "small_cluster_warning_np_lt_25": str(bl_st["n"] < SMALL_CLUSTER_WARN_THRESHOLD),
                "cross_device_sync_status": "UNVERIFIED",
            })

            abs_diff = bl_st["median"] - av_st["median"]
            if abs(av_st["median"]) > 1.0:
                rel_diff_str = fmt_val(100.0 * abs_diff / abs(av_st["median"]), 4)
            else:
                rel_diff_str = "NA_NEAR_ZERO_OR_SMALL_DENOM"

            comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "units": unit_lbl,
                "bin_name": b,
                "avail_events": n_ev_avail,
                "avail_participants": av_st["n"],
                "bal_events": n_ev_bal,
                "bal_participants": bl_st["n"],
                "attrited_events_vs_avail_bin": n_ev_avail - n_ev_bal,
                "attrited_participants_vs_avail_bin": av_st["n"] - bl_st["n"],
                "attrited_events_vs_baseline": len([1 for k, v in bl_ev_ok.items() if v]) - n_ev_bal,
                "attrited_participants_vs_baseline": len({r["participant_id"] for r in bl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid and r["baseline_eligible"] == "True"}) - bl_st["n"],
                "avail_participant_median": fmt_val(av_st["median"]),
                "bal_participant_median": fmt_val(bl_st["median"]),
                "abs_diff_bal_minus_avail": fmt_val(abs_diff),
                "rel_pct_diff_vs_abs_avail": rel_diff_str,
                "avail_iqr": fmt_val(av_st["iqr"]),
                "bal_iqr": fmt_val(bl_st["iqr"]),
                "avail_mean": fmt_val(av_st["mean"]),
                "bal_mean": fmt_val(bl_st["mean"]),
                "cross_device_sync_status": "UNVERIFIED",
            })

            for subset_lbl, b_res, n_ev_cnt in (
                ("AVAILABLE_CASE", boot_av, n_ev_avail),
                ("BALANCED_5BIN_SUBSET", boot_bl, n_ev_bal),
            ):
                uncert_rows.append({
                    "modality_device_stratum": mod,
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "units": unit_lbl,
                    "analysis_subset": subset_lbl,
                    "bin_name": b,
                    "eligible_events": n_ev_cnt,
                    "eligible_participants": b_res["eligible_participants"],
                    "observed_participant_median": fmt_val(b_res["obs_med"]),
                    "median_ci95_low": fmt_val(b_res["med_ci_low"]),
                    "median_ci95_high": fmt_val(b_res["med_ci_high"]),
                    "median_ci95_width": fmt_val(b_res["med_ci_high"] - b_res["med_ci_low"]),
                    "boot_se": fmt_val(b_res["boot_se"]),
                    "observed_participant_mean": fmt_val(b_res["obs_mean"]),
                    "mean_ci95_low": fmt_val(b_res["mean_ci_low"]),
                    "mean_ci95_high": fmt_val(b_res["mean_ci_high"]),
                    "bootstrap_replicates_total": BOOTSTRAP_REPLICATES,
                    "valid_replicates": b_res["valid_replicates"],
                    "invalid_replicates": b_res["invalid_replicates"],
                    "small_cluster_warning_np_lt_25": str(b_res["eligible_participants"] < SMALL_CLUSTER_WARN_THRESHOLD),
                    "bootstrap_ci_status": b_res["status"],
                })

            feature_plot_data[(mod, fid)].append({
                "bin_name": b,
                "midpoint_s": BIN_MIDPOINTS_S[b],
                "label": BIN_DISPLAY[b],
                "av_med": av_st["median"],
                "av_lo": boot_av["med_ci_low"],
                "av_hi": boot_av["med_ci_high"],
                "av_np": av_st["n"],
                "av_ne": n_ev_avail,
                "bl_med": bl_st["median"],
                "bl_lo": boot_bl["med_ci_low"],
                "bl_hi": boot_bl["med_ci_high"],
                "bl_np": bl_st["n"],
                "bl_ne": n_ev_bal,
            })

    return {
        "available_rows": avail_rows,
        "balanced_rows": bal_rows,
        "comparison_rows": comp_rows,
        "attrition_rows": attr_rows,
        "uncertainty_rows": uncert_rows,
        "plot_data": dict(feature_plot_data),
        "boot_idx": boot_idx,
    }


def render_sen08_feature_svg(
    mod: str,
    fid: str,
    tier: str,
    unit_lbl: str,
    points: list[dict[str, Any]],
) -> str:
    """Render one standalone SVG plot comparing Available-Case vs Balanced-5-Bin medians & 95% CIs."""
    w, h = 760, 440
    pl, pr, pt, pb = 84, 34, 72, 86
    pw, ph = w - pl - pr, h - pt - pb

    y_vals = [0.0]
    for pt_row in points:
        for k in ("av_med", "av_lo", "av_hi", "bl_med", "bl_lo", "bl_hi"):
            if math.isfinite(pt_row[k]):
                y_vals.append(pt_row[k])
    y_min_raw, y_max_raw = min(y_vals), max(y_vals)
    span = max(1e-6, y_max_raw - y_min_raw)
    y_min = y_min_raw - 0.14 * span
    y_max = y_max_raw + 0.14 * span

    def sx(mid_s: float) -> float:
        return pl + (mid_s - 5.0) / 250.0 * pw

    def sy(val: float) -> float:
        return pt + (1.0 - (val - y_min) / (y_max - y_min)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" font-weight="bold" fill="#111827">SEN_08 Missingness Sensitivity: {mod.upper()} / {fid}</text>',
        f'<text x="{w/2:.1f}" y="46" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">{tier} | Participant-weighted median delta ({unit_lbl}) &amp; 95% PCG64 cluster bootstrap CI | sync=UNVERIFIED</text>',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>',
    ]

    # Gridlines & zero reference line
    for i in range(6):
        yv = y_min + i * (y_max - y_min) / 5.0
        yy = sy(yv)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{pl-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="10" fill="#374151">{yv:.1f}</text>')
    if y_min <= 0.0 <= y_max:
        y0 = sy(0.0)
        parts.append(f'<line x1="{pl}" y1="{y0:.1f}" x2="{pl+pw}" y2="{y0:.1f}" stroke="#6b7280" stroke-dasharray="5,4" stroke-width="1.2"/>')

    # CI ribbons + lines (offset x slightly by -3px / +3px so overlapping CIs remain readable)
    def _poly(pts_xy: list[tuple[float, float]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_xy)

    av_band = [(sx(p["midpoint_s"]) - 3.0, sy(p["av_hi"])) for p in points] + [
        (sx(p["midpoint_s"]) - 3.0, sy(p["av_lo"])) for p in reversed(points)
    ]
    bl_band = [(sx(p["midpoint_s"]) + 3.0, sy(p["bl_hi"])) for p in points] + [
        (sx(p["midpoint_s"]) + 3.0, sy(p["bl_lo"])) for p in reversed(points)
    ]
    parts.append(f'<polygon points="{_poly(av_band)}" fill="#2563eb" fill-opacity="0.16"/>')
    parts.append(f'<polygon points="{_poly(bl_band)}" fill="#dc2626" fill-opacity="0.14"/>')

    av_line = [(sx(p["midpoint_s"]) - 3.0, sy(p["av_med"])) for p in points]
    bl_line = [(sx(p["midpoint_s"]) + 3.0, sy(p["bl_med"])) for p in points]
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.4" points="{_poly(av_line)}"/>')
    parts.append(f'<polyline fill="none" stroke="#b91c1c" stroke-width="2.4" stroke-dasharray="6,3" points="{_poly(bl_line)}"/>')

    for p in points:
        xa, ya = sx(p["midpoint_s"]) - 3.0, sy(p["av_med"])
        xb, yb = sx(p["midpoint_s"]) + 3.0, sy(p["bl_med"])
        parts.append(f'<line x1="{xa:.1f}" y1="{sy(p["av_lo"]):.1f}" x2="{xa:.1f}" y2="{sy(p["av_hi"]):.1f}" stroke="#1d4ed8" stroke-width="1.2"/>')
        parts.append(f'<line x1="{xb:.1f}" y1="{sy(p["bl_lo"]):.1f}" x2="{xb:.1f}" y2="{sy(p["bl_hi"]):.1f}" stroke="#b91c1c" stroke-width="1.2"/>')
        parts.append(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="4" fill="#1d4ed8"/>')
        parts.append(f'<rect x="{xb-3.5:.1f}" y="{yb-3.5:.1f}" width="7" height="7" fill="#b91c1c"/>')
        xm = sx(p["midpoint_s"])
        parts.append(f'<text x="{xm:.1f}" y="{pt+ph+16}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" font-weight="bold" fill="#111827">{p["label"]}</text>')
        parts.append(f'<text x="{xm:.1f}" y="{pt+ph+30}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9" fill="#1d4ed8">Av Np={p["av_np"]}/Ne={p["av_ne"]}</text>')
        parts.append(f'<text x="{xm:.1f}" y="{pt+ph+42}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9" fill="#b91c1c">Bal Np={p["bl_np"]}/Ne={p["bl_ne"]}</text>')

    # Legend & Axis label
    parts.extend([
        f'<text x="{20}" y="{pt+ph/2:.1f}" transform="rotate(-90 20 {pt+ph/2:.1f})" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#111827">Delta from pre_60s baseline ({unit_lbl})</text>',
        f'<text x="{w/2:.1f}" y="{h-12}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Discrete postictal window midpoint (s) — descriptive sensitivity only, small-cluster Np&lt;25 warning applies</text>',
        f'<rect x="{pl+12}" y="{pt+8}" width="12" height="4" fill="#1d4ed8"/>',
        f'<text x="{pl+30}" y="{pt+13}" font-family="Arial, sans-serif" font-size="10" fill="#111827">Available-Case (per-bin eligible)</text>',
        f'<rect x="{pl+12}" y="{pt+24}" width="12" height="4" fill="#b91c1c"/>',
        f'<text x="{pl+30}" y="{pt+29}" font-family="Arial, sans-serif" font-size="10" fill="#111827">Balanced 5-Bin Subset (Np={points[0]["bl_np"]}, Ne={points[0]["bl_ne"]})</text>',
        "</svg>",
    ])
    return "\n".join(parts)
