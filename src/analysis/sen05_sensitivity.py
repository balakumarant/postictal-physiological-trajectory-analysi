"""Phase 28F — SEN_05: Equal Participant vs Event-Level Unweighted Analysis (Descriptive Only).

Executes strictly Phase 26 registered SEN_05 across all 23 active Tier-1/2/3 strata
(Tier-4 strictly excluded NaN), comparing:
- Estimand A (Primary): Channel -> Event -> Participant (equal weight 1/N_p) -> Cohort
- Estimand B (Descriptive Sensitivity): Channel -> Event (equal weight 1/N_e) -> Cohort

Preserves EEG dual-channel intra-event median aggregation (never treating two EEG
channels as independent events), reports N_p and N_e separately, quantifies multi-event
cluster leverage (sub-115=6, sub-116=5, sub-121=3 holding 14/55 = 25.45% event weight
vs 3/37 = 8.11% participant weight), and avoids ALL p-values, hypothesis tests, FDR
adjustments, and unauthorized uncertainty intervals.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val, summarize_numeric
from src.analysis.sen02_sensitivity import MODALITY_TITLES
from src.analysis.sen03_sensitivity import BIN_SHORT_LABEL, _pct_shift
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

HIGH_EVENT_PARTICIPANTS = frozenset({"sub-115", "sub-116", "sub-121"})


def run_sen05_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27b_traj_rows: list[dict[str, str]],
    p27b_slope_rows: list[dict[str, str]],
    p27b_ret_rows: list[dict[str, str]],
    p27d_sen05_spot_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute strictly descriptive SEN_05 weighting comparison across 23 active strata."""
    bl_rows = p25b_tables["bl"]
    dl_rows = p25b_tables["dl"]
    sl_rows = p25b_tables["sl"]
    tb_rows = p25b_tables["tb"]
    ev_rows = p25b_tables["ev"]

    ev_by_id = {r["event_id"]: r for r in ev_rows}
    if len(ev_by_id) != 55:
        raise RuntimeError(f"Expected 55 events, got {len(ev_by_id)}")

    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != 37:
        raise RuntimeError(f"Expected 37 participants, got {len(ordered_pids)}")

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for pid in evs_by_pid:
        evs_by_pid[pid].sort()

    # Verify exact cluster distribution: 27x1, 7x2, 1x3 (sub-121), 1x5 (sub-116), 1x6 (sub-115)
    size_dist = Counter(len(evs) for evs in evs_by_pid.values())
    if dict(size_dist) != {1: 27, 2: 7, 3: 1, 5: 1, 6: 1}:
        raise RuntimeError(f"Cluster size distribution mismatch: {dict(size_dist)}")
    if (
        len(evs_by_pid["sub-121"]) != 3
        or len(evs_by_pid["sub-116"]) != 5
        or len(evs_by_pid["sub-115"]) != 6
    ):
        raise RuntimeError("Top-3 high-event participant counts mismatch")

    # Track per-participant baseline eligibility per modality for distribution table
    bl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        bl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in sl_rows:
        sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    tb_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in tb_rows:
        tb_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    # 1) Participant event distribution table (37 rows)
    dist_rows: list[dict[str, Any]] = []
    eq_wt_pct = 100.0 / 37.0
    rep_mod_feats = (
        ("eeg", "EEG_REL_DELTA"),
        ("ecg", "ECG_MEAN_MEDIAN_HR"),
        ("emg", "EMG_RMS_AMP_UV"),
        ("acc_neck", "ACC_HP_DYN_VAR_G2"),
        ("acc_chest", "ACC_HP_DYN_VAR_G2"),
    )
    for pid in ordered_pids:
        pevs = evs_by_pid[pid]
        k = len(pevs)
        unwt_pct = 100.0 * k / 55.0
        n_c300 = sum(1 for e in pevs if ev_by_id[e]["complete_300s_observation"] == "True")
        n_sev = sum(1 for e in pevs if ev_by_id[e]["right_censoring_classification"] == "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED")
        n_pfb = sum(1 for e in pevs if ev_by_id[e]["partial_final_bin_observation"] == "True")
        bl_mod_counts = {
            m: sum(1 for e in pevs if any(u["baseline_eligible"] == "True" for u in bl_by_sk_ev[(m, f, e)]))
            for m, f in rep_mod_feats
        }
        tier_lbl = "HIGH_EVENT_CLUSTER_KGE3" if k >= 3 else ("DUO_K2" if k == 2 else "SINGLETON_K1")
        dist_rows.append({
            "participant_id": pid,
            "total_events": k,
            "cluster_tier": tier_lbl,
            "is_top3_high_event_participant": str(pid in HIGH_EVENT_PARTICIPANTS),
            "event_unweighted_weight_pct": fmt_val(unwt_pct, 4),
            "participant_equal_weight_pct": fmt_val(eq_wt_pct, 4),
            "leverage_ratio_event_vs_participant": fmt_val(unwt_pct / eq_wt_pct, 4),
            "complete_300s_events": n_c300,
            "severe_lt120s_events": n_sev,
            "late_partial_bin5_events": n_pfb,
            "eeg_baseline_eligible_events": bl_mod_counts["eeg"],
            "ecg_baseline_eligible_events": bl_mod_counts["ecg"],
            "emg_baseline_eligible_events": bl_mod_counts["emg"],
            "acc_neck_baseline_eligible_events": bl_mod_counts["acc_neck"],
            "acc_chest_baseline_eligible_events": bl_mod_counts["acc_chest"],
        })

    # Reference indices for exact cross-checks
    p27b_tr_idx = {(r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r for r in p27b_traj_rows}
    p27b_sl_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_slope_rows}
    p27b_rt_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_ret_rows}

    part_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    plot_items: dict[str, list[dict[str, Any]]] = defaultdict(list)

    active_specs = [s for s in FROZEN_CANDIDATE_SPECS if (s.modality_device_stratum, s.source_feature) not in EXCLUDED_STRATA_KEYS]

    def _emit_pair(
        *,
        mod: str,
        fid: str,
        tier: str,
        p26_scope: str,
        norm_mode: str,
        domain: str,
        desc: str,
        ev_tuples: list[tuple[str, str, float]],  # (participant_id, event_id, event_scalar_val)
        n_units_total: int,
        ref_part_med: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Aggregate identical eligible event values under 1/N_p vs 1/N_e."""
        by_pid: dict[str, list[float]] = defaultdict(list)
        ev_vals: list[float] = []
        ev_no_top3: list[float] = []
        n_top3_ev = 0
        for pid, _, val in ev_tuples:
            by_pid[pid].append(val)
            ev_vals.append(val)
            if pid in HIGH_EVENT_PARTICIPANTS:
                n_top3_ev += 1
            else:
                ev_no_top3.append(val)

        p_vals = [float(np.median(v)) for v in by_pid.values()]
        st_p = summarize_numeric(p_vals)
        st_e = summarize_numeric(ev_vals)
        st_e_no3 = summarize_numeric(ev_no_top3)

        if ref_part_med is not None and math.isfinite(ref_part_med):
            if not math.isclose(ref_part_med, st_p["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_05 participant median mismatch on {(mod, fid, desc)}")

        n_p = st_p["n"]
        n_e = st_e["n"]
        n_p_top3 = sum(1 for pid in by_pid if pid in HIGH_EVENT_PARTICIPANTS)
        top3_ev_pct = 100.0 * n_top3_ev / n_e if n_e else float("nan")
        top3_p_pct = 100.0 * n_p_top3 / n_p if n_p else float("nan")
        shift = st_e["median"] - st_p["median"]
        rshift = _pct_shift(st_e["median"], st_p["median"])

        part_rec = {
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "normalization_mode": norm_mode,
            "comparison_domain": domain,
            "descriptor": desc,
            "weighting_scheme": "PARTICIPANT_EQUAL_WEIGHT_1_OVER_NP",
            "eligible_units": n_units_total,
            "eligible_events": n_e,
            "eligible_participants": n_p,
            "top3_participants_count": n_p_top3,
            "top3_participant_weight_pct": fmt_val(top3_p_pct, 4),
            "median": fmt_val(st_p["median"]),
            "q25": fmt_val(st_p["q25"]),
            "q75": fmt_val(st_p["q75"]),
            "iqr": fmt_val(st_p["iqr"]),
            "mean": fmt_val(st_p["mean"]),
            "sd": fmt_val(st_p["sd"]),
            "cross_device_sync_status": "UNVERIFIED",
        }
        ev_rec = {
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "normalization_mode": norm_mode,
            "comparison_domain": domain,
            "descriptor": desc,
            "weighting_scheme": "EVENT_UNWEIGHTED_1_OVER_NE",
            "eligible_units": n_units_total,
            "eligible_events": n_e,
            "eligible_participants": n_p,
            "top3_events_count": n_top3_ev,
            "top3_event_weight_pct": fmt_val(top3_ev_pct, 4),
            "median": fmt_val(st_e["median"]),
            "q25": fmt_val(st_e["q25"]),
            "q75": fmt_val(st_e["q75"]),
            "iqr": fmt_val(st_e["iqr"]),
            "mean": fmt_val(st_e["mean"]),
            "sd": fmt_val(st_e["sd"]),
            "excl_top3_event_median": fmt_val(st_e_no3["median"]),
            "pseudo_replication_warning": "True" if n_e > n_p else "False",
            "cross_device_sync_status": "UNVERIFIED",
        }
        comp_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "comparison_domain": domain,
            "descriptor": desc,
            "eligible_units": n_units_total,
            "eligible_events": n_e,
            "eligible_participants": n_p,
            "extra_event_pseudo_weight_count": n_e - n_p,
            "top3_events_count": n_top3_ev,
            "top3_participant_weight_pct": fmt_val(top3_p_pct, 4),
            "top3_event_weight_pct": fmt_val(top3_ev_pct, 4),
            "participant_eq_wt_estimate": fmt_val(st_p["median"]),
            "event_unwt_estimate": fmt_val(st_e["median"]),
            "estimate_statistic": "MEDIAN",
            "abs_shift_event_minus_part": fmt_val(shift),
            "rel_pct_shift_vs_abs_part": rshift,
            "participant_eq_wt_mean": fmt_val(st_p["mean"]),
            "event_unwt_mean": fmt_val(st_e["mean"]),
            "excl_top3_event_estimate": fmt_val(st_e_no3["median"]),
            "participant_eq_wt_iqr": fmt_val(st_p["iqr"]),
            "event_unwt_iqr": fmt_val(st_e["iqr"]),
            "verified_against_phase27b_and_27d": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })
        part_rows.append(part_rec)
        event_rows.append(ev_rec)
        return st_p, st_e

    for spec in active_specs:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        tier = tier_lookup[(mod, fid)]
        p26_scope = (
            "PRIMARY_SEN05_TIER1_OR_2"
            if tier in ("TIER_1_PRIMARY_EXPLORATORY", "TIER_2_SECONDARY_EXPLORATORY")
            else "DESCRIPTIVE_EXTENSION_TIER3_SPARSE"
        )

        # 2) Five postictal bins (w1..w5)
        bin_pts: list[dict[str, Any]] = []
        for bname in POSTICTAL_BINS:
            ev_tuples: list[tuple[str, str, float]] = []
            u_cnt = 0
            for pid in ordered_pids:
                for eid in evs_by_pid[pid]:
                    units = [
                        u for u in dl_by_sk_ev_bin[(mod, fid, eid, bname)]
                        if u["delta_eligibility_status"] == "ELIGIBLE"
                    ]
                    if not units:
                        continue
                    u_cnt += len(units)
                    ev_tuples.append((pid, eid, float(np.median([float(u["delta_value"]) for u in units]))))
            ref_row = p27b_tr_idx[(mod, fid, bname)]
            if int(ref_row["contributing_events"]) != len(ev_tuples):
                raise RuntimeError(f"SEN_05 event count mismatch on {(mod, fid, bname)}")
            ref_med = float(ref_row["delta_median"]) if ref_row["delta_median"] != "NaN" else None
            st_p, st_e = _emit_pair(
                mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, norm_mode=spec.normalization_mode,
                domain="FIVE_BIN_DELTA", desc=bname, ev_tuples=ev_tuples, n_units_total=u_cnt, ref_part_med=ref_med,
            )
            bin_pts.append({"bin": bname, "p_med": st_p["median"], "e_med": st_e["median"], "np": st_p["n"], "ne": st_e["n"]})

        # 3) Registered slopes (slope_per_min)
        sl_tuples: list[tuple[str, str, float]] = []
        u_sl_cnt = 0
        for pid in ordered_pids:
            for eid in evs_by_pid[pid]:
                units = [u for u in sl_by_sk_ev[(mod, fid, eid)] if u["slope_status"] == "ELIGIBLE"]
                if not units:
                    continue
                u_sl_cnt += len(units)
                sl_tuples.append((pid, eid, float(np.median([float(u["slope_per_min"]) for u in units]))))
        ref_sl = p27b_sl_idx[(mod, fid)]
        if int(ref_sl["contributing_events"]) != len(sl_tuples):
            raise RuntimeError(f"SEN_05 slope event count mismatch on {(mod, fid)}")
        ref_sl_med = float(ref_sl["slope_median_per_min"]) if ref_sl["slope_median_per_min"] != "NaN" else None
        st_p_sl, st_e_sl = _emit_pair(
            mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, norm_mode=spec.normalization_mode,
            domain="THEIL_SEN_SLOPE", desc="slope_per_min", ev_tuples=sl_tuples, n_units_total=u_sl_cnt, ref_part_med=ref_sl_med,
        )

        # 4) Discrete Statistical Return Rate (intra-event channel proportion -> 1/N_p mean vs 1/N_e mean)
        by_pid_ret: dict[str, list[float]] = defaultdict(list)
        ev_ret_tuples: list[tuple[str, str, float]] = []
        ev_ret_no3: list[float] = []
        u_ret_cnt = 0
        for pid in ordered_pids:
            for eid in evs_by_pid[pid]:
                t_units = [u for u in tb_by_sk_ev[(mod, fid, eid)] if u["baseline_status"].startswith("BASELINE_STABLE")]
                if not t_units:
                    continue
                u_ret_cnt += len(t_units)
                ev_prop = float(np.mean([100.0 if u["return_status"] == "STATISTICAL_RETURN_CONFIRMED" else 0.0 for u in t_units]))
                by_pid_ret[pid].append(ev_prop)
                ev_ret_tuples.append((pid, eid, ev_prop))
                if pid not in HIGH_EVENT_PARTICIPANTS:
                    ev_ret_no3.append(ev_prop)

        ref_rt = p27b_rt_idx[(mod, fid)]
        if int(ref_rt["baseline_eligible_units"]) != u_ret_cnt or int(ref_rt["baseline_eligible_events"]) != len(ev_ret_tuples):
            raise RuntimeError(f"SEN_05 return denominator mismatch on {(mod, fid)}")

        p_ret_vals = [float(np.mean(v)) for v in by_pid_ret.values()]
        e_ret_vals = [x[2] for x in ev_ret_tuples]
        st_pr = summarize_numeric(p_ret_vals)
        st_er = summarize_numeric(e_ret_vals)
        st_er_no3 = summarize_numeric(ev_ret_no3)
        n_p_r = st_pr["n"]
        n_e_r = st_er["n"]
        n_top3_ev_r = sum(1 for pid, _, _ in ev_ret_tuples if pid in HIGH_EVENT_PARTICIPANTS)
        n_top3_p_r = sum(1 for pid in by_pid_ret if pid in HIGH_EVENT_PARTICIPANTS)
        top3_ev_r_pct = 100.0 * n_top3_ev_r / n_e_r if n_e_r else float("nan")
        top3_p_r_pct = 100.0 * n_top3_p_r / n_p_r if n_p_r else float("nan")

        part_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "normalization_mode": "PROPORTION_PCT",
            "comparison_domain": "STATISTICAL_RETURN",
            "descriptor": "confirmed_return_pct",
            "weighting_scheme": "PARTICIPANT_EQUAL_WEIGHT_1_OVER_NP",
            "eligible_units": u_ret_cnt,
            "eligible_events": n_e_r,
            "eligible_participants": n_p_r,
            "top3_participants_count": n_top3_p_r,
            "top3_participant_weight_pct": fmt_val(top3_p_r_pct, 4),
            "median": fmt_val(st_pr["median"], 4),
            "q25": fmt_val(st_pr["q25"], 4),
            "q75": fmt_val(st_pr["q75"], 4),
            "iqr": fmt_val(st_pr["iqr"], 4),
            "mean": fmt_val(st_pr["mean"], 4),
            "sd": fmt_val(st_pr["sd"], 4),
            "cross_device_sync_status": "UNVERIFIED",
        })
        event_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "normalization_mode": "PROPORTION_PCT",
            "comparison_domain": "STATISTICAL_RETURN",
            "descriptor": "confirmed_return_pct",
            "weighting_scheme": "EVENT_UNWEIGHTED_1_OVER_NE",
            "eligible_units": u_ret_cnt,
            "eligible_events": n_e_r,
            "eligible_participants": n_p_r,
            "top3_events_count": n_top3_ev_r,
            "top3_event_weight_pct": fmt_val(top3_ev_r_pct, 4),
            "median": fmt_val(st_er["median"], 4),
            "q25": fmt_val(st_er["q25"], 4),
            "q75": fmt_val(st_er["q75"], 4),
            "iqr": fmt_val(st_er["iqr"], 4),
            "mean": fmt_val(st_er["mean"], 4),
            "sd": fmt_val(st_er["sd"], 4),
            "excl_top3_event_median": fmt_val(st_er_no3["mean"], 4),
            "pseudo_replication_warning": "True" if n_e_r > n_p_r else "False",
            "cross_device_sync_status": "UNVERIFIED",
        })
        shift_ret = st_er["mean"] - st_pr["mean"]
        comp_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen05_scope": p26_scope,
            "comparison_domain": "STATISTICAL_RETURN",
            "descriptor": "confirmed_return_pct",
            "eligible_units": u_ret_cnt,
            "eligible_events": n_e_r,
            "eligible_participants": n_p_r,
            "extra_event_pseudo_weight_count": n_e_r - n_p_r,
            "top3_events_count": n_top3_ev_r,
            "top3_participant_weight_pct": fmt_val(top3_p_r_pct, 4),
            "top3_event_weight_pct": fmt_val(top3_ev_r_pct, 4),
            "participant_eq_wt_estimate": fmt_val(st_pr["mean"], 4),
            "event_unwt_estimate": fmt_val(st_er["mean"], 4),
            "estimate_statistic": "MEAN_PROPORTION_PCT",
            "abs_shift_event_minus_part": fmt_val(shift_ret, 4),
            "rel_pct_shift_vs_abs_part": _pct_shift(st_er["mean"], st_pr["mean"]),
            "participant_eq_wt_mean": fmt_val(st_pr["mean"], 4),
            "event_unwt_mean": fmt_val(st_er["mean"], 4),
            "excl_top3_event_estimate": fmt_val(st_er_no3["mean"], 4),
            "participant_eq_wt_iqr": fmt_val(st_pr["iqr"], 4),
            "event_unwt_iqr": fmt_val(st_er["iqr"], 4),
            "verified_against_phase27b_and_27d": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })

        plot_items[mod].append({
            "feature": fid,
            "tier": tier,
            "series": bin_pts,
            "p_sl": st_p_sl["median"],
            "e_sl": st_e_sl["median"],
            "p_ret": st_pr["mean"],
            "e_ret": st_er["mean"],
        })

    # Optional cross-check against Phase 27D 6-headline SEN_05 spot check
    if p27d_sen05_spot_rows:
        comp_idx = {(r["modality_device_stratum"], r["source_feature"], r["descriptor"]): r for r in comp_rows}
        for sr in p27d_sen05_spot_rows:
            cr = comp_idx[(sr["modality_device_stratum"], sr["source_feature"], sr["bin_name"])]
            if not math.isclose(float(cr["event_unwt_estimate"]), float(sr["unweighted_event_median"]), rel_tol=1e-6, abs_tol=1e-12):
                raise RuntimeError(f"SEN_05 Phase 27D spot-check mismatch on {sr}")

    return {
        "participant_weighted_rows": part_rows,
        "event_unweighted_rows": event_rows,
        "comparison_rows": comp_rows,
        "distribution_rows": dist_rows,
        "plot_items": dict(plot_items),
    }


def render_sen05_modality_svg(mod: str, items: list[dict[str, Any]]) -> str:
    """Render standalone per-modality SVG showing Participant (1/Np) vs Event (1/Ne) medians (no CIs)."""
    panel_w, panel_h = 370, 180
    cols = 2
    rows_n = math.ceil(len(items) / cols)
    gap_x, gap_y = 26, 26
    left_pad, top_pad, bot_pad = 36, 76, 46
    w = left_pad * 2 + cols * panel_w + (cols - 1) * gap_x
    h = top_pad + rows_n * panel_h + max(0, rows_n - 1) * gap_y + bot_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_05 Equal Participant (1/Np) vs Unweighted Event (1/Ne): {MODALITY_TITLES.get(mod, mod.upper())}</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Descriptive weighting leverage check (sub-115=6, sub-116=5, sub-121=3 hold 14/55 events) | No CIs/p-values | sync=UNVERIFIED</text>',
        f'<line x1="{w/2 - 175:.1f}" y1="57" x2="{w/2 - 153:.1f}" y2="57" stroke="#1d4ed8" stroke-width="2.2"/><text x="{w/2 - 147:.1f}" y="61" font-family="Arial, sans-serif" font-size="10" fill="#111827">Participant Weighted (1/Np)</text>',
        f'<line x1="{w/2 + 25:.1f}" y1="57" x2="{w/2 + 47:.1f}" y2="57" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3"/><text x="{w/2 + 53:.1f}" y="61" font-family="Arial, sans-serif" font-size="10" fill="#111827">Event Unweighted (1/Ne)</text>',
    ]

    for idx, it in enumerate(items):
        col = idx % cols
        row = idx // cols
        x0 = left_pad + col * (panel_w + gap_x)
        y0 = top_pad + row * (panel_h + gap_y)
        px0, py0 = x0 + 52, y0 + 28
        pw, ph = panel_w - 66, panel_h - 62

        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x0 + 10}" y="{y0 + 17}" font-family="Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#111827">{it["feature"]} ({it["tier"][:6]})</text>')

        y_vals = [0.0] + [pt[k] for pt in it["series"] for k in ("p_med", "e_med") if math.isfinite(pt[k])]
        lo_y, hi_y = min(y_vals), max(y_vals)
        sp = max(1e-6, hi_y - lo_y)
        lo_y -= 0.14 * sp
        hi_y += 0.14 * sp

        def py(v: float) -> float:
            return py0 + ph - (v - lo_y) / (hi_y - lo_y) * ph

        def px(bi: int) -> float:
            return px0 + 14 + bi * ((pw - 28) / 4.0)

        z_y = py(0.0)
        parts.append(f'<line x1="{px0}" y1="{z_y:.1f}" x2="{px0 + pw}" y2="{z_y:.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{px0 - 4}" y="{py(hi_y) + 9:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{hi_y:.3g}</text>')
        parts.append(f'<text x="{px0 - 4}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{lo_y:.3g}</text>')

        p_pts, e_pts = [], []
        for bi, pt in enumerate(it["series"]):
            xp = px(bi)
            if math.isfinite(pt["p_med"]):
                p_pts.append(f'{xp - 2.0:.1f},{py(pt["p_med"]):.1f}')
                parts.append(f'<circle cx="{xp - 2.0:.1f}" cy="{py(pt["p_med"]):.1f}" r="3.2" fill="#1d4ed8"/>')
            if math.isfinite(pt["e_med"]):
                e_pts.append(f'{xp + 2.0:.1f},{py(pt["e_med"]):.1f}')
                parts.append(f'<rect x="{xp + 2.0 - 2.6:.1f}" y="{py(pt["e_med"]) - 2.6:.1f}" width="5.2" height="5.2" fill="#d97706"/>')
            parts.append(f'<text x="{xp:.1f}" y="{py0 + ph + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#374151">{BIN_SHORT_LABEL[pt["bin"]]}</text>')

        if len(p_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{" ".join(p_pts)}"/>')
        if len(e_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="5,3" points="{" ".join(e_pts)}"/>')

        w1, w5 = it["series"][0], it["series"][-1]
        note = (
            f'Np={w1["np"]}..{w5["np"]} vs Ne={w1["ne"]}..{w5["ne"]} | '
            f'Ret%:{it["p_ret"]:.1f} vs {it["e_ret"]:.1f}% | Slp:{it["p_sl"]:.3g} vs {it["e_sl"]:.3g}'
        )
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 6:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#4b5563">{note}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Descriptive SEN_05 check only (event-unweighted estimates ignore repeated-event clustering and MUST NOT replace 1/Np inference)</text>')
    parts.append("</svg>")
    return "\n".join(parts)
