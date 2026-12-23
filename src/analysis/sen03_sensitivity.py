"""Phase 28D — SEN_03: Complete 300-Second Observation Cohort Sensitivity Analysis.

Executes strictly Phase 26 registered SEN_03 (`Complete 300-Second Observation Cohort Only`):
Restricts strictly to the 49/55 events (across 35/37 participants) with
`complete_300s_observation == True`, eliminating all 6 administratively right-censored
truncated events (`1s, 10s, 49s, 277s, 297s, 299s`), evaluated across:
- All five postictal bins (`post_000_030` through `post_180_300`)
- Registered Theil-Sen postictal slopes (`slope_per_min`) & trajectory shape categories
- Registered discrete statistical-return and right-censoring proportions
- Deterministic B=2,000 PCG64 participant-cluster bootstrap 95% CIs (`w1..w5` & `slope_per_min`)

Preserves Channel -> Event -> Participant (equal 1/N_p) -> Cohort (1/N_p) hierarchy,
Tier-4 strict exclusion (NaN), Neck/Chest ACC & VM2/VM3 isolation, UNVERIFIED cross-device
synchronization, zero imputation/padding, zero Cox/KM, zero p-values, and zero FDR changes.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.analysis.cluster_bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    N_TOTAL_PARTICIPANTS,
    SMALL_CLUSTER_WARN_THRESHOLD,
    generate_participant_bootstrap_indices,
)
from src.analysis.descriptive_stats import (
    EXCLUDED_STRATA_KEYS,
    classify_slope_shape,
    fmt_val,
    summarize_numeric,
)
from src.analysis.sen02_sensitivity import MODALITY_TITLES, _bootstrap_with_zero_var_guard
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

EXPECTED_COMPLETE_300S_EVENTS = 49
EXPECTED_COMPLETE_300S_PARTICIPANTS = 35
EXPECTED_TRUNCATED_EVENTS: tuple[tuple[str, str, float, str], ...] = (
    ("sub-115_ses-01_run-52_ev01", "sub-115", 1.0, "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"),
    ("sub-125_ses-01_run-37_ev01", "sub-125", 10.0, "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"),
    ("sub-093_ses-01_run-63_ev01", "sub-093", 49.0, "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"),
    ("sub-025_ses-01_run-04_ev01", "sub-025", 277.0, "LATE_PARTIAL_FINAL_BIN_RIGHT_CENSORED"),
    ("sub-116_ses-01_run-24_ev01", "sub-116", 297.0, "LATE_PARTIAL_FINAL_BIN_RIGHT_CENSORED"),
    ("sub-121_ses-01_run-80_ev01", "sub-121", 299.0, "LATE_PARTIAL_FINAL_BIN_RIGHT_CENSORED"),
)
TRUNCATED_EVENT_ID_SET = frozenset(eid for eid, _, _, _ in EXPECTED_TRUNCATED_EVENTS)
SEVERE_LT120S_EVENT_ID_SET = frozenset(
    eid for eid, _, _, cls in EXPECTED_TRUNCATED_EVENTS if cls == "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"
)
PARTIAL_BIN5_EVENT_ID_SET = frozenset(
    eid for eid, _, _, cls in EXPECTED_TRUNCATED_EVENTS if cls == "LATE_PARTIAL_FINAL_BIN_RIGHT_CENSORED"
)

BIN_SHORT_LABEL: dict[str, str] = {
    "post_000_030": "0-30s",
    "post_030_060": "30-60s",
    "post_060_120": "60-120s",
    "post_120_180": "120-180s",
    "post_180_300": "180-300s",
}


def _pct_shift(new_val: float, base_val: float) -> str:
    if math.isfinite(new_val) and math.isfinite(base_val):
        if abs(base_val) > 1e-4:
            return fmt_val(100.0 * (new_val - base_val) / abs(base_val), 4)
        if new_val == 0.0 and base_val == 0.0:
            return "0"
    return "NA_NEAR_ZERO_DENOM"


def _compute_slope_shapes(
    sl_units: list[dict[str, str]],
    dl_by_unit: dict[tuple[str, str, str, str], list[dict[str, str]]],
    mod: str,
    fid: str,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sr in sl_units:
        uk = (sr["event_id"], mod, fid, sr["source_channel"])
        dvals = [
            float(x["delta_value"])
            for x in dl_by_unit[uk]
            if x["delta_eligibility_status"] == "ELIGIBLE" and x["delta_value"] != "NaN"
        ]
        sv = float(sr["slope_per_min"]) if sr["slope_per_min"] != "NaN" else float("nan")
        rv = float(sr["spearman_rho"]) if sr["spearman_rho"] != "NaN" else float("nan")
        counts[classify_slope_shape(slope_status=sr["slope_status"], slope_val=sv, rho_val=rv, delta_vals_in_order=dvals)] += 1
    return counts


def _summarize_return_cohort(
    *,
    mod: str,
    fid: str,
    tier: str,
    p26_scope: str,
    cohort_label: str,
    ordered_pids: list[str],
    evs_by_pid: dict[str, list[str]],
    allowed_ev_set: set[str],
    tb_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]],
) -> dict[str, Any]:
    """Compute discrete statistical-return & right-censoring table for one cohort subset."""
    elig_units: list[dict[str, str]] = []
    ev_elig_set: set[str] = set()
    p_ret_any_flags: list[int] = []
    p_ret_props: list[float] = []
    p_obs_noret_props: list[float] = []
    p_ret_times: list[float] = []
    ev_ret_times_all: list[float] = []

    for pid in ordered_pids:
        pevs = [eid for eid in evs_by_pid[pid] if eid in allowed_ev_set]
        ev_ret_props_p: list[float] = []
        ev_obs_nr_props_p: list[float] = []
        ev_ret_times_p: list[float] = []
        any_ret_p = 0

        for eid in pevs:
            t_units = [u for u in tb_by_sk_ev[(mod, fid, eid)] if u["baseline_status"].startswith("BASELINE_STABLE")]
            if not t_units:
                continue
            ev_elig_set.add(eid)
            elig_units.extend(t_units)
            ev_ret_props_p.append(float(np.mean([1.0 if u["return_status"] == "STATISTICAL_RETURN_CONFIRMED" else 0.0 for u in t_units])))
            ev_obs_nr_props_p.append(
                float(np.mean([1.0 if u["return_status"] == "RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN" else 0.0 for u in t_units]))
            )
            conf_times = [
                float(u["time_to_baseline_s"])
                for u in t_units
                if u["event_observed_indicator"] == "1" and u["time_to_baseline_s"] != "NaN"
            ]
            if conf_times:
                any_ret_p = 1
                med_t = float(np.median(conf_times))
                ev_ret_times_p.append(med_t)
                ev_ret_times_all.append(med_t)

        if ev_ret_props_p:
            p_ret_any_flags.append(any_ret_p)
            p_ret_props.append(float(np.mean(ev_ret_props_p)))
            p_obs_noret_props.append(float(np.mean(ev_obs_nr_props_p)))
        if ev_ret_times_p:
            p_ret_times.append(float(np.median(ev_ret_times_p)))

    n_u = len(elig_units)
    n_ev = len(ev_elig_set)
    n_p = len(p_ret_props)
    rc_cnts = Counter(u["return_status"] for u in elig_units)
    ret_bin_cnts = Counter(u["first_return_bin"] for u in elig_units if u["return_status"] == "STATISTICAL_RETURN_CONFIRMED")
    unit_ret_times = [
        float(u["time_to_baseline_s"])
        for u in elig_units
        if u["return_status"] == "STATISTICAL_RETURN_CONFIRMED" and u["time_to_baseline_s"] != "NaN"
    ]
    st_rt_p = summarize_numeric(p_ret_times)
    st_rt_u = summarize_numeric(unit_ret_times)
    conf_u = rc_cnts["STATISTICAL_RETURN_CONFIRMED"]
    conf_ev_any = len({u["event_id"] for u in elig_units if u["return_status"] == "STATISTICAL_RETURN_CONFIRMED"})
    conf_p_any = sum(p_ret_any_flags)
    obs_nr_u = rc_cnts["RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN"]
    p_mean_ret = float(np.mean(p_ret_props)) if p_ret_props else float("nan")
    p_mean_obs_nr = float(np.mean(p_obs_noret_props)) if p_obs_noret_props else float("nan")

    return {
        "modality_device_stratum": mod,
        "source_feature": fid,
        "outcome_tier": tier,
        "phase26_sen03_scope": p26_scope,
        "analysis_cohort": cohort_label,
        "baseline_eligible_participants": n_p,
        "baseline_eligible_events": n_ev,
        "baseline_eligible_units": n_u,
        "confirmed_return_units": conf_u,
        "confirmed_return_unit_pct": fmt_val(100.0 * conf_u / n_u, 4) if n_u else "NaN",
        "confirmed_return_events_any_ch": conf_ev_any,
        "confirmed_return_event_any_ch_pct": fmt_val(100.0 * conf_ev_any / n_ev, 4) if n_ev else "NaN",
        "confirmed_return_participants_any": conf_p_any,
        "confirmed_return_participant_any_pct": fmt_val(100.0 * conf_p_any / n_p, 4) if n_p else "NaN",
        "participant_mean_return_prop": fmt_val(p_mean_ret),
        "participant_observed_no_return_prop": fmt_val(p_mean_obs_nr),
        "right_censored_units_total": n_u - conf_u,
        "rc_observed_no_return_300s_units": obs_nr_u,
        "rc_observed_no_return_300s_unit_pct": fmt_val(100.0 * obs_nr_u / n_u, 4) if n_u else "NaN",
        "rc_truncated_lt_300s_units": rc_cnts["RIGHT_CENSORED_TRUNCATED"],
        "rc_incomplete_bins_300s_units": rc_cnts["RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS"],
        "rc_no_eligible_postictal_bins_units": rc_cnts["RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS"],
        "return_bin_w1_15s_units": ret_bin_cnts["post_000_030"],
        "return_bin_w2_45s_units": ret_bin_cnts["post_030_060"],
        "return_bin_w3_90s_units": ret_bin_cnts["post_060_120"],
        "return_bin_w4_150s_units": ret_bin_cnts["post_120_180"],
        "return_time_participant_median_s": fmt_val(st_rt_p["median"]),
        "return_time_participant_iqr_s": fmt_val(st_rt_p["iqr"]),
        "return_time_unit_median_s": fmt_val(st_rt_u["median"]),
        "return_time_unit_iqr_s": fmt_val(st_rt_u["iqr"]),
        "clinical_recovery_claim": "False",
        "survival_km_or_cox_applied": "False",
        "cross_device_sync_status": "UNVERIFIED",
        "_raw_unit_pct": 100.0 * conf_u / n_u if n_u else float("nan"),
        "_raw_part_prop_pct": 100.0 * p_mean_ret if math.isfinite(p_mean_ret) else float("nan"),
    }


def run_sen03_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27b_traj_rows: list[dict[str, str]],
    p27b_slope_rows: list[dict[str, str]],
    p27b_ret_rows: list[dict[str, str]],
    p27c_est_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Execute controlled SEN_03 (Complete 300-Second Observation Cohort Only) sensitivity analysis."""
    dl_rows = p25b_tables["dl"]
    sl_rows = p25b_tables["sl"]
    tb_rows = p25b_tables["tb"]
    ev_rows = p25b_tables["ev"]

    # 1) Authoritatively verify complete 300s (49 events / 35 participants) vs 6 truncated events
    ev_by_id = {r["event_id"]: r for r in ev_rows}
    if len(ev_by_id) != 55:
        raise RuntimeError(f"Expected 55 events, got {len(ev_by_id)}")

    c300_ev_set = {eid for eid, er in ev_by_id.items() if er["complete_300s_observation"] == "True"}
    trunc_ev_set = {eid for eid, er in ev_by_id.items() if er["complete_300s_observation"] != "True"}
    if len(c300_ev_set) != EXPECTED_COMPLETE_300S_EVENTS or trunc_ev_set != TRUNCATED_EVENT_ID_SET:
        raise RuntimeError(f"SEN_03 cohort split mismatch: complete={len(c300_ev_set)}, trunc={sorted(trunc_ev_set)}")

    for eid, pid, exp_dur, exp_cls in EXPECTED_TRUNCATED_EVENTS:
        er = ev_by_id[eid]
        if (
            er["participant_id"] != pid
            or abs(float(er["postictal_available_s"]) - exp_dur) > 1e-6
            or er["right_censoring_classification"] != exp_cls
        ):
            raise RuntimeError(f"Authoritative audit mismatch on truncated event {eid}: {er}")

    for eid in c300_ev_set:
        if abs(float(ev_by_id[eid]["postictal_available_s"]) - 300.0) > 1e-6:
            raise RuntimeError(f"Complete 300s event has duration != 300s: {eid}")

    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, got {len(ordered_pids)}")
    c300_pids = sorted({ev_by_id[eid]["participant_id"] for eid in c300_ev_set})
    if len(c300_pids) != EXPECTED_COMPLETE_300S_PARTICIPANTS:
        raise RuntimeError(f"Expected {EXPECTED_COMPLETE_300S_PARTICIPANTS} complete-300s participants, got {len(c300_pids)}")

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for pid in evs_by_pid:
        evs_by_pid[pid].sort()

    # Deterministic B=2,000 PCG64 cluster bootstrap matrix matching Phase 27C exactly
    boot_idx, _ = generate_participant_bootstrap_indices(
        ordered_pids, n_replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED
    )
    multiplicity_matrix = np.zeros((BOOTSTRAP_REPLICATES, N_TOTAL_PARTICIPANTS), dtype=np.int16)
    for b in range(BOOTSTRAP_REPLICATES):
        multiplicity_matrix[b] = np.bincount(boot_idx[b], minlength=N_TOTAL_PARTICIPANTS)

    # Index Phase 27B/27C reference tables for inline verification
    p27b_tr_idx = {(r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r for r in p27b_traj_rows}
    p27b_sl_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_slope_rows}
    p27b_rt_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_ret_rows}
    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27c_est_rows
    }

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    dl_by_unit: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)
        dl_by_unit[(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"])].append(r)

    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in sl_rows:
        sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    tb_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in tb_rows:
        tb_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    # 2) Participant Attrition across all 37 participants
    attr_rows: list[dict[str, Any]] = []
    for pid in ordered_pids:
        pevs = evs_by_pid[pid]
        p_c300 = [eid for eid in pevs if eid in c300_ev_set]
        p_excl = [eid for eid in pevs if eid in TRUNCATED_EVENT_ID_SET]
        p_sev = [eid for eid in p_excl if eid in SEVERE_LT120S_EVENT_ID_SET]
        p_pfb = [eid for eid in p_excl if eid in PARTIAL_BIN5_EVENT_ID_SET]
        if p_excl and not p_c300:
            impact = "COMPLETE_PARTICIPANT_LOSS_TRUNCATED_SINGLETON"
        elif p_excl and len(p_c300) == 1:
            impact = "PARTIAL_EVENT_LOSS_RETAINED_AS_SINGLETON"
        elif p_excl:
            impact = "PARTIAL_EVENT_LOSS_RETAINED_MULTI_EVENT"
        else:
            impact = "UNAFFECTED_BY_SEN03"
        attr_rows.append({
            "participant_id": pid,
            "total_events": len(pevs),
            "complete_300s_events": len(p_c300),
            "excluded_truncated_events": len(p_excl),
            "excluded_lt120s_events": len(p_sev),
            "excluded_partial_bin5_events": len(p_pfb),
            "excluded_event_ids": ";".join(p_excl) if p_excl else "NONE",
            "excluded_postictal_durations_s": ";".join(ev_by_id[eid]["postictal_available_s"] for eid in p_excl) if p_excl else "NONE",
            "retained_in_sen03_cohort": str(bool(p_c300)),
            "sen03_participant_impact": impact,
        })

    five_bin_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    return_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    uncert_rows: list[dict[str, Any]] = []
    plot_items: dict[str, list[dict[str, Any]]] = defaultdict(list)

    all_ev_set = set(ev_by_id.keys())
    active_specs = [s for s in FROZEN_CANDIDATE_SPECS if (s.modality_device_stratum, s.source_feature) not in EXCLUDED_STRATA_KEYS]

    for spec in active_specs:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        tier = tier_lookup[(mod, fid)]
        p26_scope = (
            "PRIMARY_SEN03_TIER1_OR_2"
            if tier in ("TIER_1_PRIMARY_EXPLORATORY", "TIER_2_SECONDARY_EXPLORATORY")
            else "DESCRIPTIVE_EXTENSION_TIER3_SPARSE"
        )

        # 3) Five postictal bins (w1..w5)
        bin_series: list[dict[str, Any]] = []
        for bname in POSTICTAL_BINS:
            vec_all = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            vec_c3 = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            ev_all, ev_c3, ev_excl_data = set(), set(), set()
            u_all_cnt, u_c3_cnt = 0, 0

            for p_idx, pid in enumerate(ordered_pids):
                p_av, p_c3 = [], []
                for eid in evs_by_pid[pid]:
                    units = [
                        u for u in dl_by_sk_ev_bin[(mod, fid, eid, bname)]
                        if u["delta_eligibility_status"] == "ELIGIBLE"
                    ]
                    if not units:
                        continue
                    dv = float(np.median([float(u["delta_value"]) for u in units]))
                    u_all_cnt += len(units)
                    ev_all.add(eid)
                    p_av.append(dv)
                    if eid in c300_ev_set:
                        u_c3_cnt += len(units)
                        ev_c3.add(eid)
                        p_c3.append(dv)
                    else:
                        ev_excl_data.add(eid)
                if p_av:
                    vec_all[p_idx] = float(np.median(p_av))
                if p_c3:
                    vec_c3[p_idx] = float(np.median(p_c3))

            st_all = summarize_numeric([float(x) for x in vec_all if math.isfinite(float(x))])
            st_c3 = summarize_numeric([float(x) for x in vec_c3 if math.isfinite(float(x))])
            boot_all = _bootstrap_with_zero_var_guard(vec_all, boot_idx, multiplicity_matrix)
            boot_c3 = _bootstrap_with_zero_var_guard(vec_c3, boot_idx, multiplicity_matrix)

            # Reconcile verbatim against Phase 27B/27C
            ref27b = p27b_tr_idx[(mod, fid, bname)]
            if int(ref27b["eligible_participants"]) != st_all["n"] or int(ref27b["complete_300s_only_participants"]) != st_c3["n"]:
                raise RuntimeError(f"SEN_03 bin N_p mismatch vs Phase 27B on {(mod, fid, bname)}")
            if int(ref27b["contributing_events"]) != len(ev_all) or int(ref27b["complete_300s_events"]) != len(ev_c3):
                raise RuntimeError(f"SEN_03 bin N_e mismatch vs Phase 27B on {(mod, fid, bname)}")
            if math.isfinite(st_all["median"]) and not math.isclose(float(ref27b["delta_median"]), st_all["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_03 ALL bin median mismatch vs Phase 27B on {(mod, fid, bname)}")
            if math.isfinite(st_c3["median"]) and not math.isclose(float(ref27b["complete_300s_only_delta_median"]), st_c3["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_03 C300 bin median mismatch vs Phase 27B on {(mod, fid, bname)}")
            if bname == "post_180_300":
                ref27c_c3 = p27c_idx[(mod, fid, "COMPLETE_300S_SENSITIVITY", bname)]
                if int(ref27c_c3["eligible_participants"]) != st_c3["n"]:
                    raise RuntimeError(f"SEN_03 C300 w5 N_p mismatch vs Phase 27C on {(mod, fid)}")

            excl_lt120 = sorted(ev_excl_data & SEVERE_LT120S_EVENT_ID_SET)
            excl_pfb = sorted(ev_excl_data & PARTIAL_BIN5_EVENT_ID_SET)
            shift = st_c3["median"] - st_all["median"]
            rshift = _pct_shift(st_c3["median"], st_all["median"])

            five_bin_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen03_scope": p26_scope,
                "normalization_mode": spec.normalization_mode,
                "bin_name": bname,
                "all_eligible_units": u_all_cnt,
                "all_eligible_events": len(ev_all),
                "all_eligible_participants": st_all["n"],
                "c300_eligible_units": u_c3_cnt,
                "c300_eligible_events": len(ev_c3),
                "c300_eligible_participants": st_c3["n"],
                "excluded_events_with_bin_data": len(ev_excl_data),
                "excluded_lt120s_events_with_data": len(excl_lt120),
                "excluded_partial_bin5_events_with_data": len(excl_pfb),
                "excluded_event_ids_with_data": ";".join(sorted(ev_excl_data)) if ev_excl_data else "NONE",
                "all_delta_median": fmt_val(st_all["median"]),
                "all_delta_iqr": fmt_val(st_all["iqr"]),
                "all_delta_mean": fmt_val(st_all["mean"]),
                "all_delta_sd": fmt_val(st_all["sd"]),
                "c300_delta_median": fmt_val(st_c3["median"]),
                "c300_delta_q25": fmt_val(st_c3["q25"]),
                "c300_delta_q75": fmt_val(st_c3["q75"]),
                "c300_delta_iqr": fmt_val(st_c3["iqr"]),
                "c300_delta_mean": fmt_val(st_c3["mean"]),
                "c300_delta_sd": fmt_val(st_c3["sd"]),
                "delta_shift_c300_minus_all": fmt_val(shift),
                "rel_pct_shift_vs_abs_all": rshift,
                "matches_phase27b_and_27c": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen03_scope": p26_scope,
                "comparison_domain": "FIVE_BIN_DELTA",
                "descriptor": bname,
                "unit_description": "Participant-weighted median delta",
                "all_eligible_events": len(ev_all),
                "c300_eligible_events": len(ev_c3),
                "excluded_truncated_events_count": len(ev_excl_data),
                "excluded_lt120s_events_count": len(excl_lt120),
                "excluded_partial_bin5_events_count": len(excl_pfb),
                "all_eligible_participants": st_all["n"],
                "c300_eligible_participants": st_c3["n"],
                "participants_lost": st_all["n"] - st_c3["n"],
                "all_estimate": fmt_val(st_all["median"]),
                "c300_estimate": fmt_val(st_c3["median"]),
                "abs_shift_c300_minus_all": fmt_val(shift),
                "rel_pct_shift_vs_abs_all": rshift,
                "matches_reference_audit": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            for c_lbl, b_res, n_e, n_u in (
                ("ALL_ELIGIBLE", boot_all, len(ev_all), u_all_cnt),
                ("COMPLETE_300S_ONLY", boot_c3, len(ev_c3), u_c3_cnt),
            ):
                uncert_rows.append({
                    "modality_device_stratum": mod,
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "phase26_sen03_scope": p26_scope,
                    "descriptor": bname,
                    "analysis_cohort": c_lbl,
                    "eligible_units": n_u,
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

            bin_series.append({
                "bin": bname,
                "av_med": st_all["median"],
                "av_lo": boot_all["med_ci_low"],
                "av_hi": boot_all["med_ci_high"],
                "av_ne": len(ev_all),
                "av_np": st_all["n"],
                "c3_med": st_c3["median"],
                "c3_lo": boot_c3["med_ci_low"],
                "c3_hi": boot_c3["med_ci_high"],
                "c3_ne": len(ev_c3),
                "c3_np": st_c3["n"],
                "ci_valid": (
                    boot_all["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN")
                    and boot_c3["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN")
                ),
            })

        # 4) Trajectory Slope & Shape Classification
        vec_sl_all = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
        vec_sl_c3 = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
        p_rho_all: list[float] = []
        p_rho_c3: list[float] = []
        ev_sl_all, ev_sl_c3, ev_sl_excl = set(), set(), set()
        u_sl_all, u_sl_c3 = 0, 0

        for p_idx, pid in enumerate(ordered_pids):
            p_av, p_c3, r_av, r_c3 = [], [], [], []
            for eid in evs_by_pid[pid]:
                units = [u for u in sl_by_sk_ev[(mod, fid, eid)] if u["slope_status"] == "ELIGIBLE"]
                if not units:
                    continue
                sv = float(np.median([float(u["slope_per_min"]) for u in units]))
                rhos = [float(u["spearman_rho"]) for u in units if u["spearman_rho"] != "NaN"]
                u_sl_all += len(units)
                ev_sl_all.add(eid)
                p_av.append(sv)
                if rhos:
                    r_av.append(float(np.median(rhos)))
                if eid in c300_ev_set:
                    u_sl_c3 += len(units)
                    ev_sl_c3.add(eid)
                    p_c3.append(sv)
                    if rhos:
                        r_c3.append(float(np.median(rhos)))
                else:
                    ev_sl_excl.add(eid)
            if p_av:
                vec_sl_all[p_idx] = float(np.median(p_av))
            if p_c3:
                vec_sl_c3[p_idx] = float(np.median(p_c3))
            if r_av:
                p_rho_all.append(float(np.median(r_av)))
            if r_c3:
                p_rho_c3.append(float(np.median(r_c3)))

        st_sl_all = summarize_numeric([float(x) for x in vec_sl_all if math.isfinite(float(x))])
        st_sl_c3 = summarize_numeric([float(x) for x in vec_sl_c3 if math.isfinite(float(x))])
        st_rho_all = summarize_numeric(p_rho_all)
        st_rho_c3 = summarize_numeric(p_rho_c3)
        boot_sl_all = _bootstrap_with_zero_var_guard(vec_sl_all, boot_idx, multiplicity_matrix)
        boot_sl_c3 = _bootstrap_with_zero_var_guard(vec_sl_c3, boot_idx, multiplicity_matrix)

        all_sl_raw = [r for r in sl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        c3_sl_raw = [r for r in all_sl_raw if r["event_id"] in c300_ev_set]
        shp_all = _compute_slope_shapes(all_sl_raw, dl_by_unit, mod, fid)
        shp_c3 = _compute_slope_shapes(c3_sl_raw, dl_by_unit, mod, fid)

        ref27b_sl = p27b_sl_idx[(mod, fid)]
        ref27c_sl_c3 = p27c_idx[(mod, fid, "COMPLETE_300S_SENSITIVITY", "slope_per_min")]
        if int(ref27b_sl["eligible_participants"]) != st_sl_all["n"] or int(ref27c_sl_c3["eligible_participants"]) != st_sl_c3["n"]:
            raise RuntimeError(f"SEN_03 slope N_p mismatch on {(mod, fid)}")
        if math.isfinite(st_sl_c3["median"]) and not math.isclose(float(ref27b_sl["complete_300s_slope_median"]), st_sl_c3["median"], rel_tol=1e-7, abs_tol=1e-12):
            raise RuntimeError(f"SEN_03 C300 slope median mismatch vs Phase 27B on {(mod, fid)}")

        sl_shift = st_sl_c3["median"] - st_sl_all["median"]
        sl_rshift = _pct_shift(st_sl_c3["median"], st_sl_all["median"])
        sl_excl_lt120 = sorted(ev_sl_excl & SEVERE_LT120S_EVENT_ID_SET)
        sl_excl_pfb = sorted(ev_sl_excl & PARTIAL_BIN5_EVENT_ID_SET)

        slope_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen03_scope": p26_scope,
            "all_eligible_units": u_sl_all,
            "all_eligible_events": len(ev_sl_all),
            "all_eligible_participants": st_sl_all["n"],
            "c300_eligible_units": u_sl_c3,
            "c300_eligible_events": len(ev_sl_c3),
            "c300_eligible_participants": st_sl_c3["n"],
            "excluded_slope_events_count": len(ev_sl_excl),
            "excluded_slope_event_ids": ";".join(sorted(ev_sl_excl)) if ev_sl_excl else "NONE",
            "all_slope_median_per_min": fmt_val(st_sl_all["median"]),
            "all_slope_iqr": fmt_val(st_sl_all["iqr"]),
            "all_slope_mean": fmt_val(st_sl_all["mean"]),
            "all_slope_sd": fmt_val(st_sl_all["sd"]),
            "all_spearman_rho_median": fmt_val(st_rho_all["median"]),
            "all_shape_monotonic_decreasing_units": shp_all["MONOTONIC_DECREASING"],
            "all_shape_monotonic_increasing_units": shp_all["MONOTONIC_INCREASING"],
            "all_shape_flat_floor_or_ceiling_units": shp_all["FLAT_FLOOR_OR_CEILING"],
            "all_shape_non_monotonic_rebound_units": shp_all["NON_MONOTONIC_REBOUND"],
            "c300_slope_median_per_min": fmt_val(st_sl_c3["median"]),
            "c300_slope_q25": fmt_val(st_sl_c3["q25"]),
            "c300_slope_q75": fmt_val(st_sl_c3["q75"]),
            "c300_slope_iqr": fmt_val(st_sl_c3["iqr"]),
            "c300_slope_mean": fmt_val(st_sl_c3["mean"]),
            "c300_slope_sd": fmt_val(st_sl_c3["sd"]),
            "c300_spearman_rho_median": fmt_val(st_rho_c3["median"]),
            "c300_spearman_rho_iqr": fmt_val(st_rho_c3["iqr"]),
            "c300_shape_monotonic_decreasing_units": shp_c3["MONOTONIC_DECREASING"],
            "c300_shape_monotonic_increasing_units": shp_c3["MONOTONIC_INCREASING"],
            "c300_shape_flat_floor_or_ceiling_units": shp_c3["FLAT_FLOOR_OR_CEILING"],
            "c300_shape_non_monotonic_rebound_units": shp_c3["NON_MONOTONIC_REBOUND"],
            "c300_shape_insufficient_or_ineligible_units": shp_c3["INSUFFICIENT_OR_INELIGIBLE"],
            "slope_shift_c300_minus_all": fmt_val(sl_shift),
            "rel_pct_shift_vs_abs_all": sl_rshift,
            "matches_phase27b_and_27c": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })

        comp_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen03_scope": p26_scope,
            "comparison_domain": "THEIL_SEN_SLOPE",
            "descriptor": "slope_per_min",
            "unit_description": "Participant-weighted median slope (/min)",
            "all_eligible_events": len(ev_sl_all),
            "c300_eligible_events": len(ev_sl_c3),
            "excluded_truncated_events_count": len(ev_sl_excl),
            "excluded_lt120s_events_count": len(sl_excl_lt120),
            "excluded_partial_bin5_events_count": len(sl_excl_pfb),
            "all_eligible_participants": st_sl_all["n"],
            "c300_eligible_participants": st_sl_c3["n"],
            "participants_lost": st_sl_all["n"] - st_sl_c3["n"],
            "all_estimate": fmt_val(st_sl_all["median"]),
            "c300_estimate": fmt_val(st_sl_c3["median"]),
            "abs_shift_c300_minus_all": fmt_val(sl_shift),
            "rel_pct_shift_vs_abs_all": sl_rshift,
            "matches_reference_audit": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })

        for c_lbl, b_res, n_e, n_u in (
            ("ALL_ELIGIBLE", boot_sl_all, len(ev_sl_all), u_sl_all),
            ("COMPLETE_300S_ONLY", boot_sl_c3, len(ev_sl_c3), u_sl_c3),
        ):
            uncert_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen03_scope": p26_scope,
                "descriptor": "slope_per_min",
                "analysis_cohort": c_lbl,
                "eligible_units": n_u,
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

        # 5) Statistical Return Proportions (ALL_ELIGIBLE vs COMPLETE_300S_ONLY)
        rt_all = _summarize_return_cohort(
            mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, cohort_label="ALL_ELIGIBLE",
            ordered_pids=ordered_pids, evs_by_pid=evs_by_pid, allowed_ev_set=all_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )
        rt_c3 = _summarize_return_cohort(
            mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, cohort_label="COMPLETE_300S_ONLY",
            ordered_pids=ordered_pids, evs_by_pid=evs_by_pid, allowed_ev_set=c300_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )

        # Verify ALL_ELIGIBLE return counts match Phase 27B verbatim
        ref_rt = p27b_rt_idx[(mod, fid)]
        if (
            int(ref_rt["confirmed_return_units"]) != rt_all["confirmed_return_units"]
            or int(ref_rt["baseline_eligible_units"]) != rt_all["baseline_eligible_units"]
            or int(ref_rt["right_censored_units_total"]) != rt_all["right_censored_units_total"]
            or rt_c3["rc_truncated_lt_300s_units"] != 0
        ):
            raise RuntimeError(f"SEN_03 return reconciliation mismatch on {(mod, fid)}")

        raw_pct_all = rt_all.pop("_raw_unit_pct")
        raw_prop_all = rt_all.pop("_raw_part_prop_pct")
        raw_pct_c3 = rt_c3.pop("_raw_unit_pct")
        raw_prop_c3 = rt_c3.pop("_raw_part_prop_pct")
        return_rows.extend([rt_all, rt_c3])

        ret_excl_cnt = rt_all["baseline_eligible_events"] - rt_c3["baseline_eligible_events"]
        bl_excl_ids = {
            eid for eid in TRUNCATED_EVENT_ID_SET
            if any(u["baseline_status"].startswith("BASELINE_STABLE") for u in tb_by_sk_ev[(mod, fid, eid)])
        }
        p_prop_shift = raw_prop_c3 - raw_prop_all
        comp_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen03_scope": p26_scope,
            "comparison_domain": "STATISTICAL_RETURN",
            "descriptor": "participant_mean_return_pct",
            "unit_description": "Participant-weighted confirmed return % (0-300s)",
            "all_eligible_events": rt_all["baseline_eligible_events"],
            "c300_eligible_events": rt_c3["baseline_eligible_events"],
            "excluded_truncated_events_count": ret_excl_cnt,
            "excluded_lt120s_events_count": len(bl_excl_ids & SEVERE_LT120S_EVENT_ID_SET),
            "excluded_partial_bin5_events_count": len(bl_excl_ids & PARTIAL_BIN5_EVENT_ID_SET),
            "all_eligible_participants": rt_all["baseline_eligible_participants"],
            "c300_eligible_participants": rt_c3["baseline_eligible_participants"],
            "participants_lost": rt_all["baseline_eligible_participants"] - rt_c3["baseline_eligible_participants"],
            "all_estimate": fmt_val(raw_prop_all, 4),
            "c300_estimate": fmt_val(raw_prop_c3, 4),
            "abs_shift_c300_minus_all": fmt_val(p_prop_shift, 4),
            "rel_pct_shift_vs_abs_all": _pct_shift(raw_prop_c3, raw_prop_all),
            "matches_reference_audit": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })

        plot_items[mod].append({
            "feature": fid,
            "tier": tier,
            "series": bin_series,
            "av_slope": st_sl_all["median"],
            "c3_slope": st_sl_c3["median"],
            "av_ret_pct": raw_pct_all,
            "c3_ret_pct": raw_pct_c3,
        })

    return {
        "five_bin_rows": five_bin_rows,
        "slope_rows": slope_rows,
        "return_rows": return_rows,
        "comparison_rows": comp_rows,
        "attrition_rows": attr_rows,
        "uncertainty_rows": uncert_rows,
        "plot_items": dict(plot_items),
        "boot_idx": boot_idx,
        "complete_events_count": len(c300_ev_set),
        "complete_participants_count": len(c300_pids),
    }


def render_sen03_modality_svg(mod: str, items: list[dict[str, Any]]) -> str:
    """Render standalone per-modality SVG showing w1..w5 All vs Complete-300s trajectories."""
    panel_w, panel_h = 370, 185
    cols = 2
    rows_n = math.ceil(len(items) / cols)
    gap_x, gap_y = 26, 28
    left_pad, top_pad, bot_pad = 36, 76, 48
    w = left_pad * 2 + cols * panel_w + (cols - 1) * gap_x
    h = top_pad + rows_n * panel_h + max(0, rows_n - 1) * gap_y + bot_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_03 Complete-300s Cohort (49/55 events, 35/37 Np): {MODALITY_TITLES.get(mod, mod.upper())}</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Excludes all 6 truncated events (1s, 10s, 49s, 277s, 297s, 299s) | Participant median &amp; 95% PCG64 CI | sync=UNVERIFIED</text>',
        f'<line x1="{w/2 - 140:.1f}" y1="57" x2="{w/2 - 118:.1f}" y2="57" stroke="#1d4ed8" stroke-width="2.2"/><text x="{w/2 - 112:.1f}" y="61" font-family="Arial, sans-serif" font-size="10" fill="#111827">All Eligible (solid)</text>',
        f'<line x1="{w/2 + 20:.1f}" y1="57" x2="{w/2 + 42:.1f}" y2="57" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,3"/><text x="{w/2 + 48:.1f}" y="61" font-family="Arial, sans-serif" font-size="10" fill="#111827">Complete 300s Only (dashed)</text>',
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

        y_vals = [0.0]
        for pt in it["series"]:
            for k in ("av_med", "c3_med", "av_lo", "av_hi", "c3_lo", "c3_hi"):
                if math.isfinite(pt[k]):
                    y_vals.append(pt[k])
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

        av_pts, c3_pts = [], []
        for bi, pt in enumerate(it["series"]):
            xp = px(bi)
            if pt["ci_valid"]:
                parts.append(f'<line x1="{xp - 2.5:.1f}" y1="{py(pt["av_lo"]):.1f}" x2="{xp - 2.5:.1f}" y2="{py(pt["av_hi"]):.1f}" stroke="#93c5fd" stroke-width="2"/>')
                parts.append(f'<line x1="{xp + 2.5:.1f}" y1="{py(pt["c3_lo"]):.1f}" x2="{xp + 2.5:.1f}" y2="{py(pt["c3_hi"]):.1f}" stroke="#fca5a5" stroke-width="2"/>')
            if math.isfinite(pt["av_med"]):
                av_pts.append(f'{xp - 2.5:.1f},{py(pt["av_med"]):.1f}')
                parts.append(f'<circle cx="{xp - 2.5:.1f}" cy="{py(pt["av_med"]):.1f}" r="3.1" fill="#1d4ed8"/>')
            if math.isfinite(pt["c3_med"]):
                c3_pts.append(f'{xp + 2.5:.1f},{py(pt["c3_med"]):.1f}')
                parts.append(f'<rect x="{xp + 2.5 - 2.6:.1f}" y="{py(pt["c3_med"]) - 2.6:.1f}" width="5.2" height="5.2" fill="#dc2626"/>')
            parts.append(f'<text x="{xp:.1f}" y="{py0 + ph + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#374151">{BIN_SHORT_LABEL[pt["bin"]]}</text>')

        if len(av_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{" ".join(av_pts)}"/>')
        if len(c3_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,3" points="{" ".join(c3_pts)}"/>')

        w1, w5 = it["series"][0], it["series"][-1]
        note = (
            f'w1:{w1["av_ne"]}->{w1["c3_ne"]}ev | w5:{w5["av_ne"]}->{w5["c3_ne"]}ev | '
            f'Ret%:{it["av_ret_pct"]:.1f}->{it["c3_ret_pct"]:.1f}% | Slp:{it["av_slope"]:.3g}->{it["c3_slope"]:.3g}'
        )
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 6:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#4b5563">{note}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Descriptive SEN_03 comparison (statistical return != clinical recovery; Cox/KM omitted; zero p-values)</text>')
    parts.append("</svg>")
    return "\n".join(parts)
