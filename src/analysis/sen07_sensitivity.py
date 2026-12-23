"""Phase 28H — SEN_07: Accelerometry K3 Intact-3-Axis vs K3+K2 Degraded Axis Stratification.

Executes strictly Phase 26 registered SEN_07 across `acc_neck/ACC_HP_DYN_VAR_G2`
and `acc_chest/ACC_HP_DYN_VAR_G2` independently:
- Full K3+K2 cohort (`VM3_ELIGIBLE_3AXIS` + degraded 2-axis `XY`/`YZ`: 52 neck, 48 chest)
- Intact K3-only cohort (`axis_configuration == VM3_ELIGIBLE_3AXIS`: 47 neck, 45 chest)

Enforces all Phase 24C/25A/26/28A guardrails:
- Neck ACC and Chest ACC are analyzed strictly independently (never pooled).
- Isolated 2-axis `ACC_VM2_MEAN_STD_G` remains Tier-3 descriptive (`N_p = 2-4 < 25`)
  and is NEVER pooled with `VM3`/`K3` or `ACC_HP_DYN_VAR_G2`.
- Tier-4 `GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS` remains strictly excluded (`NaN`).
- Deterministic `B = 2,000` PCG64 (`seed = 20261212`) participant-cluster bootstrap
  95% CIs on `w1..w5` and `slope_per_min`; discrete return comparisons remain strictly
  descriptive (zero p-values, hypothesis tests, FDR, Cox/KM, or imputation).
- `cross_device_sync_status == "UNVERIFIED"` everywhere.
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
from src.analysis.descriptive_stats import fmt_val, summarize_numeric
from src.analysis.sen02_sensitivity import MODALITY_TITLES, _bootstrap_with_zero_var_guard
from src.analysis.sen03_sensitivity import (
    BIN_SHORT_LABEL,
    _compute_slope_shapes,
    _pct_shift,
    _summarize_return_cohort,
)
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

SEN07_STRATA: tuple[str, ...] = ("acc_neck", "acc_chest")
TARGET_FEATURE = "ACC_HP_DYN_VAR_G2"
K3_AXIS_CFG = "VM3_ELIGIBLE_3AXIS"


def _compute_cohort_bin_or_slope(
    *,
    mod: str,
    ordered_pids: list[str],
    evs_by_pid: dict[str, list[str]],
    allowed_ev_set: set[str],
    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]],
    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]],
    descriptor: str,
) -> tuple[np.ndarray, int, int]:
    """Build 37-element participant median vector (NaN when ineligible) matching Phase 27C layout."""
    vec = np.full(len(ordered_pids), np.nan, dtype=np.float64)
    n_ev = 0
    n_rep = 0
    for idx_p, pid in enumerate(ordered_pids):
        vals_p: list[float] = []
        for eid in evs_by_pid[pid]:
            if eid not in allowed_ev_set:
                continue
            if descriptor == "slope_per_min":
                units = [
                    u for u in sl_by_sk_ev[(mod, TARGET_FEATURE, eid)]
                    if u["slope_status"] == "ELIGIBLE" and u["slope_per_min"] != "NaN"
                ]
                if units:
                    vals_p.append(float(np.median([float(u["slope_per_min"]) for u in units])))
            else:
                units = [
                    u for u in dl_by_sk_ev_bin[(mod, TARGET_FEATURE, eid, descriptor)]
                    if u["delta_eligibility_status"] == "ELIGIBLE" and u["delta_value"] != "NaN"
                ]
                if units:
                    vals_p.append(float(np.median([float(u["delta_value"]) for u in units])))
        if vals_p:
            vec[idx_p] = float(np.median(vals_p))
            n_ev += len(vals_p)
            if len(vals_p) >= 2:
                n_rep += 1
    return vec, n_ev, n_rep


def run_sen07_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27b_traj_rows: list[dict[str, str]],
    p27b_ret_rows: list[dict[str, str]],
    p27c_boot_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Execute strictly registered SEN_07 ACC K3 vs K3+K2 stratification independently per device."""
    bl_rows = p25b_tables["bl"]
    dl_rows = p25b_tables["dl"]
    sl_rows = p25b_tables["sl"]
    tb_rows = p25b_tables["tb"]
    ev_rows = p25b_tables["ev"]

    if len(ev_rows) != 55:
        raise RuntimeError(f"Expected 55 events, got {len(ev_rows)}")
    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, got {len(ordered_pids)}")

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for pid in evs_by_pid:
        evs_by_pid[pid].sort()

    bl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        bl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    dl_by_unit: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_unit[(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"])].append(r)

    sl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in sl_rows:
        sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    tb_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in tb_rows:
        tb_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    # Canonical Phase 27C bootstrap draws (37 participants x 2,000 replicates, PCG64 seed=20261212)
    boot_idx, _ = generate_participant_bootstrap_indices(
        ordered_pids,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    mult_matrix = np.zeros((BOOTSTRAP_REPLICATES, N_TOTAL_PARTICIPANTS), dtype=np.int16)
    for b in range(BOOTSTRAP_REPLICATES):
        mult_matrix[b] = np.bincount(boot_idx[b], minlength=N_TOTAL_PARTICIPANTS)

    p27b_traj_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r
        for r in p27b_traj_rows
    }
    p27b_ret_idx = {
        (r["modality_device_stratum"], r["source_feature"]): r
        for r in p27b_ret_rows
    }
    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["window_or_descriptor"]): r
        for r in p27c_boot_rows
        if r["aggregation_scope"] == "PARTICIPANT_EQUAL_WEIGHT"
    }

    norm_mode = next(
        s.normalization_mode
        for s in FROZEN_CANDIDATE_SPECS
        if s.modality_device_stratum == "acc_neck" and s.source_feature == TARGET_FEATURE
    )
    all_ev_set = {er["event_id"] for er in ev_rows}

    traj_comp_rows: list[dict[str, Any]] = []
    return_comp_rows: list[dict[str, Any]] = []
    attrition_rows: list[dict[str, Any]] = []
    plot_data: dict[str, dict[str, Any]] = {}

    expected_counts = {
        "acc_neck": {"k3": 47, "k2": 5, "absent": 3, "k3k2_np": 36, "k3_np": 33},
        "acc_chest": {"k3": 45, "k2": 3, "absent": 7, "k3k2_np": 33, "k3_np": 32},
    }

    for mod in SEN07_STRATA:
        tier = tier_lookup[(mod, TARGET_FEATURE)]
        mod_bl = [r for r in bl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == TARGET_FEATURE]
        if len(mod_bl) != 55:
            raise RuntimeError(f"Expected 55 baseline rows for {mod}/{TARGET_FEATURE}, got {len(mod_bl)}")

        k3_ev_set = {
            r["event_id"] for r in mod_bl
            if r["axis_configuration"] == K3_AXIS_CFG and r["baseline_eligible"] == "True"
        }
        k2_ev_set = {
            r["event_id"] for r in mod_bl
            if r["axis_configuration"].startswith("VM2_") and r["baseline_eligible"] == "True"
        }
        absent_ev_set = {
            r["event_id"] for r in mod_bl
            if r["baseline_eligible"] != "True"
        }
        exp = expected_counts[mod]
        if len(k3_ev_set) != exp["k3"] or len(k2_ev_set) != exp["k2"] or len(absent_ev_set) != exp["absent"]:
            raise RuntimeError(f"Axis count mismatch for {mod}: k3={len(k3_ev_set)}, k2={len(k2_ev_set)}, absent={len(absent_ev_set)}")

        # Log non-K3 (K2 degraded and absent) events verbatim in attrition table
        for r in sorted(mod_bl, key=lambda x: x["event_id"]):
            if r["event_id"] in k3_ev_set:
                continue
            eid = r["event_id"]
            dl_e = {
                x["bin_name"]: x
                for x in dl_rows
                if x["modality_device_stratum"] == mod and x["source_feature"] == TARGET_FEATURE and x["event_id"] == eid
            }
            sl_e = sl_by_sk_ev[(mod, TARGET_FEATURE, eid)][0]
            tb_e = tb_by_sk_ev[(mod, TARGET_FEATURE, eid)][0]
            dropped_pid = eid in k2_ev_set and all(
                other_r["axis_configuration"] != K3_AXIS_CFG
                for other_r in mod_bl
                if other_r["participant_id"] == r["participant_id"]
            )
            attrition_rows.append({
                "record_type": "EVENT_NON_K3_DETAIL",
                "modality_device_stratum": mod,
                "source_feature": TARGET_FEATURE,
                "outcome_tier": tier,
                "event_id": eid,
                "participant_id": r["participant_id"],
                "axis_configuration": r["axis_configuration"],
                "axis_category": "K2_DEGRADED_2AXIS" if eid in k2_ev_set else "DEVICE_ABSENT_NONE",
                "participant_dropped_from_k3_only": dropped_pid,
                "baseline_eligible": r["baseline_eligible"],
                "baseline_status": r["baseline_status"],
                "eligible_bins_count": sum(1 for b in POSTICTAL_BINS if dl_e[b]["delta_eligibility_status"] == "ELIGIBLE"),
                "w1_post_000_030_delta": dl_e["post_000_030"]["delta_value"],
                "w2_post_030_060_delta": dl_e["post_030_060"]["delta_value"],
                "w3_post_060_120_delta": dl_e["post_060_120"]["delta_value"],
                "w4_post_120_180_delta": dl_e["post_120_180"]["delta_value"],
                "w5_post_180_300_delta": dl_e["post_180_300"]["delta_value"],
                "slope_status": sl_e["slope_status"],
                "slope_per_min": sl_e["slope_per_min"],
                "return_status": tb_e["return_status"],
                "time_to_baseline_s": tb_e["time_to_baseline_s"],
                "isolation_note": "K2_ISOLATED_UNDER_SEN07_K3_ONLY" if eid in k2_ev_set else "ABSENT_BOTH_COHORTS",
                "cross_device_sync_status": "UNVERIFIED",
            })

        # Trajectory + Slope Comparison across w1..w5 & slope_per_min
        k3k2_sl_units = [u for u in sl_rows if u["modality_device_stratum"] == mod and u["source_feature"] == TARGET_FEATURE and u["slope_status"] == "ELIGIBLE"]
        k3_sl_units = [u for u in k3k2_sl_units if u["event_id"] in k3_ev_set]
        k3k2_shapes = _compute_slope_shapes(k3k2_sl_units, dl_by_unit, mod, TARGET_FEATURE)
        k3_shapes = _compute_slope_shapes(k3_sl_units, dl_by_unit, mod, TARGET_FEATURE)

        bin_plot_pts: list[dict[str, Any]] = []
        slope_plot: dict[str, Any] = {}

        for desc in (*POSTICTAL_BINS, "slope_per_min"):
            vec_all, ne_all, nrep_all = _compute_cohort_bin_or_slope(
                mod=mod, ordered_pids=ordered_pids, evs_by_pid=evs_by_pid,
                allowed_ev_set=all_ev_set, dl_by_sk_ev_bin=dl_by_sk_ev_bin,
                sl_by_sk_ev=sl_by_sk_ev, descriptor=desc,
            )
            vec_k3, ne_k3, nrep_k3 = _compute_cohort_bin_or_slope(
                mod=mod, ordered_pids=ordered_pids, evs_by_pid=evs_by_pid,
                allowed_ev_set=k3_ev_set, dl_by_sk_ev_bin=dl_by_sk_ev_bin,
                sl_by_sk_ev=sl_by_sk_ev, descriptor=desc,
            )

            valid_all = vec_all[np.isfinite(vec_all)]
            valid_k3 = vec_k3[np.isfinite(vec_k3)]
            st_all = summarize_numeric(valid_all.tolist())
            st_k3 = summarize_numeric(valid_k3.tolist())

            boot_all = _bootstrap_with_zero_var_guard(vec_all, boot_idx, mult_matrix)
            boot_k3 = _bootstrap_with_zero_var_guard(vec_k3, boot_idx, mult_matrix)

            # Reconcile K3+K2 strictly against Phase 27B & Phase 27C
            p27c_r = p27c_idx[(mod, TARGET_FEATURE, desc)]
            if int(p27c_r["eligible_participants"]) != st_all["n"]:
                raise RuntimeError(f"Phase 27C Np mismatch for {mod}/{desc}")
            if not math.isclose(float(p27c_r["observed_participant_median"]), st_all["median"], rel_tol=1e-6, abs_tol=1e-12):
                raise RuntimeError(f"Phase 27C median mismatch for {mod}/{desc}")
            if not math.isclose(float(p27c_r["median_ci95_low"]), boot_all["med_ci_low"], rel_tol=1e-6, abs_tol=1e-12):
                raise RuntimeError(f"Phase 27C boot CI low mismatch for {mod}/{desc}")
            if not math.isclose(float(p27c_r["median_ci95_high"]), boot_all["med_ci_high"], rel_tol=1e-6, abs_tol=1e-12):
                raise RuntimeError(f"Phase 27C boot CI high mismatch for {mod}/{desc}")
            if desc in POSTICTAL_BINS:
                p27b_r = p27b_traj_idx[(mod, TARGET_FEATURE, desc)]
                if not math.isclose(float(p27b_r["delta_median"]), st_all["median"], rel_tol=1e-6, abs_tol=1e-12):
                    raise RuntimeError(f"Phase 27B delta_median mismatch for {mod}/{desc}")

            ci_overlap = (
                max(boot_all["med_ci_low"], boot_k3["med_ci_low"])
                <= min(boot_all["med_ci_high"], boot_k3["med_ci_high"])
            )
            diff_med = st_k3["median"] - st_all["median"]

            traj_comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": TARGET_FEATURE,
                "outcome_tier": tier,
                "normalization_mode": norm_mode,
                "window_or_descriptor": desc,
                "k3k2_eligible_participants": st_all["n"],
                "k3k2_contributing_events": ne_all,
                "k3k2_repeated_event_participants": nrep_all,
                "k3k2_participant_median": fmt_val(st_all["median"]),
                "k3k2_participant_iqr": fmt_val(st_all["iqr"]),
                "k3k2_participant_mean": fmt_val(st_all["mean"]),
                "k3k2_median_ci95_low": fmt_val(boot_all["med_ci_low"]),
                "k3k2_median_ci95_high": fmt_val(boot_all["med_ci_high"]),
                "k3k2_boot_status": boot_all["status"],
                "k3_only_eligible_participants": st_k3["n"],
                "k3_only_contributing_events": ne_k3,
                "k3_only_repeated_event_participants": nrep_k3,
                "k3_dropped_events": ne_all - ne_k3,
                "k3_dropped_participants": st_all["n"] - st_k3["n"],
                "k3_only_participant_median": fmt_val(st_k3["median"]),
                "k3_only_participant_iqr": fmt_val(st_k3["iqr"]),
                "k3_only_participant_mean": fmt_val(st_k3["mean"]),
                "k3_only_median_ci95_low": fmt_val(boot_k3["med_ci_low"]),
                "k3_only_median_ci95_high": fmt_val(boot_k3["med_ci_high"]),
                "k3_only_boot_status": boot_k3["status"],
                "signed_shift_k3_minus_k3k2": fmt_val(diff_med),
                "pct_shift_vs_abs_k3k2": _pct_shift(st_k3["median"], st_all["median"]),
                "ci95_overlap": ci_overlap,
                "k3k2_slope_mono_inc_events": k3k2_shapes["MONOTONIC_INCREASING"] if desc == "slope_per_min" else "NA",
                "k3k2_slope_mono_dec_events": k3k2_shapes["MONOTONIC_DECREASING"] if desc == "slope_per_min" else "NA",
                "k3k2_slope_rebound_events": k3k2_shapes["NON_MONOTONIC_REBOUND"] if desc == "slope_per_min" else "NA",
                "k3_only_slope_mono_inc_events": k3_shapes["MONOTONIC_INCREASING"] if desc == "slope_per_min" else "NA",
                "k3_only_slope_mono_dec_events": k3_shapes["MONOTONIC_DECREASING"] if desc == "slope_per_min" else "NA",
                "k3_only_slope_rebound_events": k3_shapes["NON_MONOTONIC_REBOUND"] if desc == "slope_per_min" else "NA",
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "cross_device_sync_status": "UNVERIFIED",
            })

            if desc in POSTICTAL_BINS:
                bin_plot_pts.append({
                    "bin": desc,
                    "all_med": st_all["median"], "all_lo": boot_all["med_ci_low"], "all_hi": boot_all["med_ci_high"], "all_np": st_all["n"], "all_ne": ne_all,
                    "k3_med": st_k3["median"], "k3_lo": boot_k3["med_ci_low"], "k3_hi": boot_k3["med_ci_high"], "k3_np": st_k3["n"], "k3_ne": ne_k3,
                })
            else:
                slope_plot = {
                    "all_med": st_all["median"], "all_lo": boot_all["med_ci_low"], "all_hi": boot_all["med_ci_high"], "all_np": st_all["n"], "all_ne": ne_all,
                    "k3_med": st_k3["median"], "k3_lo": boot_k3["med_ci_low"], "k3_hi": boot_k3["med_ci_high"], "k3_np": st_k3["n"], "k3_ne": ne_k3,
                }

        # Statistical Return comparison (strictly descriptive, NO Cox/KM)
        ret_all = _summarize_return_cohort(
            mod=mod, fid=TARGET_FEATURE, tier=tier, p26_scope="PRIMARY_K3_PLUS_K2",
            cohort_label="K3_PLUS_K2", ordered_pids=ordered_pids, evs_by_pid=evs_by_pid,
            allowed_ev_set=all_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )
        ret_k3 = _summarize_return_cohort(
            mod=mod, fid=TARGET_FEATURE, tier=tier, p26_scope="SEN07_K3_INTACT_ONLY",
            cohort_label="K3_ONLY", ordered_pids=ordered_pids, evs_by_pid=evs_by_pid,
            allowed_ev_set=k3_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )
        p27b_rr = p27b_ret_idx[(mod, TARGET_FEATURE)]
        if int(p27b_rr["confirmed_return_units"]) != ret_all["confirmed_return_units"]:
            raise RuntimeError(f"Phase 27B confirmed_return_units mismatch for {mod}")

        base_prop_pct = ret_all["_raw_part_prop_pct"]
        base_any_pct = float(ret_all["confirmed_return_participant_any_pct"])
        for rr in (ret_all, ret_k3):
            raw_unit_pct = rr.pop("_raw_unit_pct")
            raw_prop_pct = rr.pop("_raw_part_prop_pct")
            rr["sen07_scope"] = rr.pop("phase26_sen03_scope")
            rr["participant_mean_event_return_pct"] = fmt_val(raw_prop_pct, 4)
            rr["unit_return_pct"] = fmt_val(raw_unit_pct, 4)
            rr["delta_part_mean_ret_pct_vs_k3k2"] = fmt_val(raw_prop_pct - base_prop_pct)
            rr["delta_part_any_ret_pct_vs_k3k2"] = fmt_val(float(rr["confirmed_return_participant_any_pct"]) - base_any_pct)
            return_comp_rows.append(rr)

        plot_data[mod] = {
            "modality": mod,
            "tier": tier,
            "bins": bin_plot_pts,
            "slope": slope_plot,
            "ret_all_pct": float(ret_all["participant_mean_event_return_pct"]),
            "ret_k3_pct": float(ret_k3["participant_mean_event_return_pct"]),
        }

    # Explicit isolation / exclusion audit summary rows for ACC_VM2_MEAN_STD_G (Tier-3) & GYR (Tier-4)
    for mod in ("acc_neck", "acc_chest"):
        vm2_bl = [r for r in bl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == "ACC_VM2_MEAN_STD_G" and r["baseline_eligible"] == "True"]
        attrition_rows.append({
            "record_type": "ISOLATED_STRATUM_AUDIT",
            "modality_device_stratum": mod,
            "source_feature": "ACC_VM2_MEAN_STD_G",
            "outcome_tier": tier_lookup[(mod, "ACC_VM2_MEAN_STD_G")],
            "event_id": f"MULTI_{len(vm2_bl)}_EVENTS",
            "participant_id": f"Np={len({r['participant_id'] for r in vm2_bl})}",
            "axis_configuration": "VM2_DEGRADED_2AXIS_ISOLATED",
            "axis_category": "TIER3_DESCRIPTIVE_NEVER_POOL_WITH_VM3",
            "participant_dropped_from_k3_only": False,
            "baseline_eligible": f"{len(vm2_bl)}/{len([r for r in bl_rows if r['modality_device_stratum']==mod and r['source_feature']=='ACC_VM2_MEAN_STD_G'])}",
            "baseline_status": "BASELINE_STABLE_LOW_VAR_FLOORED",
            "eligible_bins_count": "NA",
            "w1_post_000_030_delta": "NA",
            "w2_post_030_060_delta": "NA",
            "w3_post_060_120_delta": "NA",
            "w4_post_120_180_delta": "NA",
            "w5_post_180_300_delta": "NA",
            "slope_status": "NA",
            "slope_per_min": "NA",
            "return_status": "NA",
            "time_to_baseline_s": "NA",
            "isolation_note": "ISOLATED_TIER3_DESCRIPTIVE_SMALL_CLUSTER_NP_LT_25_NEVER_POOLED_WITH_VM3",
            "cross_device_sync_status": "UNVERIFIED",
        })

    gyr_bl = [r for r in bl_rows if r["source_feature"] == "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS"]
    gyr_elig = sum(1 for r in gyr_bl if r["baseline_eligible"] == "True")
    if gyr_elig != 0:
        raise RuntimeError(f"Expected 0 eligible GYR rows, got {gyr_elig}")
    attrition_rows.append({
        "record_type": "EXCLUDED_TIER4_AUDIT",
        "modality_device_stratum": "mov_gyr",
        "source_feature": "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS",
        "outcome_tier": tier_lookup[("mov_gyr", "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS")],
        "event_id": f"ALL_{len(gyr_bl)}_CHANNEL_ROWS_EXCLUDED",
        "participant_id": "Np=0_ELIGIBLE",
        "axis_configuration": "UNVERIFIED_GYR_UNITS",
        "axis_category": "TIER4_EXCLUDED_PRESERVE_NAN",
        "participant_dropped_from_k3_only": False,
        "baseline_eligible": f"0/{len(gyr_bl)}",
        "baseline_status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
        "eligible_bins_count": 0,
        "w1_post_000_030_delta": "NaN",
        "w2_post_030_060_delta": "NaN",
        "w3_post_060_120_delta": "NaN",
        "w4_post_120_180_delta": "NaN",
        "w5_post_180_300_delta": "NaN",
        "slope_status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
        "slope_per_min": "NaN",
        "return_status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
        "time_to_baseline_s": "NaN",
        "isolation_note": "EXCLUDED_TIER4_UNVERIFIED_GYR_UNITS_PRESERVE_NAN",
        "cross_device_sync_status": "UNVERIFIED",
    })

    return {
        "trajectory_comparison_rows": traj_comp_rows,
        "return_comparison_rows": return_comp_rows,
        "attrition_rows": attrition_rows,
        "plot_data": plot_data,
    }


def render_sen07_device_svg(mod: str, info: dict[str, Any]) -> str:
    """Render standalone single-device SVG (Neck or Chest ACC never pooled) comparing K3+K2 vs K3-only."""
    w, h = 760, 400
    px0, py0, pw, ph = 82, 92, 625, 222
    pts = info["bins"]
    sl = info["slope"]

    y_vals = [0.0]
    for pt in pts:
        y_vals.extend([pt["all_lo"], pt["all_hi"], pt["k3_lo"], pt["k3_hi"]])
    lo_y, hi_y = min(y_vals), max(y_vals)
    sp = max(1e-6, hi_y - lo_y)
    lo_y -= 0.12 * sp
    hi_y += 0.12 * sp

    def py(v: float) -> float:
        return py0 + ph - (v - lo_y) / (hi_y - lo_y) * ph

    def px(bi: int) -> float:
        return px0 + 48 + bi * ((pw - 96) / 4.0)

    title_dev = MODALITY_TITLES.get(mod, mod.upper())
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_07 Axis Stratification ({title_dev} Only): ACC_HP_DYN_VAR_G2</text>',
        f'<text x="{w/2:.1f}" y="45" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">K3+K2 (Primary All-Eligible) vs Intact 3-Axis K3-Only (VM3_ELIGIBLE_3AXIS) | B=2,000 PCG64 95% CIs | sync=UNVERIFIED</text>',
        f'<line x1="175" y1="64" x2="205" y2="64" stroke="#1d4ed8" stroke-width="2.4"/><text x="212" y="68" font-family="Arial, sans-serif" font-size="10.5" fill="#111827">K3+K2 Full (Np={pts[0]["all_np"]}, Ne={pts[0]["all_ne"]}w1)</text>',
        f'<line x1="425" y1="64" x2="455" y2="64" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,3"/><text x="462" y="68" font-family="Arial, sans-serif" font-size="10.5" fill="#111827">K3-Only Intact 3-Axis (Np={pts[0]["k3_np"]}, Ne={pts[0]["k3_ne"]}w1)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>',
        f'<line x1="{px0}" y1="{py(0.0):.1f}" x2="{px0 + pw}" y2="{py(0.0):.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>',
        f'<text x="{px0 - 8}" y="{py(hi_y) + 12:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="9.5" fill="#4b5563">{hi_y:.2f}</text>',
        f'<text x="{px0 - 8}" y="{py(0.0) + 3:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="9.5" fill="#4b5563">0.00</text>',
        f'<text x="{px0 - 8}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="9.5" fill="#4b5563">{lo_y:.2f}</text>',
        f'<text x="22" y="{py0 + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {py0 + ph/2:.1f})" font-family="Arial, sans-serif" font-size="10.5" fill="#374151">Delta_log10 vs Preictal Baseline</text>',
    ]

    all_line, k3_line = [], []
    for bi, pt in enumerate(pts):
        x_a = px(bi) - 8.0
        x_k = px(bi) + 8.0
        parts.append(f'<line x1="{x_a:.1f}" y1="{py(pt["all_lo"]):.1f}" x2="{x_a:.1f}" y2="{py(pt["all_hi"]):.1f}" stroke="#93c5fd" stroke-width="2.2"/>')
        parts.append(f'<line x1="{x_k:.1f}" y1="{py(pt["k3_lo"]):.1f}" x2="{x_k:.1f}" y2="{py(pt["k3_hi"]):.1f}" stroke="#fca5a5" stroke-width="2.2"/>')
        all_line.append(f'{x_a:.1f},{py(pt["all_med"]):.1f}')
        k3_line.append(f'{x_k:.1f},{py(pt["k3_med"]):.1f}')
        parts.append(f'<circle cx="{x_a:.1f}" cy="{py(pt["all_med"]):.1f}" r="3.8" fill="#1d4ed8"/>')
        parts.append(f'<rect x="{x_k - 3.4:.1f}" y="{py(pt["k3_med"]) - 3.4:.1f}" width="6.8" height="6.8" fill="#dc2626"/>')
        parts.append(f'<text x="{px(bi):.1f}" y="{py0 + ph + 18:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#374151">{BIN_SHORT_LABEL[pt["bin"]]}</text>')
        parts.append(f'<text x="{px(bi):.1f}" y="{py0 + ph + 33:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#6b7280">Np={pt["all_np"]} vs {pt["k3_np"]}</text>')

    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.2" points="{" ".join(all_line)}"/>')
    parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,3" points="{" ".join(k3_line)}"/>')
    parts.append(
        f'<text x="{w/2:.1f}" y="{h - 28}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#111827">'
        f'Slope (/min): K3+K2={sl["all_med"]:.4f} [{sl["all_lo"]:.4f}, {sl["all_hi"]:.4f}] (Np={sl["all_np"]}, Ne={sl["all_ne"]}) | '
        f'K3-Only={sl["k3_med"]:.4f} [{sl["k3_lo"]:.4f}, {sl["k3_hi"]:.4f}] (Np={sl["k3_np"]}, Ne={sl["k3_ne"]})</text>'
    )
    parts.append(
        f'<text x="{w/2:.1f}" y="{h - 11}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9.5" fill="#4b5563">'
        f'Confirmed Return (Part Mean): K3+K2={info["ret_all_pct"]:.2f}% vs K3-Only={info["ret_k3_pct"]:.2f}% | '
        f'{title_dev} analyzed strictly independently; never pooled with other device or VM2.</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
