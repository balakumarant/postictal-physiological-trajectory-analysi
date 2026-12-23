"""Phase 28E — SEN_04: Exclude Severely Truncated Runs (<120 seconds) Sensitivity Analysis.

Executes strictly Phase 26 registered SEN_04 (`Exclude Severely Truncated Runs <120 s`):
Compares all-eligible observations (55 events, 37 participants) against the cohort
excluding ONLY the 3 severely truncated events (<120 s postictal observation):
- `sub-115_ses-01_run-52_ev01` (1.00 s) — multi-event participant retained (6 -> 5)
- `sub-125_ses-01_run-37_ev01` (10.00 s) — multi-event participant retained as singleton (2 -> 1)
- `sub-093_ses-01_run-63_ev01` (49.00 s) — singleton participant lost completely (37 -> 36 N_p)

Evaluates early postictal bins (`post_000_030` w1, `post_030_060` w2), discrete
statistical-return & right-censoring proportions, and deterministic B=2,000 PCG64
participant-cluster bootstrap 95% CIs across Tier-1/2 strata (plus tagged Tier-3
sparse extensions; Tier-4 strictly excluded). Late-partial final-bin events (277 s,
297 s, 299 s) remain untouched; slopes already exclude <120 s runs per Phase 25A.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from src.analysis.cluster_bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    N_TOTAL_PARTICIPANTS,
    SMALL_CLUSTER_WARN_THRESHOLD,
    generate_participant_bootstrap_indices,
)
from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val, summarize_numeric
from src.analysis.sen02_sensitivity import MODALITY_TITLES, _bootstrap_with_zero_var_guard
from src.analysis.sen03_sensitivity import BIN_SHORT_LABEL, _pct_shift, _summarize_return_cohort
from src.features.trajectories import FROZEN_CANDIDATE_SPECS

EARLY_BINS: tuple[str, str] = ("post_000_030", "post_030_060")
EXPECTED_SEVERE_EVENTS: tuple[tuple[str, str, float], ...] = (
    ("sub-115_ses-01_run-52_ev01", "sub-115", 1.0),
    ("sub-125_ses-01_run-37_ev01", "sub-125", 10.0),
    ("sub-093_ses-01_run-63_ev01", "sub-093", 49.0),
)
SEVERE_EVENT_ID_SET = frozenset(eid for eid, _, _ in EXPECTED_SEVERE_EVENTS)
LATE_PARTIAL_EVENT_ID_SET = frozenset({
    "sub-025_ses-01_run-04_ev01",
    "sub-116_ses-01_run-24_ev01",
    "sub-121_ses-01_run-80_ev01",
})


def run_sen04_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27b_traj_rows: list[dict[str, str]],
    p27b_ret_rows: list[dict[str, str]],
    p27c_est_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Execute controlled SEN_04 sensitivity excluding only the 3 <120 s runs."""
    dl_rows = p25b_tables["dl"]
    sl_rows = p25b_tables["sl"]
    tb_rows = p25b_tables["tb"]
    ev_rows = p25b_tables["ev"]

    ev_by_id = {r["event_id"]: r for r in ev_rows}
    if len(ev_by_id) != 55:
        raise RuntimeError(f"Expected 55 events, got {len(ev_by_id)}")

    # Verify exact 3 severe <120s events and verify late-partial runs remain included
    sev_found = {
        eid for eid, er in ev_by_id.items()
        if er["right_censoring_classification"] == "SEVERE_TRUNCATION_LT_120S_RIGHT_CENSORED"
    }
    if sev_found != SEVERE_EVENT_ID_SET:
        raise RuntimeError(f"SEN_04 severe truncation event mismatch: {sorted(sev_found)}")
    for eid, pid, exp_dur in EXPECTED_SEVERE_EVENTS:
        er = ev_by_id[eid]
        if (
            er["participant_id"] != pid
            or abs(float(er["postictal_available_s"]) - exp_dur) > 1e-6
            or er["partial_final_bin_observation"] != "False"
            or er["complete_300s_observation"] != "False"
        ):
            raise RuntimeError(f"SEN_04 metadata verification failed on {eid}: {er}")

    # Confirm per Phase 25A that severe <120s events have 0 eligible slopes already
    if any(r["event_id"] in SEVERE_EVENT_ID_SET and r["slope_status"] == "ELIGIBLE" for r in sl_rows):
        raise RuntimeError("Unexpected eligible slope in a severely truncated (<120s) event!")

    kept_ev_set = set(ev_by_id.keys()) - SEVERE_EVENT_ID_SET
    if len(kept_ev_set) != 52 or not LATE_PARTIAL_EVENT_ID_SET.issubset(kept_ev_set):
        raise RuntimeError("SEN_04 kept set must have 52 events including all 3 late-partial events")

    ordered_pids = sorted({r["participant_id"] for r in ev_rows})
    if len(ordered_pids) != N_TOTAL_PARTICIPANTS:
        raise RuntimeError(f"Expected {N_TOTAL_PARTICIPANTS} participants, got {len(ordered_pids)}")
    kept_pids = sorted({ev_by_id[eid]["participant_id"] for eid in kept_ev_set})
    if len(kept_pids) != 36:
        raise RuntimeError(f"Expected 36 retained participants after excluding singleton sub-093, got {len(kept_pids)}")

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

    p27b_tr_idx = {(r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r for r in p27b_traj_rows}
    p27b_rt_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_ret_rows}
    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27c_est_rows
    }

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    tb_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in tb_rows:
        tb_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

    # 1) Participant Attrition across all 37 participants
    attr_rows: list[dict[str, Any]] = []
    for pid in ordered_pids:
        pevs = evs_by_pid[pid]
        p_sev = [eid for eid in pevs if eid in SEVERE_EVENT_ID_SET]
        p_ret = [eid for eid in pevs if eid in kept_ev_set]
        p_pfb = [eid for eid in pevs if eid in LATE_PARTIAL_EVENT_ID_SET]
        if p_sev and not p_ret:
            impact = "COMPLETE_PARTICIPANT_LOSS_SINGLETON_LT120S"
        elif p_sev and len(p_ret) == 1:
            impact = "PARTIAL_EVENT_LOSS_RETAINED_AS_SINGLETON"
        elif p_sev:
            impact = "PARTIAL_EVENT_LOSS_RETAINED_MULTI_EVENT"
        elif p_pfb:
            impact = "UNAFFECTED_LATE_PARTIAL_RETAINED"
        else:
            impact = "UNAFFECTED_BY_SEN04"
        attr_rows.append({
            "participant_id": pid,
            "total_events": len(pevs),
            "retained_sen04_events": len(p_ret),
            "excluded_severe_lt120s_events": len(p_sev),
            "retained_late_partial_events_untouched": len(p_pfb),
            "excluded_event_ids": ";".join(p_sev) if p_sev else "NONE",
            "excluded_postictal_durations_s": ";".join(ev_by_id[eid]["postictal_available_s"] for eid in p_sev) if p_sev else "NONE",
            "retained_in_sen04_cohort": str(bool(p_ret)),
            "sen04_participant_impact": impact,
        })

    early_bin_rows: list[dict[str, Any]] = []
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
            "PRIMARY_SEN04_TIER1_OR_2"
            if tier in ("TIER_1_PRIMARY_EXPLORATORY", "TIER_2_SECONDARY_EXPLORATORY")
            else "DESCRIPTIVE_EXTENSION_TIER3_SPARSE"
        )

        # 2) Early postictal bins w1 (post_000_030) and w2 (post_030_060)
        bin_series: list[dict[str, Any]] = []
        for bname in EARLY_BINS:
            vec_all = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            vec_ex = np.full(N_TOTAL_PARTICIPANTS, np.nan, dtype=np.float64)
            ev_all, ev_ex, ev_sev_dropped = set(), set(), set()
            u_all_cnt, u_ex_cnt = 0, 0

            for p_idx, pid in enumerate(ordered_pids):
                p_av, p_ex = [], []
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
                    if eid in kept_ev_set:
                        u_ex_cnt += len(units)
                        ev_ex.add(eid)
                        p_ex.append(dv)
                    else:
                        ev_sev_dropped.add(eid)
                if p_av:
                    vec_all[p_idx] = float(np.median(p_av))
                if p_ex:
                    vec_ex[p_idx] = float(np.median(p_ex))

            st_all = summarize_numeric([float(x) for x in vec_all if math.isfinite(float(x))])
            st_ex = summarize_numeric([float(x) for x in vec_ex if math.isfinite(float(x))])
            boot_all = _bootstrap_with_zero_var_guard(vec_all, boot_idx, multiplicity_matrix)
            boot_ex = _bootstrap_with_zero_var_guard(vec_ex, boot_idx, multiplicity_matrix)

            # Verify ALL_ELIGIBLE verbatim against Phase 27B & 27C
            ref27b = p27b_tr_idx[(mod, fid, bname)]
            ref27c = p27c_idx[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", bname)]
            if (
                int(ref27b["eligible_participants"]) != st_all["n"]
                or int(ref27b["contributing_events"]) != len(ev_all)
                or int(ref27c["eligible_participants"]) != st_all["n"]
            ):
                raise RuntimeError(f"SEN_04 denominator mismatch vs Phase 27B/27C on {(mod, fid, bname)}")
            if math.isfinite(st_all["median"]) and not math.isclose(float(ref27b["delta_median"]), st_all["median"], rel_tol=1e-7, abs_tol=1e-12):
                raise RuntimeError(f"SEN_04 ALL median mismatch vs Phase 27B on {(mod, fid, bname)}")

            shift = st_ex["median"] - st_all["median"]
            rshift = _pct_shift(st_ex["median"], st_all["median"])

            early_bin_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen04_scope": p26_scope,
                "normalization_mode": spec.normalization_mode,
                "bin_name": bname,
                "all_eligible_units": u_all_cnt,
                "all_eligible_events": len(ev_all),
                "all_eligible_participants": st_all["n"],
                "excl_severe_eligible_units": u_ex_cnt,
                "excl_severe_eligible_events": len(ev_ex),
                "excl_severe_eligible_participants": st_ex["n"],
                "excluded_severe_events_with_data_count": len(ev_sev_dropped),
                "excluded_severe_event_ids_with_data": ";".join(sorted(ev_sev_dropped)) if ev_sev_dropped else "NONE",
                "all_delta_median": fmt_val(st_all["median"]),
                "all_delta_iqr": fmt_val(st_all["iqr"]),
                "all_delta_mean": fmt_val(st_all["mean"]),
                "all_delta_sd": fmt_val(st_all["sd"]),
                "excl_severe_delta_median": fmt_val(st_ex["median"]),
                "excl_severe_delta_q25": fmt_val(st_ex["q25"]),
                "excl_severe_delta_q75": fmt_val(st_ex["q75"]),
                "excl_severe_delta_iqr": fmt_val(st_ex["iqr"]),
                "excl_severe_delta_mean": fmt_val(st_ex["mean"]),
                "excl_severe_delta_sd": fmt_val(st_ex["sd"]),
                "delta_shift_excl_minus_all": fmt_val(shift),
                "rel_pct_shift_vs_abs_all": rshift,
                "matches_phase27b_and_27c_all": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "phase26_sen04_scope": p26_scope,
                "comparison_domain": "EARLY_BIN_DELTA",
                "descriptor": bname,
                "unit_description": "Participant-weighted median delta",
                "all_eligible_events": len(ev_all),
                "excl_severe_eligible_events": len(ev_ex),
                "excluded_severe_events_count": len(ev_sev_dropped),
                "all_eligible_participants": st_all["n"],
                "excl_severe_eligible_participants": st_ex["n"],
                "participants_lost": st_all["n"] - st_ex["n"],
                "all_estimate": fmt_val(st_all["median"]),
                "excl_severe_estimate": fmt_val(st_ex["median"]),
                "abs_shift_excl_minus_all": fmt_val(shift),
                "rel_pct_shift_vs_abs_all": rshift,
                "matches_reference_audit": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            for c_lbl, b_res, n_e, n_u in (
                ("ALL_ELIGIBLE", boot_all, len(ev_all), u_all_cnt),
                ("EXCLUDING_SEVERE_LT120S", boot_ex, len(ev_ex), u_ex_cnt),
            ):
                uncert_rows.append({
                    "modality_device_stratum": mod,
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "phase26_sen04_scope": p26_scope,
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
                "ex_med": st_ex["median"],
                "ex_lo": boot_ex["med_ci_low"],
                "ex_hi": boot_ex["med_ci_high"],
                "ex_ne": len(ev_ex),
                "ex_np": st_ex["n"],
                "ci_valid": (
                    boot_all["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN")
                    and boot_ex["status"] in ("VALID", "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN")
                ),
            })

        # 3) Statistical Return Proportions (ALL_ELIGIBLE vs EXCLUDING_SEVERE_LT120S)
        rt_all = _summarize_return_cohort(
            mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, cohort_label="ALL_ELIGIBLE",
            ordered_pids=ordered_pids, evs_by_pid=evs_by_pid, allowed_ev_set=all_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )
        rt_ex = _summarize_return_cohort(
            mod=mod, fid=fid, tier=tier, p26_scope=p26_scope, cohort_label="EXCLUDING_SEVERE_LT120S",
            ordered_pids=ordered_pids, evs_by_pid=evs_by_pid, allowed_ev_set=kept_ev_set, tb_by_sk_ev=tb_by_sk_ev,
        )
        # Rename key from SEN_03 helper to SEN_04 clarity
        rt_all["phase26_sen04_scope"] = rt_all.pop("phase26_sen03_scope")
        rt_ex["phase26_sen04_scope"] = rt_ex.pop("phase26_sen03_scope")

        ref_rt = p27b_rt_idx[(mod, fid)]
        if (
            int(ref_rt["confirmed_return_units"]) != rt_all["confirmed_return_units"]
            or int(ref_rt["baseline_eligible_units"]) != rt_all["baseline_eligible_units"]
            or rt_ex["confirmed_return_units"] != rt_all["confirmed_return_units"]
        ):
            raise RuntimeError(f"SEN_04 return reconciliation mismatch on {(mod, fid)}")

        raw_pct_all = rt_all.pop("_raw_unit_pct")
        raw_prop_all = rt_all.pop("_raw_part_prop_pct")
        raw_pct_ex = rt_ex.pop("_raw_unit_pct")
        raw_prop_ex = rt_ex.pop("_raw_part_prop_pct")
        return_rows.extend([rt_all, rt_ex])

        ret_excl_cnt = rt_all["baseline_eligible_events"] - rt_ex["baseline_eligible_events"]
        p_prop_shift = raw_prop_ex - raw_prop_all
        comp_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "phase26_sen04_scope": p26_scope,
            "comparison_domain": "STATISTICAL_RETURN",
            "descriptor": "participant_mean_return_pct",
            "unit_description": "Participant-weighted confirmed return % (0-300s)",
            "all_eligible_events": rt_all["baseline_eligible_events"],
            "excl_severe_eligible_events": rt_ex["baseline_eligible_events"],
            "excluded_severe_events_count": ret_excl_cnt,
            "all_eligible_participants": rt_all["baseline_eligible_participants"],
            "excl_severe_eligible_participants": rt_ex["baseline_eligible_participants"],
            "participants_lost": rt_all["baseline_eligible_participants"] - rt_ex["baseline_eligible_participants"],
            "all_estimate": fmt_val(raw_prop_all, 4),
            "excl_severe_estimate": fmt_val(raw_prop_ex, 4),
            "abs_shift_excl_minus_all": fmt_val(p_prop_shift, 4),
            "rel_pct_shift_vs_abs_all": _pct_shift(raw_prop_ex, raw_prop_all),
            "matches_reference_audit": "True",
            "cross_device_sync_status": "UNVERIFIED",
        })

        plot_items[mod].append({
            "feature": fid,
            "tier": tier,
            "series": bin_series,
            "av_ret_pct": raw_pct_all,
            "ex_ret_pct": raw_pct_ex,
        })

    return {
        "early_bin_rows": early_bin_rows,
        "return_rows": return_rows,
        "comparison_rows": comp_rows,
        "attrition_rows": attr_rows,
        "uncertainty_rows": uncert_rows,
        "plot_items": dict(plot_items),
        "boot_idx": boot_idx,
        "kept_events_count": len(kept_ev_set),
        "kept_participants_count": len(kept_pids),
    }


def render_sen04_modality_svg(mod: str, items: list[dict[str, Any]]) -> str:
    """Render standalone per-modality SVG comparing All-Eligible vs Excl-<120s on w1 & w2."""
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
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_04 Severe-Truncation (&lt;120s) Exclusion (52/55 ev, 36/37 Np): {MODALITY_TITLES.get(mod, mod.upper())}</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Excludes sub-115/52 (1s), sub-125/37 (10s), sub-093/63 (49s) ONLY | w1-w2 median &amp; 95% PCG64 CI | sync=UNVERIFIED</text>',
        f'<rect x="{w/2 - 140:.1f}" y="53" width="10" height="4" fill="#1d4ed8"/><text x="{w/2 - 124:.1f}" y="58" font-family="Arial, sans-serif" font-size="10" fill="#111827">All Eligible</text>',
        f'<rect x="{w/2 + 12:.1f}" y="53" width="10" height="4" fill="#059669"/><text x="{w/2 + 28:.1f}" y="58" font-family="Arial, sans-serif" font-size="10" fill="#111827">Excl Severe (&lt;120s)</text>',
    ]

    for idx, it in enumerate(items):
        col = idx % cols
        row = idx // cols
        x0 = left_pad + col * (panel_w + gap_x)
        y0 = top_pad + row * (panel_h + gap_y)
        px0, py0 = x0 + 56, y0 + 28
        pw, ph = panel_w - 72, panel_h - 62

        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x0 + 10}" y="{y0 + 17}" font-family="Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#111827">{it["feature"]} ({it["tier"][:6]})</text>')

        y_vals = [0.0]
        for pt in it["series"]:
            for k in ("av_med", "ex_med", "av_lo", "av_hi", "ex_lo", "ex_hi"):
                if math.isfinite(pt[k]):
                    y_vals.append(pt[k])
        lo_y, hi_y = min(y_vals), max(y_vals)
        sp = max(1e-6, hi_y - lo_y)
        lo_y -= 0.14 * sp
        hi_y += 0.14 * sp

        def py(v: float) -> float:
            return py0 + ph - (v - lo_y) / (hi_y - lo_y) * ph

        z_y = py(0.0)
        parts.append(f'<line x1="{px0}" y1="{z_y:.1f}" x2="{px0 + pw}" y2="{z_y:.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{px0 - 4}" y="{py(hi_y) + 9:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{hi_y:.3g}</text>')
        parts.append(f'<text x="{px0 - 4}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{lo_y:.3g}</text>')

        xs = (px0 + pw * 0.28, px0 + pw * 0.72)
        for bi, pt in enumerate(it["series"]):
            xp = xs[bi]
            if pt["ci_valid"]:
                parts.append(f'<line x1="{xp - 7:.1f}" y1="{py(pt["av_lo"]):.1f}" x2="{xp - 7:.1f}" y2="{py(pt["av_hi"]):.1f}" stroke="#93c5fd" stroke-width="2.4"/>')
                parts.append(f'<line x1="{xp + 7:.1f}" y1="{py(pt["ex_lo"]):.1f}" x2="{xp + 7:.1f}" y2="{py(pt["ex_hi"]):.1f}" stroke="#6ee7b7" stroke-width="2.4"/>')
            if math.isfinite(pt["av_med"]):
                parts.append(f'<circle cx="{xp - 7:.1f}" cy="{py(pt["av_med"]):.1f}" r="3.6" fill="#1d4ed8"/>')
            if math.isfinite(pt["ex_med"]):
                parts.append(f'<rect x="{xp + 7 - 3.2:.1f}" y="{py(pt["ex_med"]) - 3.2:.1f}" width="6.4" height="6.4" fill="#059669"/>')
            parts.append(f'<text x="{xp:.1f}" y="{py0 + ph + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9" fill="#374151">{BIN_SHORT_LABEL[pt["bin"]]}</text>')

        w1, w2 = it["series"][0], it["series"][1]
        note = (
            f'w1:{w1["av_ne"]}->{w1["ex_ne"]}ev ({w1["av_np"]}->{w1["ex_np"]}Np) | '
            f'w2:{w2["av_ne"]}->{w2["ex_ne"]}ev | UnitRet%:{it["av_ret_pct"]:.1f}->{it["ex_ret_pct"]:.1f}%'
        )
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 6:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#4b5563">{note}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Descriptive SEN_04 early-bin sensitivity (late-partial 277s/297s/299s untouched; zero p-values)</text>')
    parts.append("</svg>")
    return "\n".join(parts)
