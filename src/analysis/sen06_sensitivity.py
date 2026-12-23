"""Phase 28G — SEN_06: Dual-Channel EEG Aggregation vs Channel-Specific Sensitivity.

Executes strictly Phase 26 registered SEN_06 across the five active EEG spectral
features (Tier 1: EEG_REL_DELTA, EEG_SPECTRAL_ENTROPY; Tier 2: EEG_REL_THETA,
EEG_REL_ALPHA, EEG_REL_BETA), while preserving the four Tier-4 EEG strata as
strictly excluded / NaN.

Compares:
1. Primary intra-event 2-channel aggregated participant-equal-weighted summary
   (Channel -> Event median -> Participant median 1/Np -> Cohort).
2. Channel-stratified participant summaries for BTEleft SD, BTEright SD, and
   CROSStop SD, consolidating Phase 27C SEN06_CH_* bootstrap 95% CIs verbatim
   (preserving small-cluster warnings Np < 25 on BTEleft SD and BTEright SD).
3. Strictly homogeneous montage-pair-matched within-event comparisons
   (BTEleft SD + CROSStop SD; BTEright SD + CROSStop SD; BTEleft SD + BTEright SD)
   without pooling disparate montages or fabricating new CIs/p-values.
4. Dual-channel return and slope shape/sign concordance vs discordance
   cross-tabulation (e.g., 25/55 discordant channel return on EEG_REL_DELTA).

Strictly descriptive + pre-existing Phase 27C bootstrap CI consolidation only:
zero new p-values, zero hypothesis tests, zero FDR adjustments, zero new
bootstrap resampling, zero clinical recovery claims, cross_device_sync_status=UNVERIFIED.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.analysis.cluster_bootstrap import EEG_SENSITIVITY_CHANNELS, SMALL_CLUSTER_WARN_THRESHOLD
from src.analysis.descriptive_stats import classify_slope_shape, fmt_val, summarize_numeric
from src.analysis.sen03_sensitivity import BIN_SHORT_LABEL
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

ACTIVE_EEG_FEATURES: tuple[str, ...] = tuple(
    s.source_feature
    for s in FROZEN_CANDIDATE_SPECS
    if s.modality_device_stratum == "eeg" and s.source_feature not in {
        "EEG_HJORTH_ACTIVITY",
        "EEG_HJORTH_MOBILITY",
        "EEG_AMP_IQR_UV",
        "EEG_LOW_VOLT_PGES_PROXY",
    }
)

EXCLUDED_EEG_FEATURES: tuple[str, ...] = (
    "EEG_HJORTH_ACTIVITY",
    "EEG_HJORTH_MOBILITY",
    "EEG_AMP_IQR_UV",
    "EEG_LOW_VOLT_PGES_PROXY",
)

HOMOGENEOUS_MONTAGE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("BTEleft SD + CROSStop SD", "BTEleft SD", "CROSStop SD"),
    ("BTEright SD + CROSStop SD", "BTEright SD", "CROSStop SD"),
    ("BTEleft SD + BTEright SD", "BTEleft SD", "BTEright SD"),
)

CH_SCOPE_MAP: dict[str, str] = {
    "BTEleft SD": "SEN06_CH_BTEleft_SD",
    "BTEright SD": "SEN06_CH_BTEright_SD",
    "CROSStop SD": "SEN06_CH_CROSStop_SD",
}


def _participant_collapse(ev_vals_by_pid: dict[str, list[float]]) -> tuple[list[float], int, int]:
    """Collapse event values -> participant medians (1/Np) -> cohort vector."""
    p_vals: list[float] = []
    n_ev = 0
    n_rep = 0
    for pid in sorted(ev_vals_by_pid.keys()):
        vals = ev_vals_by_pid[pid]
        if vals:
            p_vals.append(float(np.median(vals)))
            n_ev += len(vals)
            if len(vals) >= 2:
                n_rep += 1
    return p_vals, n_ev, n_rep


def run_sen06_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
    p27b_cohort_rows: list[dict[str, str]],
    p27b_ret_rows: list[dict[str, str]],
    p27c_boot_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Execute strictly registered SEN_06 EEG montage/channel sensitivity analysis."""
    bl_rows = [r for r in p25b_tables["bl"] if r["modality_device_stratum"] == "eeg"]
    dl_rows = [r for r in p25b_tables["dl"] if r["modality_device_stratum"] == "eeg"]
    sl_rows = [r for r in p25b_tables["sl"] if r["modality_device_stratum"] == "eeg"]
    tb_rows = [r for r in p25b_tables["tb"] if r["modality_device_stratum"] == "eeg"]
    ev_rows = p25b_tables["ev"]

    if len(ev_rows) != 55:
        raise RuntimeError(f"Expected 55 cohort events, got {len(ev_rows)}")
    ev_pid = {r["event_id"]: r["participant_id"] for r in ev_rows}
    if len(set(ev_pid.values())) != 37:
        raise RuntimeError(f"Expected 37 participants, got {len(set(ev_pid.values()))}")

    # Index Phase 27B and Phase 27C references for strict exact-match reconciliation
    p27b_idx: dict[tuple[str, str, str], dict[str, str]] = {
        (r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27b_cohort_rows
        if r["modality_device_stratum"] == "eeg"
    }
    p27b_ret_idx: dict[str, dict[str, str]] = {
        r["source_feature"]: r
        for r in p27b_ret_rows
        if r["modality_device_stratum"] == "eeg"
    }
    p27c_idx: dict[tuple[str, str, str], dict[str, str]] = {
        (r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in p27c_boot_rows
        if r["modality_device_stratum"] == "eeg"
    }

    # Index Phase 25B EEG rows
    bl_by_f_ev_ch: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in bl_rows:
        bl_by_f_ev_ch[(r["source_feature"], r["event_id"], r["source_channel"])] = r

    dl_by_f_ev_b_ch: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for r in dl_rows:
        dl_by_f_ev_b_ch[(r["source_feature"], r["event_id"], r["bin_name"], r["source_channel"])] = r

    sl_by_f_ev_ch: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in sl_rows:
        sl_by_f_ev_ch[(r["source_feature"], r["event_id"], r["source_channel"])] = r

    tb_by_f_ev_ch: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in tb_rows:
        tb_by_f_ev_ch[(r["source_feature"], r["event_id"], r["source_channel"])] = r

    # Map each event to its exact raw axis_configuration and EEG channels
    ev_channels: dict[str, tuple[str, ...]] = {}
    ev_axis_cfg: dict[str, str] = {}
    for eid in sorted(ev_pid.keys()):
        rows_e = [r for r in bl_rows if r["source_feature"] == "EEG_REL_DELTA" and r["event_id"] == eid]
        chs = tuple(sorted(r["source_channel"] for r in rows_e))
        cfgs = {r["axis_configuration"] for r in rows_e}
        if len(chs) != 2 or len(cfgs) != 1:
            raise RuntimeError(f"Unexpected EEG channel layout for {eid}: chs={chs}, cfgs={cfgs}")
        ev_channels[eid] = chs
        ev_axis_cfg[eid] = next(iter(cfgs))

    pair_counts = Counter(ev_axis_cfg.values())
    expected_pairs = {
        "BTEleft SD + CROSStop SD": 28,
        "BTEright SD + CROSStop SD": 16,
        "BTEleft SD + BTEright SD": 11,
    }
    if dict(pair_counts) != expected_pairs:
        raise RuntimeError(f"Homogeneous montage distribution mismatch: {dict(pair_counts)} != {expected_pairs}")

    norm_lookup = {s.source_feature: s.normalization_mode for s in FROZEN_CANDIDATE_SPECS if s.modality_device_stratum == "eeg"}

    channel_summary_rows: list[dict[str, Any]] = []
    matched_pair_rows: list[dict[str, Any]] = []
    discordance_rows: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    plot_traj_data: dict[str, dict[str, Any]] = {}
    plot_pair_data: dict[str, dict[str, Any]] = {}

    for fid in ACTIVE_EEG_FEATURES:
        tier = tier_lookup[("eeg", fid)]
        norm_mode = norm_lookup[fid]

        # ------------------------------------------------------------------
        # 1) Intra-event aggregated + channel-specific summary (Consolidating Phase 27B/27C)
        # ------------------------------------------------------------------
        agg_meds_by_desc: dict[str, float] = {}
        scopes: tuple[tuple[str, str | None], ...] = (
            ("PARTICIPANT_EQUAL_WEIGHT", None),
            ("SEN06_CH_BTEleft_SD", "BTEleft SD"),
            ("SEN06_CH_BTEright_SD", "BTEright SD"),
            ("SEN06_CH_CROSStop_SD", "CROSStop SD"),
        )

        # Track per-channel trajectory/slope/return stats for plots & reconciliation
        scope_series: dict[str, dict[str, Any]] = {}

        for scope_name, ch_filter in scopes:
            bin_pts: list[dict[str, Any]] = []
            for b in POSTICTAL_BINS:
                ev_vals_pid: dict[str, list[float]] = defaultdict(list)
                for eid in sorted(ev_pid.keys()):
                    pid = ev_pid[eid]
                    chs_here = (ch_filter,) if ch_filter else ev_channels[eid]
                    elig_vals = []
                    for ch in chs_here:
                        dr = dl_by_f_ev_b_ch.get((fid, eid, b, ch))
                        if dr and dr["delta_eligibility_status"] == "ELIGIBLE":
                            elig_vals.append(float(dr["delta_value"]))
                    if elig_vals:
                        ev_vals_pid[pid].append(float(np.median(elig_vals)))

                p_vals, n_ev, n_rep = _participant_collapse(ev_vals_pid)
                st = summarize_numeric(p_vals)
                if ch_filter is None:
                    agg_meds_by_desc[b] = st["median"]

                # Reconcile strictly against Phase 27B and Phase 27C
                p27b_r = p27b_idx.get((fid, scope_name, f"delta_{b}"))
                if p27b_r is not None:
                    if int(p27b_r["eligible_participants"]) != st["n"]:
                        raise RuntimeError(f"Phase 27B Np mismatch on {fid}/{scope_name}/{b}: {p27b_r['eligible_participants']} vs {st['n']}")
                    if not math.isclose(float(p27b_r["median"]), st["median"], rel_tol=1e-6, abs_tol=1e-12):
                        raise RuntimeError(f"Phase 27B median mismatch on {fid}/{scope_name}/{b}")

                p27c_r = p27c_idx.get((fid, scope_name, b))
                if p27c_r is None:
                    raise RuntimeError(f"Missing Phase 27C row for {fid}/{scope_name}/{b}")
                if int(p27c_r["eligible_participants"]) != st["n"]:
                    raise RuntimeError(f"Phase 27C Np mismatch on {fid}/{scope_name}/{b}")
                if not math.isclose(float(p27c_r["observed_participant_median"]), st["median"], rel_tol=1e-6, abs_tol=1e-12):
                    raise RuntimeError(f"Phase 27C median mismatch on {fid}/{scope_name}/{b}")

                diff_agg = st["median"] - agg_meds_by_desc[b] if ch_filter is not None else 0.0
                ci_lo = float(p27c_r["median_ci95_low"])
                ci_hi = float(p27c_r["median_ci95_high"])

                channel_summary_rows.append({
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "normalization_mode": norm_mode,
                    "analysis_scope": scope_name,
                    "channel_label": "INTRA_EVENT_2CH_MEDIAN" if ch_filter is None else ch_filter,
                    "window_or_descriptor": b,
                    "eligible_participants": st["n"],
                    "missing_participants_of_37": 37 - st["n"],
                    "contributing_events": n_ev,
                    "repeated_event_participants": n_rep,
                    "small_cluster_warning_np_lt_25": st["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                    "median": fmt_val(st["median"]),
                    "q25": fmt_val(st["q25"]),
                    "q75": fmt_val(st["q75"]),
                    "iqr": fmt_val(st["iqr"]),
                    "mean": fmt_val(st["mean"]),
                    "sd": fmt_val(st["sd"]),
                    "min": fmt_val(st["min"]),
                    "max": fmt_val(st["max"]),
                    "unit_return_pct": "NaN",
                    "participant_any_return_pct": "NaN",
                    "delta_vs_aggregated_estimate": fmt_val(diff_agg),
                    "p27c_median_ci95_low": fmt_val(ci_lo),
                    "p27c_median_ci95_high": fmt_val(ci_hi),
                    "p27c_mean_ci95_low": p27c_r["mean_ci95_low"],
                    "p27c_mean_ci95_high": p27c_r["mean_ci95_high"],
                    "p27c_bootstrap_ci_status": p27c_r["bootstrap_ci_status"],
                    "ci_provenance": "PHASE27C_REUSED_VERBATIM",
                    "cross_device_sync_status": "UNVERIFIED",
                })
                bin_pts.append({"bin": b, "med": st["median"], "ci_lo": ci_lo, "ci_hi": ci_hi, "np": st["n"], "ne": n_ev})

            # Slope descriptor
            ev_sl_pid: dict[str, list[float]] = defaultdict(list)
            for eid in sorted(ev_pid.keys()):
                pid = ev_pid[eid]
                chs_here = (ch_filter,) if ch_filter else ev_channels[eid]
                elig_sl = []
                for ch in chs_here:
                    sr = sl_by_f_ev_ch.get((fid, eid, ch))
                    if sr and sr["slope_status"] == "ELIGIBLE":
                        elig_sl.append(float(sr["slope_per_min"]))
                if elig_sl:
                    ev_sl_pid[pid].append(float(np.median(elig_sl)))

            p_sl, n_sl_ev, n_sl_rep = _participant_collapse(ev_sl_pid)
            st_sl = summarize_numeric(p_sl)
            if ch_filter is None:
                agg_meds_by_desc["slope_per_min"] = st_sl["median"]

            p27c_sl = p27c_idx.get((fid, scope_name, "slope_per_min"))
            if p27c_sl is None:
                raise RuntimeError(f"Missing Phase 27C slope row for {fid}/{scope_name}")
            if int(p27c_sl["eligible_participants"]) != st_sl["n"]:
                raise RuntimeError(f"Phase 27C slope Np mismatch on {fid}/{scope_name}")
            if not math.isclose(float(p27c_sl["observed_participant_median"]), st_sl["median"], rel_tol=1e-6, abs_tol=1e-12):
                raise RuntimeError(f"Phase 27C slope median mismatch on {fid}/{scope_name}")

            channel_summary_rows.append({
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": norm_mode,
                "analysis_scope": scope_name,
                "channel_label": "INTRA_EVENT_2CH_MEDIAN" if ch_filter is None else ch_filter,
                "window_or_descriptor": "slope_per_min",
                "eligible_participants": st_sl["n"],
                "missing_participants_of_37": 37 - st_sl["n"],
                "contributing_events": n_sl_ev,
                "repeated_event_participants": n_sl_rep,
                "small_cluster_warning_np_lt_25": st_sl["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                "median": fmt_val(st_sl["median"]),
                "q25": fmt_val(st_sl["q25"]),
                "q75": fmt_val(st_sl["q75"]),
                "iqr": fmt_val(st_sl["iqr"]),
                "mean": fmt_val(st_sl["mean"]),
                "sd": fmt_val(st_sl["sd"]),
                "min": fmt_val(st_sl["min"]),
                "max": fmt_val(st_sl["max"]),
                "unit_return_pct": "NaN",
                "participant_any_return_pct": "NaN",
                "delta_vs_aggregated_estimate": fmt_val(st_sl["median"] - agg_meds_by_desc["slope_per_min"] if ch_filter else 0.0),
                "p27c_median_ci95_low": p27c_sl["median_ci95_low"],
                "p27c_median_ci95_high": p27c_sl["median_ci95_high"],
                "p27c_mean_ci95_low": p27c_sl["mean_ci95_low"],
                "p27c_mean_ci95_high": p27c_sl["mean_ci95_high"],
                "p27c_bootstrap_ci_status": p27c_sl["bootstrap_ci_status"],
                "ci_provenance": "PHASE27C_REUSED_VERBATIM",
                "cross_device_sync_status": "UNVERIFIED",
            })

            # Confirmed return descriptor (participant mean of event return fraction * 100;
            # note Phase 27B also reports any-channel-any-event participant rate for aggregated EEG)
            ev_ret_pid: dict[str, list[float]] = defaultdict(list)
            unit_ret_flags: list[int] = []
            for eid in sorted(ev_pid.keys()):
                pid = ev_pid[eid]
                chs_here = (ch_filter,) if ch_filter else ev_channels[eid]
                elig_tb = []
                for ch in chs_here:
                    tr = tb_by_f_ev_ch.get((fid, eid, ch))
                    if tr and tr["baseline_status"].startswith("BASELINE_STABLE"):
                        elig_tb.append(1.0 if tr["return_status"] == "STATISTICAL_RETURN_CONFIRMED" else 0.0)
                        unit_ret_flags.append(1 if tr["return_status"] == "STATISTICAL_RETURN_CONFIRMED" else 0)
                if elig_tb:
                    # Event-level return indicator = 1 if any eligible channel returned (consistent with Phase 27B/SEN05)
                    ev_ret_pid[pid].append(100.0 if any(x > 0.0 for x in elig_tb) else 0.0)

            p_ret_means = [float(np.mean(ev_ret_pid[pid])) for pid in sorted(ev_ret_pid.keys())]
            p_ret_any = [100.0 if any(x > 0.0 for x in ev_ret_pid[pid]) else 0.0 for pid in sorted(ev_ret_pid.keys())]
            st_ret = summarize_numeric(p_ret_means)
            n_ret_ev = sum(len(v) for v in ev_ret_pid.values())
            n_ret_rep = sum(1 for v in ev_ret_pid.values() if len(v) >= 2)
            if ch_filter is None:
                agg_meds_by_desc["confirmed_return_pct"] = st_ret["mean"]
                # Verify Phase 27B participant-any count exact match
                p27b_rr = p27b_ret_idx[fid]
                if int(p27b_rr["confirmed_return_participants_any"]) != int(round(sum(p_ret_any) / 100.0)):
                    raise RuntimeError(f"Phase 27B any-return participant mismatch on {fid}")

            channel_summary_rows.append({
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": norm_mode,
                "analysis_scope": scope_name,
                "channel_label": "INTRA_EVENT_2CH_MEDIAN" if ch_filter is None else ch_filter,
                "window_or_descriptor": "confirmed_return_pct",
                "eligible_participants": st_ret["n"],
                "missing_participants_of_37": 37 - st_ret["n"],
                "contributing_events": n_ret_ev,
                "repeated_event_participants": n_ret_rep,
                "small_cluster_warning_np_lt_25": st_ret["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                "median": fmt_val(st_ret["median"]),
                "q25": fmt_val(st_ret["q25"]),
                "q75": fmt_val(st_ret["q75"]),
                "iqr": fmt_val(st_ret["iqr"]),
                "mean": fmt_val(st_ret["mean"]),
                "sd": fmt_val(st_ret["sd"]),
                "min": fmt_val(st_ret["min"]),
                "max": fmt_val(st_ret["max"]),
                "unit_return_pct": fmt_val(float(np.mean(unit_ret_flags) * 100.0)),
                "participant_any_return_pct": fmt_val(float(np.mean(p_ret_any))),
                "delta_vs_aggregated_estimate": fmt_val(st_ret["mean"] - agg_meds_by_desc["confirmed_return_pct"] if ch_filter else 0.0),
                "p27c_median_ci95_low": "NaN",
                "p27c_median_ci95_high": "NaN",
                "p27c_mean_ci95_low": "NaN",
                "p27c_mean_ci95_high": "NaN",
                "p27c_bootstrap_ci_status": "NOT_IN_PHASE27C_DESCRIPTIVE_ONLY",
                "ci_provenance": "DESCRIPTIVE_ONLY_NO_NEW_BOOTSTRAP",
                "cross_device_sync_status": "UNVERIFIED",
            })

            scope_series[scope_name] = {
                "bins": bin_pts,
                "slope_med": st_sl["median"],
                "slope_np": st_sl["n"],
                "ret_part_mean_pct": st_ret["mean"],
                "ret_part_any_pct": float(np.mean(p_ret_any)),
                "ret_unit_pct": float(np.mean(unit_ret_flags) * 100.0),
                "ret_np": st_ret["n"],
                "ret_ne": n_ret_ev,
            }

        plot_traj_data[fid] = {
            "feature": fid,
            "tier": tier,
            "scopes": scope_series,
        }

        # ------------------------------------------------------------------
        # 2) Strictly homogeneous montage-pair-matched within-event comparisons
        # ------------------------------------------------------------------
        pair_plot_series: dict[str, list[dict[str, Any]]] = {}
        for cfg_name, ch_a, ch_b in HOMOGENEOUS_MONTAGE_PAIRS:
            cfg_events = sorted(eid for eid, cfg in ev_axis_cfg.items() if cfg == cfg_name)
            pair_pts: list[dict[str, Any]] = []

            for desc in (*POSTICTAL_BINS, "slope_per_min"):
                ev_a_pid: dict[str, list[float]] = defaultdict(list)
                ev_b_pid: dict[str, list[float]] = defaultdict(list)
                ev_d_pid: dict[str, list[float]] = defaultdict(list)
                ev_abs_pid: dict[str, list[float]] = defaultdict(list)
                ev_gt_pid: dict[str, list[float]] = defaultdict(list)
                matched_ev_diffs: list[float] = []

                for eid in cfg_events:
                    pid = ev_pid[eid]
                    if desc == "slope_per_min":
                        ra = sl_by_f_ev_ch.get((fid, eid, ch_a))
                        rb = sl_by_f_ev_ch.get((fid, eid, ch_b))
                        ok_a = ra is not None and ra["slope_status"] == "ELIGIBLE"
                        ok_b = rb is not None and rb["slope_status"] == "ELIGIBLE"
                        va = float(ra["slope_per_min"]) if ok_a else float("nan")
                        vb = float(rb["slope_per_min"]) if ok_b else float("nan")
                    else:
                        ra = dl_by_f_ev_b_ch.get((fid, eid, desc, ch_a))
                        rb = dl_by_f_ev_b_ch.get((fid, eid, desc, ch_b))
                        ok_a = ra is not None and ra["delta_eligibility_status"] == "ELIGIBLE"
                        ok_b = rb is not None and rb["delta_eligibility_status"] == "ELIGIBLE"
                        va = float(ra["delta_value"]) if ok_a else float("nan")
                        vb = float(rb["delta_value"]) if ok_b else float("nan")

                    if ok_a and ok_b:
                        d = va - vb
                        matched_ev_diffs.append(d)
                        ev_a_pid[pid].append(va)
                        ev_b_pid[pid].append(vb)
                        ev_d_pid[pid].append(d)
                        ev_abs_pid[pid].append(abs(d))
                        ev_gt_pid[pid].append(1.0 if d > 0.0 else (0.5 if d == 0.0 else 0.0))

                p_a, n_ev_m, n_rep_m = _participant_collapse(ev_a_pid)
                p_b, _, _ = _participant_collapse(ev_b_pid)
                p_d, _, _ = _participant_collapse(ev_d_pid)
                p_abs, _, _ = _participant_collapse(ev_abs_pid)

                st_a = summarize_numeric(p_a)
                st_b = summarize_numeric(p_b)
                st_d = summarize_numeric(p_d)
                st_abs = summarize_numeric(p_abs)

                pct_ev_gt = (sum(1 for d in matched_ev_diffs if d > 0.0) / len(matched_ev_diffs) * 100.0) if matched_ev_diffs else float("nan")
                pct_part_gt = (sum(1 for d in p_d if d > 0.0) / len(p_d) * 100.0) if p_d else float("nan")

                matched_pair_rows.append({
                    "source_feature": fid,
                    "outcome_tier": tier,
                    "axis_configuration": cfg_name,
                    "contrast_direction": f"{ch_a} - {ch_b}",
                    "channel_a": ch_a,
                    "channel_b": ch_b,
                    "window_or_descriptor": desc,
                    "raw_montage_events": len(cfg_events),
                    "matched_participants": st_d["n"],
                    "matched_events": n_ev_m,
                    "repeated_matched_event_participants": n_rep_m,
                    "small_cluster_warning_np_lt_25": st_d["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                    "channel_a_participant_median": fmt_val(st_a["median"]),
                    "channel_a_participant_iqr": fmt_val(st_a["iqr"]),
                    "channel_b_participant_median": fmt_val(st_b["median"]),
                    "channel_b_participant_iqr": fmt_val(st_b["iqr"]),
                    "paired_diff_participant_median": fmt_val(st_d["median"]),
                    "paired_diff_participant_q25": fmt_val(st_d["q25"]),
                    "paired_diff_participant_q75": fmt_val(st_d["q75"]),
                    "paired_diff_participant_iqr": fmt_val(st_d["iqr"]),
                    "paired_diff_participant_mean": fmt_val(st_d["mean"]),
                    "paired_diff_participant_sd": fmt_val(st_d["sd"]),
                    "abs_diff_participant_median": fmt_val(st_abs["median"]),
                    "abs_diff_participant_iqr": fmt_val(st_abs["iqr"]),
                    "pct_matched_events_a_gt_b": fmt_val(pct_ev_gt),
                    "pct_matched_participants_a_gt_b": fmt_val(pct_part_gt),
                    "analysis_restriction": "DESCRIPTIVE_HOMOGENEOUS_MONTAGE_PAIR_ONLY_NO_POOLED_PAIRS_NO_P_VALUE",
                    "cross_device_sync_status": "UNVERIFIED",
                })
                if desc in POSTICTAL_BINS:
                    pair_pts.append({
                        "bin": desc,
                        "diff_med": st_d["median"],
                        "diff_q25": st_d["q25"],
                        "diff_q75": st_d["q75"],
                        "np": st_d["n"],
                        "ne": n_ev_m,
                    })

            pair_plot_series[cfg_name] = pair_pts

        # ------------------------------------------------------------------
        # 3) Dual-channel return & slope concordance/discordance cross-tabulation
        # ------------------------------------------------------------------
        pair_disc_summary: dict[str, dict[str, int]] = {}
        tot_conc_ret = 0
        tot_disc_ret = 0
        tot_conc_cens = 0
        tot_one_inelig = 0
        tot_both_inelig = 0
        tot_both_sl_elig = 0
        tot_conc_sl_shape = 0
        tot_disc_sl_shape = 0
        tot_same_sl_sign = 0
        tot_opp_sl_sign = 0
        tot_sl_inelig = 0
        ev_disc_flag_by_pid: dict[str, list[float]] = defaultdict(list)

        for cfg_name, ch_a, ch_b in HOMOGENEOUS_MONTAGE_PAIRS:
            cfg_events = sorted(eid for eid, cfg in ev_axis_cfg.items() if cfg == cfg_name)
            cfg_pids = {ev_pid[eid] for eid in cfg_events}

            c_conc_ret = 0
            c_disc_ret = 0
            c_cha_only_ret = 0
            c_chb_only_ret = 0
            c_conc_cens = 0
            c_one_inelig = 0
            c_both_inelig = 0

            c_both_sl_elig = 0
            c_conc_sl_shape = 0
            c_disc_sl_shape = 0
            c_same_sl_sign = 0
            c_opp_sl_sign = 0
            c_sl_inelig = 0

            cfg_disc_pid: dict[str, list[float]] = defaultdict(list)

            for eid in cfg_events:
                pid = ev_pid[eid]
                ta = tb_by_f_ev_ch[(fid, eid, ch_a)]
                tb = tb_by_f_ev_ch[(fid, eid, ch_b)]
                ea = ta["baseline_status"].startswith("BASELINE_STABLE")
                eb = tb["baseline_status"].startswith("BASELINE_STABLE")
                ra = ta["return_status"] == "STATISTICAL_RETURN_CONFIRMED"
                rb = tb["return_status"] == "STATISTICAL_RETURN_CONFIRMED"

                if ea and eb:
                    if ra and rb:
                        c_conc_ret += 1
                        cfg_disc_pid[pid].append(0.0)
                        ev_disc_flag_by_pid[pid].append(0.0)
                    elif ra or rb:
                        c_disc_ret += 1
                        if ra:
                            c_cha_only_ret += 1
                        else:
                            c_chb_only_ret += 1
                        cfg_disc_pid[pid].append(100.0)
                        ev_disc_flag_by_pid[pid].append(100.0)
                    else:
                        c_conc_cens += 1
                        cfg_disc_pid[pid].append(0.0)
                        ev_disc_flag_by_pid[pid].append(0.0)
                elif ea or eb:
                    c_one_inelig += 1
                else:
                    c_both_inelig += 1

                # Slope concordance
                sa = sl_by_f_ev_ch[(fid, eid, ch_a)]
                sb = sl_by_f_ev_ch[(fid, eid, ch_b)]
                if sa["slope_status"] == "ELIGIBLE" and sb["slope_status"] == "ELIGIBLE":
                    c_both_sl_elig += 1
                    d_vals_a = [
                        float(dl_by_f_ev_b_ch[(fid, eid, b, ch_a)]["delta_value"])
                        for b in POSTICTAL_BINS
                        if dl_by_f_ev_b_ch[(fid, eid, b, ch_a)]["delta_eligibility_status"] == "ELIGIBLE"
                    ]
                    d_vals_b = [
                        float(dl_by_f_ev_b_ch[(fid, eid, b, ch_b)]["delta_value"])
                        for b in POSTICTAL_BINS
                        if dl_by_f_ev_b_ch[(fid, eid, b, ch_b)]["delta_eligibility_status"] == "ELIGIBLE"
                    ]
                    va = float(sa["slope_per_min"])
                    vb = float(sb["slope_per_min"])
                    ra_rho = float(sa["spearman_rho"]) if sa["spearman_rho"] != "NaN" else float("nan")
                    rb_rho = float(sb["spearman_rho"]) if sb["spearman_rho"] != "NaN" else float("nan")
                    sh_a = classify_slope_shape(slope_status="ELIGIBLE", slope_val=va, rho_val=ra_rho, delta_vals_in_order=d_vals_a)
                    sh_b = classify_slope_shape(slope_status="ELIGIBLE", slope_val=vb, rho_val=rb_rho, delta_vals_in_order=d_vals_b)
                    if sh_a == sh_b:
                        c_conc_sl_shape += 1
                    else:
                        c_disc_sl_shape += 1
                    if (va > 0 and vb < 0) or (va < 0 and vb > 0):
                        c_opp_sl_sign += 1
                    else:
                        c_same_sl_sign += 1
                else:
                    c_sl_inelig += 1

            assert c_conc_ret + c_disc_ret + c_conc_cens + c_one_inelig + c_both_inelig == len(cfg_events)
            assert c_both_sl_elig + c_sl_inelig == len(cfg_events)
            assert c_conc_sl_shape + c_disc_sl_shape == c_both_sl_elig
            assert c_same_sl_sign + c_opp_sl_sign == c_both_sl_elig

            n_2ch_elig = c_conc_ret + c_disc_ret + c_conc_cens
            part_disc_pct = float(np.mean([np.mean(cfg_disc_pid[p]) for p in sorted(cfg_disc_pid.keys())])) if cfg_disc_pid else float("nan")

            discordance_rows.append({
                "source_feature": fid,
                "outcome_tier": tier,
                "axis_configuration": cfg_name,
                "channel_a": ch_a,
                "channel_b": ch_b,
                "n_events_total": len(cfg_events),
                "n_participants_total": len(cfg_pids),
                "n_both_baseline_eligible": n_2ch_elig,
                "n_concordant_confirmed_return": c_conc_ret,
                "n_discordant_single_channel_return": c_disc_ret,
                "n_channel_a_only_return": c_cha_only_ret,
                "n_channel_b_only_return": c_chb_only_ret,
                "n_concordant_right_censored": c_conc_cens,
                "n_one_channel_baseline_ineligible": c_one_inelig,
                "n_both_channels_baseline_ineligible": c_both_inelig,
                "discordant_return_pct_of_events": fmt_val(c_disc_ret / len(cfg_events) * 100.0),
                "discordant_return_pct_of_2ch_eligible": fmt_val(c_disc_ret / n_2ch_elig * 100.0 if n_2ch_elig else float("nan")),
                "participant_weighted_discordant_return_pct": fmt_val(part_disc_pct),
                "n_both_slope_eligible": c_both_sl_elig,
                "n_concordant_slope_shape": c_conc_sl_shape,
                "n_discordant_slope_shape": c_disc_sl_shape,
                "n_same_slope_sign": c_same_sl_sign,
                "n_opposite_slope_sign": c_opp_sl_sign,
                "n_one_or_both_slope_ineligible": c_sl_inelig,
                "cross_device_sync_status": "UNVERIFIED",
            })

            pair_disc_summary[cfg_name] = {
                "n_events": len(cfg_events),
                "conc_ret": c_conc_ret,
                "disc_ret": c_disc_ret,
                "conc_cens": c_conc_cens,
                "one_inelig": c_one_inelig,
                "cha_only": c_cha_only_ret,
                "chb_only": c_chb_only_ret,
            }

            tot_conc_ret += c_conc_ret
            tot_disc_ret += c_disc_ret
            tot_conc_cens += c_conc_cens
            tot_one_inelig += c_one_inelig
            tot_both_inelig += c_both_inelig
            tot_both_sl_elig += c_both_sl_elig
            tot_conc_sl_shape += c_conc_sl_shape
            tot_disc_sl_shape += c_disc_sl_shape
            tot_same_sl_sign += c_same_sl_sign
            tot_opp_sl_sign += c_opp_sl_sign
            tot_sl_inelig += c_sl_inelig

        n_all_2ch = tot_conc_ret + tot_disc_ret + tot_conc_cens
        part_all_disc_pct = float(np.mean([np.mean(ev_disc_flag_by_pid[p]) for p in sorted(ev_disc_flag_by_pid.keys())]))
        discordance_rows.append({
            "source_feature": fid,
            "outcome_tier": tier,
            "axis_configuration": "ALL_55_EVENTS_SUM_BY_CONCORDANCE_CLASS",
            "channel_a": "NA_UNPOOLED_MONTAGES",
            "channel_b": "NA_UNPOOLED_MONTAGES",
            "n_events_total": 55,
            "n_participants_total": 37,
            "n_both_baseline_eligible": n_all_2ch,
            "n_concordant_confirmed_return": tot_conc_ret,
            "n_discordant_single_channel_return": tot_disc_ret,
            "n_channel_a_only_return": "NA_UNPOOLED_MONTAGES",
            "n_channel_b_only_return": "NA_UNPOOLED_MONTAGES",
            "n_concordant_right_censored": tot_conc_cens,
            "n_one_channel_baseline_ineligible": tot_one_inelig,
            "n_both_channels_baseline_ineligible": tot_both_inelig,
            "discordant_return_pct_of_events": fmt_val(tot_disc_ret / 55.0 * 100.0),
            "discordant_return_pct_of_2ch_eligible": fmt_val(tot_disc_ret / n_all_2ch * 100.0),
            "participant_weighted_discordant_return_pct": fmt_val(part_all_disc_pct),
            "n_both_slope_eligible": tot_both_sl_elig,
            "n_concordant_slope_shape": tot_conc_sl_shape,
            "n_discordant_slope_shape": tot_disc_sl_shape,
            "n_same_slope_sign": tot_same_sl_sign,
            "n_opposite_slope_sign": tot_opp_sl_sign,
            "n_one_or_both_slope_ineligible": tot_sl_inelig,
            "cross_device_sync_status": "UNVERIFIED",
        })

        plot_pair_data[fid] = {
            "feature": fid,
            "tier": tier,
            "pair_series": pair_plot_series,
            "disc_summary": pair_disc_summary,
            "tot_disc_ret": tot_disc_ret,
            "tot_2ch_elig": n_all_2ch,
        }

        # ------------------------------------------------------------------
        # 4) Channel availability, missingness, and censoring attribution rows
        # ------------------------------------------------------------------
        for ch in EEG_SENSITIVITY_CHANNELS:
            ch_bl = [r for r in bl_rows if r["source_feature"] == fid and r["source_channel"] == ch]
            ch_dl = [r for r in dl_rows if r["source_feature"] == fid and r["source_channel"] == ch]
            ch_sl = [r for r in sl_rows if r["source_feature"] == fid and r["source_channel"] == ch]
            ch_tb = [r for r in tb_rows if r["source_feature"] == fid and r["source_channel"] == ch]

            bl_elig_pids = {r["participant_id"] for r in ch_bl if r["baseline_eligible"] == "True"}
            bl_inelig_reasons = Counter(r["exclusion_reason"] for r in ch_bl if r["baseline_eligible"] != "True")
            dl_inelig_reasons = Counter(
                r["delta_eligibility_status"] if r["delta_eligibility_status"] != "ELIGIBLE" else "ELIGIBLE"
                for r in ch_dl
            )
            tb_cnts = Counter(r["return_status"] for r in ch_tb)
            availability_rows.append({
                "source_feature": fid,
                "outcome_tier": tier,
                "channel_label": ch,
                "sen06_scope": CH_SCOPE_MAP[ch],
                "raw_channel_events": len(ch_bl),
                "raw_channel_participants": len({r["participant_id"] for r in ch_bl}),
                "baseline_eligible_events": sum(1 for r in ch_bl if r["baseline_eligible"] == "True"),
                "baseline_eligible_participants": len(bl_elig_pids),
                "small_cluster_warning_np_lt_25": len(bl_elig_pids) < SMALL_CLUSTER_WARN_THRESHOLD,
                "baseline_ineligible_events": sum(1 for r in ch_bl if r["baseline_eligible"] != "True"),
                "baseline_ineligible_details": "; ".join(f"{k}:{v}" for k, v in sorted(bl_inelig_reasons.items())) or "NONE",
                "eligible_bin_observations": dl_inelig_reasons.get("ELIGIBLE", 0),
                "bin_missing_baseline_unstable": dl_inelig_reasons.get("BASELINE_UNSTABLE", 0),
                "bin_missing_insufficient_coverage": dl_inelig_reasons.get("INSUFFICIENT_COVERAGE", 0),
                "bin_missing_right_censored": dl_inelig_reasons.get("RIGHT_CENSORED", 0),
                "slope_eligible_events": sum(1 for r in ch_sl if r["slope_status"] == "ELIGIBLE"),
                "return_confirmed_events": tb_cnts.get("STATISTICAL_RETURN_CONFIRMED", 0),
                "return_censored_300s_events": tb_cnts.get("RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN", 0),
                "return_censored_truncated_events": tb_cnts.get("RIGHT_CENSORED_TRUNCATED", 0),
                "return_censored_incomplete_bins_events": tb_cnts.get("RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS", 0),
                "inclusion_status": "INCLUDED_SEN06_ACTIVE_SPECTRAL",
                "cross_device_sync_status": "UNVERIFIED",
            })

    # Explicitly preserve the 4 Tier-4 EEG strata as non-analyzed / NaN
    for fid_ex in EXCLUDED_EEG_FEATURES:
        tier_ex = tier_lookup[("eeg", fid_ex)]
        ex_bl = [r for r in bl_rows if r["source_feature"] == fid_ex]
        n_elig_ex = sum(1 for r in ex_bl if r["baseline_eligible"] == "True")
        if n_elig_ex != 0:
            raise RuntimeError(f"Expected 0 eligible baseline rows for Tier-4 {fid_ex}, got {n_elig_ex}")
        availability_rows.append({
            "source_feature": fid_ex,
            "outcome_tier": tier_ex,
            "channel_label": "ALL_EEG_CHANNELS_EXCLUDED",
            "sen06_scope": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
            "raw_channel_events": len(ex_bl),
            "raw_channel_participants": len({r["participant_id"] for r in ex_bl}),
            "baseline_eligible_events": 0,
            "baseline_eligible_participants": 0,
            "small_cluster_warning_np_lt_25": False,
            "baseline_ineligible_events": len(ex_bl),
            "baseline_ineligible_details": "EXCLUDED_TIER4_DISALLOWED_POST_TRIM_OR_PROVISIONAL_LOW_VOLT_PGES",
            "eligible_bin_observations": 0,
            "bin_missing_baseline_unstable": 0,
            "bin_missing_insufficient_coverage": 0,
            "bin_missing_right_censored": 0,
            "slope_eligible_events": 0,
            "return_confirmed_events": 0,
            "return_censored_300s_events": 0,
            "return_censored_truncated_events": 0,
            "return_censored_incomplete_bins_events": 0,
            "inclusion_status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
            "cross_device_sync_status": "UNVERIFIED",
        })

    return {
        "channel_summary_rows": channel_summary_rows,
        "matched_pair_rows": matched_pair_rows,
        "discordance_rows": discordance_rows,
        "availability_rows": availability_rows,
        "plot_traj_data": plot_traj_data,
        "plot_pair_data": plot_pair_data,
    }


def render_sen06_channel_trajectories_svg(plot_traj_data: dict[str, dict[str, Any]]) -> str:
    """Render standalone 5-panel SVG comparing Aggregated EEG vs BTEleft SD, BTEright SD, CROSStop SD."""
    items = [plot_traj_data[fid] for fid in ACTIVE_EEG_FEATURES]
    panel_w, panel_h = 415, 225
    cols = 2
    rows_n = math.ceil(len(items) / cols)
    gap_x, gap_y = 24, 24
    left_pad, top_pad, bot_pad = 34, 82, 48
    w = left_pad * 2 + cols * panel_w + (cols - 1) * gap_x
    h = top_pad + rows_n * panel_h + max(0, rows_n - 1) * gap_y + bot_pad

    series_cfg = (
        ("PARTICIPANT_EQUAL_WEIGHT", "Aggregated (2-ch intra-event median)", "#111827", "", "2.4"),
        ("SEN06_CH_BTEleft_SD", "BTEleft SD (Np<25 warn)", "#1d4ed8", "6,3", "2.0"),
        ("SEN06_CH_BTEright_SD", "BTEright SD (Np<25 warn)", "#dc2626", "4,3", "2.0"),
        ("SEN06_CH_CROSStop_SD", "CROSStop SD (Np>=25)", "#059669", "2,2", "2.1"),
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_06 EEG Sensitivity: Intra-Event 2-Ch Median vs Channel-Stratified Trajectories</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Participant-equal-weighted medians across 5 active EEG spectral features (Tier-4 excluded NaN) | Phase 27C bootstrap CIs noted | sync=UNVERIFIED</text>',
    ]
    # Legend
    lx = 34
    for _, lbl, col, dash, sw in series_cfg:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="60" x2="{lx + 20}" y2="60" stroke="{col}" stroke-width="{sw}"{da}/>')
        parts.append(f'<text x="{lx + 25}" y="64" font-family="Arial, sans-serif" font-size="10" fill="#111827">{lbl}</text>')
        lx += 210

    for idx, it in enumerate(items):
        col = idx % cols
        row = idx // cols
        x0 = left_pad + col * (panel_w + gap_x)
        y0 = top_pad + row * (panel_h + gap_y)
        px0, py0 = x0 + 54, y0 + 28
        pw, ph = panel_w - 68, panel_h - 76

        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x0 + 10}" y="{y0 + 17}" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#111827">{it["feature"]} ({it["tier"][:6]})</text>')

        y_vals = [0.0]
        for s_name, _, _, _, _ in series_cfg:
            for pt in it["scopes"][s_name]["bins"]:
                if math.isfinite(pt["med"]):
                    y_vals.append(pt["med"])
        lo_y, hi_y = min(y_vals), max(y_vals)
        sp = max(1e-6, hi_y - lo_y)
        lo_y -= 0.16 * sp
        hi_y += 0.16 * sp

        def py(v: float) -> float:
            return py0 + ph - (v - lo_y) / (hi_y - lo_y) * ph

        def px(bi: int) -> float:
            return px0 + 16 + bi * ((pw - 32) / 4.0)

        parts.append(f'<line x1="{px0}" y1="{py(0.0):.1f}" x2="{px0 + pw}" y2="{py(0.0):.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{px0 - 4}" y="{py(hi_y) + 9:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{hi_y:.3g}</text>')
        parts.append(f'<text x="{px0 - 4}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{lo_y:.3g}</text>')

        offsets = {"PARTICIPANT_EQUAL_WEIGHT": -3.0, "SEN06_CH_BTEleft_SD": -1.0, "SEN06_CH_BTEright_SD": 1.0, "SEN06_CH_CROSStop_SD": 3.0}
        for s_name, _, stroke_col, dash, sw in series_cfg:
            pts_str = []
            for bi, pt in enumerate(it["scopes"][s_name]["bins"]):
                xp = px(bi) + offsets[s_name]
                yp = py(pt["med"])
                pts_str.append(f"{xp:.1f},{yp:.1f}")
                parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="2.6" fill="{stroke_col}"/>')
            da = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<polyline fill="none" stroke="{stroke_col}" stroke-width="{sw}"{da} points="{" ".join(pts_str)}"/>')

        for bi, b in enumerate(POSTICTAL_BINS):
            parts.append(f'<text x="{px(bi):.1f}" y="{py0 + ph + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#374151">{BIN_SHORT_LABEL[b]}</text>')

        sc = it["scopes"]
        n_line = (
            f'Np (Slp): Agg={sc["PARTICIPANT_EQUAL_WEIGHT"]["slope_np"]} '
            f'BTEl={sc["SEN06_CH_BTEleft_SD"]["slope_np"]}* '
            f'BTEr={sc["SEN06_CH_BTEright_SD"]["slope_np"]}* '
            f'CT={sc["SEN06_CH_CROSStop_SD"]["slope_np"]}'
        )
        r_line = (
            f'Ret% (PartMean): Agg={sc["PARTICIPANT_EQUAL_WEIGHT"]["ret_part_mean_pct"]:.1f}% | '
            f'BTEl={sc["SEN06_CH_BTEleft_SD"]["ret_part_mean_pct"]:.1f}% | '
            f'BTEr={sc["SEN06_CH_BTEright_SD"]["ret_part_mean_pct"]:.1f}% | '
            f'CT={sc["SEN06_CH_CROSStop_SD"]["ret_part_mean_pct"]:.1f}%'
        )
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 20:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#374151">{n_line}</text>')
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 8:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#4b5563">{r_line}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">* BTEleft SD and BTEright SD carry Phase 27C VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN (Np &lt; 25). Zero new CIs or p-values computed.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_sen06_matched_pairs_svg(plot_pair_data: dict[str, dict[str, Any]]) -> str:
    """Render standalone unpooled SVG of homogeneous within-event pair differences & return discordance."""
    items = [plot_pair_data[fid] for fid in ACTIVE_EEG_FEATURES]
    row_h = 148
    left_pad, top_pad, bot_pad = 30, 82, 46
    w = 900
    h = top_pad + len(items) * row_h + bot_pad

    pair_styles = (
        ("BTEleft SD + CROSStop SD", "BTEleft - CROSStop (28 ev)", "#1d4ed8"),
        ("BTEright SD + CROSStop SD", "BTEright - CROSStop (16 ev)", "#dc2626"),
        ("BTEleft SD + BTEright SD", "BTEleft - BTEright (11 ev)", "#7c3aed"),
    )
    disc_colors = (
        ("conc_ret", "Concordant Return", "#059669"),
        ("disc_ret", "Discordant 1-Ch Return", "#f59e0b"),
        ("conc_cens", "Concordant Censored", "#64748b"),
        ("one_inelig", "1-Ch Baseline Ineligible", "#cbd5e1"),
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_06 Homogeneous Montage-Pair Differences &amp; Return Discordance (Unpooled)</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Left: participant median paired channel differences strictly within homogeneous montages (Np&lt;25 warn) | Right: 55-event return concordance</text>',
    ]
    lx = 30
    for _, lbl, col in pair_styles:
        parts.append(f'<line x1="{lx}" y1="60" x2="{lx + 16}" y2="60" stroke="{col}" stroke-width="2.2"/><text x="{lx + 20}" y="64" font-family="Arial, sans-serif" font-size="9.5" fill="#111827">{lbl}</text>')
        lx += 165
    lx += 15
    for _, lbl, col in disc_colors:
        parts.append(f'<rect x="{lx}" y="53" width="10" height="10" fill="{col}"/><text x="{lx + 14}" y="62" font-family="Arial, sans-serif" font-size="9.5" fill="#111827">{lbl}</text>')
        lx += 130

    for idx, it in enumerate(items):
        y0 = top_pad + idx * row_h
        parts.append(f'<rect x="24" y="{y0}" width="{w - 48}" height="{row_h - 10}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
        parts.append(f'<text x="36" y="{y0 + 18}" font-family="Arial, sans-serif" font-size="11" font-weight="bold" fill="#111827">{it["feature"]} ({it["tier"][:6]}) — Discordant return: {it["tot_disc_ret"]}/55 events ({it["tot_disc_ret"]}/{it["tot_2ch_elig"]} dual-elig)</text>')

        # Left subpanel: matched pair difference medians across w1..w5
        lx0, ly0, lw, lh = 86, y0 + 28, 370, 86
        y_vals = [0.0]
        for cfg_name, _, _ in pair_styles:
            for pt in it["pair_series"][cfg_name]:
                if math.isfinite(pt["diff_med"]):
                    y_vals.append(pt["diff_med"])
        lo_y, hi_y = min(y_vals), max(y_vals)
        sp = max(1e-6, hi_y - lo_y)
        lo_y -= 0.18 * sp
        hi_y += 0.18 * sp

        def py(v: float) -> float:
            return ly0 + lh - (v - lo_y) / (hi_y - lo_y) * lh

        def px(bi: int) -> float:
            return lx0 + 16 + bi * ((lw - 32) / 4.0)

        parts.append(f'<line x1="{lx0}" y1="{py(0.0):.1f}" x2="{lx0 + lw}" y2="{py(0.0):.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{lx0 - 5}" y="{py(hi_y) + 8:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{hi_y:.3g}</text>')
        parts.append(f'<text x="{lx0 - 5}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{lo_y:.3g}</text>')

        for pi, (cfg_name, _, col) in enumerate(pair_styles):
            pts = []
            for bi, pt in enumerate(it["pair_series"][cfg_name]):
                if math.isfinite(pt["diff_med"]):
                    xp = px(bi) + (pi - 1) * 2.5
                    yp = py(pt["diff_med"])
                    pts.append(f"{xp:.1f},{yp:.1f}")
                    parts.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="2.4" fill="{col}"/>')
            if len(pts) >= 2:
                parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>')

        for bi, b in enumerate(POSTICTAL_BINS):
            parts.append(f'<text x="{px(bi):.1f}" y="{ly0 + lh + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#374151">{BIN_SHORT_LABEL[b]}</text>')

        # Right subpanel: horizontal stacked bars per homogeneous pair (raw counts scaled by 28 max)
        bx0, bar_w_max = 615, 235
        ds = it["disc_summary"]
        for pi, (cfg_name, _, _) in enumerate(pair_styles):
            by = y0 + 34 + pi * 28
            d = ds[cfg_name]
            short_cfg = cfg_name.replace(" SD", "")
            parts.append(f'<text x="{bx0 - 8}" y="{by + 12}" text-anchor="end" font-family="Arial, sans-serif" font-size="9" fill="#111827">{short_cfg} ({d["n_events"]})</text>')
            cur_x = float(bx0)
            for key, _, col in disc_colors:
                cnt = d[key]
                seg_w = (cnt / 28.0) * bar_w_max
                if seg_w > 0:
                    parts.append(f'<rect x="{cur_x:.1f}" y="{by}" width="{seg_w:.1f}" height="16" fill="{col}"/>')
                    if cnt >= 2:
                        tcol = "#ffffff" if key != "one_inelig" else "#111827"
                        parts.append(f'<text x="{cur_x + seg_w / 2:.1f}" y="{by + 11.5}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" font-weight="bold" fill="{tcol}">{cnt}</text>')
                    cur_x += seg_w

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">Descriptive SEN_06 only: homogeneous montages are NEVER pooled across disparate configurations; zero p-values or new bootstrap CIs.</text>')
    parts.append("</svg>")
    return "\n".join(parts)
