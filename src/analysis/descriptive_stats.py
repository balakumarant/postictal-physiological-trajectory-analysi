"""Phase 27B — Participant-Weighted Descriptive Statistics Engine (Descriptive Only).

Implements verbatim the Phase 26 SAP & Phase 27A aggregation hierarchy:
    Channel -> Event -> Participant (equal weight 1/N_p) -> Cohort

Strictly descriptive:
- ZERO hypothesis tests, ZERO p-values, ZERO FDR, ZERO bootstrap/CIs.
- ZERO smoothing, ZERO interpolation, ZERO missing-to-zero imputation.
- Tier-4 exclusions strictly preserve NO_ANALYSIS_PRESERVE_NAN.
- Cross-device synchronization remains UNVERIFIED; neck vs chest ACC & VM2 vs VM3 isolated.
"""

from __future__ import annotations

import csv
import hashlib
import math
import pathlib
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

TOTAL_PARTICIPANTS = 37
TOTAL_EVENTS = 55
SPARSE_NP_THRESHOLD = 20

EXCLUDED_STRATA_KEYS = frozenset(
    (s.modality_device_stratum, s.source_feature)
    for s in FROZEN_CANDIDATE_SPECS
    if s.feasibility_tier.startswith("INELIGIBLE_")
)


def summarize_numeric(vals: list[float]) -> dict[str, Any]:
    """Compute exact pure-NumPy descriptive statistics on finite scalar values."""
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "iqr": float("nan"),
            "mean": float("nan"),
            "sd": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    arr = np.asarray(clean, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "n": n,
        "median": float(np.median(arr)),
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n >= 2 else float("nan"),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def fmt_val(v: float | None, digits: int = 8) -> str:
    if v is None or not math.isfinite(float(v)):
        return "NaN"
    return f"{float(v):.{digits}g}"


def verify_phase27a_hashes(root: pathlib.Path) -> dict[str, str]:
    """Abort immediately if any frozen Phase 25B or Phase 26 input deviates from Phase 27A inventory."""
    inv_path = root / "data" / "analysis" / "phase27a" / "phase27a_input_inventory.csv"
    with inv_path.open("r", encoding="utf-8", newline="") as f:
        inv_rows = list(csv.DictReader(f))
    hashes: dict[str, str] = {}
    for r in inv_rows:
        p = root / r["relative_path"]
        if not p.is_file():
            raise RuntimeError(f"Frozen input missing: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != r["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on frozen input {r['filename']}: expected {r['sha256']}, got {h}")
        hashes[r["filename"]] = h
    return hashes


def classify_slope_shape(
    *,
    slope_status: str,
    slope_val: float,
    rho_val: float,
    delta_vals_in_order: list[float],
) -> str:
    """Apply Phase 26 RQ3 shape distinction without misclassifying flat NaN rho as rebound."""
    if slope_status != "ELIGIBLE" or not math.isfinite(slope_val):
        return "INSUFFICIENT_OR_INELIGIBLE"
    if len(delta_vals_in_order) >= 2:
        arr = np.asarray(delta_vals_in_order, dtype=np.float64)
        if float(np.std(arr)) <= 1e-12 or not math.isfinite(rho_val):
            return "FLAT_FLOOR_OR_CEILING"
    if rho_val <= -0.50:
        return "MONOTONIC_DECREASING"
    if rho_val >= 0.50:
        return "MONOTONIC_INCREASING"
    return "NON_MONOTONIC_REBOUND"


def load_phase25b_tables(root: pathlib.Path) -> dict[str, list[dict[str, str]]]:
    p25b = root / "data" / "features" / "phase25b"
    out: dict[str, list[dict[str, str]]] = {}
    for key, fn in (
        ("bl", "phase25b_baseline_values.csv"),
        ("dl", "phase25b_trajectory_delta.csv"),
        ("sl", "phase25b_trajectory_slopes.csv"),
        ("tb", "phase25b_time_to_baseline.csv"),
        ("ev", "phase25b_event_trajectory_summary.csv"),
        ("ps", "phase25b_participant_summary.csv"),
        ("fs", "phase25b_feature_summary.csv"),
        ("aa", "phase25b_accounting_audit.csv"),
    ):
        with (p25b / fn).open("r", encoding="utf-8", newline="") as f:
            out[key] = list(csv.DictReader(f))
    return out


def build_participant_and_descriptive_tables(
    tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Compute all Phase 27B descriptive summary tables strictly under equal-participant weight."""
    bl_rows = tables["bl"]
    dl_rows = tables["dl"]
    sl_rows = tables["sl"]
    tb_rows = tables["tb"]
    ev_rows = tables["ev"]

    all_pids = sorted({r["participant_id"] for r in bl_rows})
    assert len(all_pids) == TOTAL_PARTICIPANTS
    ev_complete_map = {r["event_id"]: (r["complete_300s_observation"] == "True") for r in ev_rows}
    ev_partial_map = {r["event_id"]: (r["partial_final_bin_observation"] == "True") for r in ev_rows}

    # Index unit rows
    bl_by_sk_ev: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        bl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(r)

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

    # Pre-group events per participant
    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in ev_rows:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    for p in evs_by_pid:
        evs_by_pid[p].sort()

    part_level_rows: list[dict[str, Any]] = []
    cohort_desc_rows: list[dict[str, Any]] = []
    traj_desc_rows: list[dict[str, Any]] = []
    slope_desc_rows: list[dict[str, Any]] = []
    ret_desc_rows: list[dict[str, Any]] = []
    miss_desc_rows: list[dict[str, Any]] = []

    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        sk = (mod, fid)
        tier = tier_lookup[sk]
        is_excluded = sk in EXCLUDED_STRATA_KEYS

        # 1) Participant-level equal-weight rows (37 rows per stratum)
        p_bl_f_loc: list[float] = []
        p_sl_vals: list[float] = []
        p_rho_vals: list[float] = []
        p_sl_complete_vals: list[float] = []
        p_ret_time_vals: list[float] = []
        p_ret_any_flags: list[int] = []
        p_bin_deltas: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
        p_bin_raws: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
        p_bin_deltas_c300: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}

        # Event-level counters (tracked separately, never mixed into participant cohort denominators)
        ev_bl_eligible_set: set[str] = set()
        ev_sl_eligible_set: set[str] = set()
        ev_bin_eligible_sets: dict[str, set[str]] = {b: set() for b in POSTICTAL_BINS}
        ev_bin_c300_sets: dict[str, set[str]] = {b: set() for b in POSTICTAL_BINS}
        ev_bin_pfb_sets: dict[str, set[str]] = {b: set() for b in POSTICTAL_BINS}
        rep_pid_bl_cnt = 0
        rep_pid_sl_cnt = 0
        rep_pid_bin_cnt: dict[str, int] = {b: 0 for b in POSTICTAL_BINS}

        # SEN_06 EEG per-channel sensitivity buckets (participant-weighted per EEG SD channel name)
        eeg_ch_part_bin: dict[str, dict[str, list[float]]] = defaultdict(lambda: {b: [] for b in POSTICTAL_BINS})
        eeg_ch_part_slope: dict[str, list[float]] = defaultdict(list)

        for pid in all_pids:
            evs_p = evs_by_pid[pid]
            # Channel -> Event aggregation inside participant
            ev_bl_vals: list[float] = []
            ev_bl_ch_cnts: list[int] = []
            ev_bl_ch_spreads: list[float] = []
            ev_sl_vals_p: list[float] = []
            ev_sl_c300_vals_p: list[float] = []
            ev_rho_vals_p: list[float] = []
            ev_ret_times_p: list[float] = []
            ev_any_ret_p = 0
            ev_bin_d_p: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
            ev_bin_r_p: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}
            ev_bin_d_c300_p: dict[str, list[float]] = {b: [] for b in POSTICTAL_BINS}

            eeg_ch_ev_bin: dict[str, dict[str, list[float]]] = defaultdict(lambda: {b: [] for b in POSTICTAL_BINS})
            eeg_ch_ev_slope: dict[str, list[float]] = defaultdict(list)

            if not is_excluded:
                for ev_id in evs_p:
                    # Baseline channel -> event
                    bl_units = [u for u in bl_by_sk_ev[(mod, fid, ev_id)] if u["baseline_eligible"] == "True"]
                    if bl_units:
                        ev_bl_eligible_set.add(ev_id)
                        vals_u = [float(u["f_pre_loc"]) for u in bl_units]
                        ev_bl_vals.append(float(np.median(vals_u)))
                        ev_bl_ch_cnts.append(len(vals_u))
                        if len(vals_u) >= 2:
                            ev_bl_ch_spreads.append(max(vals_u) - min(vals_u))

                    # Bins channel -> event
                    for b in POSTICTAL_BINS:
                        dl_units = [
                            u for u in dl_by_sk_ev_bin[(mod, fid, ev_id, b)]
                            if u["delta_eligibility_status"] == "ELIGIBLE"
                        ]
                        if dl_units:
                            ev_bin_eligible_sets[b].add(ev_id)
                            dv = float(np.median([float(u["delta_value"]) for u in dl_units]))
                            rv = float(np.median([float(u["raw_value"]) for u in dl_units]))
                            ev_bin_d_p[b].append(dv)
                            ev_bin_r_p[b].append(rv)
                            if ev_complete_map[ev_id]:
                                ev_bin_c300_sets[b].add(ev_id)
                                ev_bin_d_c300_p[b].append(dv)
                            elif ev_partial_map[ev_id]:
                                ev_bin_pfb_sets[b].add(ev_id)
                            if mod == "eeg":
                                for u in dl_units:
                                    eeg_ch_ev_bin[u["source_channel"]][b].append(float(u["delta_value"]))

                    # Slope channel -> event
                    sl_units = [u for u in sl_by_sk_ev[(mod, fid, ev_id)] if u["slope_status"] == "ELIGIBLE"]
                    if sl_units:
                        ev_sl_eligible_set.add(ev_id)
                        sv = float(np.median([float(u["slope_per_min"]) for u in sl_units]))
                        ev_sl_vals_p.append(sv)
                        if ev_complete_map[ev_id]:
                            ev_sl_c300_vals_p.append(sv)
                        rhos = [float(u["spearman_rho"]) for u in sl_units if u["spearman_rho"] != "NaN"]
                        if rhos:
                            ev_rho_vals_p.append(float(np.median(rhos)))
                        if mod == "eeg":
                            for u in sl_units:
                                eeg_ch_ev_slope[u["source_channel"]].append(float(u["slope_per_min"]))

                    # Return channel -> event
                    tb_units = [
                        u for u in tb_by_sk_ev[(mod, fid, ev_id)]
                        if u["baseline_status"].startswith("BASELINE_STABLE")
                    ]
                    conf_times = [
                        float(u["time_to_baseline_s"])
                        for u in tb_units
                        if u["event_observed_indicator"] == "1" and u["time_to_baseline_s"] != "NaN"
                    ]
                    if conf_times:
                        ev_any_ret_p = 1
                        ev_ret_times_p.append(float(np.median(conf_times)))

            # Collapse Event -> Participant (equal weight 1/N_p)
            p_bl_med = float(np.median(ev_bl_vals)) if ev_bl_vals else float("nan")
            p_bl_iqr = float(np.percentile(ev_bl_vals, 75) - np.percentile(ev_bl_vals, 25)) if len(ev_bl_vals) >= 2 else float("nan")
            p_sl_med = float(np.median(ev_sl_vals_p)) if ev_sl_vals_p else float("nan")
            p_sl_iqr = float(np.percentile(ev_sl_vals_p, 75) - np.percentile(ev_sl_vals_p, 25)) if len(ev_sl_vals_p) >= 2 else float("nan")

            if len(ev_bl_vals) >= 2:
                rep_pid_bl_cnt += 1
            if len(ev_sl_vals_p) >= 2:
                rep_pid_sl_cnt += 1
            if ev_bl_vals:
                p_bl_f_loc.append(p_bl_med)
            if ev_sl_vals_p:
                p_sl_vals.append(p_sl_med)
            if ev_sl_c300_vals_p:
                p_sl_complete_vals.append(float(np.median(ev_sl_c300_vals_p)))
            if ev_rho_vals_p:
                p_rho_vals.append(float(np.median(ev_rho_vals_p)))
            if ev_bl_vals:
                p_ret_any_flags.append(ev_any_ret_p)
            if ev_ret_times_p:
                p_ret_time_vals.append(float(np.median(ev_ret_times_p)))

            bin_meds: dict[str, float] = {}
            for b in POSTICTAL_BINS:
                if ev_bin_d_p[b]:
                    dm = float(np.median(ev_bin_d_p[b]))
                    rm = float(np.median(ev_bin_r_p[b]))
                    p_bin_deltas[b].append(dm)
                    p_bin_raws[b].append(rm)
                    bin_meds[b] = dm
                    if len(ev_bin_d_p[b]) >= 2:
                        rep_pid_bin_cnt[b] += 1
                else:
                    bin_meds[b] = float("nan")
                if ev_bin_d_c300_p[b]:
                    p_bin_deltas_c300[b].append(float(np.median(ev_bin_d_c300_p[b])))

            if mod == "eeg" and not is_excluded:
                for ch_lbl, bdict in eeg_ch_ev_bin.items():
                    for b, vlist in bdict.items():
                        if vlist:
                            eeg_ch_part_bin[ch_lbl][b].append(float(np.median(vlist)))
                for ch_lbl, slist in eeg_ch_ev_slope.items():
                    if slist:
                        eeg_ch_part_slope[ch_lbl].append(float(np.median(slist)))

            part_level_rows.append({
                "participant_id": pid,
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "total_participant_events": len(evs_p),
                "baseline_eligible_events": len(ev_bl_vals),
                "mean_channels_per_eligible_event": fmt_val(float(np.mean(ev_bl_ch_cnts)), 4) if ev_bl_ch_cnts else "0",
                "within_event_channel_spread_median": fmt_val(float(np.median(ev_bl_ch_spreads))) if ev_bl_ch_spreads else "NaN",
                "participant_baseline_f_loc_median": fmt_val(p_bl_med),
                "within_participant_baseline_iqr": fmt_val(p_bl_iqr),
                "delta_w1_0_30_median": fmt_val(bin_meds["post_000_030"]),
                "delta_w2_30_60_median": fmt_val(bin_meds["post_030_060"]),
                "delta_w3_60_120_median": fmt_val(bin_meds["post_060_120"]),
                "delta_w4_120_180_median": fmt_val(bin_meds["post_120_180"]),
                "delta_w5_180_300_median": fmt_val(bin_meds["post_180_300"]),
                "slope_eligible_events": len(ev_sl_vals_p),
                "participant_slope_per_min_median": fmt_val(p_sl_med),
                "within_participant_slope_iqr": fmt_val(p_sl_iqr),
                "participant_spearman_rho_median": fmt_val(float(np.median(ev_rho_vals_p))) if ev_rho_vals_p else "NaN",
                "any_confirmed_return": str(bool(ev_any_ret_p)),
                "participant_return_time_s_median": fmt_val(float(np.median(ev_ret_times_p))) if ev_ret_times_p else "NaN",
                "participant_eligibility_status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN" if is_excluded else ("ELIGIBLE" if ev_bl_vals else "MISSING_ALL_EVENTS"),
                "cross_device_sync_status": "UNVERIFIED",
            })

        # 2) Cohort descriptive summary rows (baseline + bins, STRICTLY equal participant weight 1/N_p)
        def _emit_cohort_row(
            metric_scope: str,
            wname: str,
            vals: list[float],
            n_ev_cnt: int,
            n_rep_pid: int,
            n_c300_ev: int,
            n_pfb_ev: int,
        ) -> None:
            st = summarize_numeric(vals)
            n_p = st["n"]
            sparse_flag = "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN" if is_excluded else ("SPARSE_SMALL_N_WARN" if 0 < n_p < SPARSE_NP_THRESHOLD else ("OK" if n_p >= SPARSE_NP_THRESHOLD else "NO_ELIGIBLE_PARTICIPANTS"))
            cohort_desc_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": spec.normalization_mode,
                "aggregation_scope": metric_scope,
                "window_or_descriptor": wname,
                "eligible_participants": n_p,
                "missing_participants_of_37": TOTAL_PARTICIPANTS - n_p,
                "repeated_event_participants": n_rep_pid,
                "contributing_events": n_ev_cnt,
                "complete_300s_contributing_events": n_c300_ev,
                "partial_final_bin_contributing_events": n_pfb_ev,
                "median": fmt_val(st["median"]),
                "q25": fmt_val(st["q25"]),
                "q75": fmt_val(st["q75"]),
                "iqr": fmt_val(st["iqr"]),
                "mean": fmt_val(st["mean"]),
                "sd": fmt_val(st["sd"]),
                "min": fmt_val(st["min"]),
                "max": fmt_val(st["max"]),
                "sparsity_or_status_flag": sparse_flag,
                "cross_device_sync_status": "UNVERIFIED",
            })

        # Baseline row + 5 bin delta rows + 5 complete-300s sensitivity rows
        _emit_cohort_row("PARTICIPANT_EQUAL_WEIGHT", "pre60_baseline_f_loc", p_bl_f_loc, len(ev_bl_eligible_set), rep_pid_bl_cnt, 0, 0)
        for b in POSTICTAL_BINS:
            _emit_cohort_row(
                "PARTICIPANT_EQUAL_WEIGHT", f"delta_{b}", p_bin_deltas[b],
                len(ev_bin_eligible_sets[b]), rep_pid_bin_cnt[b], len(ev_bin_c300_sets[b]), len(ev_bin_pfb_sets[b]),
            )
            st_all = summarize_numeric(p_bin_deltas[b])
            st_raw = summarize_numeric(p_bin_raws[b])
            st_c300 = summarize_numeric(p_bin_deltas_c300[b])
            traj_desc_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": spec.normalization_mode,
                "bin_name": b,
                "eligible_participants": st_all["n"],
                "missing_participants_of_37": TOTAL_PARTICIPANTS - st_all["n"],
                "repeated_event_participants": rep_pid_bin_cnt[b],
                "contributing_events": len(ev_bin_eligible_sets[b]),
                "complete_300s_events": len(ev_bin_c300_sets[b]),
                "partial_final_bin_events": len(ev_bin_pfb_sets[b]),
                "delta_median": fmt_val(st_all["median"]),
                "delta_q25": fmt_val(st_all["q25"]),
                "delta_q75": fmt_val(st_all["q75"]),
                "delta_iqr": fmt_val(st_all["iqr"]),
                "delta_mean": fmt_val(st_all["mean"]),
                "delta_sd": fmt_val(st_all["sd"]),
                "raw_median": fmt_val(st_raw["median"]),
                "raw_iqr": fmt_val(st_raw["iqr"]),
                "complete_300s_only_participants": st_c300["n"],
                "complete_300s_only_delta_median": fmt_val(st_c300["median"]),
                "complete_300s_only_delta_iqr": fmt_val(st_c300["iqr"]),
                "status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN" if is_excluded else ("SPARSE_SMALL_N_WARN" if 0 < st_all["n"] < SPARSE_NP_THRESHOLD else "OK"),
                "cross_device_sync_status": "UNVERIFIED",
            })

        # SEN_06 EEG per-channel sensitivity rows (preserve discordant behind-the-ear / CROSStop channels!)
        if mod == "eeg" and not is_excluded:
            for ch_lbl in sorted(eeg_ch_part_bin.keys()):
                for b in POSTICTAL_BINS:
                    _emit_cohort_row(
                        f"SEN06_CH_{ch_lbl.replace(' ', '_')}", f"delta_{b}",
                        eeg_ch_part_bin[ch_lbl][b],
                        sum(1 for r in dl_rows if r["modality_device_stratum"] == "eeg" and r["source_feature"] == fid and r["source_channel"] == ch_lbl and r["bin_name"] == b and r["delta_eligibility_status"] == "ELIGIBLE"),
                        0, 0, 0,
                    )

        # 3) Slope descriptive summary (from frozen Phase 25B slopes + Phase 26 shape categories)
        shape_counts: Counter[str] = Counter()
        all_sl_units = [r for r in sl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        for sr in all_sl_units:
            uk = (sr["event_id"], mod, fid, sr["source_channel"])
            dvals = [float(x["delta_value"]) for x in dl_by_unit[uk] if x["delta_eligibility_status"] == "ELIGIBLE" and x["delta_value"] != "NaN"]
            sv = float(sr["slope_per_min"]) if sr["slope_per_min"] != "NaN" else float("nan")
            rv = float(sr["spearman_rho"]) if sr["spearman_rho"] != "NaN" else float("nan")
            shp = classify_slope_shape(slope_status=sr["slope_status"], slope_val=sv, rho_val=rv, delta_vals_in_order=dvals)
            shape_counts[shp] += 1

        st_sl = summarize_numeric(p_sl_vals)
        st_rho = summarize_numeric(p_rho_vals)
        st_sl_c300 = summarize_numeric(p_sl_complete_vals)
        finite_rho_units = sum(1 for r in all_sl_units if r["slope_status"] == "ELIGIBLE" and r["spearman_rho"] != "NaN")
        nan_rho_elig_units = sum(1 for r in all_sl_units if r["slope_status"] == "ELIGIBLE" and r["spearman_rho"] == "NaN")
        slope_desc_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "eligible_participants": st_sl["n"],
            "missing_participants_of_37": TOTAL_PARTICIPANTS - st_sl["n"],
            "repeated_event_participants": rep_pid_sl_cnt,
            "contributing_events": len(ev_sl_eligible_set),
            "eligible_channel_units": shape_counts["MONOTONIC_DECREASING"] + shape_counts["MONOTONIC_INCREASING"] + shape_counts["FLAT_FLOOR_OR_CEILING"] + shape_counts["NON_MONOTONIC_REBOUND"],
            "slope_median_per_min": fmt_val(st_sl["median"]),
            "slope_q25": fmt_val(st_sl["q25"]),
            "slope_q75": fmt_val(st_sl["q75"]),
            "slope_iqr": fmt_val(st_sl["iqr"]),
            "slope_mean": fmt_val(st_sl["mean"]),
            "slope_sd": fmt_val(st_sl["sd"]),
            "slope_min": fmt_val(st_sl["min"]),
            "slope_max": fmt_val(st_sl["max"]),
            "complete_300s_slope_median": fmt_val(st_sl_c300["median"]),
            "spearman_rho_participant_median": fmt_val(st_rho["median"]),
            "spearman_rho_participant_iqr": fmt_val(st_rho["iqr"]),
            "finite_rho_eligible_units": finite_rho_units,
            "nan_rho_eligible_units": nan_rho_elig_units,
            "shape_monotonic_decreasing_units": shape_counts["MONOTONIC_DECREASING"],
            "shape_monotonic_increasing_units": shape_counts["MONOTONIC_INCREASING"],
            "shape_flat_floor_or_ceiling_units": shape_counts["FLAT_FLOOR_OR_CEILING"],
            "shape_non_monotonic_rebound_units": shape_counts["NON_MONOTONIC_REBOUND"],
            "shape_insufficient_or_ineligible_units": shape_counts["INSUFFICIENT_OR_INELIGIBLE"],
            "status": "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN" if is_excluded else ("SPARSE_SMALL_N_WARN" if 0 < st_sl["n"] < SPARSE_NP_THRESHOLD else "OK"),
            "cross_device_sync_status": "UNVERIFIED",
        })

        # 4) Statistical return descriptive summary (strictly frozen Phase 25B return categories)
        all_tb_units = [r for r in tb_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        elig_tb_units = [r for r in all_tb_units if r["baseline_status"].startswith("BASELINE_STABLE")]
        rc_cnts = Counter(r["return_status"] for r in elig_tb_units)
        ret_bin_cnts = Counter(r["first_return_bin"] for r in elig_tb_units if r["return_status"] == "STATISTICAL_RETURN_CONFIRMED")
        unit_ret_times = [float(r["time_to_baseline_s"]) for r in elig_tb_units if r["return_status"] == "STATISTICAL_RETURN_CONFIRMED"]
        st_rt_part = summarize_numeric(p_ret_time_vals)
        st_rt_unit = summarize_numeric(unit_ret_times)
        conf_events_any = len({r["event_id"] for r in elig_tb_units if r["return_status"] == "STATISTICAL_RETURN_CONFIRMED"})
        conf_pids_any = sum(p_ret_any_flags)

        ret_desc_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "baseline_eligible_participants": len(p_bl_f_loc),
            "baseline_eligible_events": len(ev_bl_eligible_set),
            "baseline_eligible_units": len(elig_tb_units),
            "confirmed_return_units": rc_cnts["STATISTICAL_RETURN_CONFIRMED"],
            "confirmed_return_events_any_ch": conf_events_any,
            "confirmed_return_participants_any": conf_pids_any,
            "right_censored_units_total": len(elig_tb_units) - rc_cnts["STATISTICAL_RETURN_CONFIRMED"],
            "rc_observed_no_return_300s_units": rc_cnts["RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN"],
            "rc_truncated_lt_300s_units": rc_cnts["RIGHT_CENSORED_TRUNCATED"],
            "rc_incomplete_bins_300s_units": rc_cnts["RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS"],
            "rc_no_eligible_postictal_bins_units": rc_cnts["RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS"],
            "return_bin_w1_15s_units": ret_bin_cnts["post_000_030"],
            "return_bin_w2_45s_units": ret_bin_cnts["post_030_060"],
            "return_bin_w3_90s_units": ret_bin_cnts["post_060_120"],
            "return_bin_w4_150s_units": ret_bin_cnts["post_120_180"],
            "return_time_participant_median_s": fmt_val(st_rt_part["median"]),
            "return_time_participant_iqr_s": fmt_val(st_rt_part["iqr"]),
            "return_time_unit_median_s": fmt_val(st_rt_unit["median"]),
            "return_time_unit_iqr_s": fmt_val(st_rt_unit["iqr"]),
            "clinical_recovery_claim": "False",
            "survival_km_or_cox_applied": "False",
            "cross_device_sync_status": "UNVERIFIED",
        })

        # 5) Missingness summary per stratum
        all_bl_u = [r for r in bl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        all_dl_u = [r for r in dl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        bl_st_cnt = Counter(r["baseline_status"] for r in all_bl_u)
        dl_st_cnt = Counter(r["delta_eligibility_status"] for r in all_dl_u)
        pre_fail_rsn = Counter(r["exclusion_reason"].split(":")[0] for r in all_bl_u if r["baseline_status"] == "BASELINE_INELIGIBLE_PRE60")
        miss_desc_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "evaluated_units": len(all_bl_u),
            "baseline_eligible_units": bl_st_cnt["BASELINE_STABLE"] + bl_st_cnt["BASELINE_STABLE_LOW_VAR_FLOORED"],
            "baseline_stable_unfloored_units": bl_st_cnt["BASELINE_STABLE"],
            "baseline_stable_low_var_floored_units": bl_st_cnt["BASELINE_STABLE_LOW_VAR_FLOORED"],
            "mandatory_excluded_units": bl_st_cnt["INELIGIBLE"],
            "missing_channel_pre60_units": pre_fail_rsn["PRE60_MISSING_CHANNEL"],
            "below_noise_floor_pre60_units": pre_fail_rsn["PRE60_BELOW_NOISE_FLOOR"],
            "invalid_signal_pre60_units": pre_fail_rsn["PRE60_INVALID_SIGNAL"],
            "ineligible_pre60_other_units": pre_fail_rsn["PRE60_INELIGIBLE"],
            "insufficient_15s_subepoch_units": bl_st_cnt["BASELINE_INSUFFICIENT"],
            "unstable_baseline_units": bl_st_cnt["BASELINE_UNSTABLE"],
            "evaluated_bin_rows": len(all_dl_u),
            "eligible_bin_rows": dl_st_cnt["ELIGIBLE"],
            "right_censored_bin_rows": dl_st_cnt["RIGHT_CENSORED"],
            "insufficient_coverage_bin_rows": dl_st_cnt["INSUFFICIENT_COVERAGE"],
            "invalid_signal_bin_rows": dl_st_cnt["INVALID_SIGNAL"],
            "below_noise_floor_bin_rows": dl_st_cnt["BELOW_NOISE_FLOOR"],
            "missing_participants_of_37_baseline": TOTAL_PARTICIPANTS - len(p_bl_f_loc),
        })

    # 6) Independent modality-level descriptive summary (strictly non-pooled, NO cross-modal p-values!)
    mod_desc_rows: list[dict[str, Any]] = []
    mod_groups = [
        ("eeg", "EEG_REL_DELTA", "SensorDot EEG SD (per-channel BTEleft/BTEright/CROSStop)"),
        ("ecg", "ECG_MEAN_MEDIAN_HR", "SensorDot ECGEMG SD (single-lead ECG SD)"),
        ("emg", "EMG_RMS_AMP_UV", "SensorDot ECGEMG SD (single-ch EMG SD)"),
        ("acc_neck", "ACC_HP_DYN_VAR_G2", "Neck ACC SensorDot EEG SD (K3+K2 stratified; isolated from chest)"),
        ("acc_chest", "ACC_HP_DYN_VAR_G2", "Chest ACC SensorDot ECGEMG SD (K3+K2 stratified; isolated from neck)"),
        ("mov_gyr", "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", "Gyroscope raw int16 (EXCLUDED: physical units unverified)"),
    ]
    for mod_k, rep_fid, mod_desc in mod_groups:
        tr_sub = [r for r in traj_desc_rows if r["modality_device_stratum"] == mod_k and r["source_feature"] == rep_fid]
        sl_row = next(r for r in slope_desc_rows if r["modality_device_stratum"] == mod_k and r["source_feature"] == rep_fid)
        rt_row = next(r for r in ret_desc_rows if r["modality_device_stratum"] == mod_k and r["source_feature"] == rep_fid)
        w1 = next(r for r in tr_sub if r["bin_name"] == "post_000_030")
        w5 = next(r for r in tr_sub if r["bin_name"] == "post_180_300")
        mod_desc_rows.append({
            "modality_device_stratum": mod_k,
            "representative_feature": rep_fid,
            "modality_scope_description": mod_desc,
            "baseline_eligible_participants_of_37": rt_row["baseline_eligible_participants"],
            "baseline_eligible_events_of_55": rt_row["baseline_eligible_events"],
            "w1_0_30_participants": w1["eligible_participants"],
            "w1_0_30_delta_median": w1["delta_median"],
            "w1_0_30_delta_iqr": w1["delta_iqr"],
            "w5_180_300_participants": w5["eligible_participants"],
            "w5_180_300_delta_median": w5["delta_median"],
            "w5_180_300_delta_iqr": w5["delta_iqr"],
            "slope_eligible_participants": sl_row["eligible_participants"],
            "slope_median_per_min": sl_row["slope_median_per_min"],
            "slope_iqr": sl_row["slope_iqr"],
            "confirmed_return_units": rt_row["confirmed_return_units"],
            "baseline_eligible_units": rt_row["baseline_eligible_units"],
            "right_censored_units": rt_row["right_censored_units_total"],
            "cross_device_sync_status": "UNVERIFIED",
        })

    return {
        "participant_level": part_level_rows,
        "cohort_descriptive": cohort_desc_rows,
        "trajectory_descriptive": traj_desc_rows,
        "slope_descriptive": slope_desc_rows,
        "return_descriptive": ret_desc_rows,
        "modality_descriptive": mod_desc_rows,
        "missingness": miss_desc_rows,
    }
