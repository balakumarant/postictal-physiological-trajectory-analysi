"""Phase 28I — SEN_01: Low-Baseline-Variance Floored Exclusion (Z_delta Sensitivity Only).

Executes strictly Phase 26 registered SEN_01 comparing participant-equal-weighted
`z_delta_sensitivity` across:
- Full Baseline-Eligible Cohort: `BASELINE_STABLE + BASELINE_STABLE_LOW_VAR_FLOORED`
- Unfloored Baseline-Stable-Only Cohort: `baseline_status == "BASELINE_STABLE"`

Applies ONLY to `z_delta_sensitivity` on EEG (5 strata), ECG (2 strata), and
EMG (5 Tier-1/2 strata + 1 Tier-3 descriptive extension `EMG_MEDIAN_FREQ_HZ`, matching
Phase 28A unit counts EEG 524/429-of-544, ECG 58/73-of-84, EMG 253/145-of-277).
NEVER alters or drops primary `Delta_abs`/`Delta_log10`, excludes ACC (100% floored
VM3 baselines -> `SEN_01 = N/A`) and all 8 Tier-4 strata (`NaN`), uses deterministic
B=2,000 PCG64 (seed=20261212) participant-cluster bootstrap 95% CIs (flagging
`VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN` whenever N_p < 25), and prohibits all
new p-values, hypothesis tests, FDR changes, and Cox/KM models.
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
from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val, summarize_numeric
from src.analysis.sen02_sensitivity import MODALITY_TITLES, _bootstrap_with_zero_var_guard
from src.analysis.sen03_sensitivity import BIN_SHORT_LABEL, _pct_shift
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

SEN01_MODALITIES = frozenset({"eeg", "ecg", "emg"})


def _aggregate_zdelta_bin(
    *,
    mod: str,
    fid: str,
    bname: str,
    ordered_pids: list[str],
    evs_by_pid: dict[str, list[str]],
    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]],
    allowed_statuses: frozenset[str],
) -> tuple[np.ndarray, int, int, int]:
    """Collapse unit -> event median -> participant median (equal 1/Np weight) for z_delta_sensitivity."""
    vec = np.full(len(ordered_pids), np.nan, dtype=np.float64)
    n_ev = 0
    n_rep = 0
    n_units = 0
    for idx_p, pid in enumerate(ordered_pids):
        ev_vals: list[float] = []
        for eid in evs_by_pid[pid]:
            units = [
                u for u in dl_by_sk_ev_bin[(mod, fid, eid, bname)]
                if u["delta_eligibility_status"] == "ELIGIBLE"
                and u["baseline_status"] in allowed_statuses
                and u["z_delta_sensitivity"] not in ("", "NaN", "nan")
                and math.isfinite(float(u["z_delta_sensitivity"]))
            ]
            if units:
                ev_vals.append(float(np.median([float(u["z_delta_sensitivity"]) for u in units])))
                n_units += len(units)
        if ev_vals:
            vec[idx_p] = float(np.median(ev_vals))
            n_ev += len(ev_vals)
            if len(ev_vals) >= 2:
                n_rep += 1
    return vec, n_ev, n_rep, n_units


def run_sen01_analysis(
    p25b_tables: dict[str, list[dict[str, str]]],
    tier_lookup: dict[tuple[str, str], str],
) -> dict[str, Any]:
    """Execute strictly registered SEN_01 Z_delta flooring sensitivity analysis."""
    bl_rows = p25b_tables["bl"]
    dl_rows = p25b_tables["dl"]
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

    boot_idx, _ = generate_participant_bootstrap_indices(
        ordered_pids,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    mult_matrix = np.zeros((BOOTSTRAP_REPLICATES, N_TOTAL_PARTICIPANTS), dtype=np.int16)
    for b in range(BOOTSTRAP_REPLICATES):
        mult_matrix[b] = np.bincount(boot_idx[b], minlength=N_TOTAL_PARTICIPANTS)

    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(r)

    comp_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    plot_items: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Track domain totals for Phase 28A exact reconciliation
    dom_w1_full: Counter[str] = Counter()
    dom_bl_elig: Counter[str] = Counter()
    dom_bl_stable: Counter[str] = Counter()

    full_statuses = frozenset({"BASELINE_STABLE", "BASELINE_STABLE_LOW_VAR_FLOORED"})
    stable_statuses = frozenset({"BASELINE_STABLE"})
    floored_statuses = frozenset({"BASELINE_STABLE_LOW_VAR_FLOORED"})

    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        sk = (mod, fid)
        tier = tier_lookup[sk]
        is_excluded = sk in EXCLUDED_STRATA_KEYS

        sk_bl = [r for r in bl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        sk_dl_w1 = [
            r for r in dl_rows
            if r["modality_device_stratum"] == mod
            and r["source_feature"] == fid
            and r["bin_name"] == "post_000_030"
            and r["delta_eligibility_status"] == "ELIGIBLE"
        ]
        n_bl_elig = sum(1 for r in sk_bl if r["baseline_eligible"] == "True")
        n_bl_stable = sum(1 for r in sk_bl if r["baseline_status"] == "BASELINE_STABLE")
        n_bl_floored = sum(1 for r in sk_bl if r["baseline_status"] == "BASELINE_STABLE_LOW_VAR_FLOORED")
        n_bl_inelig = len(sk_bl) - n_bl_elig
        n_w1_full = sum(1 for r in sk_dl_w1 if r["z_delta_sensitivity"] not in ("", "NaN", "nan") and math.isfinite(float(r["z_delta_sensitivity"])))
        n_w1_stable = sum(1 for r in sk_dl_w1 if r["baseline_status"] == "BASELINE_STABLE")
        n_w1_floored = sum(1 for r in sk_dl_w1 if r["baseline_status"] == "BASELINE_STABLE_LOW_VAR_FLOORED")

        if is_excluded:
            sen01_role = "EXCLUDED_TIER4_PRESERVE_NAN"
            note = "Mandatory Tier-4 exclusion (zero eligible baseline/postictal units)"
        elif mod in ("acc_neck", "acc_chest"):
            sen01_role = "NA_EXCLUDED_ACC_LOW_VAR_FLOORED"
            note = (
                "100% low-variance floored on VM3 ACC strata (SEN_01 N/A; never drop Delta_abs/Delta_log10)"
                if fid != "ACC_VM2_MEAN_STD_G"
                else "Isolated Tier-3 2-axis ACC_VM2_MEAN_STD_G (Np<=4, N/A under SEN_01)"
            )
        else:
            sen01_role = "TIER3_DESCRIPTIVE_EXTENSION" if tier.startswith("TIER_3") else "PRIMARY_SEN01_TIER1_TIER2"
            note = (
                "100% BASELINE_STABLE unfloored (zero floored baselines removed)"
                if n_bl_floored == 0
                else "Active SEN_01 Z_delta flooring comparison"
            )
            dom_w1_full[mod] += n_w1_full
            dom_bl_elig[mod] += n_bl_elig
            dom_bl_stable[mod] += n_bl_stable

        audit_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "primary_normalization_mode": spec.normalization_mode,
            "sen01_role": sen01_role,
            "eps_sd_floor": fmt_val(spec.eps_sd),
            "evaluated_baseline_units": len(sk_bl),
            "baseline_eligible_units": n_bl_elig,
            "baseline_stable_unfloored_units": n_bl_stable,
            "baseline_low_var_floored_units": n_bl_floored,
            "baseline_ineligible_units": n_bl_inelig,
            "pct_eligible_unfloored": fmt_val(100.0 * n_bl_stable / n_bl_elig, 4) if n_bl_elig else "NaN",
            "pct_eligible_floored": fmt_val(100.0 * n_bl_floored / n_bl_elig, 4) if n_bl_elig else "NaN",
            "w1_finite_zdelta_units": n_w1_full,
            "w1_unfloored_stable_units": n_w1_stable,
            "w1_low_var_floored_units": n_w1_floored,
            "delta_abs_or_log10_altered": "False",
            "note": note,
            "cross_device_sync_status": "UNVERIFIED",
        })

        if mod not in SEN01_MODALITIES or is_excluded:
            continue

        bin_pts: list[dict[str, Any]] = []
        for bname in POSTICTAL_BINS:
            vec_full, ne_full, nrep_full, nu_full = _aggregate_zdelta_bin(
                mod=mod, fid=fid, bname=bname, ordered_pids=ordered_pids,
                evs_by_pid=evs_by_pid, dl_by_sk_ev_bin=dl_by_sk_ev_bin,
                allowed_statuses=full_statuses,
            )
            vec_stab, ne_stab, nrep_stab, nu_stab = _aggregate_zdelta_bin(
                mod=mod, fid=fid, bname=bname, ordered_pids=ordered_pids,
                evs_by_pid=evs_by_pid, dl_by_sk_ev_bin=dl_by_sk_ev_bin,
                allowed_statuses=stable_statuses,
            )
            vec_flr, ne_flr, _, nu_flr = _aggregate_zdelta_bin(
                mod=mod, fid=fid, bname=bname, ordered_pids=ordered_pids,
                evs_by_pid=evs_by_pid, dl_by_sk_ev_bin=dl_by_sk_ev_bin,
                allowed_statuses=floored_statuses,
            )

            st_full = summarize_numeric(vec_full[np.isfinite(vec_full)].tolist())
            st_stab = summarize_numeric(vec_stab[np.isfinite(vec_stab)].tolist())
            st_flr = summarize_numeric(vec_flr[np.isfinite(vec_flr)].tolist())

            boot_full = _bootstrap_with_zero_var_guard(vec_full, boot_idx, mult_matrix)
            boot_stab = _bootstrap_with_zero_var_guard(vec_stab, boot_idx, mult_matrix)

            ci_overlap = (
                math.isfinite(boot_full["med_ci_low"])
                and math.isfinite(boot_stab["med_ci_low"])
                and max(boot_full["med_ci_low"], boot_stab["med_ci_low"]) <= min(boot_full["med_ci_high"], boot_stab["med_ci_high"])
            )
            shift = st_stab["median"] - st_full["median"] if (math.isfinite(st_stab["median"]) and math.isfinite(st_full["median"])) else float("nan")
            abs_shift_mag = (abs(st_stab["median"]) - abs(st_full["median"])) if (math.isfinite(st_stab["median"]) and math.isfinite(st_full["median"])) else float("nan")

            comp_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "sen01_scope_tag": sen01_role,
                "scale_evaluated": "z_delta_sensitivity_ONLY",
                "eps_sd_floor": fmt_val(spec.eps_sd),
                "bin_name": bname,
                "full_eligible_participants": st_full["n"],
                "full_contributing_events": ne_full,
                "full_contributing_units": nu_full,
                "full_repeated_event_participants": nrep_full,
                "full_z_median": fmt_val(st_full["median"]),
                "full_z_iqr": fmt_val(st_full["iqr"]),
                "full_z_mean": fmt_val(st_full["mean"]),
                "full_z_sd": fmt_val(st_full["sd"]),
                "full_z_median_ci95_low": fmt_val(boot_full["med_ci_low"]),
                "full_z_median_ci95_high": fmt_val(boot_full["med_ci_high"]),
                "full_boot_status": boot_full["status"],
                "full_small_cluster_warn_np_lt_25": st_full["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                "stable_only_participants": st_stab["n"],
                "stable_only_events": ne_stab,
                "stable_only_units": nu_stab,
                "stable_only_repeated_participants": nrep_stab,
                "dropped_participants": st_full["n"] - st_stab["n"],
                "dropped_events": ne_full - ne_stab,
                "dropped_floored_units": nu_full - nu_stab,
                "stable_only_z_median": fmt_val(st_stab["median"]),
                "stable_only_z_iqr": fmt_val(st_stab["iqr"]),
                "stable_only_z_mean": fmt_val(st_stab["mean"]),
                "stable_only_z_sd": fmt_val(st_stab["sd"]),
                "stable_only_z_median_ci95_low": fmt_val(boot_stab["med_ci_low"]),
                "stable_only_z_median_ci95_high": fmt_val(boot_stab["med_ci_high"]),
                "stable_only_boot_status": boot_stab["status"],
                "stable_only_small_cluster_warn_np_lt_25": st_stab["n"] < SMALL_CLUSTER_WARN_THRESHOLD,
                "floored_only_participants": st_flr["n"],
                "floored_only_events": ne_flr,
                "floored_only_units": nu_flr,
                "floored_only_z_median": fmt_val(st_flr["median"]),
                "floored_only_z_iqr": fmt_val(st_flr["iqr"]),
                "signed_shift_stable_minus_full": fmt_val(shift),
                "pct_shift_vs_abs_full": _pct_shift(st_stab["median"], st_full["median"]),
                "abs_magnitude_diff_stable_minus_full": fmt_val(abs_shift_mag),
                "ci95_overlap": ci_overlap,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "primary_delta_scale_preserved": "True",
                "cross_device_sync_status": "UNVERIFIED",
            })

            bin_pts.append({
                "bin": bname,
                "full_med": st_full["median"], "full_lo": boot_full["med_ci_low"], "full_hi": boot_full["med_ci_high"], "full_np": st_full["n"],
                "stab_med": st_stab["median"], "stab_lo": boot_stab["med_ci_low"], "stab_hi": boot_stab["med_ci_high"], "stab_np": st_stab["n"],
            })

        plot_items[mod].append({
            "feature": fid,
            "tier": tier,
            "n_bl_stable": n_bl_stable,
            "n_bl_elig": n_bl_elig,
            "bins": bin_pts,
        })

    # Reconcile exact Phase 28A unit totals
    expected_w1 = {"eeg": 524, "ecg": 58, "emg": 253}
    expected_bl = {"eeg": (429, 544), "ecg": (73, 84), "emg": (145, 277)}
    for m, w1_exp in expected_w1.items():
        if dom_w1_full[m] != w1_exp:
            raise RuntimeError(f"SEN_01 w1 finite Z_delta mismatch on {m}: {dom_w1_full[m]} != {w1_exp}")
        st_exp, tot_exp = expected_bl[m]
        if (dom_bl_stable[m], dom_bl_elig[m]) != (st_exp, tot_exp):
            raise RuntimeError(f"SEN_01 baseline mismatch on {m}: {(dom_bl_stable[m], dom_bl_elig[m])} != {(st_exp, tot_exp)}")

    return {
        "zdelta_comparison_rows": comp_rows,
        "audit_rows": audit_rows,
        "plot_items": dict(plot_items),
        "domain_totals": {
            "w1_finite_z": dict(dom_w1_full),
            "baseline_stable": dict(dom_bl_stable),
            "baseline_eligible": dict(dom_bl_elig),
        },
    }


def render_sen01_modality_svg(mod: str, items: list[dict[str, Any]]) -> str:
    """Render standalone per-modality SVG comparing Full vs Unfloored-Only Z_delta with B=2,000 CIs."""
    panel_w, panel_h = 415, 225
    cols = 2
    rows_n = math.ceil(len(items) / cols)
    gap_x, gap_y = 24, 24
    left_pad, top_pad, bot_pad = 36, 80, 46
    w = left_pad * 2 + cols * panel_w + (cols - 1) * gap_x
    h = top_pad + rows_n * panel_h + max(0, rows_n - 1) * gap_y + bot_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="24" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#111827">SEN_01 Z_delta Floored Sensitivity: {MODALITY_TITLES.get(mod, mod.upper())}</text>',
        f'<text x="{w/2:.1f}" y="42" text-anchor="middle" font-family="Arial, sans-serif" font-size="10.5" fill="#4b5563">Full Eligible (BASELINE_STABLE + LOW_VAR_FLOORED) vs Unfloored-Only (BASELINE_STABLE) | B=2,000 PCG64 95% CIs | sync=UNVERIFIED</text>',
        f'<line x1="{w/2 - 205:.1f}" y1="60" x2="{w/2 - 180:.1f}" y2="60" stroke="#1d4ed8" stroke-width="2.2"/><text x="{w/2 - 174:.1f}" y="64" font-family="Arial, sans-serif" font-size="10" fill="#111827">Full Z_delta (w/ floor)</text>',
        f'<line x1="{w/2 + 20:.1f}" y1="60" x2="{w/2 + 45:.1f}" y2="60" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,3"/><text x="{w/2 + 51:.1f}" y="64" font-family="Arial, sans-serif" font-size="10" fill="#111827">BASELINE_STABLE Only (*Np&lt;25 warn)</text>',
    ]

    for idx, it in enumerate(items):
        col = idx % cols
        row = idx // cols
        x0 = left_pad + col * (panel_w + gap_x)
        y0 = top_pad + row * (panel_h + gap_y)
        px0, py0 = x0 + 52, y0 + 28
        pw, ph = panel_w - 66, panel_h - 74

        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="6" fill="#f9fafb" stroke="#d1d5db"/>')
        parts.append(
            f'<text x="{x0 + 10}" y="{y0 + 17}" font-family="Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#111827">'
            f'{it["feature"]} ({it["tier"][:6]}, {it["n_bl_stable"]}/{it["n_bl_elig"]} unfloored)</text>'
        )

        y_vals = [0.0]
        for pt in it["bins"]:
            for k in ("full_lo", "full_hi", "full_med", "stab_lo", "stab_hi", "stab_med"):
                if math.isfinite(pt[k]):
                    y_vals.append(pt[k])
        lo_y, hi_y = min(y_vals), max(y_vals)
        sp = max(1e-6, hi_y - lo_y)
        lo_y -= 0.14 * sp
        hi_y += 0.14 * sp

        def py(v: float) -> float:
            return py0 + ph - (v - lo_y) / (hi_y - lo_y) * ph

        def px(bi: int) -> float:
            return px0 + 16 + bi * ((pw - 32) / 4.0)

        parts.append(f'<line x1="{px0}" y1="{py(0.0):.1f}" x2="{px0 + pw}" y2="{py(0.0):.1f}" stroke="#9ca3af" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{px0 - 4}" y="{py(hi_y) + 9:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{hi_y:.2f}</text>')
        parts.append(f'<text x="{px0 - 4}" y="{py(lo_y):.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="8.5" fill="#4b5563">{lo_y:.2f}</text>')

        f_pts, s_pts = [], []
        for bi, pt in enumerate(it["bins"]):
            xf = px(bi) - 4.5
            xs = px(bi) + 4.5
            if math.isfinite(pt["full_lo"]) and math.isfinite(pt["full_hi"]):
                parts.append(f'<line x1="{xf:.1f}" y1="{py(pt["full_lo"]):.1f}" x2="{xf:.1f}" y2="{py(pt["full_hi"]):.1f}" stroke="#93c5fd" stroke-width="1.8"/>')
            if math.isfinite(pt["stab_lo"]) and math.isfinite(pt["stab_hi"]):
                parts.append(f'<line x1="{xs:.1f}" y1="{py(pt["stab_lo"]):.1f}" x2="{xs:.1f}" y2="{py(pt["stab_hi"]):.1f}" stroke="#fca5a5" stroke-width="1.8"/>')
            if math.isfinite(pt["full_med"]):
                f_pts.append(f'{xf:.1f},{py(pt["full_med"]):.1f}')
                parts.append(f'<circle cx="{xf:.1f}" cy="{py(pt["full_med"]):.1f}" r="3.0" fill="#1d4ed8"/>')
            if math.isfinite(pt["stab_med"]):
                s_pts.append(f'{xs:.1f},{py(pt["stab_med"]):.1f}')
                parts.append(f'<rect x="{xs - 2.6:.1f}" y="{py(pt["stab_med"]) - 2.6:.1f}" width="5.2" height="5.2" fill="#dc2626"/>')
            parts.append(f'<text x="{px(bi):.1f}" y="{py0 + ph + 13:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8.5" fill="#374151">{BIN_SHORT_LABEL[pt["bin"]]}</text>')

        if len(f_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{" ".join(f_pts)}"/>')
        if len(s_pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,3" points="{" ".join(s_pts)}"/>')

        w1, w5 = it["bins"][0], it["bins"][-1]
        s_star = "*" if min(w1["stab_np"], w5["stab_np"]) < SMALL_CLUSTER_WARN_THRESHOLD else ""
        note = (
            f'Np Full={w1["full_np"]}..{w5["full_np"]} vs Stable={w1["stab_np"]}..{w5["stab_np"]}{s_star} | '
            f'w1={w1["full_med"]:.2f} vs {w1["stab_med"]:.2f}; w5={w5["full_med"]:.2f} vs {w5["stab_med"]:.2f}'
        )
        parts.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h - 8:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="8" fill="#4b5563">{note}</text>')

    parts.append(f'<text x="{w/2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#4b5563">SEN_01 applies strictly to Z_delta scaling check; primary Delta_abs / Delta_log10 and 100%-floored ACC remain untouched.</text>')
    parts.append("</svg>")
    return "\n".join(parts)
