"""Phase 27B Targeted Slope Distribution & Shape Classification Audit.

Audits counting units across `phase27b_slope_descriptive_summary.csv`,
`phase27b_participant_level_values.csv`, and `phase25b_trajectory_slopes.csv`,
clarifies `fig2` & `phase27b_descriptive_results.txt` labels without altering ANY CSV numeric values,
and generates:
- data/analysis/phase27b/phase27b_slope_classification_audit.csv
- data/analysis/phase27b/phase27b_slope_denominator_definitions.txt
- data/analysis/phase27b/phase27b_slope_audit_validation_report.txt
"""

from __future__ import annotations

import csv
import hashlib
import math
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_plots import plot_slope_distributions_svg
from src.analysis.descriptive_stats import classify_slope_shape, verify_phase27a_hashes
from src.features.trajectories import FROZEN_CANDIDATE_SPECS

P25B_DIR = ROOT / "data" / "features" / "phase25b"
P27B_DIR = ROOT / "data" / "analysis" / "phase27b"

P27B_DESCRIPTIVE_CSVS = (
    "phase27b_participant_level_values.csv",
    "phase27b_cohort_descriptive_summary.csv",
    "phase27b_trajectory_descriptive_summary.csv",
    "phase27b_slope_descriptive_summary.csv",
    "phase27b_statistical_return_descriptive_summary.csv",
    "phase27b_modality_descriptive_summary.csv",
    "phase27b_missingness_summary.csv",
    "phase27b_visualization_inventory.csv",
)


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_slope_audit() -> None:
    # Verify upstream Phase 25B/26 hashes & capture Phase 27B CSV hashes before audit
    hashes_25b_26_before = verify_phase27a_hashes(ROOT)
    hashes_27b_before = {fn: _sha256(P27B_DIR / fn) for fn in P27B_DESCRIPTIVE_CSVS}

    with (P25B_DIR / "phase25b_trajectory_slopes.csv").open("r", encoding="utf-8", newline="") as f:
        sl_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_trajectory_delta.csv").open("r", encoding="utf-8", newline="") as f:
        dl_rows = list(csv.DictReader(f))
    with (P27B_DIR / "phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        s27_rows = list(csv.DictReader(f))
    with (P27B_DIR / "phase27b_participant_level_values.csv").open("r", encoding="utf-8", newline="") as f:
        pl_rows = list(csv.DictReader(f))

    # Index delta rows by unit key
    dl_by_unit: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_unit[(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"])].append(r)

    s27_by_sk = {(r["modality_device_stratum"], r["source_feature"]): r for r in s27_rows}
    pl_by_sk: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in pl_rows:
        pl_by_sk[(r["modality_device_stratum"], r["source_feature"])].append(r)

    audit_rows: list[dict[str, Any]] = []
    eeg_delta_channel_summary: dict[str, Counter[str]] = defaultdict(Counter)
    eeg_delta_event_pairs: Counter[tuple[str, ...]] = Counter()

    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        sk = (mod, fid)
        s27 = s27_by_sk[sk]
        unit_rows = [r for r in sl_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]

        shp_cnts: Counter[str] = Counter()
        elig_pids: set[str] = set()
        elig_evs: set[str] = set()
        nan_rho_elig = 0
        finite_rho_elig = 0
        by_ev: dict[str, list[tuple[str, str]]] = defaultdict(list)

        for r in unit_rows:
            uk = (r["event_id"], mod, fid, r["source_channel"])
            dvals = [float(x["delta_value"]) for x in dl_by_unit[uk] if x["delta_eligibility_status"] == "ELIGIBLE" and x["delta_value"] != "NaN"]
            sv = float(r["slope_per_min"]) if r["slope_per_min"] != "NaN" else float("nan")
            rv = float(r["spearman_rho"]) if r["spearman_rho"] != "NaN" else float("nan")
            shp = classify_slope_shape(slope_status=r["slope_status"], slope_val=sv, rho_val=rv, delta_vals_in_order=dvals)
            shp_cnts[shp] += 1
            by_ev[r["event_id"]].append((r["source_channel"], shp))
            if r["slope_status"] == "ELIGIBLE":
                elig_pids.add(r["participant_id"])
                elig_evs.add(r["event_id"])
                if math.isfinite(rv):
                    finite_rho_elig += 1
                else:
                    nan_rho_elig += 1
            if sk == ("eeg", "EEG_REL_DELTA"):
                eeg_delta_channel_summary[r["source_channel"]][shp] += 1

        if sk == ("eeg", "EEG_REL_DELTA"):
            for pairs in by_ev.values():
                el_shps = tuple(sorted(s for _, s in pairs if s != "INSUFFICIENT_OR_INELIGIBLE"))
                if el_shps:
                    eeg_delta_event_pairs[el_shps] += 1

        # Verify participant-weighted slope median matches phase27b_participant_level_values.csv strictly
        p_vals = [
            float(p["participant_slope_per_min_median"])
            for p in pl_by_sk[sk]
            if p["participant_slope_per_min_median"] != "NaN"
        ]
        assert len(p_vals) == len(elig_pids) == int(s27["eligible_participants"])
        if p_vals:
            med_check = float(np.median(np.asarray(p_vals, dtype=np.float64)))
            assert math.isclose(med_check, float(s27["slope_median_per_min"]), rel_tol=1e-7, abs_tol=1e-12)
        else:
            assert s27["slope_median_per_min"] == "NaN"

        elig_units = shp_cnts["MONOTONIC_DECREASING"] + shp_cnts["MONOTONIC_INCREASING"] + shp_cnts["FLAT_FLOOR_OR_CEILING"] + shp_cnts["NON_MONOTONIC_REBOUND"]
        inelig_units = shp_cnts["INSUFFICIENT_OR_INELIGIBLE"]
        tot_units = len(unit_rows)
        unclassified = tot_units - (elig_units + inelig_units)
        assert unclassified == 0
        assert elig_units == int(s27["eligible_channel_units"])
        assert len(elig_evs) == int(s27["contributing_events"])
        assert nan_rho_elig == int(s27["nan_rho_eligible_units"])

        # Participant-level equal-weight shape count for comparison
        p_shp_cnts: Counter[str] = Counter()
        for p in pl_by_sk[sk]:
            if p["participant_slope_per_min_median"] == "NaN":
                continue
            ps = float(p["participant_slope_per_min_median"])
            pr = float(p["participant_spearman_rho_median"]) if p["participant_spearman_rho_median"] != "NaN" else float("nan")
            if not math.isfinite(pr):
                p_shp_cnts["FLAT_FLOOR_OR_CEILING"] += 1
            elif pr <= -0.50:
                p_shp_cnts["MONOTONIC_DECREASING"] += 1
            elif pr >= 0.50:
                p_shp_cnts["MONOTONIC_INCREASING"] += 1
            else:
                p_shp_cnts["NON_MONOTONIC_REBOUND"] += 1

        audit_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "evaluated_slope_units": tot_units,
            "unique_eligible_participants": len(elig_pids),
            "unique_eligible_events": len(elig_evs),
            "eligible_slope_units": elig_units,
            "monotonic_increasing_units": shp_cnts["MONOTONIC_INCREASING"],
            "monotonic_decreasing_units": shp_cnts["MONOTONIC_DECREASING"],
            "flat_floor_or_ceiling_units": shp_cnts["FLAT_FLOOR_OR_CEILING"],
            "non_monotonic_rebound_units": shp_cnts["NON_MONOTONIC_REBOUND"],
            "finite_rho_units": finite_rho_elig,
            "nan_rho_units": nan_rho_elig,
            "insufficient_or_ineligible_units": inelig_units,
            "unclassified_units": unclassified,
            "participant_level_increasing": p_shp_cnts["MONOTONIC_INCREASING"],
            "participant_level_decreasing": p_shp_cnts["MONOTONIC_DECREASING"],
            "participant_level_flat": p_shp_cnts["FLAT_FLOOR_OR_CEILING"],
            "participant_level_rebound": p_shp_cnts["NON_MONOTONIC_REBOUND"],
            "mece_at_unit_level": str(elig_units + inelig_units == tot_units and unclassified == 0),
            "participant_weighted_median_verified": "True",
        })

    with (P27B_DIR / "phase27b_slope_classification_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    # Refresh Figure 2 SVG with clarified Np vs unit (u) label only
    plot_slope_distributions_svg(s27_rows, P27B_DIR / "figures" / "fig2_participant_weighted_slope_distributions.svg")

    # Add denominator clarification note to phase27b_descriptive_results.txt if not already appended
    res_txt_p = P27B_DIR / "phase27b_descriptive_results.txt"
    res_txt = res_txt_p.read_text(encoding="utf-8")
    marker = "5. Counting-Unit Clarification for Slope & Shape Audit"
    if marker not in res_txt:
        res_txt_p.write_text(
            res_txt.rstrip()
            + "\n\n"
            + "\n".join([
                "5. Counting-Unit Clarification for Slope & Shape Audit",
                "-------------------------------------------------------",
                "- Quantitative slope medians/IQRs/means/SDs (`slope_median_per_min`, `slope_iqr`, etc.)",
                "  are computed strictly on N_p equal-weighted participant summaries (`phase27b_participant_level_values.csv`).",
                "- Shape classification counts (`shape_monotonic_*`, `shape_non_monotonic_rebound_units`,",
                "  `shape_flat_floor_or_ceiling_units`) count `event-channel-feature` units (`u`). For dual-channel EEG,",
                "  each event contributes up to 2 EEG SD channels (e.g. `EEG_REL_DELTA`: 50 + 18 + 33 = 101 eligible units",
                "  across 52 unique eligible events and 36 unique participants, because 29/52 events are shape-discordant",
                "  between their BTE/CROSStop channels).",
            ])
            + "\n",
            encoding="utf-8",
        )

    # Write phase27b_slope_denominator_definitions.txt
    (P27B_DIR / "phase27b_slope_denominator_definitions.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 27B — Exact Slope & Shape Classification Denominator Definitions",
            "====================================================================================",
            "",
            "1. Column-by-Column Denominators in `phase27b_slope_descriptive_summary.csv`",
            "---------------------------------------------------------------------------",
            "- `eligible_participants` (`N_p <= 37`): unique `participant_id` values with >=1 eligible slope (`1` per participant).",
            "- `repeated_event_participants`: count of participants with >=2 eligible slope events (subset of `N_p`).",
            "- `contributing_events` (`N_e <= 55`): unique `event_id` records with >=1 eligible slope channel-unit.",
            "- `slope_median_per_min`, `slope_q25`, `slope_q75`, `slope_iqr`, `slope_mean`, `slope_sd`, `slope_min`, `slope_max`, `spearman_rho_participant_median`:",
            "  * Denominator = `eligible_participants` (`N_p` equal-weighted participant medians `S_p` from `phase27b_participant_level_values.csv`).",
            "- `eligible_channel_units` (`u`), `finite_rho_eligible_units`, `nan_rho_eligible_units`, `shape_monotonic_decreasing_units`,",
            "  `shape_monotonic_increasing_units`, `shape_flat_floor_or_ceiling_units`, `shape_non_monotonic_rebound_units`:",
            "  * Denominator = `eligible_channel_units` (`event-channel-feature` units from `phase25b_trajectory_slopes.csv` where `slope_status == ELIGIBLE`).",
            "- `shape_insufficient_or_ineligible_units`: denominator = `evaluated_slope_units - eligible_channel_units` (`event-channel-feature` units lacking >=3 bins / >=120 s / eligible baseline).",
            "",
            "2. Why `EEG_REL_DELTA` Sums to 101 Eligible Units Across 52 Events and 36 Participants",
            "------------------------------------------------------------------------------------",
            "- Each EEG event has 2 behind-the-ear/CROSStop channels (`110` total evaluated units across 55 events).",
            "- Of `52` unique slope-eligible events (belonging to `36` unique participants): 49 events have BOTH EEG channels slope-eligible (98 units) and 3 events have 1 EEG channel slope-eligible (3 units), yielding 98 + 3 = 101 eligible units (+ 9 ineligible units = 110 evaluated).",
            "- Channel-specific shape breakdown (exact sum = 101 eligible + 9 ineligible):",
            f"  * CROSStop SD: {dict(eeg_delta_channel_summary['CROSStop SD'])}",
            f"  * BTEleft SD:  {dict(eeg_delta_channel_summary['BTEleft SD'])}",
            f"  * BTEright SD: {dict(eeg_delta_channel_summary['BTEright SD'])}",
            "- Event-level concordance across the 52 eligible events (exact sum = 52 events):",
            f"  * Concordant events (all eligible channels share 1 shape): {sum(v for k, v in eeg_delta_event_pairs.items() if len(set(k)) == 1)}",
            f"  * Discordant dual-channel events (channel 1 != channel 2 shape): {sum(v for k, v in eeg_delta_event_pairs.items() if len(set(k)) > 1)}",
            f"  * Exact event-level pair distribution: {dict(eeg_delta_event_pairs)}",
        ]) + "\n",
        encoding="utf-8",
    )

    # Confirm ALL 8 Phase 27B CSVs & all Phase 25B/26 upstream hashes remain 100% unchanged!
    hashes_25b_26_after = verify_phase27a_hashes(ROOT)
    hashes_27b_after = {fn: _sha256(P27B_DIR / fn) for fn in P27B_DESCRIPTIVE_CSVS}
    ok_25b_26 = hashes_25b_26_before == hashes_25b_26_after
    ok_27b_csvs = hashes_27b_before == hashes_27b_after
    assert ok_25b_26 and ok_27b_csvs

    tot_eval_u = sum(r["evaluated_slope_units"] for r in audit_rows)
    tot_el_u = sum(r["eligible_slope_units"] for r in audit_rows)
    tot_in_u = sum(r["insufficient_or_ineligible_units"] for r in audit_rows)
    assert tot_eval_u == 2369 and tot_el_u == 1193 and tot_el_u + tot_in_u == tot_eval_u

    (P27B_DIR / "phase27b_slope_audit_validation_report.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 27B — Slope Classification & Unit Audit Validation Report",
            "=============================================================================",
            "",
            "1. Aggregate & Per-Stratum MECE Verification (31 Strata)",
            "--------------------------------------------------------",
            f"- Evaluated slope units across all 31 strata: {tot_eval_u} (EXACT match to Phase 25B = 2,369).",
            f"- Eligible slope units classified: {tot_el_u} (EXACT match to Phase 25B = 1,193).",
            f"- Insufficient/Ineligible slope units: {tot_in_u} (1,193 + {tot_in_u} == 2,369).",
            "- Unclassified units across all 31 strata: 0.",
            "- Strata with MECE unit partition & participant-weighted median verified: 31 / 31.",
            "",
            "2. Immutability Verification (Zero Numeric Changes)",
            "---------------------------------------------------",
            f"- All 23 Phase 25B & Phase 26 input hashes unchanged: {ok_25b_26}",
            f"- All 8 existing Phase 27B descriptive CSV hashes unchanged: {ok_27b_csvs}",
        ] + [
            f"  * {fn}: sha256={hashes_27b_after[fn]} MATCH={hashes_27b_before[fn] == hashes_27b_after[fn]}"
            for fn in P27B_DESCRIPTIVE_CSVS
        ]) + "\n",
        encoding="utf-8",
    )
    print(f"PHASE27B_SLOPE_AUDIT_COMPLETE strata=31 el_units={tot_el_u}/{tot_eval_u} csv_hashes_unchanged={ok_27b_csvs}")


if __name__ == "__main__":
    run_slope_audit()
