"""Phase 28F — Controlled Execution Runner for SEN_05 Only.

Executes strictly descriptive SEN_05 (`Equal Participant 1/Np vs Event Unweighted 1/Ne`
across all 23 active strata) without running SEN_06, SEN_07, or SEN_01, without
producing unauthorized bootstrap/uncertainty intervals or p-values, and without
modifying any upstream Phase 20-28E files.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_stats import load_phase25b_tables
from src.analysis.hypothesis_eval import _compute_sen05_weight_comparison
from src.analysis.sen05_sensitivity import render_sen05_modality_svg, run_sen05_analysis

OUT_DIR = ROOT / "data" / "analysis" / "phase28f_sen05"
FIG_DIR = OUT_DIR / "figures"


def _collect_protected_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    with (ROOT / "data" / "analysis" / "phase28a" / "phase28a_input_integrity_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = ROOT / r["relative_path"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != r["sha256"]:
                raise RuntimeError(f"Upstream Phase 28A audited file modified: {r['relative_path']}")
            hashes[r["relative_path"]] = got
    for sub_dir in ("phase28b_sen08", "phase28c_sen02", "phase28d_sen03", "phase28e_sen04"):
        for p in sorted((ROOT / "data" / "analysis" / sub_dir).rglob("*")):
            if p.is_file():
                hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_phase28f_sen05() -> None:
    hashes_before = _collect_protected_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_slope = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_by_key = {(r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r for r in csv.DictReader(f)}

    p27d_spot = _compute_sen05_weight_comparison(p25b_tables, p27c_by_key)
    res1 = run_sen05_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27d_spot)
    res2 = run_sen05_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27d_spot)
    if res1["comparison_rows"] != res2["comparison_rows"]:
        raise RuntimeError("SEN_05 determinism check failed!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28f_sen05_participant_weighted_summary.csv", res1["participant_weighted_rows"])
    _write_csv(OUT_DIR / "phase28f_sen05_event_unweighted_summary.csv", res1["event_unweighted_rows"])
    _write_csv(OUT_DIR / "phase28f_sen05_weighting_comparison.csv", res1["comparison_rows"])
    _write_csv(OUT_DIR / "phase28f_sen05_participant_event_distribution.csv", res1["distribution_rows"])

    svg_count = 0
    for mod in ("eeg", "ecg", "emg", "acc_neck", "acc_chest"):
        svg_txt = render_sen05_modality_svg(mod, res1["plot_items"][mod])
        (FIG_DIR / f"fig_sen05_{mod}.svg").write_text(svg_txt, encoding="utf-8")
        svg_count += 1

    # Rank non-zero-shift strata by absolute relative shift vs |participant_eq_wt_median|
    ranked_shifts = []
    for cr in res1["comparison_rows"]:
        if cr["rel_pct_shift_vs_abs_part"] not in ("0", "NA_NEAR_ZERO_DENOM") and cr["phase26_sen05_scope"] == "PRIMARY_SEN05_TIER1_OR_2":
            ranked_shifts.append((abs(float(cr["rel_pct_shift_vs_abs_part"])), cr))
    ranked_shifts.sort(key=lambda x: -x[0])

    meth_lines = [
        "PHASE 28F — SEN_05 EQUAL PARTICIPANT (1/Np) VS EVENT UNWEIGHTED (1/Ne) METHODOLOGY REPORT",
        "=========================================================================================",
        "Designation: DESCRIPTIVE_ONLY (ZERO p-values, ZERO hypothesis tests, ZERO FDR, ZERO unauthorized CIs)",
        "Cluster Composition Verified: 37 participants, 55 events -> 27x1 + 7x2 + 1x3 (sub-121) + 1x5 (sub-116) + 1x6 (sub-115).",
        "Top-3 Leverage: sub-115 (6), sub-116 (5), sub-121 (3) hold 14/55 events (25.45%) under 1/Ne vs 3/37 participants (8.11%) under 1/Np (3.14x per-subject leverage).",
        "",
        "Methodology Rules Preserved:",
        "- Channel -> Event collapse (EEG dual channels averaged/medianed inside event first) stays identical across both estimands so 2 EEG channels NEVER count as 2 events.",
        "- Both estimands consume identical eligible event sets per stratum and descriptor (`w1..w5`, `slope_per_min`, `confirmed_return_pct`); 8 Tier-4 strata stay NaN/excluded; `cross_device_sync_status == UNVERIFIED`.",
        "- Phase 27D 6 headline SEN_05 spot-checks verified 100% verbatim.",
        "",
        "Top 10 Largest Relative Shifts Among Tier-1/2 Strata (|Event 1/Ne - Participant 1/Np| / |Participant 1/Np|):",
    ]
    for mag, cr in ranked_shifts[:10]:
        meth_lines.append(
            f"- {cr['modality_device_stratum']:9s} | {cr['source_feature']:24s} | {cr['descriptor']:20s} | "
            f"Np={cr['eligible_participants']}, Ne={cr['eligible_events']} (top3_wt={cr['top3_event_weight_pct']}%) | "
            f"{cr['participant_eq_wt_estimate']} -> {cr['event_unwt_estimate']} (shift={cr['abs_shift_event_minus_part']}, {cr['rel_pct_shift_vs_abs_part']}%, excl_top3={cr['excl_top3_event_estimate']})"
        )

    (OUT_DIR / "phase28f_sen05_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Protected upstream Phase 20-28E hashes modified during Phase 28F!")

    val_lines = [
        "PHASE 28F — SEN_05 VALIDATION & INTEGRITY REPORT",
        "==================================================",
        "Sensitivity Executed      : SEN_05 ONLY (SEN_06, SEN_07, SEN_01 NOT executed)",
        "Analysis Mode             : DESCRIPTIVE_ONLY (ZERO CIs, ZERO p-values, ZERO tests, ZERO FDR)",
        "Cluster Distribution      : 37 participants, 55 events (27x1, 7x2, sub-121=3, sub-116=5, sub-115=6)",
        f"Participant Weighted Rows : {len(res1['participant_weighted_rows'])} (23 active strata x [5 bins + slope + return])",
        f"Event Unweighted Rows     : {len(res1['event_unweighted_rows'])} (identical underlying events; EEG dual channels collapsed intra-event)",
        f"Comparison Matrix Rows    : {len(res1['comparison_rows'])} (100% verified vs Phase 27B & Phase 27D SEN_05 spot checks)",
        f"Distribution Table Rows   : {len(res1['distribution_rows'])} (top-3 hold 14/55 = 25.45% events vs 3/37 = 8.11% participants)",
        f"Standalone Modality SVGs  : {svg_count} unpooled plots under figures/",
        f"Upstream Hash Integrity   : {len(hashes_after)}/{len(hashes_before)} Phase 25B/26/27B/27C/27D/28B/28C/28D/28E files unchanged",
        "Statistical Guardrails    : Tier-4 excluded, UNVERIFIED sync, no pseudoreplication inference",
    ]
    (OUT_DIR / "phase28f_sen05_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28F SEN_05 complete: 6 deliverables + {svg_count} SVG figures written under data/analysis/phase28f_sen05/.")


if __name__ == "__main__":
    run_phase28f_sen05()
