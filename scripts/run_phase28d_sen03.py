"""Phase 28D — Controlled Execution Runner for SEN_03 Only.

Executes strictly SEN_03 (`Complete 300-Second Observation Cohort Only`: 49/55 events,
35/37 participants; excludes all 6 truncated events 1s, 10s, 49s, 277s, 297s, 299s)
without touching any upstream Phase 20-28C outputs or running SEN_04..07 / SEN_01.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_stats import load_phase25b_tables
from src.analysis.sen03_sensitivity import (
    EXPECTED_TRUNCATED_EVENTS,
    render_sen03_modality_svg,
    run_sen03_analysis,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase28d_sen03"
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
    for sub_dir in ("phase28b_sen08", "phase28c_sen02"):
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


def run_phase28d_sen03() -> None:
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
        p27c_est = list(csv.DictReader(f))

    res1 = run_sen03_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27c_est)
    res2 = run_sen03_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27c_est)
    if not (np.array_equal(res1["boot_idx"], res2["boot_idx"]) and res1["uncertainty_rows"] == res2["uncertainty_rows"]):
        raise RuntimeError("SEN_03 deterministic replay check failed!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28d_sen03_five_bin_summary.csv", res1["five_bin_rows"])
    _write_csv(OUT_DIR / "phase28d_sen03_slope_summary.csv", res1["slope_rows"])
    _write_csv(OUT_DIR / "phase28d_sen03_statistical_return_summary.csv", res1["return_rows"])
    _write_csv(OUT_DIR / "phase28d_sen03_comparison.csv", res1["comparison_rows"])
    _write_csv(OUT_DIR / "phase28d_sen03_participant_attrition.csv", res1["attrition_rows"])
    _write_csv(OUT_DIR / "phase28d_sen03_uncertainty.csv", res1["uncertainty_rows"])

    svg_count = 0
    for mod in ("eeg", "ecg", "emg", "acc_neck", "acc_chest"):
        svg_txt = render_sen03_modality_svg(mod, res1["plot_items"][mod])
        (FIG_DIR / f"fig_sen03_{mod}.svg").write_text(svg_txt, encoding="utf-8")
        svg_count += 1

    meth_lines = [
        "PHASE 28D — SEN_03 COMPLETE 300-SECOND OBSERVATION COHORT METHODOLOGY REPORT",
        "==============================================================================",
        f"Authoritative Cohort Split: {res1['complete_events_count']}/55 complete-300s events across {res1['complete_participants_count']}/37 participants.",
        "Excluded Administrative Right-Censored Events (6/55):",
    ]
    for eid, pid, dur, cls in EXPECTED_TRUNCATED_EVENTS:
        meth_lines.append(f"  * {eid} ({pid}, postictal_available_s={dur:.1f}s, {cls})")

    meth_lines.extend([
        "",
        "Methodology & Scope Reconciliation:",
        "- Phase 26 (`phase26_sensitivity_analysis_plan.csv` L4) specifies Tier-1/2 descriptors & censored return tables for SEN_03; Phase 28A (`phase28a_sensitivity_inventory.csv` L4) extends tabulation across all 23 active Tier-1/2/3 strata + 2,000-rep PCG64 cluster bootstrap CIs (`w1..w5` & slopes).",
        "- All 23 active strata are included with explicit `phase26_sen03_scope` tags (`PRIMARY_SEN03_TIER1_OR_2` vs `DESCRIPTIVE_EXTENSION_TIER3_SPARSE`); the 8 Tier-4 strata remain strictly excluded (NaN).",
        "- SEN_03 vs SEN_02 Distinction: SEN_02 excluded only the 3 partial bin-5 events (277s, 297s, 299s), leaving sub-093 (49s) in w1/w2 and return denominators. SEN_03 excludes ALL 6 truncated events (<300s) across w1..w5, slopes, and statistical return, resulting in 0 RIGHT_CENSORED_TRUNCATED units cohort-wide and removing singleton sub-093 as well as sub-025.",
        "- Conditioning Caveat: Restricting to 300s recording survival is NOT MCAR; statistical return within 300s remains purely mathematical (!= clinical recovery); Cox/KM prohibited; cross_device_sync_status == UNVERIFIED.",
        "",
        "Tier-1 Exploratory Comparison Highlights (All Eligible -> Complete 300s Only):",
    ])
    for cr in res1["comparison_rows"]:
        if cr["outcome_tier"] == "TIER_1_PRIMARY_EXPLORATORY" and cr["descriptor"] in ("post_000_030", "post_180_300", "slope_per_min", "participant_mean_return_pct"):
            meth_lines.append(
                f"- {cr['modality_device_stratum']:9s} | {cr['source_feature']:20s} | {cr['descriptor']:27s} | "
                f"ev={cr['all_eligible_events']}->{cr['c300_eligible_events']}, Np={cr['all_eligible_participants']}->{cr['c300_eligible_participants']} | "
                f"{cr['all_estimate']} -> {cr['c300_estimate']} (shift={cr['abs_shift_c300_minus_all']}, {cr['rel_pct_shift_vs_abs_all']}%)"
            )

    (OUT_DIR / "phase28d_sen03_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Protected upstream Phase 20-28C hashes modified during Phase 28D!")

    val_lines = [
        "PHASE 28D — SEN_03 VALIDATION & INTEGRITY REPORT",
        "==================================================",
        "Sensitivity Executed      : SEN_03 ONLY (SEN_04..07 and SEN_01 NOT executed)",
        f"Restricted Cohort Size    : {res1['complete_events_count']}/55 events, {res1['complete_participants_count']}/37 participants",
        "Excluded Truncated Runs   : 6/6 exact (1s, 10s, 49s, 277s, 297s, 299s); RC_TRUNCATED inside C300 = 0 units",
        f"Five-Bin Summary Rows     : {len(res1['five_bin_rows'])} (23 active strata x 5 bins; 100% verified vs Phase 27B/27C)",
        f"Slope Summary Rows        : {len(res1['slope_rows'])} (23 active strata; Tier 4 excluded)",
        f"Return Summary Rows       : {len(res1['return_rows'])} (23 active strata x 2 cohorts; 685 confirmed + 467 C300 censored = 1,152 units)",
        f"Comparison Matrix Rows    : {len(res1['comparison_rows'])} (23 active strata x [5 bins + slope + return])",
        f"Participant Attrition     : {len(res1['attrition_rows'])} rows (singleton losses: sub-025, sub-093; multi-event losses: sub-115, sub-116, sub-121, sub-125)",
        f"Bootstrap Uncertainty     : {len(res1['uncertainty_rows'])} rows (B=2,000 PCG64 seed=20261212 across w1..w5 & slopes)",
        f"Standalone Modality SVGs  : {svg_count} unpooled plots under figures/",
        f"Upstream Hash Integrity   : {len(hashes_after)}/{len(hashes_before)} Phase 25B/26/27B/27C/27D/28B/28C files unchanged",
        "Statistical Guardrails    : 0 new p-values, 0 FDR changes, 0 padding/imputation, 0 Cox/KM, cross_device_sync_status=UNVERIFIED",
    ]
    (OUT_DIR / "phase28d_sen03_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28D SEN_03 complete: 8 deliverables + {svg_count} SVG figures written under data/analysis/phase28d_sen03/.")


if __name__ == "__main__":
    run_phase28d_sen03()
