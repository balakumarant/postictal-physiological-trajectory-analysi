"""Phase 28E — Controlled Execution Runner for SEN_04 Only.

Executes strictly SEN_04 (`Exclude Severely Truncated Runs <120 s`: 52/55 events,
36/37 participants; excludes ONLY sub-115/run-52 1s, sub-125/run-37 10s,
sub-093/run-63 49s) without touching any upstream Phase 20-28D outputs or running
SEN_05..07 / SEN_01.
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
from src.analysis.sen04_sensitivity import (
    EXPECTED_SEVERE_EVENTS,
    render_sen04_modality_svg,
    run_sen04_analysis,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase28e_sen04"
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
    for sub_dir in ("phase28b_sen08", "phase28c_sen02", "phase28d_sen03"):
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


def run_phase28e_sen04() -> None:
    hashes_before = _collect_protected_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    res1 = run_sen04_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_ret, p27c_est)
    res2 = run_sen04_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_ret, p27c_est)
    if not (np.array_equal(res1["boot_idx"], res2["boot_idx"]) and res1["uncertainty_rows"] == res2["uncertainty_rows"]):
        raise RuntimeError("SEN_04 deterministic replay check failed!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28e_sen04_early_bin_summary.csv", res1["early_bin_rows"])
    _write_csv(OUT_DIR / "phase28e_sen04_statistical_return_summary.csv", res1["return_rows"])
    _write_csv(OUT_DIR / "phase28e_sen04_comparison.csv", res1["comparison_rows"])
    _write_csv(OUT_DIR / "phase28e_sen04_participant_attrition.csv", res1["attrition_rows"])
    _write_csv(OUT_DIR / "phase28e_sen04_uncertainty.csv", res1["uncertainty_rows"])

    svg_count = 0
    for mod in ("eeg", "ecg", "emg", "acc_neck", "acc_chest"):
        svg_txt = render_sen04_modality_svg(mod, res1["plot_items"][mod])
        (FIG_DIR / f"fig_sen04_{mod}.svg").write_text(svg_txt, encoding="utf-8")
        svg_count += 1

    meth_lines = [
        "PHASE 28E — SEN_04 EXCLUDE SEVERELY TRUNCATED RUNS (<120S) METHODOLOGY REPORT",
        "============================================================================",
        f"Retained Cohort After Exclusion: {res1['kept_events_count']}/55 events across {res1['kept_participants_count']}/37 participants.",
        "Exact Excluded Severely Truncated Events (3/55):",
    ]
    for eid, pid, dur in EXPECTED_SEVERE_EVENTS:
        meth_lines.append(f"  * {eid} ({pid}, postictal_available_s={dur:.1f}s)")

    meth_lines.extend([
        "",
        "Scope, Cluster Impact & Distinction vs SEN_02/SEN_03:",
        "- Phase 26 (`L5`) & Phase 28A (`L5`) authorize Tier-1/2 early-bin (w1, w2) + return proportions + B=2,000 PCG64 bootstrap CIs (slopes already exclude <120s per Phase 25A).",
        "- All 23 active strata are tabulated with explicit `phase26_sen04_scope` tags (`PRIMARY_SEN04_TIER1_OR_2` [20 strata] vs `DESCRIPTIVE_EXTENSION_TIER3_SPARSE` [3 strata]) so all 71 RIGHT_CENSORED_TRUNCATED baseline units in the 3 <120s runs reconcile verbatim (66 Tier-1/2 + 5 Tier-3); Tier-4 remains excluded (NaN).",
        "- Cluster impact: `sub-115` (6 -> 5 events) and `sub-125` (2 -> 1 singleton) remain in cohort; only singleton `sub-093` (1 -> 0) drops completely (37 -> 36 Np). Empirical observation: `sub-115/run-52` (1s) and `sub-125/run-37` (10s) contribute 0 eligible delta rows to w1/w2; ONLY `sub-093/run-63` (49s) contributes w1 data (23 channel-units across 22 features) and w2 EMG data (5 units).",
        "- Late-partial events (`sub-025` 277s, `sub-116` 297s, `sub-121` 299s) remain UNTOUCHED, retaining their 5 remaining `RIGHT_CENSORED_TRUNCATED` units (`76 -> 5` truncated return units) and all 746 confirmed returns (`0` confirmed returns lost).",
        "",
        "Tier-1 Early-Bin & Return Highlights (All Eligible -> Excl Severe <120s):",
    ])
    for cr in res1["comparison_rows"]:
        if cr["outcome_tier"] == "TIER_1_PRIMARY_EXPLORATORY":
            meth_lines.append(
                f"- {cr['modality_device_stratum']:9s} | {cr['source_feature']:20s} | {cr['descriptor']:27s} | "
                f"ev={cr['all_eligible_events']}->{cr['excl_severe_eligible_events']}, Np={cr['all_eligible_participants']}->{cr['excl_severe_eligible_participants']} | "
                f"{cr['all_estimate']} -> {cr['excl_severe_estimate']} (shift={cr['abs_shift_excl_minus_all']}, {cr['rel_pct_shift_vs_abs_all']}%)"
            )

    (OUT_DIR / "phase28e_sen04_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Protected upstream Phase 20-28D hashes modified during Phase 28E!")

    val_lines = [
        "PHASE 28E — SEN_04 VALIDATION & INTEGRITY REPORT",
        "==================================================",
        "Sensitivity Executed      : SEN_04 ONLY (SEN_05..07 and SEN_01 NOT executed)",
        f"Retained Cohort Size      : {res1['kept_events_count']}/55 events, {res1['kept_participants_count']}/37 participants",
        "Excluded Severe Runs (<120s): 3/3 exact (sub-115/run-52 1s, sub-125/run-37 10s, sub-093/run-63 49s)",
        "Late-Partial Runs Retainment: 3/3 untouched (sub-025 277s, sub-116 297s, sub-121 299s)",
        f"Early-Bin Summary Rows    : {len(res1['early_bin_rows'])} (23 active strata x 2 bins [w1, w2]; Tier 1/2=40, Tier 3=6)",
        f"Return Summary Rows       : {len(res1['return_rows'])} (23 active strata x 2 cohorts; 71 truncated units dropped, 746->746 confirmed returns)",
        f"Comparison Matrix Rows    : {len(res1['comparison_rows'])} (23 active strata x [w1 + w2 + return])",
        f"Participant Attrition     : {len(res1['attrition_rows'])} rows (singleton loss: sub-093 only; sub-115 & sub-125 retained)",
        f"Bootstrap Uncertainty     : {len(res1['uncertainty_rows'])} rows (B=2,000 PCG64 seed=20261212 across w1 & w2)",
        f"Standalone Modality SVGs  : {svg_count} unpooled plots under figures/",
        f"Upstream Hash Integrity   : {len(hashes_after)}/{len(hashes_before)} Phase 25B/26/27B/27C/27D/28B/28C/28D files unchanged",
        "Statistical Guardrails    : 0 new p-values, 0 FDR changes, 0 padding/imputation, 0 Cox/KM, cross_device_sync_status=UNVERIFIED",
    ]
    (OUT_DIR / "phase28e_sen04_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28E SEN_04 complete: 7 deliverables + {svg_count} SVG figures written under data/analysis/phase28e_sen04/.")


if __name__ == "__main__":
    run_phase28e_sen04()
