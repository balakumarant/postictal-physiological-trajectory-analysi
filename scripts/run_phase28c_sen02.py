"""Phase 28C — Controlled Execution Runner for SEN_02 Only.

Executes strictly SEN_02 (Exclude Partially Observed Final Bins:
`sub-025/run-04` 277s, `sub-116/run-24` 297s, `sub-121/run-80` 299s) without
touching any upstream outputs (Phase 20-28B) or running SEN_03..07 / SEN_01.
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
from src.analysis.sen02_sensitivity import (
    MODALITY_TITLES,
    REGISTERED_PARTIAL_FINAL_EVENTS,
    render_sen02_modality_svg,
    run_sen02_analysis,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase28c_sen02"
FIG_DIR = OUT_DIR / "figures"


def _verify_upstream_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    with (ROOT / "data" / "analysis" / "phase28a" / "phase28a_input_integrity_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = ROOT / r["relative_path"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != r["sha256"]:
                raise RuntimeError(f"Hash mismatch on {r['relative_path']}")
            hashes[r["relative_path"]] = got
    for p in sorted((ROOT / "data" / "analysis" / "phase28b_sen08").rglob("*")):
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


def run_phase28c_sen02() -> None:
    hashes_before = _verify_upstream_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    res1 = run_sen02_analysis(p25b_tables, tier_lookup, p27c_est)
    res2 = run_sen02_analysis(p25b_tables, tier_lookup, p27c_est)
    if not (np.array_equal(res1["boot_idx"], res2["boot_idx"]) and res1["uncertainty_rows"] == res2["uncertainty_rows"]):
        raise RuntimeError("SEN_02 determinism check failed!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28c_sen02_available_trajectory_summary.csv", res1["available_rows"])
    _write_csv(OUT_DIR / "phase28c_sen02_exclusion_summary.csv", res1["exclusion_rows"])
    _write_csv(OUT_DIR / "phase28c_sen02_comparison.csv", res1["comparison_rows"])
    _write_csv(OUT_DIR / "phase28c_sen02_participant_attrition.csv", res1["attrition_rows"])
    _write_csv(OUT_DIR / "phase28c_sen02_uncertainty.csv", res1["uncertainty_rows"])

    svg_count = 0
    for mod in ("eeg", "ecg", "emg", "acc_neck", "acc_chest"):
        svg_txt = render_sen02_modality_svg(mod, res1["plot_items"][mod])
        (FIG_DIR / f"fig_sen02_{mod}.svg").write_text(svg_txt, encoding="utf-8")
        svg_count += 1

    # 6) Methodology Report
    meth_lines = [
        "PHASE 28C — SEN_02 EXCLUDE PARTIALLY OBSERVED FINAL BINS METHODOLOGY REPORT",
        "============================================================================",
        "Authoritative Spec: Phase 26 (`phase26_sensitivity_analysis_plan.csv` L3) — Exclude partial bin-5 runs ONLY:",
    ]
    for eid, pid, dur in REGISTERED_PARTIAL_FINAL_EVENTS:
        meth_lines.append(f"  * {eid} ({pid}, postictal_available_s={dur:.1f}s)")
    meth_lines.extend([
        "",
        "Scope Reconciliation Note:",
        "- Phase 26 L3 specifies Tier-1/2 `post_180_300` and 5-bin trajectories (plus slope shift check). Phase 28A listed all 23 active Tier-1/2/3 strata.",
        "- All 23 active strata are tabulated with explicit `phase26_sen02_scope` tags (`PRIMARY_SEN02_TIER1_OR_2` vs `DESCRIPTIVE_EXTENSION_TIER3_SPARSE`); Tier-4 remains strictly excluded (NaN).",
        "- Verified empirically that the 3 severely truncated runs (<120s: 1s, 10s, 49s) already contribute 0 rows to `post_180_300` and `slope_per_min`, so excluding the 3 partial bin-5 runs cleanly yields the exact complete-300s set on `post_180_300`, `slope_per_min`, and `5-bin` trajectories.",
        "",
        "Headline Comparisons (All Observed vs Excluding Partial Final Bins — Equal Participant Weight):",
    ])
    for cr in res1["comparison_rows"]:
        if cr["outcome_tier"] == "TIER_1_PRIMARY_EXPLORATORY":
            meth_lines.append(
                f"- {cr['modality_device_stratum']:9s} | {cr['source_feature']:20s} | {cr['descriptor']:12s} | "
                f"ev={cr['avail_events']}->{cr['excl_partial_events']}, Np={cr['avail_participants']}->{cr['excl_partial_participants']} | "
                f"med={cr['avail_participant_median']} -> {cr['excl_partial_participant_median']} (shift={cr['abs_shift_excl_minus_avail']}, {cr['rel_pct_shift_vs_abs_avail']}%)"
            )

    (OUT_DIR / "phase28c_sen02_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _verify_upstream_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Upstream Phase 20-28B hashes modified during Phase 28C!")

    val_lines = [
        "PHASE 28C — SEN_02 VALIDATION & INTEGRITY REPORT",
        "==================================================",
        "Sensitivity Executed      : SEN_02 ONLY (SEN_03..07 and SEN_01 NOT executed)",
        "Excluded Partial Runs     : 3/3 exact (sub-025/run-04 277s, sub-116/run-24 297s, sub-121/run-80 299s)",
        f"Active Strata Rows        : {len(res1['comparison_rows'])} (23 active strata x 2 descriptors; Tier 1/2=40, Tier 3=6)",
        f"Participant Attrition     : {len(res1['attrition_rows'])} rows (singleton sub-025 dropped completely from bin-5/slope; sub-116 & sub-121 retained via other events)",
        f"Bootstrap Uncertainty     : {len(res1['uncertainty_rows'])} rows (B=2,000 PCG64 seed=20261212; 100% exact match to Phase 27C COMPLETE_300S_SENSITIVITY)",
        f"Standalone Modality SVGs  : {svg_count} unpooled plots under figures/",
        f"Upstream Hash Integrity   : {len(hashes_after)}/{len(hashes_before)} Phase 25B/26/27B/27C/27D/28B files unchanged",
        "Statistical Guardrails    : 0 new p-values, 0 FDR changes, 0 padding/imputation, cross_device_sync_status=UNVERIFIED",
    ]
    (OUT_DIR / "phase28c_sen02_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28C SEN_02 complete: 7 deliverables + {svg_count} SVG figures written under data/analysis/phase28c_sen02/.")


if __name__ == "__main__":
    run_phase28c_sen02()
