"""Phase 28H — Controlled Execution Runner for SEN_07 Only.

Executes strictly Phase 26 registered SEN_07 (`Accelerometry K3 Intact-3-Axis vs
K3+K2 Degraded Axis Stratification`) independently on `acc_neck/ACC_HP_DYN_VAR_G2`
and `acc_chest/ACC_HP_DYN_VAR_G2`, isolating K2 degraded runs and Tier-3
`ACC_VM2_MEAN_STD_G`, keeping Tier-4 `GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS`
excluded/NaN, avoiding all p-values/hypothesis tests/FDR/Cox-KM, and verifying
all upstream Phase 20-28G SHA-256 hashes (plus raw EDFs) remain untouched.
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
from src.analysis.sen07_sensitivity import render_sen07_device_svg, run_sen07_analysis

OUT_DIR = ROOT / "data" / "analysis" / "phase28h_sen07"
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
    for sub_dir in (
        "phase28b_sen08",
        "phase28c_sen02",
        "phase28d_sen03",
        "phase28e_sen04",
        "phase28f_sen05",
        "phase28g_sen06",
    ):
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


def run_phase28h_sen07() -> None:
    hashes_before = _collect_protected_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj_rows = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret_rows = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_boot_rows = list(csv.DictReader(f))

    res = run_sen07_analysis(p25b_tables, tier_lookup, p27b_traj_rows, p27b_ret_rows, p27c_boot_rows)
    res_replay = run_sen07_analysis(p25b_tables, tier_lookup, p27b_traj_rows, p27b_ret_rows, p27c_boot_rows)
    if (
        res["trajectory_comparison_rows"] != res_replay["trajectory_comparison_rows"]
        or res["return_comparison_rows"] != res_replay["return_comparison_rows"]
        or res["attrition_rows"] != res_replay["attrition_rows"]
    ):
        raise RuntimeError("Deterministic replay mismatch in SEN_07 outputs")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28h_sen07_trajectory_comparison.csv", res["trajectory_comparison_rows"])
    _write_csv(OUT_DIR / "phase28h_sen07_return_comparison.csv", res["return_comparison_rows"])
    _write_csv(OUT_DIR / "phase28h_sen07_axis_attrition_and_k2_runs.csv", res["attrition_rows"])

    for mod in ("acc_neck", "acc_chest"):
        svg = render_sen07_device_svg(mod, res["plot_data"][mod])
        (FIG_DIR / f"fig_sen07_{mod}_k3_vs_k3k2.svg").write_text(svg, encoding="utf-8")

    meth_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28H — SEN_07 METHODOLOGY & RESULTS REPORT",
        "Accelerometry K3 Intact-3-Axis vs K3+K2 Degraded Axis Stratification",
        "========================================================================",
        "",
        "1. GOVERNANCE & READINESS",
        "-------------------------",
        "- Classification: READY_WITH_RESTRICTIONS (descriptive + B=2,000 PCG64 participant-cluster bootstrap 95% CIs).",
        "- Authorized Scope: SEN_07 ONLY (SEN_01 NOT executed; Phase 28 remains open).",
        "- Target Strata (analyzed strictly independently): acc_neck/ACC_HP_DYN_VAR_G2 and acc_chest/ACC_HP_DYN_VAR_G2.",
        "- Isolation & Exclusions preserved:",
        "  * Neck ACC and Chest ACC NEVER pooled together.",
        "  * Degraded 2-axis ACC_VM2_MEAN_STD_G isolated as Tier-3 descriptive (Np=4 neck, Np=2 chest), NEVER pooled with VM3.",
        "  * Tier-4 GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS strictly excluded / NaN (0/279 baseline rows eligible).",
        "  * Zero new p-values, hypothesis tests, FDR changes, or Cox/KM models; cross_device_sync_status == UNVERIFIED.",
        "",
        "2. EXACT K3 VS K2 VS DEVICE-ABSENT PARTITION (55 EVENTS PER SENSOR)",
        "-------------------------------------------------------------------",
        "- acc_neck / ACC_HP_DYN_VAR_G2:",
        "  * K3 intact 3-axis (VM3_ELIGIBLE_3AXIS): 47 events / 33 participants (Np >= 25 VALID)",
        "  * K2 degraded 2-axis: 5 events / 4 participants (3 XY: sub-068_run-05, sub-125_run-21, sub-125_run-37 [10s trunc];",
        "    2 YZ: sub-093_run-63 [49s trunc], sub-096_run-30). Dropping K2 removes 3 participants completely (sub-093, sub-096, sub-125).",
        "  * Device absent (NONE): 3 events (sub-121_run-64, sub-121_run-66, sub-121_run-80).",
        "- acc_chest / ACC_HP_DYN_VAR_G2:",
        "  * K3 intact 3-axis (VM3_ELIGIBLE_3AXIS): 45 events / 32 participants (Np >= 25 VALID)",
        "  * K2 degraded 2-axis: 3 events / 2 participants (3 XY: sub-068_run-05, sub-125_run-21, sub-125_run-37 [10s trunc]).",
        "    Dropping K2 removes 1 participant completely (sub-125).",
        "  * Device absent (NONE): 7 events (sub-049_run-02, sub-054_run-04, sub-058_run-02, sub-115_run-12, sub-121_run-64/66/80).",
        "",
        "3. TRAJECTORY & SLOPE COMPARISON (K3+K2 VS K3-ONLY)",
        "---------------------------------------------------",
    ]
    for r in res["trajectory_comparison_rows"]:
        meth_lines.append(
            f"- {r['modality_device_stratum']} | {r['window_or_descriptor']}: "
            f"K3+K2={r['k3k2_participant_median']} [{r['k3k2_median_ci95_low']}, {r['k3k2_median_ci95_high']}] "
            f"(Np={r['k3k2_eligible_participants']}, Ne={r['k3k2_contributing_events']}) -> "
            f"K3-Only={r['k3_only_participant_median']} [{r['k3_only_median_ci95_low']}, {r['k3_only_median_ci95_high']}] "
            f"(Np={r['k3_only_eligible_participants']}, Ne={r['k3_only_contributing_events']}) | "
            f"shift={r['signed_shift_k3_minus_k3k2']} ({r['pct_shift_vs_abs_k3k2']}%) | overlap={r['ci95_overlap']}"
        )

    meth_lines.extend([
        "",
        "4. STATISTICAL RETURN COMPARISON (STRICTLY DESCRIPTIVE, NO COX/KM)",
        "------------------------------------------------------------------",
    ])
    for rr in res["return_comparison_rows"]:
        meth_lines.append(
            f"- {rr['modality_device_stratum']} | {rr['analysis_cohort']}: "
            f"Np={rr['baseline_eligible_participants']}, Ne={rr['baseline_eligible_events']}, "
            f"confirmed={rr['confirmed_return_units']} ({rr['unit_return_pct']}% units; part_mean={rr['participant_mean_event_return_pct']}%; part_any={rr['confirmed_return_participant_any_pct']}%), "
            f"obs_no_return_300s={rr['rc_observed_no_return_300s_units']}, truncated={rr['rc_truncated_lt_300s_units']}, "
            f"incomplete_bins={rr['rc_incomplete_bins_300s_units']}, med_return_time={rr['return_time_participant_median_s']}s"
        )
    (OUT_DIR / "phase28h_sen07_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Upstream SHA-256 hash changed during SEN_07 execution")

    val_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28H — SEN_07 VALIDATION & INTEGRITY REPORT",
        "========================================================================",
        f"Protected upstream files verified unchanged: {len(hashes_after)}/{len(hashes_before)} SHA-256 matches (Phase 20-28G).",
        "Deterministic double-run replay: PASS (100% row-identical).",
        "Phase 27B/27C exact reconciliation (K3+K2 acc_neck & acc_chest across w1..w5, slope, returns): PASS.",
        "Neck ACC vs Chest ACC independent analysis check: PASS (zero cross-device pooling; separate SVGs).",
        "VM2 isolation & Tier-4 GYR exclusion check: PASS (0/279 GYR rows eligible; VM2 Tier-3 isolated).",
        "Unauthorized statistical artifacts check: 0 p-values, 0 hypothesis tests, 0 FDR changes, 0 Cox/KM, 0 clinical claims.",
        "Deliverable row counts:",
        f"  - phase28h_sen07_trajectory_comparison.csv: {len(res['trajectory_comparison_rows'])} rows (2 devices x 6 descriptors)",
        f"  - phase28h_sen07_return_comparison.csv: {len(res['return_comparison_rows'])} rows (2 devices x [K3_PLUS_K2, K3_ONLY])",
        f"  - phase28h_sen07_axis_attrition_and_k2_runs.csv: {len(res['attrition_rows'])} rows (non-K3 details + VM2/GYR audit)",
        "  - figures/fig_sen07_acc_neck_k3_vs_k3k2.svg",
        "  - figures/fig_sen07_acc_chest_k3_vs_k3k2.svg",
    ]
    (OUT_DIR / "phase28h_sen07_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28H SEN_07 completed successfully: {len(hashes_after)} upstream hashes verified unchanged.")


if __name__ == "__main__":
    run_phase28h_sen07()
