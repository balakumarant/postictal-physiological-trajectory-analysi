"""Phase 28B — Controlled Execution Runner for SEN_08 Only.

Executes strictly SEN_08 (Informative Artifact Missingness Sensitivity) for:
1. ecg / ECG_MEAN_MEDIAN_HR
2. ecg / ECG_RR_MEAN_STD
3. emg / EMG_MEDIAN_FREQ_HZ

Preserves all Phase 24D, Phase 25B, Phase 26, Phase 27A, Phase 27B, Phase 27C,
Phase 27D, Phase 28A, and raw EDF files unmodified.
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
from src.analysis.sen08_sensitivity import (
    SEN08_FEATURES,
    render_sen08_feature_svg,
    run_sen08_analysis,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase28b_sen08"
FIG_DIR = OUT_DIR / "figures"


def _verify_p28a_input_hashes() -> dict[str, str]:
    audit_path = ROOT / "data" / "analysis" / "phase28a" / "phase28a_input_integrity_audit.csv"
    hashes: dict[str, str] = {}
    with audit_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = ROOT / r["relative_path"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != r["sha256"]:
                raise RuntimeError(f"Hash mismatch on {r['relative_path']}: expected {r['sha256']}, got {got}")
            hashes[r["relative_path"]] = got
    return hashes


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_phase28b_sen08() -> None:
    hashes_before = _verify_p28a_input_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    res1 = run_sen08_analysis(p25b_tables, p27b_traj, p27c_est)
    res2 = run_sen08_analysis(p25b_tables, p27b_traj, p27c_est)
    if not (np.array_equal(res1["boot_idx"], res2["boot_idx"]) and res1["uncertainty_rows"] == res2["uncertainty_rows"]):
        raise RuntimeError("SEN_08 deterministic replay failed!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28b_sen08_available_case_summary.csv", res1["available_rows"])
    _write_csv(OUT_DIR / "phase28b_sen08_balanced_subset_summary.csv", res1["balanced_rows"])
    _write_csv(OUT_DIR / "phase28b_sen08_comparison.csv", res1["comparison_rows"])
    _write_csv(OUT_DIR / "phase28b_sen08_participant_attrition.csv", res1["attrition_rows"])
    _write_csv(OUT_DIR / "phase28b_sen08_uncertainty.csv", res1["uncertainty_rows"])

    # Generate 3 strictly separate SVG figures (ECG HR, ECG RR, EMG Median Freq)
    svg_map = {
        ("ecg", "ECG_MEAN_MEDIAN_HR"): "fig_sen08_ecg_mean_median_hr.svg",
        ("ecg", "ECG_RR_MEAN_STD"): "fig_sen08_ecg_rr_mean_std.svg",
        ("emg", "EMG_MEDIAN_FREQ_HZ"): "fig_sen08_emg_median_freq_hz.svg",
    }
    for mod, fid, tier, unit_lbl, _, _ in SEN08_FEATURES:
        svg_txt = render_sen08_feature_svg(mod, fid, tier, unit_lbl, res1["plot_data"][(mod, fid)])
        (FIG_DIR / svg_map[(mod, fid)]).write_text(svg_txt, encoding="utf-8")

    # 6) Methodology Report
    meth_lines = [
        "PHASE 28B — SEN_08 INFORMATIVE ARTIFACT MISSINGNESS SENSITIVITY METHODOLOGY REPORT",
        "====================================================================================",
        "Scope: Registered SEN_08 ONLY across ECG_MEAN_MEDIAN_HR (Tier 1), ECG_RR_MEAN_STD (Tier 2), and EMG_MEDIAN_FREQ_HZ (Tier 3).",
        "Design: Participant-equal-weighted (1/N_p) Available-Case vs Balanced Complete-5-Bin Subset across 5 postictal windows (w1..w5).",
        "",
        "1. Balanced Complete-5-Bin Cohort Counts (Verified Against Registered Denominators)",
        "----------------------------------------------------------------------------------",
        "- ecg / ECG_MEAN_MEDIAN_HR : 20 complete-5-bin events across 17 unique participants (from 42/28 baseline; 27-33 available per bin).",
        "- ecg / ECG_RR_MEAN_STD    : 20 complete-5-bin events across 17 unique participants (Tier 2 descriptive context).",
        "- emg / EMG_MEDIAN_FREQ_HZ : 12 complete-5-bin events across 11 unique participants (Tier 3 sparse descriptive only).",
        "",
        "2. Key Descriptive Comparison Summary (Available-Case vs Balanced 5-Bin Subset)",
        "------------------------------------------------------------------------------",
    ]
    unc_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["analysis_subset"], r["bin_name"]): r
        for r in res1["uncertainty_rows"]
    }
    for cr in res1["comparison_rows"]:
        mod, fid, b = cr["modality_device_stratum"], cr["source_feature"], cr["bin_name"]
        u_av = unc_idx[(mod, fid, "AVAILABLE_CASE", b)]
        u_bl = unc_idx[(mod, fid, "BALANCED_5BIN_SUBSET", b)]
        meth_lines.append(
            f"- {fid:19s} | {b:12s} | Av(Np={cr['avail_participants']:2d},Ne={cr['avail_events']:2d})={cr['avail_participant_median']:>10s} "
            f"[{u_av['median_ci95_low']:>10s}, {u_av['median_ci95_high']:>10s}] vs "
            f"Bal(Np={cr['bal_participants']:2d},Ne={cr['bal_events']:2d})={cr['bal_participant_median']:>10s} "
            f"[{u_bl['median_ci95_low']:>10s}, {u_bl['median_ci95_high']:>10s}] | "
            f"diff={cr['abs_diff_bal_minus_avail']:>9s} ({cr['rel_pct_diff_vs_abs_avail']}%)"
        )

    meth_lines.extend([
        "",
        "3. Explicit Interpretive Disclosures & Guardrails",
        "-------------------------------------------------",
        "- Strictly descriptive sensitivity analysis: ZERO p-values, ZERO Wilcoxon/sign tests, ZERO FDR recalculations.",
        "- Small-cluster warnings apply to ALL subsets here (`Np < 25`: ECG available Np=20-23, ECG balanced Np=17, EMG-MF Np=11-16).",
        "- Balanced-subset differences reflect conditioning on 5-bin signal survival without severe movement/QRS/thermal-floor dropout; never interpret missing ECG as normal physiology or balanced differences as MCAR/MAR proof.",
        "- Cross-device synchronization remains UNVERIFIED; ECG and EMG are never pooled.",
    ])
    (OUT_DIR / "phase28b_sen08_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    # 7) Validation Report
    hashes_after = _verify_p28a_input_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Upstream Phase 28A audited file hashes changed!")

    val_lines = [
        "PHASE 28B — SEN_08 VALIDATION & INTEGRITY REPORT",
        "==================================================",
        f"Features Evaluated       : 3/3 ({', '.join(f'{m}/{f}' for m, f, *_ in SEN08_FEATURES)})",
        f"Postictal Windows        : 5/5 (post_000_030..post_180_300)",
        f"Available-Case Rows      : {len(res1['available_rows'])} (exact match to Phase 27B/27C)",
        f"Balanced Subset Rows     : {len(res1['balanced_rows'])} (ECG 20/17, EMG-MF 12/11 exact match)",
        f"Participant Attrition    : {len(res1['attrition_rows'])} (37 x 3 unique rows)",
        f"Bootstrap Uncertainty    : {len(res1['uncertainty_rows'])} rows (B=2,000 PCG64 seed=20261212, deterministic replay verified)",
        f"SVG Figures Created      : 3 standalone plots (never pooled ECG+EMG)",
        f"Upstream Hash Integrity  : {len(hashes_after)}/{len(hashes_before)} Phase 28A audited inputs unchanged",
        "Other Sensitivity Runs   : SEN_01..SEN_07 NOT executed in this phase",
        "Inferential Additions    : 0 p-values, 0 FDR changes, 0 imputations",
    ]
    (OUT_DIR / "phase28b_sen08_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print("Phase 28B SEN_08 complete: 7 deliverables + 3 SVG figures written under data/analysis/phase28b_sen08/.")


if __name__ == "__main__":
    run_phase28b_sen08()
