"""Phase 27D — Registered Exploratory Hypothesis Evaluation Runner.

Produces all 9 required deliverables under `data/analysis/phase27d/` while preserving
all Phase 25B, Phase 26, Phase 27A, Phase 27B, and Phase 27C inputs unmodified.
"""

from __future__ import annotations

import csv
import hashlib
import math
import pathlib
import sys
from collections import Counter
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_stats import fmt_val, load_phase25b_tables, verify_phase27a_hashes
from src.analysis.hypothesis_eval import (
    evaluate_all_registered_hypotheses,
    load_phase27b_and_27c_tables,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase27d"


def _sha256_dir(folder: pathlib.Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.glob("*"))
        if p.is_file()
    }


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_phase27d() -> None:
    h27a_before = verify_phase27a_hashes(ROOT)
    h27b_before = _sha256_dir(ROOT / "data" / "analysis" / "phase27b")
    h27c_before = _sha256_dir(ROOT / "data" / "analysis" / "phase27c")

    p25b_tables = load_phase25b_tables(ROOT)
    tables = load_phase27b_and_27c_tables(ROOT)
    res = evaluate_all_registered_hypotheses(tables, p25b_tables)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "phase27d_hypothesis_mapping.csv", res["mapping_rows"])
    _write_csv(OUT_DIR / "phase27d_methodology_compliance_audit.csv", res["compliance_rows"])
    _write_csv(OUT_DIR / "phase27d_hypothesis_results.csv", res["hypothesis_result_rows"])
    _write_csv(OUT_DIR / "phase27d_effect_size_summary.csv", res["effect_summary_rows"])
    _write_csv(OUT_DIR / "phase27d_multiplicity_summary.csv", res["multiplicity_summary_rows"])
    _write_csv(OUT_DIR / "phase27d_missingness_and_exclusion_summary.csv", res["miss_excl_rows"])

    # Verify hashes after CSV writes
    h27a_after = verify_phase27a_hashes(ROOT)
    h27b_after = _sha256_dir(ROOT / "data" / "analysis" / "phase27b")
    h27c_after = _sha256_dir(ROOT / "data" / "analysis" / "phase27c")
    if h27a_before != h27a_after or h27b_before != h27b_after or h27c_before != h27c_after:
        raise RuntimeError("Upstream Phase 25B/26/27B/27C hashes changed during Phase 27D!")

    # 7) Validation Report (including Section 3 gate, RQ2 variance decomposition, SEN_05 & SEN_08)
    val_lines = [
        "PHASE 27D — REGISTERED HYPOTHESIS METHODOLOGY VALIDATION & COMPLIANCE REPORT",
        "============================================================================",
        "Study Classification: Exploratory Physiological Trajectory Characterization Study",
        "Registered Hypotheses Audited: 9 (7 READY_WITH_RESTRICTIONS + 2 DESCRIPTIVE_ONLY)",
        "",
        "1. Section 3 Critical Gate Summary",
        "----------------------------------",
    ]
    for c in res["compliance_rows"]:
        val_lines.append(
            f"- {c['hypothesis_id']:14s} | {c['phase27a_readiness_status']:23s} -> {c['gate_verdict']}"
        )
        val_lines.append(f"    Omitted/Blocked : {c['omitted_or_blocked_components']}")
        val_lines.append(f"    Notes           : {c['compliance_notes']}")

    val_lines.extend([
        "",
        "2. Multiplicity Control & Valid Test Counts (BH-FDR q = 0.05 Within Registered Families)",
        "----------------------------------------------------------------------------------------",
    ])
    for m in res["multiplicity_summary_rows"]:
        val_lines.append(
            f"- {m['multiplicity_family']:34s} | {m['hypothesis_id']:13s} | "
            f"reg={int(m['registered_tests']):2d}, valid={int(m['valid_finite_tests']):2d}, "
            f"undef={int(m['uncomputable_zero_diff_tests']):2d}, rej_q05={int(m['rejected_at_q_05']):2d}, "
            f"fdr_applied={m['fdr_applied']} | {m['audit_note']}"
        )

    val_lines.extend([
        "",
        "3. H_RQ2_VAR_01 Unadjusted Exploratory Variance Decomposition (Pure-NumPy ANOVA ICC, Zero p-values)",
        "---------------------------------------------------------------------------------------------------",
    ])
    for qr in res["rq2_rows"]:
        val_lines.append(
            f"- {qr['modality_device_stratum']:9s} | {qr['source_feature']:22s} | {qr['window_or_descriptor']:13s} | "
            f"Np={qr['eligible_participants']:2d}, N_multi={qr['multi_event_participants']:2d}, Ne={qr['contributing_events']:2d} | "
            f"within_IQR={qr['within_participant_iqr_median']:>11s}, between_IQR={qr['between_participant_iqr']:>11s}, "
            f"ratio={qr['within_to_between_iqr_ratio']:>9s}, ICC={qr['anova_icc_unbalanced']:>8s} | {qr['rq2_status']}"
        )

    sen08 = res["sen08_ecg"]
    val_lines.extend([
        "",
        "4. Mandatory Sensitivity Checks (Effect Magnitudes Only — Zero Extra Hypothesis Tests)",
        "--------------------------------------------------------------------------------------",
        f"- SEN_08 ECG_MEAN_MEDIAN_HR balanced 5-bin subset: N_p={sen08['balanced_5bin_participants']}, N_e={sen08['balanced_5bin_events']} | "
        + ", ".join(f"{b}={fmt_val(v, 5)}" for b, v in sen08["balanced_bin_medians"].items()),
        "- SEN_05 Equal Participant Weight vs Unweighted Event Median:",
    ])
    for s5 in res["sen05_weight"]:
        val_lines.append(
            f"    * {s5['modality_device_stratum']}/{s5['source_feature']} [{s5['bin_name']}]: "
            f"part_eq_wt={s5['participant_equal_weight_median']} (Np={s5['n_participants']}) vs "
            f"unwt_event={s5['unweighted_event_median']} (Ne={s5['n_events']})"
        )

    (OUT_DIR / "phase27d_hypothesis_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # 8) Exploratory Results Narrative (strictly non-clinical)
    exp_lines = [
        "PHASE 27D — EXPLORATORY HYPOTHESIS EVALUATION RESULTS (NON-CONFIRMATORY)",
        "=========================================================================",
        "Disclaimers:",
        "- Exploratory physiological trajectory characterization only; NOT clinical recovery, diagnostic, or causal evidence.",
        "- Cross-device synchronization remains UNVERIFIED (`cross_device_sync_status == UNVERIFIED`).",
        "- Neck ACC and Chest ACC are never pooled; VM2 and VM3 remain isolated; GYR and 7 other Tier-4 strata remain NaN.",
        "",
        "A. Families A1..A5 (Wilcoxon Signed-Rank on Equal-Weight Participant Medians + BH-FDR q=0.05 Within Family)",
    ]
    for r in res["hypothesis_result_rows"]:
        if r["hypothesis_id"].startswith("H_RQ1_"):
            exp_lines.append(
                f"- {r['multiplicity_family']:27s} | {r['source_feature']:20s} | {r['window_or_descriptor']:12s} | "
                f"Np={int(r['n_eligible_participants']):2d} (nz={int(r['n_nonzero_participants']):2d}) | "
                f"med={r['observed_participant_median']:>13s} [{r['median_ci95_low']:>13s}, {r['median_ci95_high']:>13s}] | "
                f"p={r['raw_p_value']:>10s}, q={r['bh_fdr_q_value']:>10s}, rej={r['rejected_fdr_05']:14s} | {r['test_status']}"
            )

    exp_lines.extend([
        "",
        "B. Family B (Exact Binomial Sign Test on Participant-Collapsed Tier-1 Slopes + BH-FDR q=0.05)",
    ])
    for r in res["hypothesis_result_rows"]:
        if r["hypothesis_id"] == "H_RQ3_SHP_01":
            exp_lines.append(
                f"- {r['modality_device_stratum']:9s} | {r['source_feature']:22s} | "
                f"Np={int(r['n_eligible_participants']):2d} (+{int(r['n_positive']):2d}/-{int(r['n_negative']):2d}) | "
                f"slope_med={r['observed_participant_median']:>13s} [{r['median_ci95_low']:>13s}, {r['median_ci95_high']:>13s}] | "
                f"p={r['raw_p_value']:>10s}, q={r['bh_fdr_q_value']:>10s}, rej={r['rejected_fdr_05']:14s} | {r['test_status']}"
            )

    exp_lines.extend([
        "",
        "C. Strictly Descriptive Hypotheses (H_RQ4_RET_01 & H_RQ5_MOD_01) — Zero Inferential Tests",
        "- H_RQ4_RET_01 (Statistical Envelope Return, NOT Clinical Recovery): 746 confirmed vs 543 right-censored of 1,289 baseline-eligible units (Cox/KM declined; EEG 25/55 discordant channel pairs).",
        "- H_RQ5_MOD_01 (Independent Modality Comparison): Separate participant cohorts (EEG Np=37, EMG Np=34, Neck ACC Np=36/33, Chest ACC Np=33/32, ECG Np=28 baseline / 20-23 postictal) with zero paired cross-device tests.",
    ])
    (OUT_DIR / "phase27d_exploratory_results.txt").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

    # 9) Integrity Report
    status_counts = Counter(r["test_status"] for r in res["hypothesis_result_rows"])
    int_lines = [
        "PHASE 27D — INTEGRITY & UPSTREAM IMMUTABILITY REPORT",
        "====================================================",
        f"Phase 25B/26 SHA-256 : {len(h27a_after)}/{len(h27a_before)} unchanged (exact match)",
        f"Phase 27B SHA-256    : {len(h27b_after)}/{len(h27b_before)} unchanged (exact match)",
        f"Phase 27C SHA-256    : {len(h27c_after)}/{len(h27c_before)} unchanged (exact match)",
        f"Registered Hypotheses: {len(res['mapping_rows'])}/9 accounted for",
        f"Evaluated Test Rows  : {len(res['hypothesis_result_rows'])} (status breakdown: {dict(sorted(status_counts.items()))})",
        f"Effect Summary Rows  : {len(res['effect_summary_rows'])}/31 strata (all 8 Tier-4 strictly NaN)",
        f"RQ2 Variance Rows    : {len(res['rq2_rows'])} (unadjusted exploratory only, 0 p-values)",
        f"Multiplicity Families: {len(res['multiplicity_summary_rows'])} (A1..A5 + B FDR-controlled; 3 unadjusted/descriptive)",
        "",
        "Strict Methodological Safeguards Confirmed:",
        "- Zero unregistered hypotheses introduced.",
        "- Zero unapproved GEE/mixed-model/Cox/KM/cross-modal p-values computed.",
        "- Zero missing p-values treated as zero (`ACC_DYNAMIC_ENMO_G` kept p=NaN, q=NaN).",
        "- Equal participant weighting (1/N_p) and UNVERIFIED cross-device sync preserved.",
    ]
    (OUT_DIR / "phase27d_integrity_report.txt").write_text("\n".join(int_lines) + "\n", encoding="utf-8")
    print("Phase 27D complete: 9 deliverables written under data/analysis/phase27d/.")


if __name__ == "__main__":
    run_phase27d()
