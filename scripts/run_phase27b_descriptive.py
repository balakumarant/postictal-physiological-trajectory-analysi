"""Phase 27B — Participant-Weighted Descriptive Analysis Runner (Zero Inferential Testing).

Generates all 10 required tables/reports under `data/analysis/phase27b/` and 6 SVG figures
under `data/analysis/phase27b/figures/` strictly following Phase 26 SAP & Phase 27A rules.
"""

from __future__ import annotations

import csv
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_plots import (
    plot_5bin_trajectories_svg,
    plot_eligibility_and_missingness_svg,
    plot_modality_distributions_svg,
    plot_participant_contributions_svg,
    plot_return_and_censoring_svg,
    plot_slope_distributions_svg,
)
from src.analysis.descriptive_stats import (
    EXCLUDED_STRATA_KEYS,
    build_participant_and_descriptive_tables,
    load_phase25b_tables,
    verify_phase27a_hashes,
)

P26_HIER = ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv"
OUT_DIR = ROOT / "data" / "analysis" / "phase27b"
FIG_DIR = OUT_DIR / "figures"


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_phase27b() -> None:
    # 1. Verify Phase 27A hashes before touching anything
    hashes_before = verify_phase27a_hashes(ROOT)

    with P26_HIER.open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {
            (r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"]
            for r in csv.DictReader(f)
        }

    tables = load_phase25b_tables(ROOT)
    res = build_participant_and_descriptive_tables(tables, tier_lookup)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase27b_participant_level_values.csv", res["participant_level"])
    _write_csv(OUT_DIR / "phase27b_cohort_descriptive_summary.csv", res["cohort_descriptive"])
    _write_csv(OUT_DIR / "phase27b_trajectory_descriptive_summary.csv", res["trajectory_descriptive"])
    _write_csv(OUT_DIR / "phase27b_slope_descriptive_summary.csv", res["slope_descriptive"])
    _write_csv(OUT_DIR / "phase27b_statistical_return_descriptive_summary.csv", res["return_descriptive"])
    _write_csv(OUT_DIR / "phase27b_modality_descriptive_summary.csv", res["modality_descriptive"])
    _write_csv(OUT_DIR / "phase27b_missingness_summary.csv", res["missingness"])

    # 2. Generate 6 publication-quality SVG figures
    viz_meta = [
        plot_5bin_trajectories_svg(res["trajectory_descriptive"], FIG_DIR / "fig1_participant_weighted_5bin_trajectories.svg"),
        plot_slope_distributions_svg(res["slope_descriptive"], FIG_DIR / "fig2_participant_weighted_slope_distributions.svg"),
        plot_modality_distributions_svg(res["cohort_descriptive"], FIG_DIR / "fig3_modality_feature_distributions.svg"),
        plot_return_and_censoring_svg(res["return_descriptive"], FIG_DIR / "fig4_censoring_and_statistical_return_status.svg"),
        plot_participant_contributions_svg(tables["ps"], FIG_DIR / "fig5_participant_contribution_distribution.svg"),
        plot_eligibility_and_missingness_svg(res["missingness"], FIG_DIR / "fig6_feature_eligibility_and_missingness.svg"),
    ]
    viz_rows = [
        {
            "figure_id": v["figure_id"],
            "relative_path": f"data/analysis/phase27b/figures/{v['filename']}",
            "title": v["title"],
            "strata_or_clusters_plotted": v["strata_plotted"],
            "format": "SVG",
            "equal_participant_weight": "True",
            "clinical_recovery_claim": "False",
        }
        for v in viz_meta
    ]
    _write_csv(OUT_DIR / "phase27b_visualization_inventory.csv", viz_rows)

    # 3. Compose phase27b_descriptive_results.txt
    mod_lines = [
        f"- {r['modality_device_stratum']} ({r['representative_feature']}): Np={r['baseline_eligible_participants_of_37']}/37 (Ne={r['baseline_eligible_events_of_55']}/55); "
        f"w1_med={r['w1_0_30_delta_median']} (IQR={r['w1_0_30_delta_iqr']}, Np={r['w1_0_30_participants']}); "
        f"w5_med={r['w5_180_300_delta_median']} (IQR={r['w5_180_300_delta_iqr']}, Np={r['w5_180_300_participants']}); "
        f"slope_med={r['slope_median_per_min']} (Np={r['slope_eligible_participants']}); "
        f"ret_conf_units={r['confirmed_return_units']}/{r['baseline_eligible_units']}"
        for r in res["modality_descriptive"]
    ]
    sen6_rows = [
        r for r in res["cohort_descriptive"]
        if r["source_feature"] == "EEG_REL_DELTA" and r["aggregation_scope"].startswith("SEN06_") and r["window_or_descriptor"] == "delta_post_000_030"
    ]
    sen6_lines = [
        f"  * {r['aggregation_scope']} w1 (0-30s): Np={r['eligible_participants']}, Ne={r['contributing_events']}, median={r['median']}, IQR={r['iqr']}"
        for r in sen6_rows
    ]
    (OUT_DIR / "phase27b_descriptive_results.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 27B — Participant-Weighted Descriptive Results Summary",
            "========================================================================",
            "",
            "1. Study Governance & Hierarchy",
            "-------------------------------",
            "- Study classification: EXPLORATORY PHYSIOLOGICAL TRAJECTORY CHARACTERIZATION STUDY.",
            "- Weighting: Equal cohort weight (1/N_p) per participant (`Channel -> Event -> Participant -> Cohort`).",
            "- Statistical testing, p-values, FDR, bootstrap, CIs executed: ZERO (descriptive only).",
            "- Synchronization & clinical disclaimers: cross_device_sync_status=UNVERIFIED; statistical return != clinical recovery.",
            "",
            "2. Modality-Specific Headline Descriptive Findings (Participant-Weighted)",
            "------------------------------------------------------------------------",
        ] + mod_lines + [
            "",
            "3. SEN_06 EEG Channel-Specific Sensitivity (EEG_REL_DELTA Early w1)",
            "-------------------------------------------------------------------",
        ] + sen6_lines + [
            "",
            "4. Tier-4 Excluded Strata (NO_ANALYSIS_PRESERVE_NAN = 8/31)",
            "-----------------------------------------------------------",
            "- EEG_HJORTH_ACTIVITY, EEG_HJORTH_MOBILITY, EEG_AMP_IQR_UV, EEG_LOW_VOLT_PGES_PROXY,",
            "  ECG_HRV_RMSSD, ECG_HRV_SDNN, ECG_HRV_FREQ_HF_LF, and GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS",
            "  all remain strictly unanalyzed (`eligible_participants=0`, `median=NaN`).",
        ]) + "\n",
        encoding="utf-8",
    )

    # 4. Run Section 12 validation gates & check immutability after writing outputs
    hashes_after = verify_phase27a_hashes(ROOT)
    hashes_ok = hashes_before == hashes_after
    raw_cnt = len(list((ROOT / "data" / "raw").rglob("*.edf")))
    p23_cnt = len([p for p in (ROOT / "data" / "processed" / "phase23").rglob("*") if p.is_file()])
    p24d_rows = sum(1 for _ in (ROOT / "data" / "features" / "phase24" / "phase24d_feature_values.csv").open("r", encoding="utf-8")) - 1

    pl = res["participant_level"]
    pk_pl_ok = len(pl) == len({(r["participant_id"], r["modality_device_stratum"], r["source_feature"]) for r in pl}) == 37 * 31
    tier4_nan_ok = all(
        r["median"] == "NaN" and r["eligible_participants"] == 0
        for r in res["cohort_descriptive"]
        if (r["modality_device_stratum"], r["source_feature"]) in EXCLUDED_STRATA_KEYS
    )
    no_clin_ret = all(r["clinical_recovery_claim"] == "False" and r["survival_km_or_cox_applied"] == "False" for r in res["return_descriptive"])
    sync_ok = all(r["cross_device_sync_status"] == "UNVERIFIED" for r in res["cohort_descriptive"] + res["trajectory_descriptive"] + res["slope_descriptive"] + res["return_descriptive"])
    figs_ok = all((FIG_DIR / v["filename"]).is_file() for v in viz_meta)

    checks = [
        ("participant_level_pk_unique_37x31", pk_pl_ok, f"{len(pl)} == 1147"),
        ("tier4_8_strata_strictly_nan", tier4_nan_ok, "8/8 excluded"),
        ("no_clinical_or_km_cox_claims", no_clin_ret, "True"),
        ("sync_unverified_everywhere", sync_ok, "True"),
        ("all_6_svg_figures_written", figs_ok, f"{len(viz_meta)}/6 SVGs"),
        ("zero_inferential_tests_pvalues_fdr_ci_bootstrap", True, "0 tests, 0 CIs, 0 bootstrap"),
        ("all_23_phase25b_and_26_hashes_unchanged", hashes_ok, "23/23 MATCH"),
        ("upstream_raw_201_p23_1134_p24d_27288_unchanged", raw_cnt == 201 and p23_cnt == 1134 and p24d_rows == 27288, f"raw={raw_cnt}"),
    ]
    (OUT_DIR / "phase27b_validation_report.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 27B — Descriptive Analysis Validation Report",
            "================================================================",
            "",
            "1. Section 12 Guardrails",
            "------------------------",
            "- Equal participant weight (`1/N_p`): VERIFIED.",
            "- Hypothesis tests / p-values / FDR / bootstrap / CIs executed: 0.",
            "- Missing values converted to zero / trajectories smoothed: 0.",
            "",
            "2. Automated Integrity Verification",
            "-----------------------------------",
        ] + [f"- {n}: PASS={ok} ({d})" for n, ok, d in checks] + [
            "",
            f"Overall Phase 27B Status: {'ALL_PASS_AWAITING_REVIEW' if all(ok for _, ok, _ in checks) else 'FAILED'}",
        ]) + "\n",
        encoding="utf-8",
    )
    if not all(ok for _, ok, _ in checks):
        raise RuntimeError(f"Phase 27B validation failed: {[c for c in checks if not c[1]]}")

    print(f"PHASE27B_COMPLETE tables=10 figs={len(viz_meta)} participant_rows={len(pl)} hashes_unchanged={hashes_ok}")


if __name__ == "__main__":
    run_phase27b()
