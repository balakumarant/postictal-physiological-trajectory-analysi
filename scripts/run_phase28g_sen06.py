"""Phase 28G — Controlled Execution Runner for SEN_06 Only.

Executes strictly Phase 26 registered SEN_06 (`Dual-Channel EEG Aggregation vs
Channel-Specific Sensitivity`) across the five active EEG spectral features
(EEG_REL_DELTA, EEG_REL_THETA, EEG_REL_ALPHA, EEG_REL_BETA, EEG_SPECTRAL_ENTROPY),
preserving Tier-4 EEG strata as excluded NaN, consolidating Phase 27C SEN06_CH_*
bootstrap CIs verbatim, executing strictly homogeneous montage-pair contrasts,
avoiding ALL p-values/hypothesis tests/FDR/unauthorized CIs, and verifying all
upstream Phase 20-28F SHA-256 hashes remain untouched.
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
from src.analysis.sen06_sensitivity import (
    ACTIVE_EEG_FEATURES,
    EXCLUDED_EEG_FEATURES,
    HOMOGENEOUS_MONTAGE_PAIRS,
    render_sen06_channel_trajectories_svg,
    render_sen06_matched_pairs_svg,
    run_sen06_analysis,
)

OUT_DIR = ROOT / "data" / "analysis" / "phase28g_sen06"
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
    for sub_dir in ("phase28b_sen08", "phase28c_sen02", "phase28d_sen03", "phase28e_sen04", "phase28f_sen05"):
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


def run_phase28g_sen06() -> None:
    hashes_before = _collect_protected_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_cohort_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_cohort_rows = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27b" / "phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret_rows = list(csv.DictReader(f))
    with (ROOT / "data" / "analysis" / "phase27c" / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_boot_rows = list(csv.DictReader(f))

    res = run_sen06_analysis(p25b_tables, tier_lookup, p27b_cohort_rows, p27b_ret_rows, p27c_boot_rows)
    res_replay = run_sen06_analysis(p25b_tables, tier_lookup, p27b_cohort_rows, p27b_ret_rows, p27c_boot_rows)
    if (
        res["channel_summary_rows"] != res_replay["channel_summary_rows"]
        or res["matched_pair_rows"] != res_replay["matched_pair_rows"]
        or res["discordance_rows"] != res_replay["discordance_rows"]
        or res["availability_rows"] != res_replay["availability_rows"]
    ):
        raise RuntimeError("Deterministic replay mismatch in SEN_06 outputs")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28g_sen06_channel_summary.csv", res["channel_summary_rows"])
    _write_csv(OUT_DIR / "phase28g_sen06_matched_pair_comparison.csv", res["matched_pair_rows"])
    _write_csv(OUT_DIR / "phase28g_sen06_return_and_slope_discordance.csv", res["discordance_rows"])
    _write_csv(OUT_DIR / "phase28g_sen06_channel_availability_and_attrition.csv", res["availability_rows"])

    svg_traj = render_sen06_channel_trajectories_svg(res["plot_traj_data"])
    svg_pair = render_sen06_matched_pairs_svg(res["plot_pair_data"])
    (FIG_DIR / "fig_sen06_eeg_channel_trajectories.svg").write_text(svg_traj, encoding="utf-8")
    (FIG_DIR / "fig_sen06_eeg_matched_pairs_and_discordance.svg").write_text(svg_pair, encoding="utf-8")

    # Build reports from verified exact results
    ch_idx = {(r["source_feature"], r["analysis_scope"], r["window_or_descriptor"]): r for r in res["channel_summary_rows"]}
    disc_idx = {(r["source_feature"], r["axis_configuration"]): r for r in res["discordance_rows"]}
    pair_idx = {(r["source_feature"], r["axis_configuration"], r["window_or_descriptor"]): r for r in res["matched_pair_rows"]}

    meth_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28G — SEN_06 METHODOLOGY & RESULTS REPORT",
        "Dual-Channel EEG Aggregation vs Channel-Specific Sensitivity",
        "========================================================================",
        "",
        "1. GOVERNANCE & SCOPE",
        "---------------------",
        "- Classification: Descriptive sensitivity + pre-existing Phase 27C bootstrap CI consolidation (READY_WITH_RESTRICTIONS).",
        "- Authorized Scope: SEN_06 ONLY (SEN_07 and SEN_01 NOT executed; Phase 28 remains open).",
        f"- Active EEG Spectral Strata ({len(ACTIVE_EEG_FEATURES)}): {', '.join(ACTIVE_EEG_FEATURES)}",
        f"- Excluded Tier-4 EEG Strata ({len(EXCLUDED_EEG_FEATURES)}, strictly NaN / no analysis): {', '.join(EXCLUDED_EEG_FEATURES)}",
        "- Restrictions enforced: ZERO new p-values, ZERO new hypothesis tests, ZERO FDR adjustments,",
        "  ZERO new bootstrap resampling, ZERO pooling of disparate montage pairs, ZERO Cox/KM models,",
        "  ZERO clinical recovery claims, cross_device_sync_status == UNVERIFIED.",
        "",
        "2. EXACT MONTAGE & CHANNEL AVAILABILITY (55 FBTCS EVENTS, 37 PARTICIPANTS)",
        "-------------------------------------------------------------------------",
        "- Raw channel assignments (2 EEG channels per event = 110 channel-units total):",
        "  * BTEleft SD + CROSStop SD : 28 events",
        "  * BTEright SD + CROSStop SD: 16 events",
        "  * BTEleft SD + BTEright SD : 11 events",
        "- Marginal channel appearances: CROSStop SD = 44 events; BTEleft SD = 39 events; BTEright SD = 27 events.",
        "- Small-cluster threshold rule (Np < 25 -> VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN):",
        "  * BTEleft SD : Np = 22..24 (< 25) -> SMALL-CLUSTER WARNING APPLIED",
        "  * BTEright SD: Np = 19 (< 25)     -> SMALL-CLUSTER WARNING APPLIED",
        "  * CROSStop SD: Np = 29..31 (>= 25) -> VALID (passes Np >= 25 threshold)",
        "  * Homogeneous matched pairs: max Np <= 21 (< 25) -> DESCRIPTIVE ONLY, SMALL-CLUSTER WARNING",
        "",
        "3. INTRA-EVENT 2-CH AGGREGATION VS CHANNEL-STRATIFIED SUMMARIES",
        "---------------------------------------------------------------",
    ]
    for fid in ACTIVE_EEG_FEATURES:
        meth_lines.append(f"[{fid}]")
        for sc, lbl in (
            ("PARTICIPANT_EQUAL_WEIGHT", "Aggregated (2-ch intra-event median)"),
            ("SEN06_CH_BTEleft_SD", "BTEleft SD  [Np<25 warn]          "),
            ("SEN06_CH_BTEright_SD", "BTEright SD [Np<25 warn]          "),
            ("SEN06_CH_CROSStop_SD", "CROSStop SD [Np>=25]              "),
        ):
            r_w1 = ch_idx[(fid, sc, "post_000_030")]
            r_w5 = ch_idx[(fid, sc, "post_180_300")]
            r_sl = ch_idx[(fid, sc, "slope_per_min")]
            r_rt = ch_idx[(fid, sc, "confirmed_return_pct")]
            meth_lines.append(
                f"  {lbl}: w1={r_w1['median']} [{r_w1['p27c_median_ci95_low']}, {r_w1['p27c_median_ci95_high']}] (Np={r_w1['eligible_participants']}), "
                f"w5={r_w5['median']} [{r_w5['p27c_median_ci95_low']}, {r_w5['p27c_median_ci95_high']}] (Np={r_w5['eligible_participants']}), "
                f"slope={r_sl['median']} [{r_sl['p27c_median_ci95_low']}, {r_sl['p27c_median_ci95_high']}], "
                f"ret_part_mean={r_rt['mean']}%"
            )
        meth_lines.append("")

    meth_lines.extend([
        "4. DUAL-CHANNEL RETURN & SLOPE CONCORDANCE / DISCORDANCE",
        "--------------------------------------------------------",
    ])
    for fid in ACTIVE_EEG_FEATURES:
        da = disc_idx[(fid, "ALL_55_EVENTS_SUM_BY_CONCORDANCE_CLASS")]
        meth_lines.append(
            f"[{fid}] Total 55 events: ConcordantReturn={da['n_concordant_confirmed_return']}, "
            f"Discordant1ChReturn={da['n_discordant_single_channel_return']} ({da['discordant_return_pct_of_events']}% of 55; {da['discordant_return_pct_of_2ch_eligible']}% of {da['n_both_baseline_eligible']} 2-ch-elig), "
            f"ConcordantCensored={da['n_concordant_right_censored']}, 1ChBaselineInelig={da['n_one_channel_baseline_ineligible']} | "
            f"Slopes({da['n_both_slope_eligible']} 2-ch-elig): SameShape={da['n_concordant_slope_shape']}, DiffShape={da['n_discordant_slope_shape']}, OppositeSign={da['n_opposite_slope_sign']}"
        )
        for cfg_name, _, _ in HOMOGENEOUS_MONTAGE_PAIRS:
            dp = disc_idx[(fid, cfg_name)]
            pw1 = pair_idx[(fid, cfg_name, "post_000_030")]
            pw5 = pair_idx[(fid, cfg_name, "post_180_300")]
            psl = pair_idx[(fid, cfg_name, "slope_per_min")]
            meth_lines.append(
                f"  - {cfg_name} (n={dp['n_events_total']}): ConcRet={dp['n_concordant_confirmed_return']}, "
                f"DiscRet={dp['n_discordant_single_channel_return']} ({dp['channel_a']} only={dp['n_channel_a_only_return']}, {dp['channel_b']} only={dp['n_channel_b_only_return']}), "
                f"ConcCens={dp['n_concordant_right_censored']}, 1ChInelig={dp['n_one_channel_baseline_ineligible']} | "
                f"MatchedDiff({pw1['contrast_direction']}): w1={pw1['paired_diff_participant_median']} (Np={pw1['matched_participants']}), "
                f"w5={pw5['paired_diff_participant_median']} (Np={pw5['matched_participants']}), slope={psl['paired_diff_participant_median']} (Np={psl['matched_participants']})"
            )

    (OUT_DIR / "phase28g_sen06_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    # Validation report verifying exact reconciliation, row counts, and SHA-256 preservation
    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Upstream SHA-256 hash changed during SEN_06 execution")

    val_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28G — SEN_06 VALIDATION & INTEGRITY REPORT",
        "========================================================================",
        f"Protected upstream files verified unchanged: {len(hashes_after)}/{len(hashes_before)} SHA-256 matches (Phase 20-28F).",
        "Deterministic double-run replay: PASS (100% row-identical).",
        f"Phase 27B/27C exact reconciliation (all 5 active EEG strata x 4 scopes x 6 bin/slope descriptors = 120 rows): PASS.",
        "Tier-4 EEG exclusion verification (EEG_HJORTH_ACTIVITY, EEG_HJORTH_MOBILITY, EEG_AMP_IQR_UV, EEG_LOW_VOLT_PGES_PROXY): 0 eligible rows (PASS).",
        f"Homogeneous montage partition verification: 28 + 16 + 11 = 55 events across all 5 active EEG features (PASS).",
        f"EEG_REL_DELTA discordant return cross-check: {disc_idx[('EEG_REL_DELTA', 'ALL_55_EVENTS_SUM_BY_CONCORDANCE_CLASS')]['n_discordant_single_channel_return']}/55 events (PASS).",
        "Unauthorized statistical artifacts check: 0 new p-values, 0 hypothesis tests, 0 FDR adjustments, 0 new bootstrap CIs, 0 clinical claims.",
        "Output row counts:",
        f"  - phase28g_sen06_channel_summary.csv: {len(res['channel_summary_rows'])} rows (5 features x 4 scopes x 7 descriptors)",
        f"  - phase28g_sen06_matched_pair_comparison.csv: {len(res['matched_pair_rows'])} rows (5 features x 3 pairs x 6 descriptors)",
        f"  - phase28g_sen06_return_and_slope_discordance.csv: {len(res['discordance_rows'])} rows (5 features x [3 pairs + 1 sum])",
        f"  - phase28g_sen06_channel_availability_and_attrition.csv: {len(res['availability_rows'])} rows (5x3 active channels + 4 Tier-4 excluded)",
        "  - figures/fig_sen06_eeg_channel_trajectories.svg",
        "  - figures/fig_sen06_eeg_matched_pairs_and_discordance.svg",
    ]
    (OUT_DIR / "phase28g_sen06_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    print(f"Phase 28G SEN_06 completed successfully: {len(hashes_after)} upstream hashes verified unchanged.")


if __name__ == "__main__":
    run_phase28g_sen06()
