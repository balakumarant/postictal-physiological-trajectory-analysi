"""Phase 27C — Participant-Cluster Bootstrap Execution & Validation Runner.

Produces the 8 required deliverables under `data/analysis/phase27c/` using the
frozen Phase 26 & Phase 27A participant-cluster bootstrap parameters:
- Resampling unit: participant_id (37 participants)
- Replicates: B = 2,000
- RNG: numpy.random.PCG64, seed = 20261212

Strictly exploratory uncertainty estimation:
- ZERO hypothesis tests, ZERO p-values, ZERO FDR, ZERO clinical recovery claims.
- ZERO modification of Phase 25B, Phase 26, Phase 27A, or Phase 27B inputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import Counter
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.cluster_bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    MIN_DRAWN_UNIQUE_ELIGIBLE,
    MIN_PARTICIPANTS_FOR_CI,
    N_TOTAL_PARTICIPANTS,
    SMALL_CLUSTER_WARN_THRESHOLD,
    VARIANCE_FLOOR_EPS,
    run_participant_cluster_bootstrap,
)
from src.analysis.descriptive_stats import load_phase25b_tables, verify_phase27a_hashes

P26_HIER = ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv"
P27B_DIR = ROOT / "data" / "analysis" / "phase27b"
OUT_DIR = ROOT / "data" / "analysis" / "phase27c"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _capture_p27b_hashes() -> dict[str, str]:
    return {p.name: _sha256(p) for p in sorted(P27B_DIR.glob("*.csv"))}


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _cross_check_against_phase27b(estimate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify exact numerical consistency between Phase 27C observed estimates and Phase 27B."""
    with (P27B_DIR / "phase27b_cohort_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_cohort = {
            (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
            for r in csv.DictReader(f)
        }
    with (P27B_DIR / "phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_slope = {
            (r["modality_device_stratum"], r["source_feature"]): r
            for r in csv.DictReader(f)
        }
    with (P27B_DIR / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = {
            (r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r
            for r in csv.DictReader(f)
        }

    checked_cohort = 0
    checked_traj = 0
    checked_slope = 0
    checked_c300 = 0
    max_abs_diff = 0.0

    for er in estimate_rows:
        mod = er["modality_device_stratum"]
        fid = er["source_feature"]
        scope = er["aggregation_scope"]
        wdesc = er["window_or_descriptor"]
        obs_med = float(er["observed_participant_median"])
        obs_np = int(er["eligible_participants"])

        # Match phase27b_cohort_descriptive_summary
        p27b_wdesc = (
            "pre60_baseline_f_loc"
            if wdesc == "baseline_f_loc"
            else (f"delta_{wdesc}" if wdesc.startswith("post_") else wdesc)
        )
        key_c = (mod, fid, scope, p27b_wdesc)
        if key_c in p27b_cohort:
            ref = p27b_cohort[key_c]
            ref_np = int(ref["eligible_participants"])
            ref_med = float(ref["median"])
            if obs_np != ref_np:
                raise RuntimeError(f"N_p mismatch vs Phase 27B cohort for {key_c}: {obs_np} vs {ref_np}")
            if math.isfinite(obs_med) or math.isfinite(ref_med):
                diff = abs(obs_med - ref_med)
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"Observed median mismatch for {key_c}: {obs_med} vs {ref_med}")
            checked_cohort += 1

        # Match phase27b_trajectory_descriptive_summary
        if scope == "PARTICIPANT_EQUAL_WEIGHT" and wdesc.startswith("post_") and (mod, fid, wdesc) in p27b_traj:
            ref_t = p27b_traj[(mod, fid, wdesc)]
            if int(ref_t["eligible_participants"]) != obs_np:
                raise RuntimeError(f"Trajectory N_p mismatch for {(mod, fid, wdesc)}")
            ref_med = float(ref_t["delta_median"])
            if math.isfinite(obs_med) or math.isfinite(ref_med):
                diff = abs(obs_med - ref_med)
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"Trajectory delta median mismatch for {(mod, fid, wdesc)}: {obs_med} vs {ref_med}")
            checked_traj += 1

        # Match phase27b_slope_descriptive_summary
        if scope == "PARTICIPANT_EQUAL_WEIGHT" and wdesc == "slope_per_min" and (mod, fid) in p27b_slope:
            ref_s = p27b_slope[(mod, fid)]
            if int(ref_s["eligible_participants"]) != obs_np:
                raise RuntimeError(f"Slope N_p mismatch for {(mod, fid)}")
            ref_med = float(ref_s["slope_median_per_min"])
            if math.isfinite(obs_med) or math.isfinite(ref_med):
                diff = abs(obs_med - ref_med)
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"Slope median mismatch for {(mod, fid)}: {obs_med} vs {ref_med}")
            checked_slope += 1

        # Match complete_300s sensitivity columns
        if scope == "COMPLETE_300S_SENSITIVITY" and wdesc == "post_180_300":
            ref_t = p27b_traj[(mod, fid, wdesc)]
            ref_med = float(ref_t["complete_300s_only_delta_median"])
            if int(ref_t["complete_300s_only_participants"]) != obs_np:
                raise RuntimeError(f"complete_300s participant mismatch for {(mod, fid)}")
            if math.isfinite(obs_med) or math.isfinite(ref_med):
                diff = abs(obs_med - ref_med)
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"complete_300s delta median mismatch for {(mod, fid)}")
            checked_c300 += 1

        if scope == "COMPLETE_300S_SENSITIVITY" and wdesc == "slope_per_min":
            ref_s = p27b_slope[(mod, fid)]
            ref_med = float(ref_s["complete_300s_slope_median"])
            if math.isfinite(obs_med) or math.isfinite(ref_med):
                diff = abs(obs_med - ref_med)
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 1e-6:
                    raise RuntimeError(f"complete_300s slope median mismatch for {(mod, fid)}")
            checked_c300 += 1

    if checked_cohort == 0 or checked_traj == 0 or checked_slope == 0:
        raise RuntimeError(
            f"Incomplete cross-check coverage: cohort={checked_cohort}, traj={checked_traj}, slope={checked_slope}"
        )

    return {
        "checked_cohort_rows": checked_cohort,
        "checked_trajectory_rows": checked_traj,
        "checked_slope_rows": checked_slope,
        "checked_complete_300s_rows": checked_c300,
        "max_abs_diff": max_abs_diff,
    }


def run_phase27c() -> None:
    hashes_27a_before = verify_phase27a_hashes(ROOT)
    hashes_27b_before = _capture_p27b_hashes()

    with P26_HIER.open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {
            (r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"]
            for r in csv.DictReader(f)
        }

    tables = load_phase25b_tables(ROOT)
    run1 = run_participant_cluster_bootstrap(
        tables,
        tier_lookup,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
        include_replicates=True,
    )
    # Independent second invocation for bit-for-bit determinism proof
    run2 = run_participant_cluster_bootstrap(
        tables,
        tier_lookup,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
        include_replicates=False,
    )

    deterministic_idx_equal = bool(np.array_equal(run1["boot_idx"], run2["boot_idx"]))
    deterministic_est_equal = (run1["estimate_rows"] == run2["estimate_rows"])
    if not (deterministic_idx_equal and deterministic_est_equal):
        raise RuntimeError("Bootstrap determinism verification failed!")

    xcheck = _cross_check_against_phase27b(run1["estimate_rows"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "phase27c_bootstrap_estimates.csv", run1["estimate_rows"])
    _write_csv(OUT_DIR / "phase27c_bootstrap_replicates.csv", run1["replicate_rows"])
    _write_csv(OUT_DIR / "phase27c_bootstrap_validity_summary.csv", run1["validity_rows"])
    _write_csv(OUT_DIR / "phase27c_bootstrap_participant_coverage.csv", run1["coverage_rows"])

    hashes_27a_after = verify_phase27a_hashes(ROOT)
    hashes_27b_after = _capture_p27b_hashes()
    if hashes_27a_before != hashes_27a_after or hashes_27b_before != hashes_27b_after:
        raise RuntimeError("Upstream Phase 25B/26/27B file hashes changed during Phase 27C!")

    # Configuration JSON
    status_counts = Counter(r["bootstrap_ci_status"] for r in run1["estimate_rows"])
    cov_unique = [r["n_unique_participants_drawn"] for r in run1["coverage_rows"]]
    cov_max_mult = [r["max_cluster_multiplicity"] for r in run1["coverage_rows"]]
    config_payload = {
        "phase": "27C",
        "title": "Participant-Cluster Bootstrap Uncertainty Estimation",
        "study_classification": "EXPLORATORY_PHYSIOLOGICAL_TRAJECTORY_CHARACTERIZATION_STUDY",
        "resampling_unit": "participant_id",
        "n_total_participants": N_TOTAL_PARTICIPANTS,
        "ordered_participant_ids": run1["ordered_pids"],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "rng_algorithm": "numpy.random.PCG64",
        "seed": BOOTSTRAP_SEED,
        "ci_method": "equal_tailed_empirical_percentile_2.5_97.5",
        "min_participants_for_ci": MIN_PARTICIPANTS_FOR_CI,
        "small_cluster_warn_threshold": SMALL_CLUSTER_WARN_THRESHOLD,
        "min_drawn_unique_eligible_per_replicate": MIN_DRAWN_UNIQUE_ELIGIBLE,
        "variance_floor_eps": VARIANCE_FLOOR_EPS,
        "total_estimands_evaluated": len(run1["estimate_rows"]),
        "replicate_rows_archived": len(run1["replicate_rows"]),
        "status_breakdown": dict(sorted(status_counts.items())),
        "deterministic_replay_verified": True,
        "phase27b_cross_check": xcheck,
        "hypothesis_testing_or_pvalues": False,
        "fdr_applied": False,
        "clinical_recovery_claims": False,
        "cross_device_sync_status": "UNVERIFIED",
    }
    with (OUT_DIR / "phase27c_bootstrap_configuration.json").open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    # 6) Integrity Report
    integrity_lines = [
        "PHASE 27C — BOOTSTRAP INTEGRITY & UPSTREAM HASH VERIFICATION REPORT",
        "====================================================================",
        f"RNG / Seed / Replicates   : numpy.random.PCG64 | seed={BOOTSTRAP_SEED} | B={BOOTSTRAP_REPLICATES}",
        f"Sampling Unit             : participant_id (N_total={N_TOTAL_PARTICIPANTS}, ordered sorted IDs)",
        f"Determinism Replay        : boot_idx equal={deterministic_idx_equal}, estimate_rows equal={deterministic_est_equal}",
        f"Phase 25B/26 SHA-256      : {len(hashes_27a_after)}/{len(hashes_27a_before)} unchanged (exact match)",
        f"Phase 27B CSV SHA-256     : {len(hashes_27b_after)}/{len(hashes_27b_before)} unchanged (exact match)",
        f"Phase 27B Point CrossCheck: cohort_rows={xcheck['checked_cohort_rows']}, traj_rows={xcheck['checked_trajectory_rows']}, slope_rows={xcheck['checked_slope_rows']}, c300_rows={xcheck['checked_complete_300s_rows']}, max_abs_diff={xcheck['max_abs_diff']:.3e}",
        f"Total Estimands           : {len(run1['estimate_rows'])}",
        f"Archived Replicate Rows   : {len(run1['replicate_rows'])}",
        "",
        "Coverage Diagnostics Across B=2,000 Cluster Draws:",
        f"- Drawn unique participants per replicate: min={min(cov_unique)}, median={float(np.median(cov_unique)):.1f}, max={max(cov_unique)} (mean={float(np.mean(cov_unique)):.2f})",
        f"- Max single-participant multiplicity:   min={min(cov_max_mult)}, median={float(np.median(cov_max_mult)):.1f}, max={max(cov_max_mult)}",
        "- Total participant slots drawn per replicate: constant 37 (cluster weights = copy multiplicity)",
        "",
        "Guardrail Compliance:",
        "- Zero p-values computed, zero hypothesis tests executed, zero FDR applied.",
        "- Tier-4 excluded strata preserved as NaN with zero manufactured intervals.",
        "- Zero-variance flat-floor/ceiling estimands preserved without manufactured intervals.",
        "- Cross-device synchronization status retained as UNVERIFIED.",
    ]
    (OUT_DIR / "phase27c_bootstrap_integrity_report.txt").write_text("\n".join(integrity_lines) + "\n", encoding="utf-8")

    # 7) Validation Report
    val_lines = [
        "PHASE 27C — BOOTSTRAP VALIDITY & DIAGNOSTIC REPORT",
        "==================================================",
        f"Total Estimands Assessed: {len(run1['estimate_rows'])}",
        "",
        "Bootstrap CI Status Breakdown:",
    ]
    for k, v in sorted(status_counts.items()):
        val_lines.append(f"- {k}: {v}")

    val_lines.extend([
        "",
        "Explicitly Flagged or Omitted Categories:",
    ])
    for r in run1["validity_rows"]:
        if r["aggregation_scope"] == "PARTICIPANT_EQUAL_WEIGHT" and r["bootstrap_ci_status"] != "VALID":
            val_lines.append(
                f"  * {r['modality_device_stratum']}/{r['source_feature']} [{r['window_or_descriptor']}]: "
                f"N_p={r['eligible_participants']}, valid={r['valid_replicates']}/2000, "
                f"invalid_pct={r['invalid_replicate_pct']}%, status={r['bootstrap_ci_status']} ({r['omission_or_failure_reason']})"
            )

    (OUT_DIR / "phase27c_bootstrap_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    # 8) Concise Exploratory Results Report (primary trajectories & slopes + sensitivity)
    res_lines = [
        "PHASE 27C — PARTICIPANT-CLUSTER BOOTSTRAP UNCERTAINTY RESULTS (EXPLORATORY ONLY)",
        "================================================================================",
        f"Methodology: B={BOOTSTRAP_REPLICATES} participant-cluster draws (N={N_TOTAL_PARTICIPANTS}), PCG64 seed={BOOTSTRAP_SEED}, percentile 95% CI.",
        "Study Note : Exploratory physiological characterization only. Not confirmatory clinical evidence.",
        "Sync Note  : Cross-device synchronization UNVERIFIED; neck and chest ACC analyzed separately.",
        "",
        "A. Primary & Key Secondary Estimands — Participant-Weighted Median [95% Percentile Bootstrap CI]",
    ]
    for r in run1["estimate_rows"]:
        if r["aggregation_scope"] != "PARTICIPANT_EQUAL_WEIGHT":
            continue
        if r["window_or_descriptor"] not in ("post_000_030", "post_180_300", "slope_per_min"):
            continue
        if r["outcome_tier"] == "TIER_4_EXCLUDED_INELIGIBLE":
            continue
        res_lines.append(
            f"- {r['modality_device_stratum']:9s} | {r['source_feature']:26s} | {r['window_or_descriptor']:13s} | "
            f"N_p={int(r['eligible_participants']):2d} | med={r['observed_participant_median']:>13s} "
            f"[{r['median_ci95_low']:>13s}, {r['median_ci95_high']:>13s}] | "
            f"valid={int(r['valid_replicates']):4d}/2000 | {r['bootstrap_ci_status']}"
        )

    res_lines.extend([
        "",
        "B. Censoring Sensitivity (SEN_02): All Observed vs Complete-300s Subset (post_180_300 & slope)",
    ])
    est_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in run1["estimate_rows"]
    }
    for r in run1["estimate_rows"]:
        if r["aggregation_scope"] == "COMPLETE_300S_SENSITIVITY" and r["outcome_tier"] == "TIER_1_PRIMARY_EXPLORATORY":
            all_r = est_idx[(r["modality_device_stratum"], r["source_feature"], "PARTICIPANT_EQUAL_WEIGHT", r["window_or_descriptor"])]
            res_lines.append(
                f"- {r['modality_device_stratum']:9s} | {r['source_feature']:24s} | {r['window_or_descriptor']:13s} | "
                f"All(N={all_r['eligible_participants']}): {all_r['observed_participant_median']} [{all_r['median_ci95_low']}, {all_r['median_ci95_high']}] vs "
                f"C300(N={r['eligible_participants']}): {r['observed_participant_median']} [{r['median_ci95_low']}, {r['median_ci95_high']}]"
            )

    res_lines.extend([
        "",
        "C. EEG Per-Channel Sensitivity (SEN_06): Primary EEG Features Slopes & Late Bin (post_180_300)",
    ])
    for r in run1["estimate_rows"]:
        if r["aggregation_scope"].startswith("SEN06_CH_") and r["outcome_tier"] == "TIER_1_PRIMARY_EXPLORATORY":
            if r["window_or_descriptor"] in ("post_180_300", "slope_per_min"):
                res_lines.append(
                    f"- {r['source_feature']:22s} | {r['aggregation_scope']:20s} | {r['window_or_descriptor']:13s} | "
                    f"N_p={int(r['eligible_participants']):2d} | {r['observed_participant_median']:>13s} "
                    f"[{r['median_ci95_low']:>13s}, {r['median_ci95_high']:>13s}] | {r['bootstrap_ci_status']}"
                )

    (OUT_DIR / "phase27c_bootstrap_results.txt").write_text("\n".join(res_lines) + "\n", encoding="utf-8")
    print(f"Phase 27C complete: {len(run1['estimate_rows'])} estimands, {len(run1['replicate_rows'])} replicate rows written.")


if __name__ == "__main__":
    run_phase27c()
