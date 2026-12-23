"""Phase 25B — Regression, Synthetic, Censoring & Integrity Tests for Cohort Trajectories."""

from __future__ import annotations

import csv
import math
import pathlib

from src.features.trajectories import (
    MANDATORY_EXCLUSIONS,
    POSTICTAL_BINS,
    run_synthetic_trajectory_suite,
)


def test_phase25b_15_synthetic_validation_cases():
    results = run_synthetic_trajectory_suite()
    assert len(results) == 15
    by_id = {r["case_id"]: r for r in results}

    # Verify late partial final bins (277s, 297s, 299s) never count as complete 300s
    for cid, exp_dur in [
        ("SYN25B_03_partial_277s", 277.0),
        ("SYN25B_04_partial_297s", 297.0),
        ("SYN25B_05_partial_299s", 299.0),
    ]:
        r = by_id[cid]
        assert r["deltas"][4]["is_partial_final_bin"] is True
        assert r["deltas"][4]["is_complete_bin"] is False
        assert r["return"]["return_status"] == "RIGHT_CENSORED_TRUNCATED"
        assert r["return"]["censoring_duration_s"] == exp_dur

    # Verify terminal bin alone never confirms return, missing middle bin never bridged, exclusions enforced
    assert by_id["SYN25B_10_terminal_bin_only"]["return"]["event_observed_indicator"] == 0
    assert by_id["SYN25B_02_missing_middle_bin"]["return"]["first_return_bin"] == "post_120_180"
    assert by_id["SYN25B_14_rmssd_rejected"]["baseline"]["baseline_eligible"] is False
    assert by_id["SYN25B_15_hjorth_rejected"]["baseline"]["baseline_eligible"] is False


def test_phase25b_deliverables_censoring_exclusions_and_immutability():
    out_dir = pathlib.Path("data/features/phase25b")
    required = (
        "phase25b_baseline_values.csv",
        "phase25b_trajectory_delta.csv",
        "phase25b_trajectory_slopes.csv",
        "phase25b_time_to_baseline.csv",
        "phase25b_event_trajectory_summary.csv",
        "phase25b_feature_summary.csv",
        "phase25b_participant_summary.csv",
        "phase25b_integrity_report.txt",
        "phase25b_validation_report.txt",
        "phase25b_methodology_compliance_report.txt",
    )
    for fn in required:
        assert (out_dir / fn).is_file(), f"Missing Phase 25B output: {fn}"

    with (out_dir / "phase25b_baseline_values.csv").open("r", encoding="utf-8", newline="") as f:
        bl = list(csv.DictReader(f))
    with (out_dir / "phase25b_trajectory_delta.csv").open("r", encoding="utf-8", newline="") as f:
        dl = list(csv.DictReader(f))
    with (out_dir / "phase25b_trajectory_slopes.csv").open("r", encoding="utf-8", newline="") as f:
        sl = list(csv.DictReader(f))
    with (out_dir / "phase25b_time_to_baseline.csv").open("r", encoding="utf-8", newline="") as f:
        tb = list(csv.DictReader(f))
    with (out_dir / "phase25b_event_trajectory_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ev = list(csv.DictReader(f))
    with (out_dir / "phase25b_feature_summary.csv").open("r", encoding="utf-8", newline="") as f:
        fs = list(csv.DictReader(f))
    with (out_dir / "phase25b_participant_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ps = list(csv.DictReader(f))

    # Cardinalities & exact bin order
    assert len(ev) == 55
    assert len(ps) == 37
    assert len(fs) == 31
    assert len(bl) == 2369
    assert len(sl) == 2369
    assert len(tb) == 2369
    assert len(dl) == 5 * 2369
    assert [dl[i]["bin_name"] for i in range(5)] == list(POSTICTAL_BINS)

    # Mandatory exclusions strictly 0 eligible across all 4 trajectory files
    for r in bl:
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["baseline_eligible"] == "False"
            assert r["f_pre_loc"] == "NaN"
    for r in dl:
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["delta_value"] == "NaN"
            assert r["delta_eligibility_status"] != "ELIGIBLE"
    for r in sl:
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["slope_status"] == "INELIGIBLE"
            assert r["slope_per_min"] == "NaN"
    for r in tb:
        assert r["clinical_recovery_claim"] == "False"
        assert r["cross_device_sync_status"] == "UNVERIFIED"
        assert not (r["terminal_bin_only_flag"] == "True" and r["event_observed_indicator"] == "1")
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["event_observed_indicator"] == "0"
            assert r["return_status"] == "INELIGIBLE"

    # Right-censored cohort accounting
    ev_by_id = {r["event_id"]: r for r in ev}
    assert sum(1 for r in ev if r["complete_300s_observation"] == "True") == 49
    for late_ev in ("sub-025_ses-01_run-04_ev01", "sub-116_ses-01_run-24_ev01", "sub-121_ses-01_run-80_ev01"):
        assert ev_by_id[late_ev]["complete_300s_observation"] == "False"
        assert ev_by_id[late_ev]["partial_final_bin_observation"] == "True"
    for sev_ev in ("sub-115_ses-01_run-52_ev01", "sub-125_ses-01_run-37_ev01", "sub-093_ses-01_run-63_ev01"):
        assert ev_by_id[sev_ev]["complete_300s_observation"] == "False"
        assert ev_by_id[sev_ev]["valid_slope_units"] == "0"

    # Device separation (never merge neck & chest ACC, never mix VM2 & VM3, no cross-subject predictor leakage)
    for r in fs:
        a5 = int(r["all_5_bins_have_eligible_observation_events"])
        c300 = int(r["complete_300s_observation_events"])
        pfb = int(r["partial_final_bin_events"])
        assert a5 == c300 + pfb
        assert c300 <= 49
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["baseline_eligible_events"] == "0"
            assert r["valid_slope_events"] == "0"
            assert r["confirmed_return_events"] == "0"
    assert all(r["participant_id_used_as_predictor"] == "False" for r in ps)

    # Verify numerical finiteness on all ELIGIBLE outputs
    for r in bl:
        if r["baseline_eligible"] == "True":
            assert math.isfinite(float(r["f_pre_loc"])) and math.isfinite(float(r["iqr_pre_sub"]))
    for r in sl:
        if r["slope_status"] == "ELIGIBLE":
            assert math.isfinite(float(r["slope_per_min"]))

    # Confirm upstream artifacts remain strictly immutable
    assert len(list(pathlib.Path("data/raw").rglob("*.edf"))) == 201
    assert len([p for p in pathlib.Path("data/processed/phase22").rglob("*") if p.is_file()]) == 152
    assert len([p for p in pathlib.Path("data/processed/phase23").rglob("*") if p.is_file()]) == 1134
    assert sum(1 for _ in pathlib.Path("data/features/phase24/phase24d_feature_values.csv").open("r", encoding="utf-8")) - 1 == 27288


def test_phase25b_accounting_audit_deliverables_and_hashes():
    p25b = pathlib.Path("data/features/phase25b")
    for fn in (
        "phase25b_accounting_audit.csv",
        "phase25b_denominator_definitions.txt",
        "phase25b_accounting_validation_report.txt",
    ):
        assert (p25b / fn).is_file(), f"Missing Phase 25B audit artifact: {fn}"

    with (p25b / "phase25b_accounting_audit.csv").open("r", encoding="utf-8", newline="") as f:
        audit = list(csv.DictReader(f))
    assert len(audit) == 31
    assert all(r["unit_partition_reconciles"] == "True" for r in audit)
    assert all(r["event_return_partition_reconciles"] == "True" for r in audit)

    assert sum(int(r["evaluated_event_channel_feature_combinations"]) for r in audit) == 2369
    assert sum(int(r["eligible_event_channel_feature_combinations"]) for r in audit) == 1289
    assert sum(int(r["five_bin_trajectories_units"]) for r in audit) == 1135
    assert sum(int(r["valid_slopes_units"]) for r in audit) == 1193
    assert sum(int(r["confirmed_returns_units"]) for r in audit) == 746
    assert sum(int(r["right_censored_units_total"]) for r in audit) == 543
    assert sum(int(r["other_baseline_ineligible_units_total"]) for r in audit) == 1080

    # Verify discordant EEG event reconciliation (e.g. 14 + 25 + 16 = 55; 52 + 56 = 108)
    eeg_d = next(r for r in audit if r["source_feature"] == "EEG_REL_DELTA")
    assert int(eeg_d["confirmed_returns_events_all_eligible_ch"]) == 14
    assert int(eeg_d["mixed_discordant_return_events"]) == 25
    assert int(eeg_d["right_censored_events_all_eligible_ch"]) == 16
    assert int(eeg_d["confirmed_returns_events_any_ch"]) == 39
    assert int(eeg_d["right_censored_events_any_ch"]) == 41
    assert int(eeg_d["confirmed_returns_units"]) + int(eeg_d["right_censored_units_total"]) == 108


def test_phase26_sap_deliverables_and_planning_only_guardrails():
    sap_dir = pathlib.Path("data/analysis/phase26")
    required = (
        "phase26_research_questions.csv",
        "phase26_hypothesis_register.csv",
        "phase26_outcome_hierarchy.csv",
        "phase26_statistical_methods_assessment.csv",
        "phase26_clustering_strategy.txt",
        "phase26_missingness_and_censoring_plan.txt",
        "phase26_multiplicity_strategy.txt",
        "phase26_effect_size_and_uncertainty_plan.txt",
        "phase26_power_and_feasibility_assessment.txt",
        "phase26_sensitivity_analysis_plan.csv",
        "phase26_final_statistical_analysis_plan.txt",
        "phase26_validation_report.txt",
    )
    for fn in required:
        assert (sap_dir / fn).is_file(), f"Missing Phase 26 SAP deliverable: {fn}"

    with (sap_dir / "phase26_research_questions.csv").open("r", encoding="utf-8", newline="") as f:
        rqs = list(csv.DictReader(f))
    assert [r["rq_id"] for r in rqs] == ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5"]

    with (sap_dir / "phase26_hypothesis_register.csv").open("r", encoding="utf-8", newline="") as f:
        hyps = list(csv.DictReader(f))
    assert len(hyps) == 9
    assert all(h["execution_status"] == "REGISTERED_NOT_EXECUTED" for h in hyps)
    assert all(h["analysis_unit"] and h["multiplicity_family"] and h["effect_size_metric"] for h in hyps)

    with (sap_dir / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        hier = list(csv.DictReader(f))
    assert len(hier) == 31
    excl_hier = [h for h in hier if h["source_feature"] in MANDATORY_EXCLUSIONS]
    assert len(excl_hier) == 8
    assert all(h["outcome_tier"] == "TIER_4_EXCLUDED_INELIGIBLE" and h["permitted_statistical_scope"] == "NO_ANALYSIS_PRESERVE_NAN" for h in excl_hier)

    with (sap_dir / "phase26_sensitivity_analysis_plan.csv").open("r", encoding="utf-8", newline="") as f:
        sens = list(csv.DictReader(f))
    assert len(sens) == 8
    assert sens[0]["sensitivity_id"] == "SEN_01" and "Z_delta" in sens[0]["target_features_and_outcomes"]

    with (sap_dir / "phase26_statistical_methods_assessment.csv").open("r", encoding="utf-8", newline="") as f:
        meths = list(csv.DictReader(f))
    assert any("Cox" in m["method_name"] and m["verdict"] == "DECLINED_NOT_DEFENSIBLE" for m in meths)
    val_txt = (sap_dir / "phase26_validation_report.txt").read_text(encoding="utf-8")
    assert "ALL_PASS_READY_FOR_REVIEW" in val_txt


def test_phase27a_input_audit_and_readiness_guardrails():
    from collections import Counter

    p27a = pathlib.Path("data/analysis/phase27a")
    required = (
        "phase27a_input_inventory.csv",
        "phase27a_participant_cluster_audit.csv",
        "phase27a_analysis_unit_audit.csv",
        "phase27a_hypothesis_readiness.csv",
        "phase27a_participant_aggregation_specification.txt",
        "phase27a_cluster_bootstrap_readiness.txt",
        "phase27a_missingness_censoring_audit.csv",
        "phase27a_multiplicity_family_audit.csv",
        "phase27a_environment_audit.txt",
        "phase27a_validation_report.txt",
    )
    for fn in required:
        assert (p27a / fn).is_file(), f"Missing Phase 27A artifact: {fn}"

    with (p27a / "phase27a_participant_cluster_audit.csv").open("r", encoding="utf-8", newline="") as f:
        cl = list(csv.DictReader(f))
    assert len(cl) == 37
    assert sum(int(r["reconstructed_event_count"]) for r in cl) == 55
    assert Counter(int(r["reconstructed_event_count"]) for r in cl) == {1: 27, 2: 7, 3: 1, 5: 1, 6: 1}
    assert all(r["matches_all_phase25b_tables"] == "True" for r in cl)

    with (p27a / "phase27a_analysis_unit_audit.csv").open("r", encoding="utf-8", newline="") as f:
        ua = list(csv.DictReader(f))
    assert len(ua) == 8
    assert all(r["duplicate_pk_count"] == "0" and r["audit_status"] == "PASS_UNIQUE_AND_CLEAN" for r in ua)

    with (p27a / "phase27a_hypothesis_readiness.csv").open("r", encoding="utf-8", newline="") as f:
        hr = list(csv.DictReader(f))
    assert len(hr) == 9
    assert Counter(r["feasibility_status"] for r in hr) == {"READY_WITH_RESTRICTIONS": 7, "DESCRIPTIVE_ONLY": 2}

    with (p27a / "phase27a_multiplicity_family_audit.csv").open("r", encoding="utf-8", newline="") as f:
        mf = list(csv.DictReader(f))
    assert len(mf) == 31
    assert all(r["p_values_computed_in_phase27a"] == "0" for r in mf)

    val = (p27a / "phase27a_validation_report.txt").read_text(encoding="utf-8")
    assert "READY_FOR_PHASE27B_APPROVAL" in val


def test_phase27b_descriptive_outputs_figures_and_immutability():
    from src.features.trajectories import MANDATORY_EXCLUSIONS

    p27b = pathlib.Path("data/analysis/phase27b")
    required = (
        "phase27b_participant_level_values.csv",
        "phase27b_cohort_descriptive_summary.csv",
        "phase27b_trajectory_descriptive_summary.csv",
        "phase27b_slope_descriptive_summary.csv",
        "phase27b_statistical_return_descriptive_summary.csv",
        "phase27b_modality_descriptive_summary.csv",
        "phase27b_missingness_summary.csv",
        "phase27b_visualization_inventory.csv",
        "phase27b_descriptive_results.txt",
        "phase27b_validation_report.txt",
    )
    for fn in required:
        assert (p27b / fn).is_file(), f"Missing Phase 27B deliverable: {fn}"

    with (p27b / "phase27b_participant_level_values.csv").open("r", encoding="utf-8", newline="") as f:
        pl = list(csv.DictReader(f))
    assert len(pl) == 37 * 31
    assert len({(r["participant_id"], r["modality_device_stratum"], r["source_feature"]) for r in pl}) == 37 * 31

    with (p27b / "phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        tr = list(csv.DictReader(f))
    assert len(tr) == 31 * 5
    for r in tr:
        if r["source_feature"] in MANDATORY_EXCLUSIONS:
            assert r["eligible_participants"] == "0" and r["delta_median"] == "NaN"
        assert int(r["complete_300s_only_participants"]) <= int(r["eligible_participants"])

    with (p27b / "phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        sl = list(csv.DictReader(f))
    # Verify flat floor/ceiling (ACC_IMMOBILITY_FRACTION / ACC_DYNAMIC_ENMO_G) never misclassified as rebound
    for r in sl:
        if r["source_feature"] in ("ACC_IMMOBILITY_FRACTION", "ACC_DYNAMIC_ENMO_G"):
            assert int(r["shape_non_monotonic_rebound_units"]) == 0
            assert int(r["shape_flat_floor_or_ceiling_units"]) == int(r["nan_rho_eligible_units"]) > 0

    with (p27b / "phase27b_visualization_inventory.csv").open("r", encoding="utf-8", newline="") as f:
        vz = list(csv.DictReader(f))
    assert len(vz) == 6
    for r in vz:
        fp = pathlib.Path(r["relative_path"])
        assert fp.is_file() and fp.read_text(encoding="utf-8").lstrip().startswith("<svg")

    val_txt = (p27b / "phase27b_validation_report.txt").read_text(encoding="utf-8")
    assert "ALL_PASS_AWAITING_REVIEW" in val_txt


def test_phase27b_slope_classification_audit_and_hashes():
    p27b = pathlib.Path("data/analysis/phase27b")
    for fn in (
        "phase27b_slope_classification_audit.csv",
        "phase27b_slope_denominator_definitions.txt",
        "phase27b_slope_audit_validation_report.txt",
    ):
        assert (p27b / fn).is_file(), f"Missing Phase 27B slope audit artifact: {fn}"

    with (p27b / "phase27b_slope_classification_audit.csv").open("r", encoding="utf-8", newline="") as f:
        sa = list(csv.DictReader(f))
    assert len(sa) == 31
    assert all(r["mece_at_unit_level"] == "True" and r["participant_weighted_median_verified"] == "True" for r in sa)
    assert all(int(r["unclassified_units"]) == 0 for r in sa)
    assert sum(int(r["evaluated_slope_units"]) for r in sa) == 2369
    assert sum(int(r["eligible_slope_units"]) for r in sa) == 1193

    eeg_d = next(r for r in sa if r["source_feature"] == "EEG_REL_DELTA")
    assert int(eeg_d["unique_eligible_participants"]) == 36
    assert int(eeg_d["unique_eligible_events"]) == 52
    assert int(eeg_d["eligible_slope_units"]) == 101
    assert int(eeg_d["monotonic_increasing_units"]) == 50
    assert int(eeg_d["monotonic_decreasing_units"]) == 18
    assert int(eeg_d["non_monotonic_rebound_units"]) == 33
    assert int(eeg_d["nan_rho_units"]) == 0

    fig2 = (p27b / "figures" / "fig2_participant_weighted_slope_distributions.svg").read_text(encoding="utf-8")
    assert "Observed Event-Channel-Feature Unit Shapes (u)" in fig2
    val_rep = (p27b / "phase27b_slope_audit_validation_report.txt").read_text(encoding="utf-8")
    assert "All 8 existing Phase 27B descriptive CSV hashes unchanged: True" in val_rep


def test_phase27c_cluster_bootstrap_reproducibility_and_guardrails():
    import json
    import numpy as np
    from src.analysis.cluster_bootstrap import (
        BOOTSTRAP_REPLICATES,
        BOOTSTRAP_SEED,
        N_TOTAL_PARTICIPANTS,
        generate_participant_bootstrap_indices,
        run_participant_cluster_bootstrap,
    )
    from src.analysis.descriptive_stats import load_phase25b_tables

    root = pathlib.Path(__file__).resolve().parent.parent
    p27c_dir = root / "data" / "analysis" / "phase27c"
    required = [
        "phase27c_bootstrap_estimates.csv",
        "phase27c_bootstrap_replicates.csv",
        "phase27c_bootstrap_validity_summary.csv",
        "phase27c_bootstrap_participant_coverage.csv",
        "phase27c_bootstrap_configuration.json",
        "phase27c_bootstrap_integrity_report.txt",
        "phase27c_bootstrap_validation_report.txt",
        "phase27c_bootstrap_results.txt",
    ]
    for fn in required:
        assert (p27c_dir / fn).is_file(), f"Missing Phase 27C output: {fn}"

    cfg = json.loads((p27c_dir / "phase27c_bootstrap_configuration.json").read_text(encoding="utf-8"))
    assert cfg["bootstrap_replicates"] == BOOTSTRAP_REPLICATES == 2000
    assert cfg["seed"] == BOOTSTRAP_SEED == 20261212
    assert cfg["rng_algorithm"] == "numpy.random.PCG64"
    assert cfg["n_total_participants"] == N_TOTAL_PARTICIPANTS == 37
    assert cfg["deterministic_replay_verified"] is True
    assert cfg["hypothesis_testing_or_pvalues"] is False
    assert cfg["fdr_applied"] is False
    assert cfg["clinical_recovery_claims"] is False
    assert cfg["cross_device_sync_status"] == "UNVERIFIED"
    assert cfg["phase27b_cross_check"]["checked_cohort_rows"] == 261
    assert cfg["phase27b_cross_check"]["checked_trajectory_rows"] == 155
    assert cfg["phase27b_cross_check"]["checked_slope_rows"] == 31
    assert cfg["phase27b_cross_check"]["checked_complete_300s_rows"] == 46
    assert cfg["phase27b_cross_check"]["max_abs_diff"] == 0.0

    # Verify exact PCG64 determinism across two index draws
    pids = [f"sub-{i:03d}" for i in range(1, 38)]
    idx1, cov1 = generate_participant_bootstrap_indices(list(reversed(pids)))
    idx2, _ = generate_participant_bootstrap_indices(pids)
    assert np.array_equal(idx1, idx2)
    assert idx1.shape == (2000, 37)
    assert all(r["total_drawn_slots"] == 37 for r in cov1)

    # Verify cluster multiplicity preservation & explicit omission categories on real estimates
    with (p27c_dir / "phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        est_rows = list(csv.DictReader(f))
    by_key = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in est_rows
    }
    assert len(est_rows) == 353

    # Tier 4 must remain NaN without manufactured CIs
    t4 = by_key[("ecg", "ECG_HRV_RMSSD", "PARTICIPANT_EQUAL_WEIGHT", "post_000_030")]
    assert t4["bootstrap_ci_status"] == "EXCLUDED_TIER4_NO_ANALYSIS_PRESERVE_NAN"
    assert t4["median_ci95_low"] == "NaN" and t4["median_ci95_high"] == "NaN"
    assert int(t4["valid_replicates"]) == 0 and int(t4["invalid_replicates"]) == 2000

    # Zero-variance flat-floor/ceiling must remain undefined without manufactured CIs
    zvar = by_key[("acc_neck", "ACC_DYNAMIC_ENMO_G", "PARTICIPANT_EQUAL_WEIGHT", "slope_per_min")]
    assert zvar["bootstrap_ci_status"] == "UNDEFINED_ZERO_VARIANCE_FLOOR_OR_CEILING"
    assert zvar["median_ci95_low"] == "NaN" and int(zvar["valid_replicates"]) == 0

    # Sparse N_p < 5 must be omitted from CI manufacture
    sparse = by_key[("acc_chest", "ACC_VM2_MEAN_STD_G", "PARTICIPANT_EQUAL_WEIGHT", "post_000_030")]
    assert sparse["bootstrap_ci_status"] == "DESCRIPTIVE_TOO_SPARSE_FOR_BOOTSTRAP"
    assert sparse["median_ci95_low"] == "NaN" and int(sparse["eligible_participants"]) == 2

    # 5 <= N_p < 25 must carry small-cluster warning with valid 2000/2000 replicates
    warn_ecg = by_key[("ecg", "ECG_MEAN_MEDIAN_HR", "PARTICIPANT_EQUAL_WEIGHT", "post_000_030")]
    assert warn_ecg["bootstrap_ci_status"] == "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN"
    assert warn_ecg["small_cluster_warning_np_lt_25"] == "True"
    assert int(warn_ecg["valid_replicates"]) == 2000

    # Exact explicit Python-loop multiplicity cross-check on one primary estimand (EEG_REL_DELTA slope)
    tables = load_phase25b_tables(root)
    with (root / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    live = run_participant_cluster_bootstrap(tables, tier_lookup, n_replicates=2000, seed=20261212, include_replicates=False)
    live_key = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in live["estimate_rows"]
    }
    obs_eeg = by_key[("eeg", "EEG_REL_DELTA", "PARTICIPANT_EQUAL_WEIGHT", "slope_per_min")]
    live_eeg = live_key[("eeg", "EEG_REL_DELTA", "PARTICIPANT_EQUAL_WEIGHT", "slope_per_min")]
    assert obs_eeg == {k: str(v) for k, v in live_eeg.items()}
    assert float(obs_eeg["median_ci95_low"]) < float(obs_eeg["observed_participant_median"]) < float(obs_eeg["median_ci95_high"])

    # Verify cluster multiplicity mathematically on replicate b=0 for EEG_REL_DELTA slope
    # Repeating S_p by cluster copy multiplicity in naive Python must match boot_idx[0]
    with (root / "data" / "analysis" / "phase27b" / "phase27b_participant_level_values.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_eeg = {
            r["participant_id"]: float(r["participant_slope_per_min_median"])
            for r in csv.DictReader(f)
            if r["modality_device_stratum"] == "eeg" and r["source_feature"] == "EEG_REL_DELTA"
        }
    drawn_vals = [p27b_eeg[live["ordered_pids"][idx]] for idx in live["boot_idx"][0] if math.isfinite(p27b_eeg[live["ordered_pids"][idx]])]
    with (p27c_dir / "phase27c_bootstrap_replicates.csv").open("r", encoding="utf-8", newline="") as f:
        rep0 = next(
            r for r in csv.DictReader(f)
            if r["replicate_idx"] == "0"
            and r["modality_device_stratum"] == "eeg"
            and r["source_feature"] == "EEG_REL_DELTA"
            and r["aggregation_scope"] == "PARTICIPANT_EQUAL_WEIGHT"
            and r["window_or_descriptor"] == "slope_per_min"
        )
    assert math.isclose(float(rep0["boot_cohort_median"]), float(np.median(drawn_vals)), rel_tol=1e-7, abs_tol=1e-12)
    assert int(rep0["n_eligible_copies_drawn"]) == len(drawn_vals)

    # Integrity report must verify untouched Phase 25B/26 and 27B hashes
    irep = (p27c_dir / "phase27c_bootstrap_integrity_report.txt").read_text(encoding="utf-8")
    assert "Phase 25B/26 SHA-256      : 23/23 unchanged (exact match)" in irep
    assert "Phase 27B CSV SHA-256     : 9/9 unchanged (exact match)" in irep


def test_phase27d_hypothesis_evaluation_and_guardrails():
    from src.analysis.hypothesis_eval import (
        apply_benjamini_hochberg_fdr,
        binomial_sign_test_two_sided,
        wilcoxon_signed_rank_one_sample,
    )

    # 1. Exact textbook Wilcoxon signed-rank & all-zero degeneracy guardrails
    w_exact = wilcoxon_signed_rank_one_sample([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert w_exact["test_status"] == "EXECUTED"
    assert w_exact["test_statistic_w"] == 0.0
    assert math.isclose(w_exact["p_value"], 2.0 / 64.0, rel_tol=1e-12)

    w_zero = wilcoxon_signed_rank_one_sample([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert w_zero["test_status"] == "NOT_EVALUABLE_ALL_ZERO_DIFFERENCES"
    assert math.isnan(w_zero["p_value"])

    # 2. Exact Binomial Sign Test & BH-FDR missing-p preservation
    st = binomial_sign_test_two_sided([1.0] + [-1.0] * 9)
    assert math.isclose(st["p_value"], 22.0 / 1024.0, rel_tol=1e-12)
    fdr = apply_benjamini_hochberg_fdr([0.001, float("nan"), 0.04], alpha=0.05)
    assert math.isclose(fdr[0]["bh_q_value"], 0.002, rel_tol=1e-12)
    assert fdr[1]["rejected_fdr_05"] == "NOT_APPLICABLE" and math.isnan(fdr[1]["bh_q_value"])
    assert math.isclose(fdr[2]["bh_q_value"], 0.04, rel_tol=1e-12)

    # 3. Verify all 9 Phase 27D deliverables and methodology gate outputs
    root = pathlib.Path(__file__).resolve().parent.parent
    p27d = root / "data" / "analysis" / "phase27d"
    req_files = [
        "phase27d_hypothesis_mapping.csv",
        "phase27d_methodology_compliance_audit.csv",
        "phase27d_hypothesis_results.csv",
        "phase27d_effect_size_summary.csv",
        "phase27d_multiplicity_summary.csv",
        "phase27d_missingness_and_exclusion_summary.csv",
        "phase27d_hypothesis_validation_report.txt",
        "phase27d_exploratory_results.txt",
        "phase27d_integrity_report.txt",
    ]
    for fn in req_files:
        assert (p27d / fn).is_file(), f"Missing Phase 27D deliverable: {fn}"

    with (p27d / "phase27d_methodology_compliance_audit.csv").open("r", encoding="utf-8", newline="") as f:
        comp = {r["hypothesis_id"]: r for r in csv.DictReader(f)}
    assert len(comp) == 9
    assert comp["H_RQ2_VAR_01"]["gate_verdict"] == "DESCRIPTIVE_ESTIMATION_ONLY_NO_HYPOTHESIS_TEST"
    assert comp["H_RQ4_RET_01"]["gate_verdict"] == "DESCRIPTIVE_ONLY_PRESERVED"
    assert comp["H_RQ5_MOD_01"]["gate_verdict"] == "DESCRIPTIVE_ONLY_PRESERVED"

    with (p27d / "phase27d_multiplicity_summary.csv").open("r", encoding="utf-8", newline="") as f:
        mult = {r["multiplicity_family"]: r for r in csv.DictReader(f)}
    assert int(mult["Family_A4_ACC_Neck_Primary"]["registered_tests"]) == 15
    assert int(mult["Family_A4_ACC_Neck_Primary"]["valid_finite_tests"]) == 10
    assert int(mult["Family_B_Primary_Slopes"]["valid_finite_tests"]) == 9
    assert mult["Descriptive_Censored_No_Tests"]["fdr_applied"] == "False"

    with (p27d / "phase27d_hypothesis_results.csv").open("r", encoding="utf-8", newline="") as f:
        res_rows = list(csv.DictReader(f))
    enmo_rows = [r for r in res_rows if r["source_feature"] == "ACC_DYNAMIC_ENMO_G"]
    assert len(enmo_rows) == 12
    assert all(r["raw_p_value"] == "NaN" and r["bh_fdr_q_value"] == "NaN" for r in enmo_rows)

    irep = (p27d / "phase27d_integrity_report.txt").read_text(encoding="utf-8")
    assert "Phase 25B/26 SHA-256 : 23/23 unchanged (exact match)" in irep
    assert "Phase 27B SHA-256    : 13/13 unchanged (exact match)" in irep
    assert "Phase 27C SHA-256    : 11/11 unchanged (exact match)" in irep


def test_phase28b_sen08_outputs_and_guardrails():
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen08_sensitivity import run_sen08_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    p28b = root / "data" / "analysis" / "phase28b_sen08"
    req_files = [
        "phase28b_sen08_available_case_summary.csv",
        "phase28b_sen08_balanced_subset_summary.csv",
        "phase28b_sen08_comparison.csv",
        "phase28b_sen08_participant_attrition.csv",
        "phase28b_sen08_uncertainty.csv",
        "phase28b_sen08_methodology_report.txt",
        "phase28b_sen08_validation_report.txt",
    ]
    for fn in req_files:
        assert (p28b / fn).is_file(), f"Missing Phase 28B SEN_08 file: {fn}"

    svg_names = [
        "fig_sen08_ecg_mean_median_hr.svg",
        "fig_sen08_ecg_rr_mean_std.svg",
        "fig_sen08_emg_median_freq_hz.svg",
    ]
    for sfn in svg_names:
        sp = p28b / "figures" / sfn
        assert sp.is_file()
        txt = sp.read_text(encoding="utf-8")
        assert "<svg" in txt and "</svg>" in txt
        # Verify ECG and EMG are never combined onto one plot
        if "ecg" in sfn:
            assert "EMG_MEDIAN_FREQ_HZ" not in txt
        else:
            assert "ECG_MEAN_MEDIAN_HR" not in txt and "ECG_RR_MEAN_STD" not in txt

    with (p28b / "phase28b_sen08_balanced_subset_summary.csv").open("r", encoding="utf-8", newline="") as f:
        bal = list(csv.DictReader(f))
    assert len(bal) == 15
    for r in bal:
        if r["modality_device_stratum"] == "ecg":
            assert int(r["balanced_eligible_events"]) == 20 and int(r["balanced_eligible_participants"]) == 17
        else:
            assert int(r["balanced_eligible_events"]) == 12 and int(r["balanced_eligible_participants"]) == 11

    with (p28b / "phase28b_sen08_participant_attrition.csv").open("r", encoding="utf-8", newline="") as f:
        attr = list(csv.DictReader(f))
    assert len(attr) == 111
    assert len({(r["participant_id"], r["source_feature"]) for r in attr}) == 111

    with (p28b / "phase28b_sen08_uncertainty.csv").open("r", encoding="utf-8", newline="") as f:
        unc = list(csv.DictReader(f))
    assert len(unc) == 30
    assert all(r["bootstrap_ci_status"] == "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN" for r in unc)
    assert all(int(r["valid_replicates"]) + int(r["invalid_replicates"]) == 2000 for r in unc)
    assert all(int(r["valid_replicates"]) == (1999 if r["source_feature"] == "EMG_MEDIAN_FREQ_HZ" and r["analysis_subset"] == "BALANCED_5BIN_SUBSET" else 2000) for r in unc)

    # Verify deterministic live match against written uncertainty CSV
    p25b_tables = load_phase25b_tables(root)
    p27b_traj = list(csv.DictReader((root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv").open(encoding="utf-8")))
    p27c_est = list(csv.DictReader((root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open(encoding="utf-8")))
    live = run_sen08_analysis(p25b_tables, p27b_traj, p27c_est)
    assert [{k: str(v) for k, v in row.items()} for row in live["uncertainty_rows"]] == unc

    # Verify all 20 Phase 28A audited upstream hashes remain intact
    with (root / "data/analysis/phase28a/phase28a_input_integrity_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            assert hashlib.sha256((root / r["relative_path"]).read_bytes()).hexdigest() == r["sha256"]


def test_phase28c_sen02_outputs_and_guardrails():
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen02_sensitivity import REGISTERED_PARTIAL_FINAL_EVENTS, run_sen02_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    p28c = root / "data" / "analysis" / "phase28c_sen02"
    req_files = [
        "phase28c_sen02_available_trajectory_summary.csv",
        "phase28c_sen02_exclusion_summary.csv",
        "phase28c_sen02_comparison.csv",
        "phase28c_sen02_participant_attrition.csv",
        "phase28c_sen02_uncertainty.csv",
        "phase28c_sen02_methodology_report.txt",
        "phase28c_sen02_validation_report.txt",
    ]
    for fn in req_files:
        assert (p28c / fn).is_file(), f"Missing Phase 28C SEN_02 file: {fn}"

    svg_names = [
        "fig_sen02_eeg.svg",
        "fig_sen02_ecg.svg",
        "fig_sen02_emg.svg",
        "fig_sen02_acc_neck.svg",
        "fig_sen02_acc_chest.svg",
    ]
    for sfn in svg_names:
        sp = p28c / "figures" / sfn
        assert sp.is_file()
        txt = sp.read_text(encoding="utf-8")
        assert "<svg" in txt and "</svg>" in txt
        # Verify unpooled modality isolation (never combine distinct physiological modalities in one SVG)
        assert not ("EEG_" in txt and "ECG_" in txt)
        assert not ("EMG_" in txt and "ACC_" in txt)

    with (p28c / "phase28c_sen02_available_trajectory_summary.csv").open("r", encoding="utf-8", newline="") as f:
        avail = list(csv.DictReader(f))
    with (p28c / "phase28c_sen02_exclusion_summary.csv").open("r", encoding="utf-8", newline="") as f:
        excl = list(csv.DictReader(f))
    with (p28c / "phase28c_sen02_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comp = list(csv.DictReader(f))

    assert len(avail) == 46
    assert len(excl) == 46
    assert len(comp) == 46
    assert sum(1 for r in comp if r["phase26_sen02_scope"] == "PRIMARY_SEN02_TIER1_OR_2") == 40
    assert sum(1 for r in comp if r["phase26_sen02_scope"] == "DESCRIPTIVE_EXTENSION_TIER3_SPARSE") == 6
    assert all(r["outcome_tier"].startswith(("TIER_1", "TIER_2", "TIER_3")) for r in comp)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in avail)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in excl)

    registered_partial_ids = {eid for eid, _, _ in REGISTERED_PARTIAL_FINAL_EVENTS}
    assert registered_partial_ids == {
        "sub-025_ses-01_run-04_ev01",
        "sub-116_ses-01_run-24_ev01",
        "sub-121_ses-01_run-80_ev01",
    }
    for r in excl:
        if r["excluded_partial_event_ids"] != "NONE":
            dropped = set(r["excluded_partial_event_ids"].split(";"))
            assert dropped.issubset(registered_partial_ids)

    with (p28c / "phase28c_sen02_participant_attrition.csv").open("r", encoding="utf-8", newline="") as f:
        attr = list(csv.DictReader(f))
    assert len(attr) == 37
    by_pid = {r["participant_id"]: r for r in attr}
    assert len(by_pid) == 37
    assert by_pid["sub-025"]["sen02_participant_impact"] == "COMPLETE_PARTICIPANT_LOSS_FROM_BIN5_AND_SLOPE"
    assert by_pid["sub-116"]["sen02_participant_impact"] == "PARTIAL_EVENT_LOSS_PARTICIPANT_RETAINED_VIA_OTHER_COMPLETE_EVENTS"
    assert by_pid["sub-121"]["sen02_participant_impact"] == "PARTIAL_EVENT_LOSS_PARTICIPANT_RETAINED_VIA_OTHER_COMPLETE_EVENTS"
    assert by_pid["sub-093"]["sen02_participant_impact"] == "UNAFFECTED_BY_SEN02_ALREADY_EXCLUDED_LT_120S"

    with (p28c / "phase28c_sen02_uncertainty.csv").open("r", encoding="utf-8", newline="") as f:
        unc = list(csv.DictReader(f))
    assert len(unc) == 92
    assert all(int(r["valid_replicates"]) + int(r["invalid_replicates"]) == 2000 for r in unc)

    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    live = run_sen02_analysis(p25b_tables, tier_lookup, p27c_est)
    assert [{k: str(v) for k, v in row.items()} for row in live["uncertainty_rows"]] == unc

    # Verify all 20 Phase 28A audited inputs and all 10 Phase 28B SEN_08 outputs remain unmodified
    with (root / "data/analysis/phase28a/phase28a_input_integrity_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            assert hashlib.sha256((root / r["relative_path"]).read_bytes()).hexdigest() == r["sha256"]

    p28b_hashes = {
        "data/analysis/phase28b_sen08/figures/fig_sen08_ecg_mean_median_hr.svg": "ccf6f24561915acbabcdd13cf77b194d2ed6cc3fc59c7ffbedc5e29698f7619e",
        "data/analysis/phase28b_sen08/figures/fig_sen08_ecg_rr_mean_std.svg": "ba37951b101df4f0ba0cc3ac11ea0c35f1796d9e75bb42e361a23d14c81db169",
        "data/analysis/phase28b_sen08/figures/fig_sen08_emg_median_freq_hz.svg": "67f67f85094bf32811e4dc9968899acba7120a760bb514287f91f74964d0acbd",
        "data/analysis/phase28b_sen08/phase28b_sen08_available_case_summary.csv": "530142de7621c7403f3d4877c62fec948c4e969b1f3a1fa03f7ebf270975ee31",
        "data/analysis/phase28b_sen08/phase28b_sen08_balanced_subset_summary.csv": "c2f51417e906a9234bb66a85b0090e49d3604dfe2031ce985f68d51477251c3f",
        "data/analysis/phase28b_sen08/phase28b_sen08_comparison.csv": "6ba8b11f45420731b110f446752336b51170852a6410dc32ab7a9af03c432240",
        "data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt": "0b4cbebc94cbaaf1b39867f648093594cb33b67319e902d8f3d5831ecfeaa906",
        "data/analysis/phase28b_sen08/phase28b_sen08_participant_attrition.csv": "8267cb4cedafd14ac076fcb92eae6fd04fbf036d10eda8193adec683b6565274",
        "data/analysis/phase28b_sen08/phase28b_sen08_uncertainty.csv": "f59f0fe693547b34f339be2114196b73cfb41a0fa09b06a513dcf024a8bdd01d",
        "data/analysis/phase28b_sen08/phase28b_sen08_validation_report.txt": "1107e61f7822779c0ff00573733bcd9e67dac4a22e59465b089c7e23722eb2ba",
    }
    for rel, expected_sha in p28b_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28d_sen03_outputs_and_guardrails():
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen03_sensitivity import EXPECTED_TRUNCATED_EVENTS, run_sen03_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    p28d = root / "data" / "analysis" / "phase28d_sen03"
    req_files = [
        "phase28d_sen03_five_bin_summary.csv",
        "phase28d_sen03_slope_summary.csv",
        "phase28d_sen03_statistical_return_summary.csv",
        "phase28d_sen03_comparison.csv",
        "phase28d_sen03_participant_attrition.csv",
        "phase28d_sen03_uncertainty.csv",
        "phase28d_sen03_methodology_report.txt",
        "phase28d_sen03_validation_report.txt",
    ]
    for fn in req_files:
        assert (p28d / fn).is_file(), f"Missing Phase 28D SEN_03 file: {fn}"

    svg_names = [
        "fig_sen03_eeg.svg",
        "fig_sen03_ecg.svg",
        "fig_sen03_emg.svg",
        "fig_sen03_acc_neck.svg",
        "fig_sen03_acc_chest.svg",
    ]
    for sfn in svg_names:
        sp = p28d / "figures" / sfn
        assert sp.is_file()
        txt = sp.read_text(encoding="utf-8")
        assert "<svg" in txt and "</svg>" in txt
        assert not ("EEG_" in txt and "ECG_" in txt)
        assert not ("EMG_" in txt and "ACC_" in txt)

    with (p28d / "phase28d_sen03_five_bin_summary.csv").open("r", encoding="utf-8", newline="") as f:
        five_bin = list(csv.DictReader(f))
    with (p28d / "phase28d_sen03_slope_summary.csv").open("r", encoding="utf-8", newline="") as f:
        slopes = list(csv.DictReader(f))
    with (p28d / "phase28d_sen03_statistical_return_summary.csv").open("r", encoding="utf-8", newline="") as f:
        returns = list(csv.DictReader(f))
    with (p28d / "phase28d_sen03_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comp = list(csv.DictReader(f))
    with (p28d / "phase28d_sen03_participant_attrition.csv").open("r", encoding="utf-8", newline="") as f:
        attr = list(csv.DictReader(f))
    with (p28d / "phase28d_sen03_uncertainty.csv").open("r", encoding="utf-8", newline="") as f:
        unc = list(csv.DictReader(f))

    assert len(five_bin) == 115
    assert len(slopes) == 23
    assert len(returns) == 46
    assert len(comp) == 161
    assert len(attr) == 37
    assert len(unc) == 276

    assert all(r["matches_phase27b_and_27c"] == "True" for r in five_bin)
    assert all(r["matches_phase27b_and_27c"] == "True" for r in slopes)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in comp)
    assert all(r["outcome_tier"].startswith(("TIER_1", "TIER_2", "TIER_3")) for r in comp)

    # Exact 49/55 events and 35/37 participants reconciliation + exact 6 truncated events excluded
    assert sum(int(r["total_events"]) for r in attr) == 55
    assert sum(int(r["complete_300s_events"]) for r in attr) == 49
    assert sum(int(r["excluded_truncated_events"]) for r in attr) == 6
    assert sum(1 for r in attr if r["retained_in_sen03_cohort"] == "True") == 35
    by_pid = {r["participant_id"]: r for r in attr}
    assert by_pid["sub-025"]["sen03_participant_impact"] == "COMPLETE_PARTICIPANT_LOSS_TRUNCATED_SINGLETON"
    assert by_pid["sub-093"]["sen03_participant_impact"] == "COMPLETE_PARTICIPANT_LOSS_TRUNCATED_SINGLETON"
    assert by_pid["sub-125"]["sen03_participant_impact"] == "PARTIAL_EVENT_LOSS_RETAINED_AS_SINGLETON"
    for eid in {e[0] for e in EXPECTED_TRUNCATED_EVENTS}:
        assert any(eid in r["excluded_event_ids"].split(";") for r in attr)

    # Inside COMPLETE_300S_ONLY, truncated censoring must be 0 on every stratum; Cox/KM prohibited
    c3_ret = [r for r in returns if r["analysis_cohort"] == "COMPLETE_300S_ONLY"]
    assert len(c3_ret) == 23
    assert all(int(r["rc_truncated_lt_300s_units"]) == 0 for r in c3_ret)
    assert all(r["clinical_recovery_claim"] == "False" and r["survival_km_or_cox_applied"] == "False" for r in returns)
    assert all(int(r["valid_replicates"]) + int(r["invalid_replicates"]) == 2000 for r in unc)

    # Live replay determinism
    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_slope = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    live = run_sen03_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27c_est)
    assert [{k: str(v) for k, v in row.items()} for row in live["uncertainty_rows"]] == unc

    # Verify all 12 Phase 28C SEN_02 outputs remain unmodified alongside Phase 28A/28B
    p28c_hashes = {
        "data/analysis/phase28c_sen02/figures/fig_sen02_acc_chest.svg": "75ef899912bdc52a1accee70da473a5b902670e21deef483373c640d72b268d5",
        "data/analysis/phase28c_sen02/figures/fig_sen02_acc_neck.svg": "e7ea1458e6cdc53f86fd87ce1a76871b7e68035da7387679d2250524cf0b4f92",
        "data/analysis/phase28c_sen02/figures/fig_sen02_ecg.svg": "3cb3375ea740a49c573fd8661a026769d220e1eb02e53b9f842d43930410d4b5",
        "data/analysis/phase28c_sen02/figures/fig_sen02_eeg.svg": "b204c8376d315ca2793c7639325fa2068c23e47227cd529478ba07e207e34e86",
        "data/analysis/phase28c_sen02/figures/fig_sen02_emg.svg": "511e0e27c33a6c61956d52c26c3639a2f680269dc9ebbb9ae8c9751b08995eca",
        "data/analysis/phase28c_sen02/phase28c_sen02_available_trajectory_summary.csv": "9eb3247f6b43c5c993f4b924f661bfdfb1e8ab7231121bfa45e3802daf607c24",
        "data/analysis/phase28c_sen02/phase28c_sen02_comparison.csv": "c8354bf7d9e3d639875c7bda4704f631ac65be0dea58d46edaba20446d248366",
        "data/analysis/phase28c_sen02/phase28c_sen02_exclusion_summary.csv": "2702fbbf79859cf4f7d58bb139fcefa868f0c5e8bde41fd4df8371ee14a893d9",
        "data/analysis/phase28c_sen02/phase28c_sen02_methodology_report.txt": "e8fabe76b55777e0d870842e5646f09d485a4f20d2238d960576dbdf55d675a2",
        "data/analysis/phase28c_sen02/phase28c_sen02_participant_attrition.csv": "b90d0bf00648b4e0a4a0f2bb6440c0a63483f42c61b9db99f813e0e8de7df8b5",
        "data/analysis/phase28c_sen02/phase28c_sen02_uncertainty.csv": "f0b99b1bceaf9608b947220353f4cddeed38f9455e133be1ca6bdd73a5b423cb",
        "data/analysis/phase28c_sen02/phase28c_sen02_validation_report.txt": "5a5dfdf696d91888dc930c4d385f937690ea2aaf1b36f2aaacdfe3d049e3b070",
    }
    for rel, expected_sha in p28c_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28e_sen04_outputs_and_guardrails():
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen04_sensitivity import EXPECTED_SEVERE_EVENTS, run_sen04_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    p28e = root / "data" / "analysis" / "phase28e_sen04"
    req_files = [
        "phase28e_sen04_early_bin_summary.csv",
        "phase28e_sen04_statistical_return_summary.csv",
        "phase28e_sen04_comparison.csv",
        "phase28e_sen04_participant_attrition.csv",
        "phase28e_sen04_uncertainty.csv",
        "phase28e_sen04_methodology_report.txt",
        "phase28e_sen04_validation_report.txt",
    ]
    for fn in req_files:
        assert (p28e / fn).is_file(), f"Missing Phase 28E SEN_04 file: {fn}"

    svg_names = [
        "fig_sen04_eeg.svg",
        "fig_sen04_ecg.svg",
        "fig_sen04_emg.svg",
        "fig_sen04_acc_neck.svg",
        "fig_sen04_acc_chest.svg",
    ]
    for sfn in svg_names:
        sp = p28e / "figures" / sfn
        assert sp.is_file()
        txt = sp.read_text(encoding="utf-8")
        assert "<svg" in txt and "</svg>" in txt
        assert not ("EEG_" in txt and "ECG_" in txt)
        assert not ("EMG_" in txt and "ACC_" in txt)

    with (p28e / "phase28e_sen04_early_bin_summary.csv").open("r", encoding="utf-8", newline="") as f:
        early = list(csv.DictReader(f))
    with (p28e / "phase28e_sen04_statistical_return_summary.csv").open("r", encoding="utf-8", newline="") as f:
        returns = list(csv.DictReader(f))
    with (p28e / "phase28e_sen04_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comp = list(csv.DictReader(f))
    with (p28e / "phase28e_sen04_participant_attrition.csv").open("r", encoding="utf-8", newline="") as f:
        attr = list(csv.DictReader(f))
    with (p28e / "phase28e_sen04_uncertainty.csv").open("r", encoding="utf-8", newline="") as f:
        unc = list(csv.DictReader(f))

    assert len(early) == 46
    assert len(returns) == 46
    assert len(comp) == 69
    assert len(attr) == 37
    assert len(unc) == 92

    assert sum(1 for r in early if r["phase26_sen04_scope"] == "PRIMARY_SEN04_TIER1_OR_2") == 40
    assert sum(1 for r in early if r["phase26_sen04_scope"] == "DESCRIPTIVE_EXTENSION_TIER3_SPARSE") == 6
    assert all(r["matches_phase27b_and_27c_all"] == "True" for r in early)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in comp)
    assert all(r["outcome_tier"].startswith(("TIER_1", "TIER_2", "TIER_3")) for r in comp)

    # Exact 3 severe <120s events excluded, all 3 late-partial retained, 36/37 participants retained
    assert sum(int(r["total_events"]) for r in attr) == 55
    assert sum(int(r["retained_sen04_events"]) for r in attr) == 52
    assert sum(int(r["excluded_severe_lt120s_events"]) for r in attr) == 3
    assert sum(int(r["retained_late_partial_events_untouched"]) for r in attr) == 3
    assert sum(1 for r in attr if r["retained_in_sen04_cohort"] == "True") == 36
    by_pid = {r["participant_id"]: r for r in attr}
    assert by_pid["sub-093"]["sen04_participant_impact"] == "COMPLETE_PARTICIPANT_LOSS_SINGLETON_LT120S"
    assert by_pid["sub-115"]["sen04_participant_impact"] == "PARTIAL_EVENT_LOSS_RETAINED_MULTI_EVENT"
    assert by_pid["sub-125"]["sen04_participant_impact"] == "PARTIAL_EVENT_LOSS_RETAINED_AS_SINGLETON"
    for lp_pid in ("sub-025", "sub-116", "sub-121"):
        assert by_pid[lp_pid]["sen04_participant_impact"] == "UNAFFECTED_LATE_PARTIAL_RETAINED"
    for eid, _, _ in EXPECTED_SEVERE_EVENTS:
        assert any(r["excluded_event_ids"] == eid for r in attr)

    # Confirmed returns unchanged (746 -> 746), truncated return units drop by exactly 71 (76 -> 5)
    ret_all = [r for r in returns if r["analysis_cohort"] == "ALL_ELIGIBLE"]
    ret_ex = [r for r in returns if r["analysis_cohort"] == "EXCLUDING_SEVERE_LT120S"]
    assert sum(int(r["confirmed_return_units"]) for r in ret_all) == 746
    assert sum(int(r["confirmed_return_units"]) for r in ret_ex) == 746
    assert sum(int(r["rc_truncated_lt_300s_units"]) for r in ret_all) == 76
    assert sum(int(r["rc_truncated_lt_300s_units"]) for r in ret_ex) == 5
    assert all(r["clinical_recovery_claim"] == "False" and r["survival_km_or_cox_applied"] == "False" for r in returns)
    assert all(int(r["valid_replicates"]) + int(r["invalid_replicates"]) == 2000 for r in unc)

    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_est = list(csv.DictReader(f))

    live = run_sen04_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_ret, p27c_est)
    assert [{k: str(v) for k, v in row.items()} for row in live["uncertainty_rows"]] == unc

    # Verify all 13 Phase 28D SEN_03 outputs remain unmodified
    p28d_hashes = {
        "data/analysis/phase28d_sen03/figures/fig_sen03_acc_chest.svg": "0a72d3cac46969232c8fee9a565776aff78852ff3e2e3ddf70c9d0a86c256f8d",
        "data/analysis/phase28d_sen03/figures/fig_sen03_acc_neck.svg": "a46b92ba087d573e597a01bb724e96b66deacb2e7d5b9051a5acd737e2040aac",
        "data/analysis/phase28d_sen03/figures/fig_sen03_ecg.svg": "b6825b2e171eb2309bfbc77167464ab8cad95fdfdacfc9e229b6d836df49fcb7",
        "data/analysis/phase28d_sen03/figures/fig_sen03_eeg.svg": "1085208208ca45ccb54ebe7302ea6edf72613a4ec7ef76ba05d6e879356be390",
        "data/analysis/phase28d_sen03/figures/fig_sen03_emg.svg": "6787ed1e2be2dfdf7819e8007d627cbbd6d91e916ca2a9634364c58d49f39cd3",
        "data/analysis/phase28d_sen03/phase28d_sen03_comparison.csv": "621ac407f5e66209151cf6a7d6da266d4ecbbae70172a63a73eb07708bf14b3a",
        "data/analysis/phase28d_sen03/phase28d_sen03_five_bin_summary.csv": "49fe8d33b7d815afb1615932374d130fa4264a9f76251c4d8878386ee181c079",
        "data/analysis/phase28d_sen03/phase28d_sen03_methodology_report.txt": "0a82d9edc40f12a8b950ecdc088939672b5c1c6414cf09da6112b2d4fb267b68",
        "data/analysis/phase28d_sen03/phase28d_sen03_participant_attrition.csv": "93574716e9f541209f9390963d287161198024e49431cfa8700006b887334b0f",
        "data/analysis/phase28d_sen03/phase28d_sen03_slope_summary.csv": "df5512f4737d1c39ecc14c91968401792753ef568676733cc3e9037d647be5c5",
        "data/analysis/phase28d_sen03/phase28d_sen03_statistical_return_summary.csv": "b67d35a449ff34d351ee0efb941f8f78278f447c161244297e4bb3f390a57d34",
        "data/analysis/phase28d_sen03/phase28d_sen03_uncertainty.csv": "65e35f4bf3d07d460f99c8775c39d3ae3caefdd067e8535c03069263fc50a66c",
        "data/analysis/phase28d_sen03/phase28d_sen03_validation_report.txt": "595568264c401be9bc8da55e1480b693bea322441d55b35117b4b0b3705f8b5c",
    }
    for rel, expected_sha in p28d_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28f_sen05_outputs_and_guardrails():
    import hashlib
    from collections import Counter
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.hypothesis_eval import _compute_sen05_weight_comparison
    from src.analysis.sen05_sensitivity import run_sen05_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    p28f = root / "data" / "analysis" / "phase28f_sen05"
    req_files = [
        "phase28f_sen05_participant_weighted_summary.csv",
        "phase28f_sen05_event_unweighted_summary.csv",
        "phase28f_sen05_weighting_comparison.csv",
        "phase28f_sen05_participant_event_distribution.csv",
        "phase28f_sen05_methodology_report.txt",
        "phase28f_sen05_validation_report.txt",
    ]
    for fn in req_files:
        assert (p28f / fn).is_file(), f"Missing Phase 28F SEN_05 file: {fn}"
    # Guardrail: no unauthorized uncertainty CSV for DESCRIPTIVE_ONLY SEN_05
    assert not any("uncertainty" in p.name for p in p28f.rglob("*") if p.is_file())

    svg_names = [
        "fig_sen05_eeg.svg",
        "fig_sen05_ecg.svg",
        "fig_sen05_emg.svg",
        "fig_sen05_acc_neck.svg",
        "fig_sen05_acc_chest.svg",
    ]
    for sfn in svg_names:
        sp = p28f / "figures" / sfn
        assert sp.is_file()
        txt = sp.read_text(encoding="utf-8")
        assert "<svg" in txt and "</svg>" in txt
        assert not ("EEG_" in txt and "ECG_" in txt)
        assert not ("EMG_" in txt and "ACC_" in txt)

    with (p28f / "phase28f_sen05_participant_weighted_summary.csv").open("r", encoding="utf-8", newline="") as f:
        pw = list(csv.DictReader(f))
    with (p28f / "phase28f_sen05_event_unweighted_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ew = list(csv.DictReader(f))
    with (p28f / "phase28f_sen05_weighting_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comp = list(csv.DictReader(f))
    with (p28f / "phase28f_sen05_participant_event_distribution.csv").open("r", encoding="utf-8", newline="") as f:
        dist = list(csv.DictReader(f))

    assert len(pw) == 161
    assert len(ew) == 161
    assert len(comp) == 161
    assert len(dist) == 37

    # Both weighting schemes must use identical underlying observations; EEG channels collapsed intra-event
    for pr, er, cr in zip(pw, ew, comp):
        assert pr["eligible_units"] == er["eligible_units"] == cr["eligible_units"]
        assert pr["eligible_events"] == er["eligible_events"] == cr["eligible_events"]
        assert pr["eligible_participants"] == er["eligible_participants"] == cr["eligible_participants"]
        assert cr["verified_against_phase27b_and_27d"] == "True"
        assert cr["cross_device_sync_status"] == "UNVERIFIED"
        assert cr["outcome_tier"].startswith(("TIER_1", "TIER_2", "TIER_3"))
        if cr["modality_device_stratum"] == "eeg":
            assert int(cr["eligible_events"]) <= 55

    # Verify exact cluster distribution: 27x1, 7x2, 1x3 (sub-121), 1x5 (sub-116), 1x6 (sub-115)
    assert sum(int(r["total_events"]) for r in dist) == 55
    assert dict(Counter(int(r["total_events"]) for r in dist)) == {1: 27, 2: 7, 3: 1, 5: 1, 6: 1}
    top3 = [r for r in dist if r["is_top3_high_event_participant"] == "True"]
    assert {r["participant_id"]: int(r["total_events"]) for r in top3} == {"sub-115": 6, "sub-116": 5, "sub-121": 3}

    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_slope_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_slope = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_by_key = {(r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r for r in csv.DictReader(f)}
    p27d_spot = _compute_sen05_weight_comparison(p25b_tables, p27c_by_key)

    live = run_sen05_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_slope, p27b_ret, p27d_spot)
    assert [{k: str(v) for k, v in row.items()} for row in live["comparison_rows"]] == comp

    # Verify all 12 Phase 28E SEN_04 outputs remain unmodified
    p28e_hashes = {
        "data/analysis/phase28e_sen04/figures/fig_sen04_acc_chest.svg": "284d268cbbf290ed23e379993093b3e52188f19b3e21f8595c02c376f8ea5ef6",
        "data/analysis/phase28e_sen04/figures/fig_sen04_acc_neck.svg": "6088d987d06adea918384f3284b7e87f5e85c0048b24f82f8a5f83f242ea1d05",
        "data/analysis/phase28e_sen04/figures/fig_sen04_ecg.svg": "0752dcbe10252ce02e92fdd8ff73b443cfd30886f1e16f4aa6d01518259a1e56",
        "data/analysis/phase28e_sen04/figures/fig_sen04_eeg.svg": "8b1b5b56263ee2700e5713707910e402bf7214bbc142b0cf9108cb410af857cb",
        "data/analysis/phase28e_sen04/figures/fig_sen04_emg.svg": "2d1d0de0e6b3f9e79a3320f077c0a439f435b88e0364299c0efe30b3fc254559",
        "data/analysis/phase28e_sen04/phase28e_sen04_comparison.csv": "7107faee21e4a749734dd750a55553fbef17c5cdb384096a92abb1b198052359",
        "data/analysis/phase28e_sen04/phase28e_sen04_early_bin_summary.csv": "fb5d33789869db9b738402ed10b9237997c85667c29933be0c689d2c7032e105",
        "data/analysis/phase28e_sen04/phase28e_sen04_methodology_report.txt": "c605e45e89f1df4938de1fa73258aa78054366ceda7ffbbd30eb1a0dc16f6703",
        "data/analysis/phase28e_sen04/phase28e_sen04_participant_attrition.csv": "1e38a0a3184d64f31b66d74c20022bcdbfa60947c49350bba6591715ff16010d",
        "data/analysis/phase28e_sen04/phase28e_sen04_statistical_return_summary.csv": "b19ce9cbcbf1378f625ee2b3b2038c8151a7427dcd053597bd54103f9661864c",
        "data/analysis/phase28e_sen04/phase28e_sen04_uncertainty.csv": "830eba8f37bf16eebb228245e0c04e1b64b0e041605eb52b6063f1a93e8c273b",
        "data/analysis/phase28e_sen04/phase28e_sen04_validation_report.txt": "d34c68a8a153d7dd7f3cbaa73a86c6cefe7efcd5d832491cd8ab506c7c678df8",
    }
    for rel, expected_sha in p28e_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28g_sen06_outputs_and_guardrails() -> None:
    """Verify Phase 28G SEN_06 outputs, strict unpooled montages, Tier-4 exclusion, and Phase 28F SHA-256 preservation."""
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen06_sensitivity import run_sen06_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "data" / "analysis" / "phase28g_sen06"
    req_files = [
        out / "phase28g_sen06_channel_summary.csv",
        out / "phase28g_sen06_matched_pair_comparison.csv",
        out / "phase28g_sen06_return_and_slope_discordance.csv",
        out / "phase28g_sen06_channel_availability_and_attrition.csv",
        out / "phase28g_sen06_methodology_report.txt",
        out / "phase28g_sen06_validation_report.txt",
        out / "figures" / "fig_sen06_eeg_channel_trajectories.svg",
        out / "figures" / "fig_sen06_eeg_matched_pairs_and_discordance.svg",
    ]
    for p in req_files:
        assert p.is_file(), f"Missing Phase 28G deliverable: {p}"

    with (out / "phase28g_sen06_channel_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ch_sum = list(csv.DictReader(f))
    with (out / "phase28g_sen06_matched_pair_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        matched = list(csv.DictReader(f))
    with (out / "phase28g_sen06_return_and_slope_discordance.csv").open("r", encoding="utf-8", newline="") as f:
        disc = list(csv.DictReader(f))
    with (out / "phase28g_sen06_channel_availability_and_attrition.csv").open("r", encoding="utf-8", newline="") as f:
        avail = list(csv.DictReader(f))

    # Row counts and active/excluded scope enforcement
    assert len(ch_sum) == 140
    assert len(matched) == 90
    assert len(disc) == 20
    assert len(avail) == 19

    # Zero p-values/q-values/hypothesis-test columns or Cox/KM artifacts
    for rows in (ch_sum, matched, disc, avail):
        cols = set(rows[0].keys())
        assert not (cols & {"p_value", "q_value", "bh_q_value", "cox_hr", "km_estimate"})
        assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in rows)

    # Tier-4 EEG strata strictly excluded / NaN
    t4 = [r for r in avail if r["inclusion_status"] == "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN"]
    assert len(t4) == 4
    assert {r["source_feature"] for r in t4} == {
        "EEG_HJORTH_ACTIVITY",
        "EEG_HJORTH_MOBILITY",
        "EEG_AMP_IQR_UV",
        "EEG_LOW_VOLT_PGES_PROXY",
    }
    assert all(r["baseline_eligible_events"] == "0" for r in t4)

    # Small-cluster warning checks on BTEleft SD and BTEright SD (Np < 25) vs CROSStop SD (Np >= 25)
    for r in ch_sum:
        if r["analysis_scope"] in {"SEN06_CH_BTEleft_SD", "SEN06_CH_BTEright_SD"}:
            assert r["small_cluster_warning_np_lt_25"] == "True"
            if r["window_or_descriptor"] != "confirmed_return_pct":
                assert r["p27c_bootstrap_ci_status"] == "VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN"
        elif r["analysis_scope"] == "SEN06_CH_CROSStop_SD":
            assert r["small_cluster_warning_np_lt_25"] == "False"
            if r["window_or_descriptor"] != "confirmed_return_pct":
                assert r["p27c_bootstrap_ci_status"] == "VALID"

    # Homogeneous pair partition (28 + 16 + 11 = 55) & exact EEG_REL_DELTA 25/55 discordant return
    delta_sum = [r for r in disc if r["source_feature"] == "EEG_REL_DELTA" and r["axis_configuration"] == "ALL_55_EVENTS_SUM_BY_CONCORDANCE_CLASS"][0]
    assert delta_sum["n_events_total"] == "55"
    assert delta_sum["n_both_baseline_eligible"] == "53"
    assert delta_sum["n_concordant_confirmed_return"] == "13"
    assert delta_sum["n_discordant_single_channel_return"] == "25"
    assert delta_sum["n_concordant_right_censored"] == "15"
    assert delta_sum["n_one_channel_baseline_ineligible"] == "2"

    # SVGs valid and standalone
    for svg_p in (
        out / "figures" / "fig_sen06_eeg_channel_trajectories.svg",
        out / "figures" / "fig_sen06_eeg_matched_pairs_and_discordance.svg",
    ):
        txt = svg_p.read_text(encoding="utf-8")
        assert txt.startswith("<svg ") and txt.rstrip().endswith("</svg>")

    # Replay check against live runner
    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27b/phase27b_cohort_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_cohort = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_boot = list(csv.DictReader(f))

    live = run_sen06_analysis(p25b_tables, tier_lookup, p27b_cohort, p27b_ret, p27c_boot)
    assert [{k: str(v) for k, v in row.items()} for row in live["channel_summary_rows"]] == ch_sum
    assert [{k: str(v) for k, v in row.items()} for row in live["matched_pair_rows"]] == matched
    assert [{k: str(v) for k, v in row.items()} for row in live["discordance_rows"]] == disc

    # Verify all 11 Phase 28F SEN_05 outputs remain unmodified
    p28f_hashes = {
        "data/analysis/phase28f_sen05/figures/fig_sen05_acc_chest.svg": "3c8d8e347902a413d61bb99906c837542ea151e509df385146ecd9fc28cbdb0d",
        "data/analysis/phase28f_sen05/figures/fig_sen05_acc_neck.svg": "062bcd1fea594fc65735b30b7f7ae574cf00d64262ef390fc00161b4eb2f82b8",
        "data/analysis/phase28f_sen05/figures/fig_sen05_ecg.svg": "70914d73e80e3a89b13fb70570ef67bf1710708e8e01c85de28e3282c2b959fa",
        "data/analysis/phase28f_sen05/figures/fig_sen05_eeg.svg": "97370c5dc37777030c19f5ed780faf4b658ba06a6fffc89cf25f2285cf83c62f",
        "data/analysis/phase28f_sen05/figures/fig_sen05_emg.svg": "b07f13f2dde8af9d4d436ac5b788f9b84e05562e93a78df9f45a9a15413583b5",
        "data/analysis/phase28f_sen05/phase28f_sen05_event_unweighted_summary.csv": "93b591274836854ae0c2f426599d529e92fe72720c407370c4c28216367e2f4c",
        "data/analysis/phase28f_sen05/phase28f_sen05_methodology_report.txt": "04a026e96e7dcc5bdfb5212d75889818c81046d57eb0c2cb786e84701dc3f3be",
        "data/analysis/phase28f_sen05/phase28f_sen05_participant_event_distribution.csv": "256adf6f96bbd861f6e25cdd11016ea187bd0beee4dfda2f042e35e51e7327fa",
        "data/analysis/phase28f_sen05/phase28f_sen05_participant_weighted_summary.csv": "31a96a3e24e1a40dde044646ece41fa3663fecd1c0f5024e3d4ccad073ad93a7",
        "data/analysis/phase28f_sen05/phase28f_sen05_validation_report.txt": "40895338a09bab4aaad98f93422833a41565496d9f4f4563188fc658675a2a44",
        "data/analysis/phase28f_sen05/phase28f_sen05_weighting_comparison.csv": "419a15061e905137b42858827e68ed613021c1effed7a0de954bf1b0cf4b25fe",
    }
    for rel, expected_sha in p28f_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28h_sen07_outputs_and_guardrails() -> None:
    """Verify Phase 28H SEN_07 outputs, independent Neck/Chest ACC, K3/K2 counts, GYR/VM2 exclusions, and Phase 28G hashes."""
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen07_sensitivity import run_sen07_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "data" / "analysis" / "phase28h_sen07"
    req_files = [
        out / "phase28h_sen07_trajectory_comparison.csv",
        out / "phase28h_sen07_return_comparison.csv",
        out / "phase28h_sen07_axis_attrition_and_k2_runs.csv",
        out / "phase28h_sen07_methodology_report.txt",
        out / "phase28h_sen07_validation_report.txt",
        out / "figures" / "fig_sen07_acc_neck_k3_vs_k3k2.svg",
        out / "figures" / "fig_sen07_acc_chest_k3_vs_k3k2.svg",
    ]
    for p in req_files:
        assert p.is_file(), f"Missing Phase 28H deliverable: {p}"

    with (out / "phase28h_sen07_trajectory_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        traj = list(csv.DictReader(f))
    with (out / "phase28h_sen07_return_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        ret = list(csv.DictReader(f))
    with (out / "phase28h_sen07_axis_attrition_and_k2_runs.csv").open("r", encoding="utf-8", newline="") as f:
        att = list(csv.DictReader(f))

    assert len(traj) == 12
    assert len(ret) == 4
    assert len(att) == 21
    assert {r["modality_device_stratum"] for r in traj} == {"acc_neck", "acc_chest"}

    for rows in (traj, ret, att):
        cols = set(rows[0].keys())
        assert not (cols & {"p_value", "q_value", "bh_q_value", "cox_hr", "km_estimate"})
        assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in rows)

    # Exact K3 vs K3+K2 baseline counts on returns
    ret_idx = {(r["modality_device_stratum"], r["analysis_cohort"]): r for r in ret}
    assert ret_idx[("acc_neck", "K3_PLUS_K2")]["baseline_eligible_events"] == "52"
    assert ret_idx[("acc_neck", "K3_ONLY")]["baseline_eligible_events"] == "47"
    assert ret_idx[("acc_chest", "K3_PLUS_K2")]["baseline_eligible_events"] == "48"
    assert ret_idx[("acc_chest", "K3_ONLY")]["baseline_eligible_events"] == "45"
    assert all(r["survival_km_or_cox_applied"] == "False" and r["clinical_recovery_claim"] == "False" for r in ret)

    # Verify GYR exclusion & VM2 isolation rows
    gyr_rows = [r for r in att if r["record_type"] == "EXCLUDED_TIER4_AUDIT"]
    assert len(gyr_rows) == 1 and gyr_rows[0]["baseline_eligible"] == "0/279"
    vm2_rows = [r for r in att if r["record_type"] == "ISOLATED_STRATUM_AUDIT"]
    assert len(vm2_rows) == 2

    # Standalone SVGs valid
    for svg_p in (
        out / "figures" / "fig_sen07_acc_neck_k3_vs_k3k2.svg",
        out / "figures" / "fig_sen07_acc_chest_k3_vs_k3k2.svg",
    ):
        txt = svg_p.read_text(encoding="utf-8")
        assert txt.startswith("<svg ") and txt.rstrip().endswith("</svg>")

    # Replay match
    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    with (root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_traj = list(csv.DictReader(f))
    with (root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv").open("r", encoding="utf-8", newline="") as f:
        p27b_ret = list(csv.DictReader(f))
    with (root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv").open("r", encoding="utf-8", newline="") as f:
        p27c_boot = list(csv.DictReader(f))

    live = run_sen07_analysis(p25b_tables, tier_lookup, p27b_traj, p27b_ret, p27c_boot)
    assert [{k: str(v) for k, v in row.items()} for row in live["trajectory_comparison_rows"]] == traj
    assert [{k: str(v) for k, v in row.items()} for row in live["return_comparison_rows"]] == ret

    # Verify all 8 Phase 28G SEN_06 files + 201 raw EDFs remain untouched
    assert len(list((root / "data" / "raw").rglob("*.edf"))) == 201
    p28g_hashes = {
        "data/analysis/phase28g_sen06/figures/fig_sen06_eeg_channel_trajectories.svg": "11a9a883f50e3b9dcbb7e8cd00380548d5f38fdf6618498b93b8c9f2cccf0e54",
        "data/analysis/phase28g_sen06/figures/fig_sen06_eeg_matched_pairs_and_discordance.svg": "d1c07046c06ed1162b5215d55e33386911fcbec5e79cc57b963ac0096dfefe26",
        "data/analysis/phase28g_sen06/phase28g_sen06_channel_availability_and_attrition.csv": "573a6d69ff47e2e5f067e98ad669b3f91511699dbbf9de2deddfa91011ae7850",
        "data/analysis/phase28g_sen06/phase28g_sen06_channel_summary.csv": "03cf82c127a26c5f8091cac75e649765916ae4c07e0941b6d2a12f8b922a3353",
        "data/analysis/phase28g_sen06/phase28g_sen06_matched_pair_comparison.csv": "c5fe2b2a94c9751a63a1114b90094ff73f907a2541d313e2541f63a44745f0e8",
        "data/analysis/phase28g_sen06/phase28g_sen06_methodology_report.txt": "8af21703e501d928d9f1657b523480c1125ea49e83051cd7b5d59623e8afd5b4",
        "data/analysis/phase28g_sen06/phase28g_sen06_return_and_slope_discordance.csv": "f2a305033b3c70f40b78533c279b2edddd0ebc77212d5a793dcc49aaa5853514",
        "data/analysis/phase28g_sen06/phase28g_sen06_validation_report.txt": "83fe076229db9936e3d0b0e7fb993e648e9561e7e1e44ab10af8e6aa2989eef8",
    }
    for rel, expected_sha in p28g_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28i_sen01_outputs_and_guardrails() -> None:
    """Verify Phase 28I SEN_01 Z_delta outputs, Phase 28A counts, ACC/Tier-4 rules, and Phase 28H hashes."""
    import hashlib
    from src.analysis.descriptive_stats import load_phase25b_tables
    from src.analysis.sen01_sensitivity import run_sen01_analysis

    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "data" / "analysis" / "phase28i_sen01"
    req_files = [
        out / "phase28i_sen01_zdelta_comparison.csv",
        out / "phase28i_sen01_baseline_flooring_audit.csv",
        out / "phase28i_sen01_methodology_report.txt",
        out / "phase28i_sen01_validation_report.txt",
        out / "figures" / "fig_sen01_eeg_zdelta.svg",
        out / "figures" / "fig_sen01_ecg_zdelta.svg",
        out / "figures" / "fig_sen01_emg_zdelta.svg",
    ]
    for p in req_files:
        assert p.is_file(), f"Missing Phase 28I deliverable: {p}"

    with (out / "phase28i_sen01_zdelta_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comp = list(csv.DictReader(f))
    with (out / "phase28i_sen01_baseline_flooring_audit.csv").open("r", encoding="utf-8", newline="") as f:
        audit = list(csv.DictReader(f))

    assert len(comp) == 65  # 13 active EEG/ECG/EMG strata x 5 bins
    assert len(audit) == 31  # all 31 frozen Phase 25B candidate strata
    assert not ({r["modality_device_stratum"] for r in comp} & {"acc_neck", "acc_chest", "mov_gyr"})

    for rows in (comp, audit):
        cols = set(rows[0].keys())
        assert not (cols & {"p_value", "q_value", "bh_q_value", "cox_hr", "km_estimate"})
        assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in rows)

    assert all(r["scale_evaluated"] == "z_delta_sensitivity_ONLY" and r["primary_delta_scale_preserved"] == "True" for r in comp)
    assert all(r["delta_abs_or_log10_altered"] == "False" for r in audit)

    # Phase 28A exact unit counts
    w1_comp = [r for r in comp if r["bin_name"] == "post_000_030"]
    assert sum(int(r["full_contributing_units"]) for r in w1_comp if r["modality_device_stratum"] == "eeg") == 524
    assert sum(int(r["full_contributing_units"]) for r in w1_comp if r["modality_device_stratum"] == "ecg") == 58
    assert sum(int(r["full_contributing_units"]) for r in w1_comp if r["modality_device_stratum"] == "emg") == 253

    t4 = [r for r in audit if r["sen01_role"] == "EXCLUDED_TIER4_PRESERVE_NAN"]
    assert len(t4) == 8 and all(r["baseline_eligible_units"] == "0" for r in t4)
    acc_aud = [r for r in audit if r["sen01_role"] == "NA_EXCLUDED_ACC_LOW_VAR_FLOORED"]
    assert len(acc_aud) == 10

    # Standalone SVGs valid
    for mod in ("eeg", "ecg", "emg"):
        txt = (out / "figures" / f"fig_sen01_{mod}_zdelta.svg").read_text(encoding="utf-8")
        assert txt.startswith("<svg ") and txt.rstrip().endswith("</svg>")

    # Live replay match
    p25b_tables = load_phase25b_tables(root)
    with (root / "data/analysis/phase26/phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}
    live = run_sen01_analysis(p25b_tables, tier_lookup)
    assert [{k: str(v) for k, v in row.items()} for row in live["zdelta_comparison_rows"]] == comp
    assert [{k: str(v) for k, v in row.items()} for row in live["audit_rows"]] == audit

    # Verify all 7 Phase 28H SEN_07 outputs + 201 raw EDFs remain unmodified
    assert len(list((root / "data" / "raw").rglob("*.edf"))) == 201
    p28h_hashes = {
        "data/analysis/phase28h_sen07/figures/fig_sen07_acc_chest_k3_vs_k3k2.svg": "3b4f4814f1948086e6fe559c63bb2836516b9615be1bb1a0a4723005ccb29f12",
        "data/analysis/phase28h_sen07/figures/fig_sen07_acc_neck_k3_vs_k3k2.svg": "fc277e091b5b068ac609dbf4e868297ba8cca817cf0d3541dda71ebc01b665c2",
        "data/analysis/phase28h_sen07/phase28h_sen07_axis_attrition_and_k2_runs.csv": "bebb66509042104d9cd1f728d74b5a8df6c91dbdf7c2f6a08e4c58fd6fe7fc8e",
        "data/analysis/phase28h_sen07/phase28h_sen07_methodology_report.txt": "eb70b09180696cb0c7b9bf6653a2c0e4c8664e692bf7b0ca615ab00d789ebad7",
        "data/analysis/phase28h_sen07/phase28h_sen07_return_comparison.csv": "fa2ad5d2e839f69ce273172502bb3af1128face135c8c398e06bcc7bb4bad935",
        "data/analysis/phase28h_sen07/phase28h_sen07_trajectory_comparison.csv": "969f4bcd585ec1b7e814e92d782f185032f01836f0bf8888751a0b00f5d28ad2",
        "data/analysis/phase28h_sen07/phase28h_sen07_validation_report.txt": "a73c6526ca59a518a53e1b411f5c27add347503e6d29ca9ec5e8d014c95f6196",
    }
    for rel, expected_sha in p28h_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha


def test_phase28j_closure_audit_and_p28i_hashes() -> None:
    """Verify Phase 28J closure deliverables, 8/8 SEN closure matrix, 422-file integrity manifest, and Phase 28I hashes."""
    import hashlib
    from src.analysis.sen_closure_audit import run_phase28j_closure_audit

    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "data" / "analysis" / "phase28j_closure"
    req_files = [
        out / "phase28j_sensitivity_closure_matrix.csv",
        out / "phase28j_deliverable_inventory.csv",
        out / "phase28j_upstream_integrity_manifest.csv",
        out / "phase28j_statistical_governance_audit.csv",
        out / "phase28j_final_closure_report.txt",
        out / "phase28j_validation_report.txt",
    ]
    for p in req_files:
        assert p.is_file(), f"Missing Phase 28J closure deliverable: {p}"

    with (out / "phase28j_sensitivity_closure_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        matrix = list(csv.DictReader(f))
    with (out / "phase28j_deliverable_inventory.csv").open("r", encoding="utf-8", newline="") as f:
        deliv = list(csv.DictReader(f))
    with (out / "phase28j_upstream_integrity_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    with (out / "phase28j_statistical_governance_audit.csv").open("r", encoding="utf-8", newline="") as f:
        gov = list(csv.DictReader(f))

    assert len(matrix) == 8
    assert all(r["closure_eligibility"] == "ELIGIBLE_FOR_CLOSURE" for r in matrix)
    sen01_row = [r for r in matrix if r["sensitivity_id"] == "SEN_01"][0]
    assert sen01_row["independent_review_status"] == "APPROVED_WITH_INTERPRETATION_RESTRICTIONS"
    assert "cohort-composition sensitivity" in sen01_row["restriction_or_audit_note"]

    assert len(deliv) == 85
    assert all(r["readable_and_valid"] == "True" and r["authorized_expected_file"] == "True" for r in deliv)

    assert len(manifest) == 422
    assert all(r["verification_status"] != "HASH_MISMATCH_FAIL" for r in manifest)
    assert sum(1 for r in manifest if r["file_category"] == "RAW_EDF_SOURCE") == 201

    assert len(gov) == 11
    assert all(
        r["cross_device_sync_status"] == "UNVERIFIED"
        and r["zero_unregistered_tests_p_fdr_survival"] == "PASS"
        and r["phase27b_primary_estimates_untouched"] == "PASS"
        for r in gov
    )

    # Verify all 7 Phase 28I SEN_01 outputs remain unmodified
    p28i_hashes = {
        "data/analysis/phase28i_sen01/figures/fig_sen01_ecg_zdelta.svg": "3ec0ba8fc054d09628f21bb7daf3818aceed87fb207b2f16e01ae042bb121d0a",
        "data/analysis/phase28i_sen01/figures/fig_sen01_eeg_zdelta.svg": "10ec20080d356be150ff20de281a9cd7bba6c1f76f0bd1d87868c3be373fbda7",
        "data/analysis/phase28i_sen01/figures/fig_sen01_emg_zdelta.svg": "2e441bdb5d3c5487196bb90a298f0c4479c5dfdb003a30a4d55b0cd701d738ad",
        "data/analysis/phase28i_sen01/phase28i_sen01_baseline_flooring_audit.csv": "fcceed3aebed5f800466f364b71849c115285bd6cf04ad844ae7557f256968e7",
        "data/analysis/phase28i_sen01/phase28i_sen01_methodology_report.txt": "c745d9f54d24135945cdb9248392c886f3f44d5546fb10457b2d703931311850",
        "data/analysis/phase28i_sen01/phase28i_sen01_validation_report.txt": "82894d02b56d08b4aa99ae8704015dbe0969911a2b018817603234e00ca2e689",
        "data/analysis/phase28i_sen01/phase28i_sen01_zdelta_comparison.csv": "de8f9b4e00a235810b8efa22f79795bb9f0baf957ea0d545c6ee2ab7bdce89e3",
    }
    for rel, expected_sha in p28i_hashes.items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == expected_sha

    live = run_phase28j_closure_audit(root)
    assert [{k: str(v) for k, v in row.items()} for row in live["closure_matrix_rows"]] == matrix
    assert [{k: str(v) for k, v in row.items()} for row in live["governance_audit_rows"]] == gov


def test_phase29a_synthesis_outputs_and_guardrails() -> None:
    import csv
    import hashlib
    from pathlib import Path
    from src.analysis.evidence_synthesis import run_phase29a_synthesis

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "analysis" / "phase29a_synthesis"
    expected_files = {
        "phase29a_cohort_summary.csv",
        "phase29a_modality_findings.csv",
        "phase29a_primary_estimates.csv",
        "phase29a_trajectory_findings.csv",
        "phase29a_sensitivity_synthesis.csv",
        "phase29a_limitations_register.csv",
        "phase29a_scientific_claim_register.csv",
        "phase29a_source_traceability.csv",
        "phase29a_evidence_synthesis_report.txt",
        "phase29a_validation_report.txt",
    }
    actual_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files

    def _read_csv(name: str) -> list[dict[str, str]]:
        with (out_dir / name).open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    cohort_rows = _read_csv("phase29a_cohort_summary.csv")
    modality_rows = _read_csv("phase29a_modality_findings.csv")
    primary_rows = _read_csv("phase29a_primary_estimates.csv")
    traj_rows = _read_csv("phase29a_trajectory_findings.csv")
    sen_rows = _read_csv("phase29a_sensitivity_synthesis.csv")
    lim_rows = _read_csv("phase29a_limitations_register.csv")
    claim_rows = _read_csv("phase29a_scientific_claim_register.csv")
    trace_rows = _read_csv("phase29a_source_traceability.csv")

    assert len(cohort_rows) == 16
    assert len(modality_rows) == 6
    assert len(primary_rows) == 186
    assert len(traj_rows) == 32
    assert len(sen_rows) == 8
    assert len(lim_rows) == 15
    assert len(claim_rows) == 14
    assert len(trace_rows) == 32

    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in primary_rows)
    agg = next(r for r in traj_rows if r["row_scope"] == "COHORT_AGGREGATE_PARTITION")
    assert agg["evaluated_units"] == "2369"
    assert agg["baseline_eligible_units"] == "1289"
    assert agg["five_bin_trajectories_units"] == "1135"
    assert agg["valid_slopes_units"] == "1193"
    assert agg["confirmed_return_units"] == "746"
    assert agg["right_censored_units_total"] == "543"
    assert all(r["clinical_recovery_claim"] == "False" for r in traj_rows)

    expected_phase28j_hashes = {
        "phase28j_deliverable_inventory.csv": "5d8b16c8859a3bc899f2e06894c91fdf5469ab88c16e480c655ba1cb39fbd330",
        "phase28j_final_closure_report.txt": "613e49489993c51b50923f0dc0055c4e9e6e7d2811c7651f27ad3cd18db7191e",
        "phase28j_sensitivity_closure_matrix.csv": "09d05f8c8840b821373222d2dcf150e8941b22c20e34c477f0cfa05e85767a32",
        "phase28j_statistical_governance_audit.csv": "9439496603ab7b8c4284d800002d46bbc2cb22d21a473e712fce42db7604b1f7",
        "phase28j_upstream_integrity_manifest.csv": "822ae80cc68fb4bf9450049db6ac9de953295bb439435fbb9a9f72d337bb6bab",
        "phase28j_validation_report.txt": "6ef4f174ea2dcbb0ab98f6100e3cbd1e8dfdf8ab9e959bea6c3bd96f8c379247",
    }
    p28j_dir = root / "data" / "analysis" / "phase28j_closure"
    for fname, digest in expected_phase28j_hashes.items():
        with (p28j_dir / fname).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == digest

    edf_files = list((root / "data" / "raw").rglob("*.edf"))
    assert len(edf_files) == 201

    live = run_phase29a_synthesis(root)
    assert len(live["cohort_summary_rows"]) == 16
    assert len(live["modality_findings_rows"]) == 6
    assert len(live["primary_estimates_rows"]) == 186
    assert len(live["trajectory_findings_rows"]) == 32
    assert len(live["sensitivity_synthesis_rows"]) == 8
    assert len(live["limitations_register_rows"]) == 15
    assert len(live["scientific_claim_register_rows"]) == 14
    assert len(live["source_traceability_rows"]) == 32
    assert live["manifest_checked_count"] == 422




