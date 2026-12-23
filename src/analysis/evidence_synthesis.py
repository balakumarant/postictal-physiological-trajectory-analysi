"""Phase 29A — Consolidated Research Findings and Evidence Synthesis Module.

Strictly read-only synthesis consolidating verified Phases 20-28J outputs
into traceable scientific evidence tables without executing new statistics,
bootstrap draws, feature extraction, external literature claims, or modifying
any upstream dataset or Phase 20-28J deliverable.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
from typing import Any

from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _sha256(path: pathlib.Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_phase29a_synthesis(root: pathlib.Path) -> dict[str, Any]:
    """Assemble and cross-verify all Phase 29A evidence synthesis deliverables."""
    # ------------------------------------------------------------------
    # 0) Load & verify authoritative source files directly from disk
    # ------------------------------------------------------------------
    p25b_audit = _read_csv(root / "data/features/phase25b/phase25b_accounting_audit.csv")
    p25b_ev = _read_csv(root / "data/features/phase25b/phase25b_event_trajectory_summary.csv")
    p25b_feat = _read_csv(root / "data/features/phase25b/phase25b_feature_summary.csv")
    p27b_traj = _read_csv(root / "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv")
    p27b_slope = _read_csv(root / "data/analysis/phase27b/phase27b_slope_descriptive_summary.csv")
    p27b_ret = _read_csv(root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv")
    p27b_miss = _read_csv(root / "data/analysis/phase27b/phase27b_missingness_summary.csv")
    p27c_boot = _read_csv(root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv")
    p27d_fdr = _read_csv(root / "data/analysis/phase27d/phase27d_fdr_denominator_sensitivity.csv")
    p27d_hyp = _read_csv(root / "data/analysis/phase27d/phase27d_hypothesis_results.csv")
    p28a_inv = _read_csv(root / "data/analysis/phase28a/phase28a_sensitivity_inventory.csv")
    p28j_mat = _read_csv(root / "data/analysis/phase28j_closure/phase28j_sensitivity_closure_matrix.csv")
    p28j_man = _read_csv(root / "data/analysis/phase28j_closure/phase28j_upstream_integrity_manifest.csv")
    p28g_disc = _read_csv(root / "data/analysis/phase28g_sen06/phase28g_sen06_return_and_slope_discordance.csv")
    p28h_traj = _read_csv(root / "data/analysis/phase28h_sen07/phase28h_sen07_trajectory_comparison.csv")
    p28i_comp = _read_csv(root / "data/analysis/phase28i_sen01/phase28i_sen01_zdelta_comparison.csv")
    p20_ev = _read_csv(root / "data/metadata/phase20_event_eligibility_matrix.csv")
    p20_ch = _read_csv(root / "data/metadata/phase20_channel_eligibility_matrix.csv")
    fbtcs_ev = _read_csv(root / "data/metadata/fbtcs_event_inventory.csv")

    # Verify exact upstream manifest integrity before reading/synthesizing
    if len(p28j_man) != 422:
        raise RuntimeError(f"Expected 422 manifest rows in Phase 28J, got {len(p28j_man)}")
    for mr in p28j_man:
        p = root / mr["relative_path"]
        if not p.is_file() or _sha256(p) != mr["sha256"]:
            raise RuntimeError(f"Protected upstream file modified or missing: {mr['relative_path']}")

    # Recompute exact accounting checks directly from CSVs
    n_events = len(p25b_ev)
    n_runs = len({(r["participant_id"], r["session_id"], r["run_id"]) for r in p25b_ev})
    n_pids = len({r["participant_id"] for r in p25b_ev})
    n_c300 = sum(1 for r in p25b_ev if r["complete_300s_observation"] == "True")
    n_trunc = n_events - n_c300
    n_edfs = sum(1 for r in p28j_man if r["file_category"] == "RAW_EDF_SOURCE")

    sum_eval = sum(int(r["evaluated_event_channel_feature_combinations"]) for r in p25b_audit)
    sum_bl_elig = sum(int(r["eligible_event_channel_feature_combinations"]) for r in p25b_audit)
    sum_5bin = sum(int(r["five_bin_trajectories_units"]) for r in p25b_audit)
    sum_slope = sum(int(r["valid_slopes_units"]) for r in p25b_audit)
    sum_conf = sum(int(r["confirmed_returns_units"]) for r in p25b_audit)
    sum_rc = sum(int(r["right_censored_units_total"]) for r in p25b_audit)
    assert (n_pids, n_events, n_runs, n_edfs, n_c300, n_trunc) == (37, 55, 53, 201, 49, 6)
    assert (sum_eval, sum_bl_elig, sum_5bin, sum_slope, sum_conf, sum_rc) == (2369, 1289, 1135, 1193, 746, 543)

    # ------------------------------------------------------------------
    # 1) phase29a_cohort_summary.csv
    # ------------------------------------------------------------------
    cohort_rows: list[dict[str, Any]] = [
        {"metric_id": "DATASET_NAME", "category": "DATASET", "verified_value": "SeizeIT2 (NEMAR on005873 v1.0.0)", "unit_or_scope": "Repository release", "source_file": "data/metadata/fbtcs_audit_report.txt", "notes": "Metadata-audited full release before FBTCS EDF selection"},
        {"metric_id": "TOTAL_DATASET_PARTICIPANTS", "category": "DATASET", "verified_value": "125", "unit_or_scope": "Participants inspected in on005873", "source_file": "data/metadata/fbtcs_audit_report.txt", "notes": "2,850 *_events.tsv files and 3,660 total annotations across 125 participants; 88 had 0 FBTCS"},
        {"metric_id": "FBTCS_PARTICIPANTS", "category": "COHORT", "verified_value": "37", "unit_or_scope": "Unique participants with >=1 sz_foc_f2b", "source_file": "data/features/phase25b/phase25b_event_trajectory_summary.csv", "notes": "27 size-1 singletons, 7 size-2, sub-121=3, sub-116=5, sub-115=6 (top-3 hold 14/55=25.45% events)"},
        {"metric_id": "FBTCS_EVENTS", "category": "COHORT", "verified_value": str(n_events), "unit_or_scope": "Annotated sz_foc_f2b events", "source_file": "data/metadata/fbtcs_event_inventory.csv", "notes": f"Confirmed across {len(fbtcs_ev)} inventory records; 2 runs contain 2 events each (sub-046/run-01, sub-110/run-08)"},
        {"metric_id": "FBTCS_RECORDING_RUNS", "category": "COHORT", "verified_value": str(n_runs), "unit_or_scope": "Unique participant/session/run recordings", "source_file": "data/metadata/phase20_research_eligibility_report.txt", "notes": "All 53 runs occur in ses-01"},
        {"metric_id": "RAW_EDF_FILES", "category": "COHORT", "verified_value": str(n_edfs), "unit_or_scope": "Raw EDF files (4.4568 GiB / 4,785,429,424 B)", "source_file": "data/metadata/phase23_validation_report.txt", "notes": "All 201 EDF headers declare EDF+C while JSON sidecars declare RecordingType=discontinuous; 0 bytes modified"},
        {"metric_id": "PREPROCESSED_SIGNAL_BUNDLES", "category": "PREPROCESSING", "verified_value": "567", "unit_or_scope": "Phase 23 NPZ/JSON bundles across 53 runs", "source_file": "data/metadata/phase23_validation_report.txt", "notes": "Config phase22c_frozen_v1.0; 759 raw channels (477 PASS, 268 PASS_WITH_MASKS, 6 REVIEW_REQUIRED, 8 EXCLUDED)"},
        {"metric_id": "COMPLETE_300S_POSTICTAL_EVENTS", "category": "OBSERVATION_COVERAGE", "verified_value": str(n_c300), "unit_or_scope": "Events with full 0-300 s postictal window", "source_file": "data/features/phase25b/phase25b_event_trajectory_summary.csv", "notes": "Representing 35/37 unique participants"},
        {"metric_id": "TRUNCATED_RIGHT_CENSORED_EVENTS", "category": "OBSERVATION_COVERAGE", "verified_value": str(n_trunc), "unit_or_scope": "Events truncated <300 s postictally", "source_file": "data/analysis/phase28d_sen03/phase28d_sen03_methodology_report.txt", "notes": "3 severe <120s (sub-115/52 1s, sub-125/37 10s, sub-093/63 49s) + 3 late-partial bin-5 (sub-025/04 277s, sub-116/24 297s, sub-121/80 299s)"},
        {"metric_id": "EEG_AVAILABILITY", "category": "MODALITIES", "verified_value": "53/53 runs (55/55 events, 106/110 SD channel-slots)", "unit_or_scope": "256 Hz behind-the-ear / CROSStop uV", "source_file": "data/metadata/phase20_research_eligibility_report.txt", "notes": "2 channels per event: 28 BTEleft+CROSStop, 16 BTEright+CROSStop, 11 BTEleft+BTEright; 0.5-45 Hz BPF (1-4 Hz primary delta due to -6.02 dB 0.5 Hz skirt)"},
        {"metric_id": "ECG_AVAILABILITY", "category": "MODALITIES", "verified_value": "49/53 runs (51/55 events; 42 baseline-eligible)", "unit_or_scope": "256 Hz single-lead ECG SD uV", "source_file": "data/analysis/phase27b/phase27b_missingness_summary.csv", "notes": "Absent in 4 runs (sub-049/02, sub-054/04, sub-058/02, sub-115/12); 47-51% early postictal QRS rejection leaves Np=20-23 postictally"},
        {"metric_id": "EMG_AVAILABILITY", "category": "MODALITIES", "verified_value": "49/53 runs (51/55 events; 51 baseline-eligible)", "unit_or_scope": "256 Hz surface EMG SD uV", "source_file": "data/analysis/phase27b/phase27b_missingness_summary.csv", "notes": "Absent in same 4 runs; 3,544 HW_RAIL_SATURATION_2588UV intervals masked; EMG_MEDIAN_FREQ_HZ drops to 22/55 (Np=16) via noise floor"},
        {"metric_id": "ACC_AVAILABILITY", "category": "MODALITIES", "verified_value": "50/53 MOV runs (Neck 52/55, Chest 48/55 calibrated)", "unit_or_scope": "25 Hz triaxial ACC (g) on EEG SD & ECGEMG SD", "source_file": "data/metadata/phase20_research_eligibility_report.txt", "notes": "Absent in sub-121 (3 runs); Neck & Chest isolated; K3 (47 neck, 45 chest) separated from K2 XY/YZ (5 neck, 3 chest); 100% VM3 baselines low-var floored"},
        {"metric_id": "GYR_AVAILABILITY_AND_EXCLUSION", "category": "MODALITIES", "verified_value": "49/50 MOV runs raw (0/279 units eligible)", "unit_or_scope": "25 Hz raw int16 GYR (Tier-4 excluded)", "source_file": "data/metadata/phase20_measurement_limitations.txt", "notes": "267/267 channels declare unverified physical_dimension=g without deg/s calibration; mandatory Tier-4 exclusion"},
        {"metric_id": "MISSING_CARDIORESPIRATORY_MODALITIES", "category": "MODALITIES_ABSENT", "verified_value": "SpO2=ABSENT; Respiratory=ABSENT", "unit_or_scope": "Entire on005873 dataset", "source_file": "data/metadata/phase20_measurement_limitations.txt", "notes": "No pulse oximetry, airflow, or respiratory effort belt channels exist"},
        {"metric_id": "CROSS_DEVICE_SYNCHRONIZATION", "category": "SYNCHRONIZATION", "verified_value": "UNVERIFIED across 53/53 runs", "unit_or_scope": "cross_device_sync_status=UNVERIFIED", "source_file": "data/metadata/synchronisation_audit_report.txt", "notes": "50/53 runs carry 01.01.00 electrophysiology vs 20.02.25 MOV clocks; staggered EOF stop gaps up to ~5.9 s; sample-aligned cross-modal edges prohibited"},
    ]

    # ------------------------------------------------------------------
    # 2) phase29a_primary_estimates.csv (Verbatim Phase 27B + 27C + 27D)
    # ------------------------------------------------------------------
    p27b_traj_idx = {(r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r for r in p27b_traj}
    p27b_slope_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_slope}
    p27c_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["window_or_descriptor"]): r
        for r in p27c_boot
        if r["aggregation_scope"] == "PARTICIPANT_EQUAL_WEIGHT"
    }
    p27d_var_b_idx = {
        (r["modality_device_stratum"], r["source_feature"], r["window_or_descriptor"]): r
        for r in p27d_fdr
    }

    primary_rows: list[dict[str, Any]] = []
    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        for desc in (*POSTICTAL_BINS, "slope_per_min"):
            bc = p27c_idx[(mod, fid, desc)]
            fb = p27d_var_b_idx.get((mod, fid, desc))
            if desc == "slope_per_min":
                sr = p27b_slope_idx[(mod, fid)]
                est_val = sr["slope_median_per_min"]
                est_iqr = sr["slope_iqr"]
                est_mean = sr["slope_mean"]
                n_ev = sr["contributing_events"]
                src_files = "data/analysis/phase27b/phase27b_slope_descriptive_summary.csv; data/analysis/phase27c/phase27c_bootstrap_estimates.csv"
            else:
                tr = p27b_traj_idx[(mod, fid, desc)]
                est_val = tr["delta_median"]
                est_iqr = tr["delta_iqr"]
                est_mean = tr["delta_mean"]
                n_ev = tr["contributing_events"]
                src_files = "data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv; data/analysis/phase27c/phase27c_bootstrap_estimates.csv"

            # Guard exact equality of observed medians between 27B and 27C
            if est_val != "NaN" and bc["observed_participant_median"] != "NaN":
                if abs(float(est_val) - float(bc["observed_participant_median"])) > 1e-9:
                    raise RuntimeError(f"27B vs 27C median mismatch on {mod}/{fid}/{desc}")

            if mod == "mov_gyr" or bc["outcome_tier"] == "TIER_4_EXCLUDED_INELIGIBLE":
                restr = "TIER_4_EXCLUDED_NO_ANALYSIS_PRESERVE_NAN"
            elif fid == "EEG_REL_DELTA":
                restr = "Primary delta defined 1.0-4.0 Hz; 25/55 discordant channel return (SEN_06); wearable BTE/CROSStop != clinical scalp EEG"
            elif mod == "eeg":
                restr = "Wearable BTE/CROSStop channels; heterogeneous montage pairings; intra-event 2-ch median"
            elif mod == "ecg":
                restr = "SMALL_CLUSTER_INSTABILITY_WARN (Np<25); 47-51% early QRS rejection (SEN_08); missing != normal HR"
            elif fid == "EMG_MEDIAN_FREQ_HZ":
                restr = "TIER_3_SPARSE_DESCRIPTIVE_ONLY (Np=15-16 < 25); noise-floor exclusion (<6 uV) & severe baseline flooring (SEN_01/08)"
            elif mod == "emg":
                restr = "HW_RAIL_SATURATION_2588UV truncates extreme tonic peaks; Z_delta sensitive to baseline flooring (SEN_01); primary Delta untouched"
            elif fid in ("ACC_DYNAMIC_ENMO_G", "ACC_IMMOBILITY_FRACTION"):
                restr = "Zero-variance stationary median plateau at sleep baseline (bootstrap UNDEFINED_ZERO_VARIANCE); low/zero movement != clinical recovery"
            elif fid == "ACC_VM2_MEAN_STD_G":
                restr = "TIER_3_SPARSE_DESCRIPTIVE_ONLY (Np=2-4); degraded 2-axis K2 runs strictly isolated from VM3 and opposite device"
            else:
                restr = "100% baselines low-var floored (SEN_01 N/A on Z_delta); Neck & Chest strictly independent; K3 vs K2 checked (SEN_07); low movement != recovery"

            primary_rows.append({
                "modality": mod,
                "source_feature": fid,
                "outcome_tier": bc["outcome_tier"],
                "normalization_mode": bc["normalization_mode"],
                "window_or_slope": desc,
                "participant_weighted_median": est_val,
                "participant_weighted_iqr": est_iqr,
                "participant_weighted_mean": est_mean,
                "boot_ci95_low": bc["median_ci95_low"],
                "boot_ci95_high": bc["median_ci95_high"],
                "bootstrap_ci_status": bc["bootstrap_ci_status"],
                "valid_bootstrap_replicates": bc["valid_replicates"],
                "contributing_participants": bc["eligible_participants"],
                "contributing_events": n_ev,
                "small_cluster_warning_np_lt_25": bc["small_cluster_warning_np_lt_25"],
                "phase27d_family": fb["multiplicity_family"] if fb else "NONE_NOT_IN_FAMILY_A_OR_B",
                "phase27d_raw_p_value": fb["raw_p_value"] if fb else "NA",
                "phase27d_variant_b_q_value": fb["recalculated_q_variant_b"] if fb else "NA",
                "phase27d_variant_b_rejected_q05": fb["recalculated_rejected_q05_variant_b"] if fb else "NA",
                "scientific_interpretation_restriction": restr,
                "cross_device_sync_status": "UNVERIFIED",
                "original_source_files": src_files + ("; data/analysis/phase27d/phase27d_fdr_denominator_sensitivity.csv" if fb else ""),
            })

    # ------------------------------------------------------------------
    # 3) phase29a_modality_findings.csv (Section 4 A-E)
    # ------------------------------------------------------------------
    modality_rows: list[dict[str, Any]] = [
        {
            "modality_domain": "EEG",
            "stratum_identifier": "eeg (wearable behind-the-ear & CROSStop SensorDot)",
            "eligible_features_by_tier": "Tier-1: EEG_REL_DELTA (1-4 Hz), EEG_SPECTRAL_ENTROPY; Tier-2: EEG_REL_THETA, EEG_REL_ALPHA, EEG_REL_BETA",
            "excluded_features_preserved_nan": "Tier-4 (4): EEG_HJORTH_ACTIVITY, EEG_HJORTH_MOBILITY, EEG_AMP_IQR_UV (<15s after 40 Hz trim), EEG_LOW_VOLT_PGES_PROXY (postictal-only, never confirmed PGES)",
            "cohort_coverage": "37/37 participants, 55/55 events, 53/53 runs (108-110/110 channel-units baseline-eligible; w1 Np=37, w5 Np=36)",
            "primary_trajectory_and_ci_summary": "EEG_REL_DELTA neutral early (w1=-0.00417 [-0.0483, 0.0560], q=1) rising monotonically w3..w5 (w5=+0.08120 [0.0258, 0.1139], q=0.000459; slope=+0.01808/min [0.0089, 0.0318]); EEG_SPECTRAL_ENTROPY drops w1..w5 (-0.1309 [-0.1790, 0.00166] -> -0.1474 [-0.2247, -0.1002], all q<=0.00213); Theta (-0.0644 -> -0.0629), Alpha (-0.0590 -> -0.0691), Beta (+0.0207 -> -0.0695) descriptive shifts.",
            "phase27d_registered_hypothesis_result": "H_RQ1_EEG_01 (Family_A1): 8/10 rejected at q<=0.05 (DELTA 60-300s, ENTROPY 0-300s). H_RQ3_SHP_01 (Family_B): DELTA slope p=0.01133, q_B=0.06232 (False); ENTROPY slope q_B=0.1763 (False).",
            "key_sensitivity_impact": "SEN_06: CROSStop SD (Np=30-31 >= 25) drives late delta (+0.1089) and entropy drop (-0.1797), while BTEleft SD (w5=+0.0282, Np=23) and BTEright SD (w5=+0.0288, Np=19) sit flatter (BTEright-CROSStop w5=-0.0877); 25/55 events show discordant channel return on EEG_REL_DELTA and 29/49 discordant slope shape. SEN_02/03/04: <=3% delta change on w5; SEN_05: unweighted 1/Ne attenuates DELTA w5 by -20.06%.",
            "mandatory_scientific_guardrail": "Wearable 2-ch behind-the-ear/CROSStop EEG spectral features CANNOT be equated with full 10-20 clinical scalp EEG; EEG_LOW_VOLT_PGES_PROXY is excluded/NaN and NEVER labeled confirmed clinical PGES.",
            "source_files": "data/analysis/phase27d/phase27d_final_closure_record.txt; data/analysis/phase28g_sen06/phase28g_sen06_methodology_report.txt; data/analysis/phase27c/phase27c_bootstrap_results.txt",
        },
        {
            "modality_domain": "ECG",
            "stratum_identifier": "ecg (single-lead ECG SensorDot)",
            "eligible_features_by_tier": "Tier-1: ECG_MEAN_MEDIAN_HR; Tier-2: ECG_RR_MEAN_STD",
            "excluded_features_preserved_nan": "Tier-4 (3): ECG_HRV_RMSSD (<30s 15s subepoch conflict), ECG_HRV_SDNN (<120s window), ECG_HRV_FREQ_HF_LF (<180-300s & non-stationarity).",
            "cohort_coverage": "28/37 baseline participants, 42/55 events (49/53 runs have ECG, 9 baseline ineligible); postictal QRS dropout reduces active postictal bins to Np=20-23 (Ne=27-33) -> SMALL_CLUSTER_INSTABILITY_WARN.",
            "primary_trajectory_and_ci_summary": "Marked postictal tachycardia (ECG_MEAN_MEDIAN_HR w1=+65.62 bpm [55.20, 73.44], declining monotonically to w5=+36.04 bpm [21.94, 48.75]; slope=-9.009 bpm/min [-11.05, -5.63]); reciprocal ECG_RR_MEAN_STD shortening (w1=-378.88 ms [-558.61, -354.93] -> w5=-263.54 ms [-383.42, -227.47]; slope=+43.77 ms/min); low 300s return confirmation (5/42 units, 4.64% participant mean).",
            "phase27d_registered_hypothesis_result": "H_RQ1_ECG_01 (Family_A2): 5/5 bins rejected at q<=0.05 (q=1.19e-6..3.81e-6). H_RQ3_SHP_01 (Family_B): ECG_MEAN_MEDIAN_HR is the single rejected Family B slope (17/20 negative, p=0.002577, q_B=0.02835).",
            "key_sensitivity_impact": "SEN_08 (Available vs Balanced 5-bin Np=17, Ne=20): identical w1-w3 medians (+65.62, +63.01, +54.19 bpm) and +15.16% higher w5 tachycardia (+36.04 -> +41.50 bpm) & -39.58% deeper RR depression (-263.54 -> -367.86 ms), proving missingness cannot be treated as normalization; SEN_05: unweighted 1/Ne inflates return rate 4.64% -> 11.90% via sub-116's 5 events.",
            "mandatory_scientific_guardrail": "SDNN/RMSSD/LF_HF remain excluded/NaN (insufficient subepoch/window duration); LF/HF is NEVER treated as validated sympathovagal balance; 47-51% missing early postictal ECG NEVER implies normal HR.",
            "source_files": "data/analysis/phase27d/phase27d_final_closure_record.txt; data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt; data/features/phase25b/phase25b_time_to_baseline.csv",
        },
        {
            "modality_domain": "EMG",
            "stratum_identifier": "emg (surface EMG SensorDot)",
            "eligible_features_by_tier": "Tier-1: EMG_RMS_AMP_UV (log10), EMG_ZCR_HZ; Tier-2: EMG_MEDIAN_ABS_UV, EMG_IEMG_RATE_UV_S, EMG_WAVEFORM_LENGTH_RATE; Tier-3: EMG_MEDIAN_FREQ_HZ",
            "excluded_features_preserved_nan": "None in Tier-4 after pre-LPF 50 Hz notch + rail masking (EMG_MEDIAN_FREQ_HZ is sparse Tier-3 descriptive Np=15-16 due to <6 uV noise floor).",
            "cohort_coverage": "34/37 participants, 51/55 events (Tier-1/2); 3,544 HW_RAIL_SATURATION_2588UV intervals masked cleanly; EMG_MEDIAN_FREQ_HZ restricted to 22/55 baseline & 18 w1 units.",
            "primary_trajectory_and_ci_summary": "EMG_RMS_AMP_UV elevated at w1 (+0.3729 log10 = 2.36x [0.1165, 0.6600]) decaying toward w5 (+0.2356 = 1.72x [0.0959, 0.5029]; slope=-0.01737/min [-0.0681, -0.00128]); EMG_ZCR_HZ peaks early (w1=+3.26 Hz [0.93, 4.03], w2=+2.60 Hz [0.50, 5.10]) and weakens later (w5=+1.85 Hz); Tier-3 EMG_MEDIAN_FREQ_HZ CI crosses 0 across all bins.",
            "phase27d_registered_hypothesis_result": "H_RQ1_EMG_01 (Family_A3): 6/10 rejected (EMG_RMS_AMP_UV all 5 bins q=0.00263..0.02643; EMG_ZCR_HZ w2 only q=0.02643). H_RQ3_SHP_01: RMS/ZCR slopes non-significant (q_B=0.1763 / 0.5430).",
            "key_sensitivity_impact": "SEN_01 (APPROVED WITH INTERPRETATION RESTRICTIONS): Baseline flooring varies 0% (EMG_WAVEFORM_LENGTH_RATE 51/51 stable) to 74.51% (EMG_MEDIAN_ABS_UV). Dropping floored quiet-baseline runs drops Np<25 (RMS 34->23, MEDIAN_ABS 34->12, IEMG 34->21, ZCR 34->19) and shrinks RMS Z_delta -75.2% (6.035->1.499), reflecting cohort-composition sensitivity rather than isolated flooring causality; SEN_08: balanced EMG-MF shrinks to Np=11.",
            "mandatory_scientific_guardrail": "Surface rail saturation masks cap maximal ictal/early amplitudes; EMG results depend strongly on baseline-variance composition & <6 uV noise-floor eligibility (Tier-3 EMG_MEDIAN_FREQ_HZ descriptive only).",
            "source_files": "data/analysis/phase28i_sen01/phase28i_sen01_methodology_report.txt; data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt; data/analysis/phase27d/phase27d_final_closure_record.txt",
        },
        {
            "modality_domain": "ACC_NECK",
            "stratum_identifier": "acc_neck (EEG SensorDot 25 Hz ACC — analyzed independently from Chest)",
            "eligible_features_by_tier": "Tier-1: ACC_HP_DYN_VAR_G2 (log10), ACC_VM_MEAN_STD_G, ACC_DYNAMIC_ENMO_G (all-zero medians); Tier-2: ACC_IMMOBILITY_FRACTION; Tier-3 isolated: ACC_VM2_MEAN_STD_G (Np=3-4)",
            "excluded_features_preserved_nan": "Defective [-1,0] g ACC_X (sub-093/63, sub-096/30) and stuck [-32.768, 32.767/22.0] ACC_Z (sub-068/05, sub-125/21,37) excluded from VM3 and isolated into K2 XY/YZ (5 events).",
            "cohort_coverage": "HP_DYN_VAR: 36/37 participants, 52/55 events (47 K3 + 5 K2; absent sub-121); VM3 strata (VM/ENMO/Immob): 33/37 participants, 47/55 events (100% baselines LOW_VAR_FLOORED).",
            "primary_trajectory_and_ci_summary": "ACC_HP_DYN_VAR_G2 jumps sharply early (w1=+1.1186 log10 = 13.14x [0.7459, 1.2735]) and stays elevated at w5 (+0.6054 = 4.03x [0.2903, 0.9312]; slope=-0.02030/min, wide CI [-0.148, +0.078]; 48/52 rapid return in 15s); ACC_DYNAMIC_ENMO_G and ACC_IMMOBILITY_FRACTION sit at 0.00 median / zero variance across sleep baselines (bootstrap UNDEFINED_ZERO_VARIANCE).",
            "phase27d_registered_hypothesis_result": "H_RQ1_ACCN_01 (Family_A4, Variant B m=15): 7/10 finite rejected (ACC_HP_DYN_VAR_G2 all 5 bins q_B=3.39e-6..1.63e-5; ACC_VM_MEAN_STD_G w3 & w5 q_B=0.02275; ENMO w1-w5 p=NaN/non-evaluable). Family B slopes non-significant (q_B=0.8994).",
            "key_sensitivity_impact": "SEN_07 (K3-only Np=33, Ne=47 vs K3+K2 Np=36, Ne=52): removing 5 K2 runs (dropping sub-093, sub-096, sub-125) shifts w1..w5 <=5.6% (+1.1186 -> +1.1204; w5 +0.6054 -> +0.6137) with 100% CI overlap; SEN_01 N/A (100% VM3 baselines floored, Delta_log10/abs untouched); SEN_05: unweighted 1/Ne steepens slope by -47.5%.",
            "mandatory_scientific_guardrail": "Strictly isolated from Chest ACC (UNVERIFIED cross-device sync) and VM2; zero-variance ENMO/Immobility or low postictal variance NEVER implies clinical recovery.",
            "source_files": "data/analysis/phase28h_sen07/phase28h_sen07_methodology_report.txt; data/analysis/phase27d/phase27d_final_closure_record.txt; data/analysis/phase27c/phase27c_bootstrap_results.txt",
        },
        {
            "modality_domain": "ACC_CHEST",
            "stratum_identifier": "acc_chest (ECGEMG SensorDot 25 Hz ACC — analyzed independently from Neck)",
            "eligible_features_by_tier": "Tier-1: ACC_HP_DYN_VAR_G2 (log10), ACC_VM_MEAN_STD_G, ACC_DYNAMIC_ENMO_G (all-zero medians); Tier-2: ACC_IMMOBILITY_FRACTION; Tier-3 isolated: ACC_VM2_MEAN_STD_G (Np=2)",
            "excluded_features_preserved_nan": "Stuck [-32.768, 32.767] ACC_Z excluded in sub-068/05, sub-125/21, sub-125/37 (3 K2_XY events); Chest absent in 7 runs (4 no-ECG/EMG + 3 sub-121 no-MOV).",
            "cohort_coverage": "HP_DYN_VAR: 33/37 participants, 48/55 events (45 K3 + 3 K2); VM3 strata: 32/37 participants, 45/55 events (100% baselines LOW_VAR_FLOORED).",
            "primary_trajectory_and_ci_summary": "ACC_HP_DYN_VAR_G2 mirrors sustained elevation on its own clock (w1=+0.9284 log10 = 8.48x [0.5727, 1.1739] -> w5=+0.6181 = 4.15x [0.4451, 0.8688]; slope=-0.09317/min [-0.1430, 0.0539]; 44/48 returns in 15s); ACC_VM_MEAN_STD_G (~0) and ENMO/Immobility (=0) non-responsive.",
            "phase27d_registered_hypothesis_result": "H_RQ1_ACCC_01 (Family_A5, Variant B m=15): 5/10 finite rejected (ACC_HP_DYN_VAR_G2 all 5 bins q_B=1.11e-5; ACC_VM_MEAN_STD_G 0/5 q_B=1.0; ENMO p=NaN). Family B slopes non-significant (q_B=0.1763..0.8994).",
            "key_sensitivity_impact": "SEN_07 (K3-only Np=32, Ne=45 vs K3+K2 Np=33, Ne=48): removing 3 K2 runs (dropping sub-125) produces <=4.6% shift (w1 +0.9284 -> +0.9342, w5 +0.6181 -> +0.6429, slope -0.09317 -> -0.09744) with 100% CI overlap; SEN_01 N/A; SEN_02/03 w5 invariant (+0.6181).",
            "mandatory_scientific_guardrail": "Strictly isolated from Neck ACC (UNVERIFIED cross-device sync) and VM2; low movement or fast 15s ACC envelope return NEVER implies clinical neurological/autonomic recovery.",
            "source_files": "data/analysis/phase28h_sen07/phase28h_sen07_methodology_report.txt; data/analysis/phase27d/phase27d_final_closure_record.txt; data/analysis/phase27c/phase27c_bootstrap_results.txt",
        },
        {
            "modality_domain": "MOV_GYR",
            "stratum_identifier": "mov_gyr (25 Hz gyroscope — Tier-4 excluded Cohort-Wide)",
            "eligible_features_by_tier": "NONE (0 eligible strata)",
            "excluded_features_preserved_nan": "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS (Tier-4 excluded across 279 evaluated channel-units / 49 MOV runs).",
            "cohort_coverage": "Raw int16 data exist across 49/50 MOV runs (267 channels; 2 excluded defective sub-124/47 & sub-125/21 GYR B); 0/279 units baseline- or trajectory-eligible.",
            "primary_trajectory_and_ci_summary": "Strictly NaN across all Phase 25B, 27B, 27C, 27D, and Phase 28 outputs (`0` eligible participants).",
            "phase27d_registered_hypothesis_result": "NOT_TESTED (Mandatory Tier-4 exclusion).",
            "key_sensitivity_impact": "Audited as 0/279 eligible across SEN_05, SEN_07, and SEN_01.",
            "mandatory_scientific_guardrail": "267/267 EDF headers declare physical_dimension='g' (bounds [-1.0, 1.0]) without deg/s or rad/s calibration factor; raw int16 values MUST NOT be converted to deg/s or interpreted in physical angular-velocity units.",
            "source_files": "data/metadata/phase20_measurement_limitations.txt; data/analysis/phase28h_sen07/phase28h_sen07_axis_attrition_and_k2_runs.csv; data/features/phase25b/phase25b_accounting_audit.csv",
        },
    ]

    # ------------------------------------------------------------------
    # 4) phase29a_trajectory_findings.csv (32 rows: 1 aggregate + 31 strata)
    # ------------------------------------------------------------------
    p25b_feat_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p25b_feat}
    p25b_aud_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p25b_audit}
    p27b_ret_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_ret}
    p27b_miss_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_miss}

    traj_rows: list[dict[str, Any]] = [
        {
            "row_scope": "COHORT_AGGREGATE_PARTITION",
            "modality_device_stratum": "ALL_31_STRATA",
            "source_feature": "ALL_3_TRAJ_DESCRIPTORS",
            "outcome_tier": "ALL_TIERS",
            "evaluated_units": sum_eval,
            "baseline_eligible_units": sum_bl_elig,
            "baseline_stable_unfloored_units": sum(int(r["baseline_stable_unfloored_units"]) for r in p27b_miss),
            "baseline_low_var_floored_units": sum(int(r["baseline_stable_low_var_floored_units"]) for r in p27b_miss),
            "five_bin_trajectories_units": sum_5bin,
            "valid_slopes_units": sum_slope,
            "confirmed_return_units": sum_conf,
            "right_censored_units_total": sum_rc,
            "rc_observed_no_return_300s": sum(int(r["rc_300s_observed_no_return_units"]) for r in p25b_audit),
            "rc_truncated_lt_300s": sum(int(r["rc_truncated_units"]) for r in p25b_audit),
            "rc_incomplete_bins_300s": sum(int(r["rc_300s_incomplete_bins_units"]) for r in p25b_audit),
            "rc_no_eligible_postictal_bins": sum(int(r["rc_no_eligible_postictal_bins_units"]) for r in p25b_audit),
            "shape_monotonic_inc_units": sum(int(r["shape_monotonic_increasing_units"]) for r in p27b_slope),
            "shape_monotonic_dec_units": sum(int(r["shape_monotonic_decreasing_units"]) for r in p27b_slope),
            "shape_flat_floor_or_ceiling_units": sum(int(r["shape_flat_floor_or_ceiling_units"]) for r in p27b_slope),
            "shape_non_monotonic_rebound_units": sum(int(r["shape_non_monotonic_rebound_units"]) for r in p27b_slope),
            "clinical_recovery_claim": "False",
            "accounting_note": "1,289 = 648 unfloored + 641 floored; 1,193 slopes = 1,135 (5-bin) + 58 (3-4 bins spanning >=135s); 1,289 = 746 confirmed + 543 right-censored; statistical return != clinical recovery.",
            "source_file": "data/features/phase25b/phase25b_accounting_validation_report.txt; data/analysis/phase27b/phase27b_slope_descriptive_summary.csv",
        }
    ]
    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        aa = p25b_aud_idx[(mod, fid)]
        sl = p27b_slope_idx[(mod, fid)]
        ms = p27b_miss_idx[(mod, fid)]
        rr = p27b_ret_idx[(mod, fid)]
        traj_rows.append({
            "row_scope": "STRATUM_ACCOUNTING",
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": rr["outcome_tier"],
            "evaluated_units": int(aa["evaluated_event_channel_feature_combinations"]),
            "baseline_eligible_units": int(aa["eligible_event_channel_feature_combinations"]),
            "baseline_stable_unfloored_units": int(ms["baseline_stable_unfloored_units"]),
            "baseline_low_var_floored_units": int(ms["baseline_stable_low_var_floored_units"]),
            "five_bin_trajectories_units": int(aa["five_bin_trajectories_units"]),
            "valid_slopes_units": int(aa["valid_slopes_units"]),
            "confirmed_return_units": int(aa["confirmed_returns_units"]),
            "right_censored_units_total": int(aa["right_censored_units_total"]),
            "rc_observed_no_return_300s": int(aa["rc_300s_observed_no_return_units"]),
            "rc_truncated_lt_300s": int(aa["rc_truncated_units"]),
            "rc_incomplete_bins_300s": int(aa["rc_300s_incomplete_bins_units"]),
            "rc_no_eligible_postictal_bins": int(aa["rc_no_eligible_postictal_bins_units"]),
            "shape_monotonic_inc_units": int(sl["shape_monotonic_increasing_units"]),
            "shape_monotonic_dec_units": int(sl["shape_monotonic_decreasing_units"]),
            "shape_flat_floor_or_ceiling_units": int(sl["shape_flat_floor_or_ceiling_units"]),
            "shape_non_monotonic_rebound_units": int(sl["shape_non_monotonic_rebound_units"]),
            "clinical_recovery_claim": rr["clinical_recovery_claim"],
            "accounting_note": f"Part return med time={rr['return_time_participant_median_s']}s; slope status={sl['status']}",
            "source_file": "data/features/phase25b/phase25b_accounting_audit.csv; data/analysis/phase27b/phase27b_slope_descriptive_summary.csv",
        })

    # ------------------------------------------------------------------
    # 5) phase29a_sensitivity_synthesis.csv (8 rows: SEN_08..SEN_01)
    # ------------------------------------------------------------------
    p28a_by_id = {r["sensitivity_id"]: r for r in p28a_inv}
    p28j_by_id = {r["sensitivity_id"]: r for r in p28j_mat}

    sen_details: dict[str, dict[str, str]] = {
        "SEN_08": {
            "change": "Restrict ECG HR, ECG RR, and Tier-3 EMG MF to balanced complete-5-bin events (all 5 bins post_000_030..post_180_300 clean).",
            "denom": "ECG HR/RR: Np=20-23 (Ne=27-33) -> Np=17 (Ne=20); EMG_MEDIAN_FREQ_HZ: Np=15-16 (Ne=16-18) -> Np=11 (Ne=12).",
            "stable": "ECG_MEAN_MEDIAN_HR w1..w3 medians identical (+65.62, +63.01, +54.19 bpm) and 95% CIs overlap across all bins.",
            "changed": "Late w5 ECG tachycardia rises +15.16% (+36.04 -> +41.50 bpm) and ECG_RR_MEAN_STD deepens -39.58% (-263.54 -> -367.86 ms); balanced EMG-MF shifts sign on w1 (-4.57 -> -0.92 Hz).",
            "limits": "All subsets Np<25 (SMALL_CLUSTER_INSTABILITY_WARN); selects runs without early motion/QRS rejection; cannot prove MCAR/MAR.",
        },
        "SEN_02": {
            "change": "Exclude the 3 partially observed bin-5 runs (sub-025/04 277s, sub-116/24 297s, sub-121/80 299s) on post_180_300 & slopes.",
            "denom": "Drops 3 events across 23 strata (e.g., EEG Ne=52->49, Np=36->35; EMG Ne=48->45, Np=33->32; ECG Ne=33->31, Np=23->22).",
            "stable": "Direction and 95% CI overlap preserved cohort-wide; EEG_REL_DELTA w5 -2.97% (+0.0812->+0.0788) & slope -1.0%; ACC_HP_DYN_VAR Chest w5 0%.",
            "changed": "EMG_RMS_AMP_UV w5 +25.71% (+0.2356->+0.2962) & slope -46.35% (-0.0174->-0.0254); EMG_ZCR slope +41.17% (-0.683->-0.402); ACC Neck w5 -7.09%.",
            "limits": "Applies strictly to bin-5 & slope; keeps 3 severe <120s runs untouched on early bins; singleton sub-025 lost from bin-5.",
        },
        "SEN_03": {
            "change": "Condition full 5-bin, slope, and statistical-return cohorts on complete_300s_observation == True.",
            "denom": "55 -> 49 events; 37 -> 35 participants (drops 6 truncated runs: 1s, 10s, 49s, 277s, 297s, 299s; singletons sub-025 & sub-093 lost).",
            "stable": "Core Tier-1 bin directions preserved (w1 identical on EEG_REL_DELTA, SPECTRAL_ENTROPY, ECG_HR, EMG_RMS, ACC_CHEST_HP); return rates modestly higher (ECG 4.64->6.73%, Neck ACC 92.59->97.06%).",
            "changed": "Eliminates all 76 RIGHT_CENSORED_TRUNCATED units (1,289 -> 1,152 units); EMG_RMS slope -46.35% and ACC_VM_MEAN_STD Neck w1 +48.42% (near-zero baseline).",
            "limits": "Conditioning on 300s recording survival can induce selection bias; statistical return != clinical recovery; Cox/KM prohibited.",
        },
        "SEN_04": {
            "change": "Exclude the 3 severely truncated <120s runs (sub-115/52 1s, sub-125/37 10s, sub-093/63 49s) from early bins w1-w2 and returns.",
            "denom": "55 -> 52 events; 37 -> 36 participants (singleton sub-093 removed; 71/76 truncated return units dropped; 0 confirmed returns lost).",
            "stable": "w2 medians 100% invariant on EEG/ECG/ACC because 1s and 10s runs contribute 0 eligible w1/w2 rows; all 95% CIs overlap.",
            "changed": "Only sub-093/63 (49s) contributes w1 data (23 units), slightly shifting EEG_SPECTRAL_ENTROPY w1 (-0.1309 -> -0.0956) and boosting return denominators (ACC_CHEST 91.82 -> 96.88%).",
            "limits": "Leaves late-partial 277s/297s/299s runs untouched; slopes already excluded <120s per Phase 25A.",
        },
        "SEN_05": {
            "change": "Contrast equal-participant weight (1/Np, Np<=37) vs unweighted event-level estimation (1/Ne, Ne<=55).",
            "denom": "Same events & intra-event dual EEG collapse; weights shift from 2.703% each for sub-115/116/121 (8.11% total) to 14/55 = 25.45% (sub-115 alone 10.91%).",
            "stable": "Directions on strongest effects (ECG tachycardia w1, ACC_HP_DYN_VAR w1, EEG entropy w5) remain concordant.",
            "changed": "Substantial magnitude/leverage attenuation on EEG_REL_DELTA w5 (-20.06%, +0.0812 -> +0.0649) & w1 (-0.00417 -> +0.00619); ECG HR return +156.4% (4.64% -> 11.90% driven by sub-116's 5 events); EMG_RMS slope -46.35%; ACC Neck slope -47.51% (-0.0203 -> -0.0299).",
            "limits": "DESCRIPTIVE_ONLY: unweighted event estimates violate participant independence and MUST NOT replace 1/Np primary inference.",
        },
        "SEN_06": {
            "change": "Decompose intra-event dual-channel EEG median into channel-stratified (BTEleft, BTEright, CROSStop) & homogeneous montage pairs.",
            "denom": "55 events = 28 BTEleft+CROSStop + 16 BTEright+CROSStop + 11 BTEleft+BTEright; CROSStop Np=29-31 (>=25) vs BTEleft Np=22-24 & BTEright Np=19 (<25 warned).",
            "stable": "Intra-event median preserves participant clustering and matches Phase 27B/27C across all 120 bin/slope rows.",
            "changed": "CROSStop SD carries late delta rise (w5=+0.1089 [0.0658, 0.1362]) & entropy drop (-0.1797), while BTEleft/right w5 delta CIs cross 0; 25/55 events show discordant channel return on EEG_REL_DELTA and 29/49 discordant slope shapes.",
            "limits": "Clinical montage pairings are observational, not randomized; paired contrasts have max Np<=18 (Np<25); never pool disparate montages.",
        },
        "SEN_07": {
            "change": "Restrict ACC_HP_DYN_VAR_G2 from K3+K2 to intact 3-axis K3 (VM3_ELIGIBLE_3AXIS) independently per device.",
            "denom": "Neck ACC: Np=36->33, Ne=52->47 (drops 5 K2 runs -> loses sub-093, sub-096, sub-125); Chest ACC: Np=33->32, Ne=48->45 (drops 3 K2 runs -> loses sub-125).",
            "stable": "All bin/slope shifts <=5.6% (Neck w1 +1.1186->+1.1204, w5 +0.6054->+0.6137; Chest w1 +0.9284->+0.9342, w5 +0.6181->+0.6429) with 100% CI overlap (Np>=30 VALID).",
            "changed": "Isolating Neck K2 removes 2/3 truncated runs (sub-093 49s, sub-125 10s), lifting Neck participant return rate from 92.59% to 96.46%.",
            "limits": "Neck & Chest remain strictly unpooled (UNVERIFIED sync); Tier-3 VM2 (Np=2-4) isolated & Tier-4 GYR excluded.",
        },
        "SEN_01": {
            "change": "Restrict standardized z_delta_sensitivity from full baseline-eligible to unfloored BASELINE_STABLE-only across 13 EEG/ECG/EMG strata.",
            "denom": "EEG w1=524 (429/544 unfloored: 95.4% Delta -> 63.6% Alpha); ECG w1=58 (73/84 unfloored); EMG w1=253 (145/277 unfloored: 100% WL vs 25.5% MedianAbs).",
            "stable": "100% (65/65) 95% CIs overlap; EEG_REL_DELTA, SPECTRAL_ENTROPY, ECG_HR direction/magnitude stable; EMG_WAVEFORM_LENGTH_RATE 100% unchanged.",
            "changed": "Floored baselines hold larger postictal |Z_delta| swings; dropping them shrinks Np<25 on 4 Tier-1/2 EMG features and drops EMG_RMS w1 Z_delta -75.16% (+6.035 -> +1.499) & EMG_ZCR flips (+1.71 -> -0.39).",
            "limits": "APPROVED_WITH_INTERPRETATION_RESTRICTIONS: strictly Z_delta only (primary Delta_abs/Delta_log10 & 100%-floored ACC untouched); reflects cohort-composition sensitivity, NOT isolated within-observation causal flooring effect.",
        },
    }

    sens_rows: list[dict[str, Any]] = []
    for mr in p28j_mat:
        sid = mr["sensitivity_id"]
        inv = p28a_by_id[sid]
        det = sen_details[sid]
        sens_rows.append({
            "sensitivity_id": sid,
            "phase_id": mr["phase_id"],
            "execution_order": mr["execution_order"],
            "registered_question": inv["scientific_question"],
            "main_methodological_change": det["change"],
            "cohort_or_denominator_change": det["denom"],
            "findings_remained_stable": det["stable"],
            "findings_materially_changed": det["changed"],
            "limitations": det["limits"],
            "final_approval_status": mr["independent_review_status"],
            "interpretation_restrictions": mr["restriction_or_audit_note"],
            "traceable_sources": f"{mr['output_directory']}/phase28{chr(96 + int(mr['execution_order']) + 1)}_{sid.lower().replace('_','')}_methodology_report.txt; data/analysis/phase28j_closure/phase28j_sensitivity_closure_matrix.csv",
        })

    # ------------------------------------------------------------------
    # 6) phase29a_limitations_register.csv (Exact 15 required limitations)
    # ------------------------------------------------------------------
    lim_specs = (
        ("LIM_01", "Small cohort and limited participant count", "37 unique FBTCS participants out of 125 SeizeIT2 participants; subgroup Np drops to 19 (BTEright EEG), 20-23 (postictal ECG), and 11-16 (EMG_MEDIAN_FREQ_HZ).", "Cohort-wide inference & RQ2/family A1-A5/B power", "Constrains statistical power, widens cluster CIs, triggers Np<25 instability warnings; prohibits multi-branch ML.", "Yes (flagged Np<25 across checks)", "SEN_01;SEN_06;SEN_08", "UNRESOLVED_INHERENT_COHORT_LIMIT", "data/analysis/phase27c/phase27c_bootstrap_results.txt; data/metadata/phase20_research_eligibility_report.txt"),
        ("LIM_02", "Repeated-event clustering", "27 size-1 singletons, 7 size-2 clusters, plus clusters of size 3 (sub-121), 5 (sub-116), and 6 (sub-115); two multi-event runs overlap windows (sub-046/01, sub-110/08).", "Primary medians, variance ICC (RQ2), hypothesis testing", "Requires strict subject-level collapsing/clustering; naive event pooling causes pseudoreplication.", "Yes (1/Np vs 1/Ne quantified)", "SEN_05", "CONTROLLED_BY_1_OVER_NP_WEIGHTING", "data/analysis/phase28f_sen05/phase28f_sen05_methodology_report.txt; data/analysis/phase27d/phase27d_hypothesis_validation_report.txt"),
        ("LIM_03", "Unequal event distribution across participants", "Top-3 multi-event participants (sub-115=6, sub-116=5, sub-121=3) contribute 14/55 (25.45%) of cohort events while accounting for 3/37 (8.11%) participants (3.14x leverage).", "Event-weighted estimates, RQ2 variance (73% singletons limit repeat df)", "Multi-event subjects pull unweighted event medians (e.g., ECG return 4.64% -> 11.90%, EEG delta w5 -20.06%).", "Yes (explicit 1/Ne leverage audit)", "SEN_05", "CONTROLLED_BY_1_OVER_NP_AND_DISCLOSED", "data/analysis/phase28f_sen05/phase28f_sen05_participant_event_distribution.csv"),
        ("LIM_04", "Early ECG missingness", "4 runs lack ECG completely (Np=28 baseline of 37); 47-51% early postictal QRS rejection leaves Np=20-23 (Ne=27-33) vs 42 baseline events due to tachycardia/motion artifact.", "ECG_MEAN_MEDIAN_HR, ECG_RR_MEAN_STD, balanced subsets", "Non-ignorable MAR/MNAR selection risk; balanced 5-bin conditioning lifts w5 HR +15.16% (+36.04 -> +41.50 bpm); missingness != normal HR.", "Yes (balanced 5-bin sensitivity)", "SEN_08", "UNRESOLVED_INFORMATIVE_MISSINGNESS", "data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt; data/analysis/phase27b/phase27b_missingness_summary.csv"),
        ("LIM_05", "EMG noise-floor and rail-saturation restrictions", "3,544 HW_RAIL_SATURATION_2588UV intervals masked across EMG (up to 23.58% in sub-064/01); <6 uV noise floor eliminates 33/55 EMG_MEDIAN_FREQ_HZ baselines (Np=16 postictal).", "All EMG features, especially EMG_MEDIAN_FREQ_HZ & peak RMS", "Clips extreme tonic amplitudes during intense convulsions and renders EMG_MEDIAN_FREQ_HZ Tier-3 sparse descriptive only.", "Yes (balanced EMG-MF & baseline floor checks)", "SEN_08;SEN_01", "UNRESOLVED_HARDWARE_DYNAMIC_RANGE", "data/metadata/phase20_measurement_limitations.txt; data/analysis/phase27b/phase27b_missingness_summary.csv"),
        ("LIM_06", "ACC low-variance baseline flooring", "100% of VM3 ACC baselines (47/47 neck VM/ENMO/Immob, 52/52 neck HP; 45/45 chest VM/ENMO/Immob, 48/48 chest HP) have sd_pre_sub < eps_sd during sleep rest.", "ACC standardized Z_delta; ACC_DYNAMIC_ENMO_G & ACC_IMMOBILITY_FRACTION variance", "Forces SEN_01 N/A on ACC and leaves ENMO & Immobility at 0.00 postictal delta median (p=NaN, q=NaN, UNDEFINED_ZERO_VARIANCE).", "Audited & excluded from Z_delta check", "SEN_01", "UNRESOLVED_SLEEP_FLOOR_BEHAVIOUR", "data/analysis/phase28i_sen01/phase28i_sen01_baseline_flooring_audit.csv; data/analysis/phase27d/phase27d_exploratory_results.txt"),
        ("LIM_07", "Six right-censored postictal observations", "Six runs truncate prior to 300 s (sub-115/52 1s, sub-125/37 10s, sub-093/63 49s, sub-025/04 277s, sub-116/24 297s, sub-121/80 299s), generating 76 truncated return units.", "w5 trajectories, slopes (<120s disallowed), statistical return proportions", "Prevents fixed-300s observation on 6/55 events and forbids equating partial bin-5 observations with full 300s trajectories.", "Yes (partial, full-300s, <120s exclusions)", "SEN_02;SEN_03;SEN_04", "PRESERVED_BY_EXPLICIT_RIGHT_CENSORING", "data/analysis/phase28d_sen03/phase28d_sen03_methodology_report.txt"),
        ("LIM_08", "Incomplete observation windows and masking gaps", "Of 1,289 baseline-eligible units, 543 stay right-censored (397 observed no return, 76 truncated, 62 incomplete clean bins inside 300s, 8 zero eligible post bins); 1,135/1,289 complete 5-bin vs 1,193 slopes.", "Bin coverage, trajectory slopes, return confirmation requiring >=2 adjacent bins", "28 terminal-bin-only returns stay right-censored; coarse bins (30/30/60/60/120s) limit temporal resolution of rapid shifts.", "Partially evaluated via censoring & missingness checks", "SEN_02;SEN_03;SEN_08", "UNRESOLVED_OBSERVATION_GAPS", "data/features/phase25b/phase25b_accounting_validation_report.txt"),
        ("LIM_09", "EEG montage heterogeneity and channel discordance", "Three non-randomized montage pairs (28 BTEleft+CROSStop, 16 BTEright+CROSStop, 11 BTEleft+BTEright); 25/55 events discordant return & 29/49 discordant slope shape on EEG_REL_DELTA.", "Intra-event 2-ch EEG aggregation & spatial interpretation", "CROSStop SD drives late delta (+0.1089) while behind-the-ear BTE channels show weaker changes; pooling masks regional asymmetry.", "Yes (channel stratification & matched homogeneous pairs)", "SEN_06", "UNRESOLVED_CLINICAL_MONTAGE_ALLOCATION", "data/analysis/phase28g_sen06/phase28g_sen06_methodology_report.txt"),
        ("LIM_10", "Gyroscope calibration limitations", "267/267 GYR EDF headers declare unverified physical_dimension='g' with [-1, 1] bounds and no deg/s or rad/s conversion; 2 channels stuck/quantized.", "mov_gyr (GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS)", "All 279 evaluated GYR channel-units permanently excluded (Tier-4 NaN); rotational velocities cannot be quantified.", "Verified 0/279 included", "SEN_07", "UNRESOLVED_HARDWARE_METADATA_DEFICIT", "data/metadata/phase20_measurement_limitations.txt; data/analysis/phase28h_sen07/phase28h_sen07_axis_attrition_and_k2_runs.csv"),
        ("LIM_11", "Unverified cross-device synchronization", "50/53 runs show 01.01.00 electrophysiology vs 20.02.25 MOV clocks; staggered EOF drops up to ~5.9s; Phase 11 pilot showed signal-dependent lag ambiguity; EDF+C vs BIDS discontinuous.", "All multimodal comparisons (H_RQ5_MOD_01, ACC neck vs chest, EEG-ECG timing)", "Cross-modal sample-level temporal alignment and causal lead-lag ordering are strictly prohibited.", "Independent per-device analyses maintained", "SEN_06;SEN_07", "UNRESOLVED_HARDWARE_CLOCK_LIMIT", "data/metadata/synchronisation_audit_report.txt; data/metadata/phase20_research_eligibility_report.txt"),
        ("LIM_12", "Lack of SpO2 and dedicated respiratory signals", "Dataset on005873 contains zero pulse oximetry (SpO2), airflow, or respiratory effort channels.", "Hypoxemia, apnea, and cardiorespiratory SUDEP mechanism evaluation", "Postictal respiratory/hypoxemic dynamics cannot be observed or inferred from EEG/ECG/EMG/ACC alone.", "No (absent hardware cannot be recovered)", "NONE", "UNRESOLVED_ABSENT_SENSORS", "data/metadata/phase20_measurement_limitations.txt"),
        ("LIM_13", "Lack of external validation cohort", "Single retrospective open dataset (SeizeIT2 on005873 v1.0.0; 37 FBTCS patients, 55 events).", "Cohort generalization outside SeizeIT2 EMU monitoring", "Findings characterize observed SeizeIT2 sample distributions only; external generalizability is unverified.", "No (internal cohort sensitivities only)", "NONE", "UNRESOLVED_EXTERNAL_VALIDATION", "data/analysis/phase26/phase26_final_statistical_analysis_plan.txt"),
        ("LIM_14", "Exploratory rather than confirmatory study design", "Hypotheses evaluated across small Np with pure-NumPy nonparametrics, post-audit FDR Variant B resolution, omitted unparameterized GEE, and zero Cox/KM models.", "All Phase 27D findings (H_RQ1..H_RQ5)", "Establishes structured exploratory characterization and effect-size precision bounds — not confirmatory diagnostic/clinical proof.", "Yes (multiple robustness checks preserve directional patterns)", "SEN_01..SEN_08", "INHERENT_STUDY_DESIGN", "data/analysis/phase27d/phase27d_final_closure_record.txt"),
        ("LIM_15", "Wearable SensorDot measurement and R3 limitations", "Wearable EEG lacks 10-20 coverage; 0.5 Hz HPF attenuates 0.5-1.0 Hz sub-delta by -6.02 dB; 99/288 ACC channels show unresolved periodic 1-sample R3 dips; faulty ACC axes require K2 isolation.", "Low-frequency EEG interpretation, high-frequency ACC jerk features, clinical PGES proxy", "Forbids calling low-voltage wearable EEG clinical PGES, restricts primary delta to 1-4 Hz, and isolates K2 degraded runs (SEN_07).", "Yes (K3 vs K3+K2 ACC stratification; spectral separation)", "SEN_06;SEN_07", "UNRESOLVED_FIRMWARE_SENSOR_LIMITS", "data/metadata/phase20_measurement_limitations.txt; data/metadata/phase22c_validation_report.txt"),
    )
    lim_rows = [
        {
            "limitation_id": lid,
            "limitation_title": title,
            "verified_evidence": ev,
            "affected_modalities_or_analyses": aff,
            "consequence_for_interpretation": cons,
            "addressed_by_sensitivity_analyses": addr,
            "sensitivity_ids": sids,
            "unresolved_status": unres,
            "traceable_sources": srcs,
        }
        for lid, title, ev, aff, cons, addr, sids, unres, srcs in lim_specs
    ]

    # ------------------------------------------------------------------
    # 7) phase29a_scientific_claim_register.csv
    # ------------------------------------------------------------------
    claim_specs = (
        ("CLM_01", "Multimodal physiological changes occur across postictal observation windows", "SUPPORTED_WITH_RESTRICTIONS", "Supported independently within calibrated EEG (q_B<=0.00213), ECG (q_B<=3.81e-6), EMG_RMS (q_B<=0.02643), Neck & Chest ACC_HP_DYN_VAR_G2 (q_B<=1.63e-5).", "Each modality analyzed separately with UNVERIFIED cross-device sync; exploratory Np<=37 only (Np=20-23 on ECG).", "data/analysis/phase27d/phase27d_exploratory_results.txt"),
        ("CLM_02", "Physiological features show different temporal trajectories across domains", "SUPPORTED_WITH_RESTRICTIONS", "Participant medians rise late in EEG_REL_DELTA (slope +0.0181/min), fall in EEG_SPECTRAL_ENTROPY (-0.0181/min), decelerate steeply in ECG HR (-9.01 bpm/min, q_B=0.02835), and stay elevated in ACC_HP_DYN_VAR_G2 (13.1x->4.0x neck).", "Cross-modal comparisons are strictly descriptive (H_RQ5_MOD_01, varying Np & UNVERIFIED clocks); 5 of 11 Family B slopes cross 0.", "data/analysis/phase27d/phase27d_final_closure_record.txt; data/analysis/phase27c/phase27c_bootstrap_results.txt"),
        ("CLM_03", "Postictal deviation and trajectory patterns differ between participants", "SUPPORTED_WITH_RESTRICTIONS", "Observed wide between-participant IQRs across Tier-1 strata (e.g., ECG w1 IQR=21.56 bpm, EMG RMS w1 IQR=0.729 log10, Neck ACC w5 IQR=1.248 log10) and non-zero exploratory ICCs on several features.", "Exploratory estimation only (H_RQ2_VAR_01): 73% clusters are singletons, leaving within-participant variance anchored by few multi-event subjects.", "data/analysis/phase27d/phase27d_hypothesis_validation_report.txt"),
        ("CLM_04", "EEG channel configurations exhibit discordant postictal trajectories and return behavior", "SUPPORTED_BY_CURRENT_ANALYSIS", "SEN_06 confirms CROSStop SD (Np=30-31) drives late delta elevation (w5=+0.1089) & entropy drop (-0.1797) while BTEleft/BTEright w5 delta CIs cross 0; 25/55 events discordant on return & 29/49 discordant slope shapes.", "Montage pairs (28/16/11) reflect clinical assignment rather than randomized placement; BTEleft/BTEright Np<25.", "data/analysis/phase28g_sen06/phase28g_sen06_methodology_report.txt"),
        ("CLM_05", "Cardiac acceleration persists across the observed 300-second postictal window", "SUPPORTED_WITH_RESTRICTIONS", "ECG_MEAN_MEDIAN_HR stays elevated across w1 (+65.62 bpm [55.20, 73.44]) through w5 (+36.04 bpm [21.94, 48.75], q_B<=3.81e-6) despite -9.01 bpm/min deceleration, with only 5/42 units confirming baseline return.", "Subgroup Np=20-23 (<25 warned) with 47-51% early QRS rejection (SEN_08 balanced w5=+41.50 bpm); missing ECG != normalization.", "data/analysis/phase27d/phase27d_exploratory_results.txt; data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt"),
        ("CLM_06", "EMG changes are robust to baseline-floor restrictions", "NOT_SUPPORTED", "SEN_01 proves excluding LOW_VAR_FLOORED baselines removes 47-74.5% of amplitude/rate EMG units (Np drops <25) and compresses RMS Z_delta by -75.2% (6.035->1.499), reflecting strong sensitivity to baseline variability composition (while EMG_WAVEFORM_LENGTH_RATE has 0% flooring).", "Cannot claim general EMG Z_delta robustness across baseline-variance filtering; primary Delta_log10/abs untouched.", "data/analysis/phase28i_sen01/phase28i_sen01_methodology_report.txt"),
        ("CLM_07", "Accelerometry HPF dynamic variance changes consistently vs zero-variance ENMO/Immobility descriptors", "DESCRIPTIVE_ONLY", "ACC_HP_DYN_VAR_G2 rises robustly across w1..w5 independently on Neck (Np=34-36, q_B<=1.63e-5) & Chest (Np=31-33, q_B=1.11e-5) and resists K2 exclusion (SEN_07 <=5.6% shift), whereas ACC_DYNAMIC_ENMO_G & ACC_IMMOBILITY_FRACTION sit at 0.00 floored medians.", "ACC detects dynamic variance relative to sleep baseline ONLY; low/zero ACC movement NEVER establishes clinical recovery.", "data/analysis/phase28h_sen07/phase28h_sen07_methodology_report.txt; data/analysis/phase27d/phase27d_exploratory_results.txt"),
        ("CLM_08", "Accelerometry provides a consistent clinical movement-recovery indicator", "NOT_SUPPORTED", "Rapid statistical envelope return (48/52 neck, 44/48 chest at 15s) reflects low-variance sleep baseline floors and tolerance definitions rather than clinical recovery of awareness or motor function.", "Explicit Phase 25A/26/27D prohibition against equating statistical ACC return with clinical recovery.", "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv; data/analysis/phase26/phase26_final_statistical_analysis_plan.txt"),
        ("CLM_09", "Weighted equal-participant (1/Np) summaries guard against multi-event cluster leverage", "SUPPORTED_BY_CURRENT_ANALYSIS", "SEN_05 shows sub-115 (6), sub-116 (5), sub-121 (3) carry 25.45% unweighted weight vs 8.11% equal weight, shifting ECG return +156.4% and EEG delta w5 -20.06% under unweighted pooling.", "Strictly supports retaining equal 1/Np hierarchy; event-unweighted estimates must not be used for inference.", "data/analysis/phase28f_sen05/phase28f_sen05_methodology_report.txt"),
        ("CLM_10", "The framework establishes clinical postictal recovery", "NOT_SUPPORTED", "Study measured uncalibrated post-seizure physiological deviations and mathematical return to 60 s preictal envelopes (with 543/1,289 units still censored at <=300s) without clinical outcome labels.", "Clinical recovery claims explicitly prohibited across Phases 25A-28J.", "data/analysis/phase27d/phase27d_final_closure_record.txt"),
        ("CLM_11", "The framework predicts future seizures", "NOT_SUPPORTED", "Zero seizure-forecasting models, held-out prospective predictions, or interictal/preictal predictive evaluations were performed.", "Explicitly outside study scope.", "data/analysis/phase26/phase26_final_statistical_analysis_plan.txt"),
        ("CLM_12", "The framework identifies SUDEP risk or cardiorespiratory hypoxemia", "NOT_SUPPORTED", "Dataset on005873 contains zero SUDEP outcomes, zero SpO2, and zero dedicated respiratory measurements; HRV RMSSD/SDNN/LF_HF remain excluded.", "SUDEP risk and respiratory claims have zero empirical support in this cohort.", "data/metadata/phase20_measurement_limitations.txt"),
        ("CLM_13", "Wearable EEG low-voltage episodes confirm clinical PGES", "NOT_SUPPORTED", "EEG_LOW_VOLT_PGES_PROXY is excluded Tier-4 (0/55 eligible) with no clinical scalp montage confirmation.", "Explicit Phase 24B/25A/27B guardrail.", "data/metadata/phase20_research_eligibility_report.txt; data/analysis/phase27b/phase27b_descriptive_results.txt"),
        ("CLM_14", "Gyroscope angular velocity trajectories characterize postictal rotational kinetics", "NOT_SUPPORTED", "267/267 GYR headers declare unverified 'g' dimensions without deg/s calibration; all 279 evaluated units are excluded Tier-4 NaN.", "Gyroscope physical-unit claims prohibited.", "data/metadata/phase20_measurement_limitations.txt; data/features/phase25b/phase25b_accounting_audit.csv"),
    )
    claim_rows = [
        {
            "claim_id": cid,
            "scientific_statement": stmt,
            "classification": cls,
            "empirical_basis": basis,
            "required_restriction_or_gap": gap,
            "traceable_sources": srcs,
        }
        for cid, stmt, cls, basis, gap, srcs in claim_specs
    ]

    # ------------------------------------------------------------------
    # 8) phase29a_source_traceability.csv (All inspected Primary + SEN sources)
    # ------------------------------------------------------------------
    trace_candidates = (
        ("data/metadata/fbtcs_audit_report.txt", "PRIMARY_AUDIT", "Cohort total dataset count (125) and FBTCS distribution (37/55)"),
        ("data/metadata/fbtcs_event_inventory.csv", "PRIMARY_AUDIT", "Exact 55 sz_foc_f2b event metadata"),
        ("data/metadata/phase20_research_eligibility_report.txt", "PRIMARY_ELIGIBILITY", "Modality eligibility families A-G and channel counts"),
        ("data/metadata/phase20_measurement_limitations.txt", "PRIMARY_ELIGIBILITY", "EDF+C vs discontinuous, GYR calibration, rail, sync, R3, absent SpO2/resp"),
        ("data/metadata/synchronisation_audit_report.txt", "PRIMARY_AUDIT", "53/53 UNVERIFIED cross-device synchronization audit"),
        ("data/metadata/phase21a_methodological_refinements.txt", "PRIMARY_SPECIFICATION", "Feature specification & Welch/HRV restrictions"),
        ("data/metadata/phase22c_validation_report.txt", "PRIMARY_PREPROCESSING", "Frozen phase22c_frozen_v1.0 configuration & 1-4 Hz delta rule"),
        ("data/metadata/phase23_validation_report.txt", "PRIMARY_PREPROCESSING", "53/53 runs, 567 bundles, 759 QC channel preservation"),
        ("data/features/phase24/phase24d_feature_values.csv", "PRIMARY_FEATURES", "Full-cohort event-window physiological feature extraction"),
        ("data/features/phase25b/phase25b_accounting_audit.csv", "PRIMARY_TRAJECTORY", "Reconciles 2,369 / 1,289 / 1,135 / 1,193 / 746 / 543"),
        ("data/features/phase25b/phase25b_accounting_validation_report.txt", "PRIMARY_TRAJECTORY", "Exact denominator & partition proofs + Phase 25B SHA-256"),
        ("data/analysis/phase26/phase26_final_statistical_analysis_plan.txt", "PRIMARY_SAP", "SAP blueprint, exploratory designation & clustering rules"),
        ("data/analysis/phase26/phase26_sensitivity_analysis_plan.csv", "SENSITIVITY_REGISTRY", "Authoritative definitions of SEN_01..SEN_08"),
        ("data/analysis/phase27a/phase27a_validation_report.txt", "PRIMARY_READINESS", "Statistical readiness & hash lock before execution"),
        ("data/analysis/phase27b/phase27b_trajectory_descriptive_summary.csv", "PRIMARY_RESULTS", "155 participant-weighted bin delta medians & IQRs"),
        ("data/analysis/phase27b/phase27b_slope_descriptive_summary.csv", "PRIMARY_RESULTS", "31 stratum slope medians & trajectory shape unit counts"),
        ("data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv", "PRIMARY_RESULTS", "31 stratum statistical return & 4 censoring subcategories"),
        ("data/analysis/phase27b/phase27b_missingness_summary.csv", "PRIMARY_RESULTS", "Baseline unfloored vs floored and postictal missingness counts"),
        ("data/analysis/phase27c/phase27c_bootstrap_estimates.csv", "PRIMARY_UNCERTAINTY", "353 B=2,000 PCG64 participant-cluster 95% CIs & SEN06_CH_*"),
        ("data/analysis/phase27d/phase27d_fdr_denominator_sensitivity.csv", "PRIMARY_HYPOTHESES", "66 hypothesis tests under Variant B primary & Variant A sensitivity"),
        ("data/analysis/phase27d/phase27d_final_closure_record.txt", "PRIMARY_HYPOTHESES", "Phase 27D formal closure & Variant B denominator governance"),
        ("data/analysis/phase28a/phase28a_sensitivity_inventory.csv", "SENSITIVITY_READINESS", "Phase 28A sensitivity inventory & exact unit denominators"),
        ("data/analysis/phase28b_sen08/phase28b_sen08_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_08 ECG/EMG-MF informative missingness results"),
        ("data/analysis/phase28c_sen02/phase28c_sen02_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_02 partial final-bin exclusion results"),
        ("data/analysis/phase28d_sen03/phase28d_sen03_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_03 complete 300s observation cohort results"),
        ("data/analysis/phase28e_sen04/phase28e_sen04_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_04 <120s severe truncation exclusion results"),
        ("data/analysis/phase28f_sen05/phase28f_sen05_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_05 equal-participant 1/Np vs unweighted 1/Ne leverage"),
        ("data/analysis/phase28g_sen06/phase28g_sen06_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_06 EEG BTE/CROSStop heterogeneity & 25/55 discordance"),
        ("data/analysis/phase28h_sen07/phase28h_sen07_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_07 ACC K3 vs K3+K2 independent device stratification"),
        ("data/analysis/phase28i_sen01/phase28i_sen01_methodology_report.txt", "SENSITIVITY_ANALYSIS", "SEN_01 Z_delta flooring & cohort-composition sensitivity"),
        ("data/analysis/phase28j_closure/phase28j_final_closure_report.txt", "CLOSURE_AUDIT", "Phase 28 closure audit & 422-file integrity verdict"),
        ("research_progress.md", "NAVIGATION_REFERENCE", "Project status log (used for navigation only)"),
    )
    trace_rows: list[dict[str, Any]] = []
    for rel, role, scope in trace_candidates:
        p = root / rel
        if not p.is_file():
            raise RuntimeError(f"Expected authoritative source file missing: {rel}")
        trace_rows.append({
            "relative_path": rel,
            "source_role": role,
            "size_bytes": p.stat().st_size,
            "sha256": _sha256(p),
            "verified_present": "True",
            "synthesized_evidence_scope": scope,
        })

    return {
        "cohort_summary_rows": cohort_rows,
        "modality_findings_rows": modality_rows,
        "primary_estimates_rows": primary_rows,
        "trajectory_findings_rows": traj_rows,
        "sensitivity_synthesis_rows": sens_rows,
        "limitations_register_rows": lim_rows,
        "scientific_claim_register_rows": claim_rows,
        "source_traceability_rows": trace_rows,
        "manifest_checked_count": len(p28j_man),
    }
