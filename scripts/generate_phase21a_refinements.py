"""Phase 21A — Build and validate the refined feature specification matrix without altering Phase 21 files or touching raw signals."""

from __future__ import annotations

import csv
import pathlib

META_DIR = pathlib.Path("data/metadata")
P21_CSV = META_DIR / "phase21_feature_specification_matrix.csv"
P21_LIT = META_DIR / "phase21_literature_evidence_matrix.csv"
OUT_CSV = META_DIR / "phase21a_feature_specification_matrix.csv"

NEW_COLS = [
    "window_specific_eligibility",
    "min_clean_observation_s",
    "dimensional_compatibility",
    "calibration_requirements",
    "censoring_behaviour",
    "methodological_uncertainty",
    "literature_evidence_tier",
    "revision_notes_phase21a",
]


def build_refinements() -> list[dict[str, str]]:
    with P21_CSV.open("r", encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))
    with P21_LIT.open("r", encoding="utf-8", newline="") as f:
        valid_refs = {r["ref_id"] for r in csv.DictReader(f)}

    out_rows: list[dict[str, str]] = []
    for r in base_rows:
        fid = r["feature_id"]
        mod = r["modality"]
        row = dict(r)
        # Defaults by modality, refined per specific feature below
        rev_note = "RETAINED_FROM_PHASE21_WITH_EXPLICIT_METADATA"

        if mod == "eeg":
            row["calibration_requirements"] = "Verified EDF physical_dimension='uV'; physical_calibration_defensible=True (106/106 EEG ch)"
            row["dimensional_compatibility"] = "1ch_scalar_uV (evaluate within channel or average over identical montage subset only)"
            row["censoring_behaviour"] = "Strict sample mask exclusion; no zero-fill; 6 truncated runs right-censored at postictal end"

            if fid in ("EEG_REL_DELTA", "EEG_REL_THETA", "EEG_REL_ALPHA", "EEG_REL_BETA", "EEG_SPECTRAL_ENTROPY"):
                row["mathematical_definition"] = (
                    f"{r['mathematical_definition']}; Primary=4 s Hann Welch (1024 samp @ 256 Hz, 50% overlap, df=0.25 Hz, arithmetic mean of >=5 complete unmasked segments); "
                    "Secondary/Sensitivity=8 s Hann Welch (2048 samp, df=0.125 Hz) on >=60 s/120 s/300 s contiguous segments ONLY"
                )
                row["preprocessing_requirements"] = (
                    "1) Apply QC masks first; 2) Split into contiguous unmasked blocks >=6 s (for 4 s Welch); "
                    "3) 0.5-45 Hz zero-phase 4th-order Butterworth bandpass + conditional 50 Hz notch inside block (trim 0.5 s edge margin); "
                    "4) Drop ANY 4 s segment touching a mask (never zero-pad partial segment)"
                )
                row["minimum_clean_data_requirement"] = ">=70% unmasked duration AND >=5 complete unmasked 4 s segments (>=12 s covered) in 30 s bins (>=10 segments in 60 s+)"
                row["window_specific_eligibility"] = (
                    "pre60:ELIGIBLE(>=10 segs); ictal:ELIGIBLE(>=5 segs); post_000_030:ELIGIBLE(>=5 segs); post_030_060:ELIGIBLE(>=5 segs); "
                    "post_060_120:ELIGIBLE; post_120_180:ELIGIBLE; post_180_300:ELIGIBLE; pooled_300s:ELIGIBLE. (8 s Welch DISALLOWED in 30 s bins)"
                )
                row["min_clean_observation_s"] = "12 s (>=5x4s) for 30 s bins; 22 s (>=10x4s) for 60 s bins"
                if fid == "EEG_REL_DELTA":
                    row["methodological_uncertainty"] = (
                        "4 s Hann (df=0.25 Hz, ENBW=0.375 Hz) main lobe around 0.50 Hz spans [0.00, 1.00] Hz, overlapping the 0.5 Hz HPF skirt and residual drift; "
                        "8 s Hann (0.125 Hz) doubles delta bin density (29 bins vs 15) at the cost of only ~6 segments/30 s & higher mask rejection. Behind-the-ear fields != 10-20 cortex."
                    )
                    row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                elif fid == "EEG_REL_BETA":
                    row["methodological_uncertainty"] = "Cranial/cervical sEMG leaks heavily into 13-30 Hz at behind-the-ear sites; cortical vs myogenic beta inseparable in 2-ch BTE EEG."
                    row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                elif fid == "EEG_SPECTRAL_ENTROPY":
                    row["methodological_uncertainty"] = "Broadband noise/EMG raises entropy equally with cortical desynchronization; strictly descriptive flatness metric (Inouye 1991)."
                    row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                else:
                    row["methodological_uncertainty"] = "Vigilance state (awake vs asleep) strongly modulates theta/alpha baseline; BTE geometry captures focal lateralized fields."
                    row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                rev_note = "REFINED_WELCH_4S_VS_8S_SEGMENT_COUNT_AND_MASK_FIRST_FILTER_ORDER"

            elif fid in ("EEG_HJORTH_ACTIVITY", "EEG_HJORTH_MOBILITY", "EEG_HJORTH_COMPLEXITY", "EEG_AMP_IQR_UV"):
                row["preprocessing_requirements"] = (
                    "1) Apply QC masks first; 2) Filter 0.5-40 Hz zero-phase Butterworth + conditional 50 Hz notch per contiguous unmasked block >=3 s (trim 0.5 s filter edges); "
                    "3) Compute differences strictly inside clean blocks (no differencing across mask jumps)"
                )
                row["window_specific_eligibility"] = "All macro and postictal sub-bins (30/60/120/300 s) when >=70% unmasked contiguous coverage holds"
                row["min_clean_observation_s"] = "21.0 s in 30 s bin; 42.0 s in 60 s bin"
                row["methodological_uncertainty"] = "1st/2nd derivatives (Mobility/Complexity) amplify high-frequency residual EMG noise; BTE amplitude scales smaller than 10-20 arrays."
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                rev_note = "REFINED_CONTIGUOUS_FILTER_EDGE_TRIMMING_AND_CLEAN_SEC"

            elif fid == "EEG_LOW_VOLT_PGES_PROXY":
                row["feature_name"] = "Exploratory Wearable Low-Voltage EEG Fraction (<10 uV Peak-to-Peak) [Non-PGES Indicator]"
                row["physiological_interpretation"] = (
                    "Measures ONLY local wearable behind-the-ear/cross-head voltage attenuation (<10 uV pp). "
                    "A voltage threshold on 2-channel BTE/CROSStop EEG does NOT establish clinical PGES (which requires full 10-20 scalp arrays & artifact confirmation)."
                )
                row["window_specific_eligibility"] = "Postictal sub-bins ONLY (0-30, 30-60, 60-120, 120-180, 180-300 s) when both EEG SD channels are simultaneously clean"
                row["min_clean_observation_s"] = "22.5 s (75% complete clean 1 s epochs) in 30 s bin"
                row["dimensional_compatibility"] = "2ch_montage_heterogeneity_warned (shorter inter-electrode spacing yields lower uV than 10-20 scalp)"
                row["methodological_uncertainty"] = (
                    "CRITICAL: 2-ch SensorDot spacing differs from clinical 10-20 chains; low-voltage attenuation is neither pan-cortical nor confirmed PGES. Retained strictly exploratory."
                )
                row["literature_evidence_tier"] = "EXPLORATORY_HYPOTHESIS (extrapolated from Lhatoo 2010 / Surges 2011 10-20 criteria)"
                rev_note = "REFINED_TERMINOLOGY_DISTINGUISHING_WEARABLE_LOW_VOLT_FROM_CONFIRMED_PGES"

            elif fid == "EEG_MONTAGE_INTERCH_RATIO":
                row["window_specific_eligibility"] = "pre60 & postictal sub-bins (30/60/120 s) strictly stratified by montage (26 BTEleft-CROSStop vs 16 BTEright-CROSStop vs 11 BTE-BTE)"
                row["min_clean_observation_s"] = "22.5 s (75% simultaneously clean in both EEG channels)"
                row["dimensional_compatibility"] = "montage_stratified_pair_ONLY (never pool bilateral vs CROSStop)"
                row["methodological_uncertainty"] = "Cross-head vs bilateral asymmetries reflect different dipole orientations; impedance differences can mimic hemispheric asymmetry."
                row["literature_evidence_tier"] = "EXPLORATORY_HYPOTHESIS"
                rev_note = "EXPLICIT_MONTAGE_STRATIFICATION_AND_TIMING_GATES"

        elif mod == "ecg":
            row["calibration_requirements"] = "Verified EDF physical_dimension='uV'; 49/53 runs available (excludes 4 no-ECG runs); sub-098 REVIEW_REQUIRED masked on mid-run flatlines"
            row["dimensional_compatibility"] = "1ch_single_lead_ECG_SD (peripheral cardiac intervals only; respiratory co-variates absent)"
            row["censoring_behaviour"] = "Never bridge NN intervals across QC masks; truncated runs right-censored without NN padding"

            if fid in ("ECG_MEAN_MEDIAN_HR", "ECG_RR_MEAN_STD", "ECG_SQI_CONFIDENCE"):
                row["preprocessing_requirements"] = (
                    "1) Apply QC masks first; 2) 0.5-40 Hz zero-phase bandpass within contiguous clean blocks >=5 s (trim 0.5 s filter edges); "
                    "3) Detect R-peaks, drop beats within 0.25 s of masks, enforce 300<=NN<=2000 ms & <=20-25% local 5-beat outlier filter; "
                    "4) Require beat_acceptance_ratio >= 0.80 & unmasked_duration >= 70%"
                )
                row["minimum_clean_data_requirement"] = ">=70% clean duration, >=0.80 NN beat acceptance ratio, and >=10 verified NN intervals (>=15 s)"
                row["window_specific_eligibility"] = "pre60, ictal (SQI >=0.70), post_000_030, post_030_060, post_060_120, post_120_180, post_180_300, pooled_300s"
                row["min_clean_observation_s"] = "18-21 s in 30 s bin (>=10 valid beats, >=0.80 SQI acceptance)"
                row["methodological_uncertainty"] = "Ictal myogenic noise lowers QRS SNR (ECG_SQI_CONFIDENCE gates validity); HR captures net chronotropic drive, not isolated autonomic tone."
                row["literature_evidence_tier"] = "DIRECT_EVIDENCE (Arbune 2020; Jeppesen 2015/2020) | GENERAL_SP_METHODOLOGY"
                rev_note = "REFINED_CLEAN_RR_EXCLUSION_0.25S_MASK_MARGIN_AND_0.80_BEAT_ACCEPTANCE"

            elif fid == "ECG_HRV_RMSSD":
                row["window_specific_eligibility"] = (
                    "pre60:PRIMARY; ictal:DISALLOWED(non-stationary/EMG); post_000_030:SECONDARY_ULTRA_SHORT(stationarity warning); "
                    "post_030_060:SECONDARY_ULTRA_SHORT; post_060_120:PRIMARY; post_120_180:PRIMARY; post_180_300:PRIMARY; pooled_300s:PRIMARY"
                )
                row["min_clean_observation_s"] = "21 s (>=15 consecutive pairs) in 30 s secondary; 42 s (>=20 consecutive pairs) in 60 s+ primary"
                row["methodological_uncertainty"] = "Steep postictal heart-rate deceleration produces trend non-stationarity inside 30 s windows; single missed beat corrupts squared differences."
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (Munoz 2015; Shaffer 2017) | DIRECT_EVIDENCE (Arbune 2020)"
                rev_note = "EXPLICIT_PER_WINDOW_PRIMARY_VS_SECONDARY_ULTRA_SHORT_GATES"

            elif fid == "ECG_HRV_SDNN":
                row["window_length_s"] = "120-180 (marginal/secondary); 180-300 & 0-300 pooled (preferred); DISALLOWED in pre60, 0-30, 30-60, 60-120, and ictal"
                row["minimum_clean_data_requirement"] = ">=120 s clean contiguous/near-contiguous duration (prefer 180-300 s), >=75% valid NN coverage, >=0.80 beat acceptance"
                row["window_specific_eligibility"] = (
                    "pre60:DISALLOWED(<120s); ictal:DISALLOWED; post_000_030:DISALLOWED; post_030_060:DISALLOWED; post_060_120:DISALLOWED; "
                    "post_120_180:SECONDARY(marginal); post_180_300:SECONDARY(>=120s); pooled_300s:PRIMARY_WITH_TREND_CAVEAT"
                )
                row["min_clean_observation_s"] = "120 s minimum (180-300 s preferred); 0 s in <120 s windows (ineligible)"
                row["methodological_uncertainty"] = (
                    "RESOLVED PHASE 21 INCONSISTENCY: preictal_60s removed from SDNN because Shaffer & Ginsberg (2017) & Munoz (2015) require >=120-300 s to resolve slow total variability cleanly."
                )
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (Task Force 1996; Shaffer 2017; Munoz 2015)"
                rev_note = "FIXED_60S_CONTRADICTION_DISALLOWED_IN_PRE60_AND_ALL_WINDOWS_LT_120S"

            elif fid == "ECG_HRV_FREQ_HF_LF":
                row["window_length_s"] = "300 s (5-min stationary conventional standard) preferred; 180-299 s exploratory sensitivity ONLY; DISALLOWED in pre60, ictal, 30/60/120 s, and truncated <180 s"
                row["minimum_clean_data_requirement"] = "300 s preferred (>=180 s strict exploratory floor) with <=5% artifact rejection AND verified quasi-stationary HR (slope check)"
                row["window_specific_eligibility"] = (
                    "pre60:DISALLOWED; ictal:DISALLOWED; post_000_030:DISALLOWED; post_030_060:DISALLOWED; post_060_120:DISALLOWED; "
                    "post_120_180:DISALLOWED; post_180_300:DISALLOWED(120s); pooled_300s:EXPLORATORY_STATIONARY_ONLY(180-300s if HR slope flat)"
                )
                row["min_clean_observation_s"] = "300 s conventional preferred (180 s exploratory minimum only with explicit non-stationarity rejection check)"
                row["physiological_interpretation"] = (
                    "EXPLORATORY frequency-domain tachogram descriptor only. Must NOT be interpreted as sympathetic/parasympathetic balance: "
                    "LF (0.04-0.15 Hz) mixes sympathetic, vagal, and baroreflex activity, 180 s holds only ~7.2 cycles of 0.04 Hz, and absent respiration invalidates fixed HF RSA bounds."
                )
                row["methodological_uncertainty"] = (
                    "1) 300 s is conventional short-term standard (180 s NOT automatically sufficient for 0.04 Hz LF); "
                    "2) Postictal HR recovery is inherently non-stationary; 3) Absent SpO2/respiratory rate confounds HF (0.15-0.40 Hz) interpretation."
                )
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (Task Force 1996; Shaffer 2017) | EXPLORATORY_HYPOTHESIS (postictal use)"
                rev_note = "ENFORCED_300S_PREFERRED_REFERENCE_NO_180S_ASSUMPTION_NO_LFHF_AUTONOMIC_BALANCE_CLAIM"

        elif mod == "emg":
            row["calibration_requirements"] = "Verified EDF physical_dimension='uV'; 49/53 runs available; rail threshold +-2587.95 uV strictly excluded"
            row["dimensional_compatibility"] = "1ch_scalar_sEMG_20_120Hz_passband_limited"
            row["censoring_behaviour"] = "Saturated blocks masked strictly prior to filtering/metric evaluation; truncated tails right-censored"
            if fid != "EMG_RAIL_SATURATION_FRACTION":
                row["preprocessing_requirements"] = (
                    "1) Exclude Phase 20 rail (+/-2587.95 uV), flatline, and EOF masks BEFORE filtering to prevent IIR step ringing; "
                    "2) Within contiguous clean segments >=3.0 s, apply 20-120 Hz zero-phase Butterworth bandpass; "
                    "3) Compute PSD per clean block: apply conditional 50 Hz IIR notch (Q=30-35, +100 Hz harmonic if needed) ONLY when narrowband 50 Hz +/-1 Hz power exceeds flanking median by >=4x (log notch_applied); "
                    "4) Trim 0.5 s boundary edges of each filtered block prior to amplitude/ZCR/PSD"
                )
                row["window_specific_eligibility"] = "pre60, ictal, post_000_030, post_030_060, post_060_120, post_120_180, post_180_300, pooled_300s when >=60% clean (>=70% MF)"
                row["min_clean_observation_s"] = "18-21 s in 30 s bin (>=10 s min in truncated/ictal)"
                row["methodological_uncertainty"] = (
                    "256 Hz sampling caps Nyquist at 128 Hz, truncating true tonic sEMG energy >120 Hz (critical for Median Frequency); "
                    "rail saturation masks reject peak amplitudes, making RMS/MAV lower bounds."
                )
                row["literature_evidence_tier"] = "DIRECT_EVIDENCE (Conradsen 2011; Beniczky 2014/2016) | GENERAL_SP_METHODOLOGY (Hudgins 1993) | SEIZEIT2_ADAPTATION (conditional 50 Hz notch & 256 Hz Nyquist)"
                rev_note = "REFINED_CONDITIONAL_50HZ_NOTCH_MASK_BEFORE_FILTER_AND_0.5S_EDGE_TRIM"
            else:
                row["window_specific_eligibility"] = "All windows across all 49 EMG runs (mandatory QC covariate)"
                row["min_clean_observation_s"] = "1 s (>0 expected samples)"
                row["methodological_uncertainty"] = "High rail fraction (>20% in sub-115/run-55 & sub-064/run-01) confirms severe truncation of peak contraction values."
                row["literature_evidence_tier"] = "SEIZEIT2_ADAPTATION"
                rev_note = "EXPLICIT_METADATA_ADDED"

        elif mod == "acc":
            row["censoring_behaviour"] = "Faulty axes excluded channel-wise without discarding healthy sibling axes; truncated postictal tails right-censored"
            if fid == "ACC_AXIS_MEAN_STD_G":
                row["calibration_requirements"] = "Per-axis calibrated 'g' verified (280/288 ch; excludes 6 stuck ACC Z and 2 defective [-1,0] ACC X)"
                row["dimensional_compatibility"] = "1ch_calibrated_axis_g (preserve X/Y/Z axis identity and EEG SD neck vs ECGEMG SD chest separation; never mix across axes/devices)"
                row["window_specific_eligibility"] = "All windows across all 50 MOV runs / 52 events on valid calibrated axes"
                row["min_clean_observation_s"] = "24 s (80% of 30 s bin)"
                row["methodological_uncertainty"] = "Static axis mean shifts reflect 3D gravitational posture change, not motion energy; R3 attenuation ticks slightly inflate raw axis SD."
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY | SEIZEIT2_ADAPTATION"
                rev_note = "REINFORCED_PER_AXIS_AND_NECK_CHEST_SEPARATION"

            elif fid == "ACC_VM_MEAN_STD_G":
                row["feature_name"] = "Three-Axis Vector Magnitude (VM3) Mean & SD [Intact 3-Axis Only]"
                row["mathematical_definition"] = "VM3_t = sqrt(a_x^2 + a_y^2 + a_z^2) strictly across 3 calibrated orthogonal axes on ONE SensorDot unit; Mean(VM3) & SD(VM3)"
                row["dimensional_compatibility"] = "3axis_orthogonal_calibrated_g_ONLY (STRICTLY NEVER pool with 2-axis ACC_VM2)"
                row["calibration_requirements"] = "All 3 axes X,Y,Z on target SensorDot calibrated 'g' (45/50 neck runs, 43/46 chest runs)"
                row["window_specific_eligibility"] = "All windows on 45 intact neck groups / 43 intact chest groups; DISALLOWED on 2-axis faulty runs (sub-068/05, 093/63, 096/30, 125/21, 125/37)"
                row["min_clean_observation_s"] = "24 s (80% of 30 s bin)"
                row["methodological_uncertainty"] = "Static baseline varies slightly ~0.97-1.03 g due to accelerometer gain/offset tolerances; R3 attenuation spikes transiently pull VM3 toward 0 g."
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (van Hees 2013) | DIRECT_EVIDENCE (Beniczky 2013; Bruno 2020)"
                rev_note = "MADE_STRICT_3AXIS_VM3_DISALLOWING_2AXIS_POOLING"

            elif fid == "ACC_DYNAMIC_ENMO_G":
                row["dimensional_compatibility"] = "3axis_orthogonal_calibrated_g_WITH_1G_GRAVITY_BASELINE_ONLY (cannot compute on 2-axis)"
                row["calibration_requirements"] = "All 3 axes calibrated 'g' + stationary mean VM3 offset check near 1.00 +/- 0.05 g"
                row["window_specific_eligibility"] = "Same intact 3-axis subset only (45 neck / 43 chest runs); DISALLOWED on degraded 2-axis devices"
                row["min_clean_observation_s"] = "24 s (80% of 30 s bin)"
                row["methodological_uncertainty"] = "Minor DC calibration offset shifts baseline ENMO bias non-linearly due to max(0, VM3-1); max(0, .) clips downward R3 ticks below 1 g."
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (van Hees 2013) | SEIZEIT2_ADAPTATION"
                rev_note = "EXPLICIT_3AXIS_AND_1G_OFFSET_REQUIREMENT"

            elif fid == "ACC_HP_DYN_VAR_G2":
                row["feature_name"] = "Per-Axis High-Pass Filtered Dynamic Acceleration Variance (Axis-Count Stratified)"
                row["mathematical_definition"] = (
                    "0.25-10 Hz zero-phase bandpass per valid axis INSIDE contiguous clean blocks (trim 2 s edge margin for 0.25 Hz corner); "
                    "DynVar = mean_{valid axes}(Var(a_hp,axis)), analyzed STRICTLY within K=3 vs K=2 axis_count strata"
                )
                row["preprocessing_requirements"] = "1) Mask EOF gaps first; 2) 0.25-10 Hz zero-phase Butterworth bandpass per contiguous segment (>=10 s) with 2 s edge trim to suppress 0.25 Hz startup transient"
                row["dimensional_compatibility"] = "stratified_dynamic_variance_K3_vs_K2_SEPARATE (do not pool 2-axis planar variance blindly with 3-axis isotropic variance without axis-count covariate)"
                row["calibration_requirements"] = ">=2 valid calibrated 'g' axes on target SensorDot; record exact active_axes string (XYZ vs XY vs YZ)"
                row["window_specific_eligibility"] = "All windows across 50 MOV runs (45 K=3 + 5 K=2 neck; 43 K=3 + 3 K=2 chest)"
                row["min_clean_observation_s"] = "24 s (80% of 30 s bin, >=10 s contiguous for 0.25 Hz HPF)"
                row["methodological_uncertainty"] = (
                    "1) High-pass filtering causes ringing around single-sample R3 dips (pair with ACC_R3_DENSITY_AND_DELTA); "
                    "2) Missing Z/X motion in K=2 runs reduces variance differently depending on limb/head trajectory orientation."
                )
                row["literature_evidence_tier"] = "GENERAL_SP_METHODOLOGY (van Hees 2013) | SEIZEIT2_ADAPTATION"
                rev_note = "REFINED_K2_VS_K3_STRATIFICATION_AND_0.25HZ_HPF_EDGE_TRIM"

            elif fid == "ACC_IMMOBILITY_FRACTION":
                row["dimensional_compatibility"] = "3axis_calibrated_ENMO_preferred (45 neck / 43 chest runs); keep neck vs chest independent"
                row["calibration_requirements"] = "Intact 3-axis calibrated SensorDot group (calibrated 'g')"
                row["window_specific_eligibility"] = "pre60 & postictal sub-bins (30/60/120/300 s) on intact 3-axis devices"
                row["min_clean_observation_s"] = "24 s (80% complete 1 s epochs in 30 s bin)"
                row["methodological_uncertainty"] = "Postictal immobility threshold (0.020 g) requires stationary sensitivity check; quiet nocturnal sleep produces identical ACC immobility."
                row["literature_evidence_tier"] = "DIRECT_EVIDENCE (Bruno 2020) | SEIZEIT2_ADAPTATION"
                rev_note = "EXPLICIT_3AXIS_AND_SLEEP_CONFOUND_LIMITATIONS"

        elif mod == "acc_r3_diagnostic":
            row["window_specific_eligibility"] = "All windows across 280 calibrated ACC channels (strictly parallel read-only sensitivity audit)"
            row["min_clean_observation_s"] = "Same as target ACC metric (>=24 s / 80%)"
            row["dimensional_compatibility"] = "per_axis_sensitivity_audit"
            row["calibration_requirements"] = "Calibrated ACC channels (280/288 ch); excluded on faulty quantized ACC Z"
            row["censoring_behaviour"] = "Read-only parallel run; NEVER modifies original samples or masks active ictal motion globally"
            row["methodological_uncertainty"] = "Hardware/firmware root cause unresolved; sharp convulsive spikes in 29 channels trigger R3 alongside true periodic attenuation."
            row["literature_evidence_tier"] = "EXPLORATORY_HYPOTHESIS"
            rev_note = "PRESERVED_READ_ONLY_EXPERIMENTAL_AUDIT"

        elif mod == "mov_gyr":
            row["window_specific_eligibility"] = "Optional exploratory comparison on pre60/postictal ONLY (excluded from primary/secondary recovery pipeline)"
            row["min_clean_observation_s"] = "24 s (80%)"
            row["dimensional_compatibility"] = "within_channel_dimensionless_ratio_ONLY (cross-channel/cross-run scale unverified)"
            row["calibration_requirements"] = "PHYSICAL UNITS UNVERIFIED ('g' reported in header on 267/267 GYR ch); calibrated deg/s INELIGIBLE"
            row["censoring_behaviour"] = "Exclude 2 defective GYR B channels; no cross-axis or unit inference"
            row["methodological_uncertainty"] = "Missing physical sensitivity factor (LSB per deg/s) renders absolute rotational energy invalid."
            row["literature_evidence_tier"] = "EXPLORATORY_HYPOTHESIS"
            rev_note = "EXPLICIT_CALIBRATION_INELIGIBILITY_CONFIRMED"

        elif mod == "trajectory":
            row["calibration_requirements"] = "Inherits target primary modality's verified physical calibration (same channel & montage)"
            row["dimensional_compatibility"] = "within_modality_within_channel_trajectory_ONLY (cross-device sync UNVERIFIED)"
            row["censoring_behaviour"] = "Strictly right-censored at min(300.0 s, postictal_available_s); 6 truncated events NEVER imputed or forward-filled"

            if fid == "TRAJ_DELTA_PREICTAL_BASELINE":
                row["mathematical_definition"] = (
                    "Delta(w_k) = F(w_k) - F_pre_loc (bounded/linear metrics) OR log10(F(w_k)/max(F_pre_loc, eps)) (positive skewed power/RMS), "
                    "plus standardized effect Z_delta(w_k) = (F(w_k) - F_pre_mean) / max(SD_pre_sub, eps_floor) when >=4 clean 15 s preictal sub-epochs allow estimating baseline variability SD_pre_sub"
                )
                row["preprocessing_requirements"] = (
                    "Compute F_pre_loc and baseline spread (IQR_pre_sub / SD_pre_sub across four 15 s sub-epochs of preictal_60s) strictly within SAME channel/montage; "
                    "preserve non-monotonic bin vector [0-30, 30-60, 60-120, 120-180, 180-300] without smoothing"
                )
                row["window_specific_eligibility"] = "Each bin w_k eligible independently whenever BOTH pre60 baseline AND w_k meet >=70% clean coverage (truncated bins=UNOBSERVED)"
                row["min_clean_observation_s"] = ">=42 s in pre60 AND bin clean threshold in target w_k"
                row["methodological_uncertainty"] = "Preictal 60 s may reflect pre-seizure arousal/agitation rather than stationary resting wakefulness; awake/asleep shifts bias baseline."
                row["literature_evidence_tier"] = "SEIZEIT2_ADAPTATION | GENERAL_SP_METHODOLOGY"
                rev_note = "ADDED_BASELINE_SUBEPOCH_VARIABILITY_AND_EXPLICIT_NORMALIZATION_RULES"

            elif fid == "TRAJ_POSTICTAL_SLOPE":
                row["preprocessing_requirements"] = (
                    "Theil-Sen median pairwise slope over observed bin midpoints [15, 45, 90, 150, 240 s] inside [0, 300 s]; "
                    "MUST report non-monotonicity diagnostic (e.g. Spearman monotonicity / sign reversals) alongside slope; NEVER extrapolate beyond last observed bin"
                )
                row["window_specific_eligibility"] = "Full 300 s tier (49 events) + >=120 s censored tier (50-52 events depending on modality); DISALLOWED on sub-115/52 (1 s), 125/37 (10 s), 093/63 (49 s)"
                row["min_clean_observation_s"] = ">=3 valid observed bins spanning >=120 s within [0, 300 s]"
                row["methodological_uncertainty"] = "Biphasic recovery (initial PGES-like drop -> delta surge -> later fade) violates linearity, attenuating any single linear/Theil-Sen slope."
                row["literature_evidence_tier"] = "SEIZEIT2_ADAPTATION | EXPLORATORY_HYPOTHESIS"
                rev_note = "ADDED_NONMONOTONIC_DIAGNOSTIC_AND_NO_EXTRAPOLATION_RULE"

            elif fid == "TRAJ_TIME_TO_BASELINE_CENSORED":
                row["mathematical_definition"] = (
                    "T_stat_ret = midpoint t_k of FIRST of >=2 CONSECUTIVE valid postictal bins satisfying |F(w_k) - F_pre_loc| <= max(k_tol * IQR_pre_sub, eps_floor) "
                    "(sensitivity tol: k_tol=1.5 baseline IQR or +/-20% relative band when degenerate), with delta_obs=1 ONLY when persistence holds; else right-censored at min(300.0, postictal_available_s)"
                )
                row["physiological_interpretation"] = (
                    "Measures strictly STATISTICAL return toward an individual's preictal_60s signal envelope (event=1 requires >=2 consecutive bins for persistence). "
                    "MUST NOT be interpreted as clinical recovery, neurological awakening, or absence of postictal vulnerability."
                )
                row["window_specific_eligibility"] = "Tier 1 (49 full 300 s events) + Tier 2 (all 55 events survival right-censored at min(300 s, postictal_available_s))"
                row["min_clean_observation_s"] = "Valid pre60 (>=42 s, >=3 sub-epochs) + >=2 observed postictal bins for recovery event; >=1 bin for censoring record"
                row["methodological_uncertainty"] = (
                    "1) Tolerance cutoff k_tol is a statistical convention, not a validated clinical cutoff; "
                    "2) Many FBTCS recover slowly (>5-15 min), making 300 s censoring frequent; 3) Terminal-bin crossings (180-300 s) lack a subsequent bin to verify persistence."
                )
                row["literature_evidence_tier"] = "EXPLORATORY_HYPOTHESIS"
                rev_note = "ADDED_PERSISTENCE_GE2_BINS_STATISTICAL_TOLERANCE_AND_CLINICAL_NON_EQUIVALENCE"

        row["revision_notes_phase21a"] = rev_note
        out_rows.append(row)

    # Insert explicit separated 2-axis planar Vector Magnitude (ACC_VM2_MEAN_STD_G) after ACC_VM_MEAN_STD_G
    vm2_row = {
        "feature_id": "ACC_VM2_MEAN_STD_G",
        "modality": "acc",
        "feature_name": "Two-Axis Planar Acceleration Vector Magnitude (VM2) [Degraded 2-Axis Subset Only]",
        "mathematical_definition": "VM2_t = sqrt(a_1^2 + a_2^2) over the 2 valid calibrated axes of a device missing 1 axis (e.g. XY on stuck-Z runs, YZ on unscaled-X runs); NEVER subtract 1.0 g and NEVER pool with ACC_VM_MEAN_STD_G (VM3)",
        "required_signal": "mov:devices with exactly 2 valid calibrated ACC axes where 3rd axis is excluded/defective (sub-068/05, 093/63, 096/30, 125/21, 125/37)",
        "units": "g (2D planar projection ONLY)",
        "sampling_rate_hz": "25",
        "window_length_s": "60 (pre); var 30-661 (ictal); 30/60/120 postictal bins; 300 pooled",
        "preprocessing_requirements": "Same-device calibrated 2-axis samples with EOF masks applied; strictly log excluded axis identity (missing Z vs missing X); NEVER compute ENMO or combine with 3-axis VM3",
        "minimum_clean_data_requirement": ">=80% simultaneously unmasked samples across the 2 valid axes",
        "artifact_sensitivity": "2D norm varies between 0 g and 1 g purely from changes in static 3D gravity projection along the missing orthogonal axis",
        "qc_eligibility_requirements": "structural_valid=True; exactly 2 calibrated axes on target SensorDot while 3rd axis is excluded; keep neck vs chest separate",
        "missing_data_handling": "Do NOT zero-fill faulty 3rd axis; analyze ONLY inside degraded 2-axis sensitivity strata matching identical axis pair (XY vs YZ)",
        "physiological_interpretation": "Planar 2-axis acceleration magnitude ONLY; confounded by static posture tilt into the unmeasured 3rd axis and strictly non-equivalent to 3-axis VM3",
        "literature_support_required": "REF_VANHEES2013;REF_BHAGUBAI2025",
        "priority": "exploratory",
        "implementation_status": "not implemented",
        "window_specific_eligibility": "Exploratory fallback ONLY on the 5 runs lacking 3 intact ACC axes per SensorDot (sub-068/05, 093/63, 096/30, 125/21, 125/37)",
        "min_clean_observation_s": "24 s (80% of 30 s bin)",
        "dimensional_compatibility": "2axis_planar_XY_or_YZ_ONLY (INCOMMENSURABLE with 3axis VM3; strictly separate strata)",
        "calibration_requirements": "2 valid calibrated 'g' axes; 3rd axis documented excluded",
        "censoring_behaviour": "Truncated postictal tails right-censored without axis imputation",
        "methodological_uncertainty": "Missing orthogonal gravity component breaks rotation invariance; axis-wise high-pass dynamic variance (ACC_HP_DYN_VAR_G2) is strongly preferred over raw VM2.",
        "literature_evidence_tier": "SEIZEIT2_ADAPTATION | EXPLORATORY_HYPOTHESIS",
        "revision_notes_phase21a": "NEW_PHASE21A_ROW_SEPARATING_2AXIS_VM2_FROM_3AXIS_VM3",
    }

    idx_vm3 = next(i for i, r in enumerate(out_rows) if r["feature_id"] == "ACC_VM_MEAN_STD_G")
    out_rows.insert(idx_vm3 + 1, vm2_row)

    fieldnames = list(base_rows[0].keys()) + NEW_COLS
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            for col in fieldnames:
                assert r.get(col, "").strip(), f"Empty col {col} on {r['feature_id']}"
            for ref in [x.strip() for x in r["literature_support_required"].split(";") if x.strip()]:
                assert ref in valid_refs, f"Unknown ref {ref} on {r['feature_id']}"
            assert r["implementation_status"] == "not implemented"
            w.writerow(r)

    print(f"PHASE21A_MATRIX_OK rows={len(out_rows)} cols={len(fieldnames)} preserved_35={len(base_rows)}")


if __name__ == "__main__":
    build_refinements()
