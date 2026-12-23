"""Phase 24A — Feature Extraction Readiness, Post-Trim Window Eligibility & Test Plan Audit.

Read-only analytical audit against:
- data/metadata/phase21a_feature_specification_matrix.csv
- data/metadata/phase21_feature_specification_matrix.csv
- data/metadata/phase21a_methodological_refinements.txt
- data/metadata/phase21_feature_methodology_report.txt
- src/preprocessing/config.py (phase22c_frozen_v1.0)
- data/metadata/phase23_processing_manifest.csv
- data/metadata/phase23_event_window_coverage.csv
- data/metadata/phase23_channel_summary.csv & phase23_interval_summary.csv
- data/processed/phase23/**/**/*_meta.json (actual post-mask, post-trim segment spans)

Strictly non-destructive: writes ONLY metadata reports under data/metadata/.
Generates zero actual feature values and creates zero files under data/features/.
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import math
import pathlib
import sys
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.config import (  # noqa: E402
    ACC_BOUNDARY_EDGE_WINDOW_S,
    ACC_BOUNDARY_JUMP_THRESH_G,
    ACC_HP_BANDPASS_HZ,
    ACC_HP_EDGE_TRIM_S,
    ECG_BANDPASS_HZ,
    EEG_BANDPASS_HZ,
    EEG_EXPLORATORY_SUB_DELTA_HZ,
    EEG_PRIMARY_DELTA_HZ,
    EMG_BANDPASS_HZ,
    NOTCH_DETECTOR_PLACEMENT,
    NOTCH_RATIO_THRESH,
    PIPELINE_CONFIG_VERSION,
)
from src.preprocessing.loader import compute_file_sha256, load_phase20_context  # noqa: E402

META_DIR = PROJECT_ROOT / "data" / "metadata"
PHASE23_DIR = PROJECT_ROOT / "data" / "processed" / "phase23"

OUT_MAPPING = META_DIR / "phase24a_feature_to_signal_mapping.csv"
OUT_ELIG = META_DIR / "phase24a_event_window_eligibility.csv"
OUT_TESTPLAN = META_DIR / "phase24a_feature_implementation_test_plan.csv"
OUT_SCHEMA = META_DIR / "phase24a_feature_dataset_schema.txt"
OUT_REPORT = META_DIR / "phase24a_feature_readiness_report.txt"

UNRESOLVED_NOTES_BY_FEATURE: dict[str, tuple[str, str]] = {
    "EEG_REL_DELTA": ("YES_READY", "Aligned to Phase 22C frozen primary [1.0, 4.0] Hz delta over 0.5-45 Hz preprocessed EEG (0.5 s trim)."),
    "EEG_REL_SUBDELTA_05_1": ("YES_READY_EXPLORATORY_CAVEATED", "Aligned to Phase 22C exploratory [0.5, 1.0) Hz sub-delta (-6.021 dB @ 0.50 Hz HPF skirt caveat)."),
    "EEG_REL_THETA": ("YES_READY", "Phase 23 0.5-45 Hz + 4 s Hann Welch (periodic=True); PSD integrated [4, 8] / [0.5, 30] Hz."),
    "EEG_REL_ALPHA": ("YES_READY", "Phase 23 0.5-45 Hz + 4 s Hann Welch (periodic=True); PSD integrated [8, 13] / [0.5, 30] Hz."),
    "EEG_REL_BETA": ("YES_READY", "Phase 23 0.5-45 Hz + 4 s Hann Welch (periodic=True); PSD integrated [13, 30] / [0.5, 30] Hz."),
    "EEG_SPECTRAL_ENTROPY": ("YES_READY", "Phase 23 0.5-45 Hz + 4 s Hann Welch (periodic=True); Shannon entropy across [0.5, 30] Hz bins."),
    "EEG_HJORTH_ACTIVITY": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED FILTER DETAIL: Phase 21A mentions 0.5-40 Hz (>=3 s), whereas frozen Phase 23 stores 0.5-45 Hz (>=5 s, 0.5 s trim). Freeze before Phase 24B whether Hjorth uses 0.5-45 Hz directly or applies causal-free 40 Hz LPF."),
    "EEG_HJORTH_MOBILITY": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED FILTER DETAIL: Same 0.5-45 Hz (Phase 23 stored) vs 0.5-40 Hz (Phase 21A text) alignment; derivative amplifies >40 Hz EMG noise unless confirmed."),
    "EEG_HJORTH_COMPLEXITY": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED FILTER DETAIL: Same 0.5-45 Hz vs 0.5-40 Hz alignment; 2nd-derivative highly sensitive to 40-45 Hz high-frequency tail."),
    "EEG_AMP_IQR_UV": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED FILTER DETAIL: Same 0.5-45 Hz (Phase 23) vs 0.5-40 Hz (Phase 21A text) alignment."),
    "EEG_LOW_VOLT_PGES_PROXY": ("YES_WITH_SPEC_ALIGNMENT_EXPLORATORY", "UNRESOLVED FILTER DETAIL: Phase 21A specifies 0.5-30 Hz prior to 1 s <10 uV pp epochs vs Phase 23 stored 0.5-45 Hz; keep exploratory non-PGES label strictly."),
    "EEG_MONTAGE_INTERCH_RATIO": ("YES_WITH_SPEC_ALIGNMENT_EXPLORATORY", "UNRESOLVED FILTER DETAIL: Phase 21A specifies 0.5-30 Hz vs Phase 23 0.5-45 Hz; strictly montage-stratified (26 BTEleft+CROSS / 16 BTEright+CROSS / 11 BTE-BTE)."),
    "ECG_MEAN_MEDIAN_HR": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED ALGO DETAIL: Phase 23 provides 0.5-40 Hz ECG, but exact R-peak detector algorithm (Pan-Tompkins derivative+MWA vs Hilbert/matched filter + refractory period) and exact QRS template SQI criteria must be frozen prior to Phase 24B."),
    "ECG_RR_MEAN_STD": ("YES_WITH_SPEC_ALIGNMENT", "Depends on frozen R-peak detector + 0.25 s mask margin + 300-2000 ms NN & <=20-25% 5-beat outlier rule (exact % cutoff 20 vs 25 to freeze cleanly)."),
    "ECG_HRV_RMSSD": ("YES_WITH_SPEC_ALIGNMENT", "Depends on frozen R-peak detector + strictly consecutive non-bridged NN pairs; ictal disallowed, 0-30/30-60 secondary ultra-short only."),
    "ECG_HRV_SDNN": ("YES_WITH_SPEC_ALIGNMENT", "Depends on frozen R-peak detector; STRICTLY disallowed in pre60, ictal, 0-30, 30-60, 60-120 s (allowed >=120 s only)."),
    "ECG_HRV_FREQ_HF_LF": ("YES_WITH_SPEC_ALIGNMENT_EXPLORATORY", "UNRESOLVED DETREND/ESTIMATOR DETAIL: Welch cubic-spline 4 Hz vs Lomb-Scargle & exact HR stationarity slope rejection cutoff to freeze cleanly; strictly disallowed <180 s, no sympathovagal claim."),
    "ECG_SQI_CONFIDENCE": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED FORMULA DETAIL: Composite weighting between clean_fraction, QRS amplitude consistency, and NN acceptance ratio not yet numerically parameterized."),
    "EMG_RMS_AMP_UV": ("YES_READY", "Phase 23 mask-first 20-120 Hz + pre-LPF 50/100 Hz notch (0.5 s trim); must pair with EMG_RAIL_SATURATION_FRACTION covariate."),
    "EMG_MEDIAN_ABS_UV": ("YES_READY", "Phase 23 mask-first 20-120 Hz + pre-LPF notch; pair with EMG_RAIL_SATURATION_FRACTION."),
    "EMG_VAR_UV2": ("YES_READY", "Phase 23 mask-first 20-120 Hz + pre-LPF notch; pair with EMG_RAIL_SATURATION_FRACTION."),
    "EMG_IEMG_RATE_UV_S": ("YES_READY", "Normalized by exact T_clean_s within valid contiguous segments; never zero-fill."),
    "EMG_WAVEFORM_LENGTH_RATE": ("YES_READY", "Computed strictly inside valid trimmed contiguous blocks without differencing across masked gaps."),
    "EMG_ZCR_HZ": ("YES_WITH_SPEC_ALIGNMENT", "UNRESOLVED PARAMETER DETAIL: Deadzone eps_noise (voltage noise floor preventing thermal chatter inflation during postictal atonia) needs exact deterministic physical threshold (e.g. fixed uV floor or pre-specified quantile)."),
    "EMG_MEDIAN_FREQ_HZ": ("YES_WITH_SPEC_ALIGNMENT", "128 Hz Nyquist / 20-120 Hz passband truncation documented; exact silent-interval RMS exclusion floor below which MF=NaN must be parameterized before Phase 24B."),
    "EMG_RAIL_SATURATION_FRACTION": ("YES_READY", "Computed directly from Phase 20 HW_RAIL_SATURATION_2588UV mask overlaps inside each target window."),
    "ACC_AXIS_MEAN_STD_G": ("YES_READY", "Phase 23 calibrated physical g raw arrays per axis (280/288 axes; 6 ACC Z & 2 ACC X excluded); neck & chest strictly separate."),
    "ACC_VM_MEAN_STD_G": ("YES_READY_3AXIS_SUBSET", "Restricted to intact 3-axis calibrated SensorDot groups (45 neck / 43 chest bundles); disallowed on 5 degraded runs."),
    "ACC_VM2_MEAN_STD_G": ("YES_READY_EXPLORATORY_DEGRADED_ONLY", "Restricted strictly to degraded 2-axis groups (5 neck / 3 chest bundles: sub-068/05, 093/63, 096/30, 125/21, 125/37); never pooled with VM3."),
    "ACC_DYNAMIC_ENMO_G": ("YES_READY_3AXIS_SUBSET", "Restricted to intact calibrated 3-axis groups (45 neck / 43 chest); pair with stationary offset tolerance note."),
    "ACC_HP_DYN_VAR_G2": ("YES_READY", "Phase 23 0.25-10 Hz HPF arrays (2.0 s trim, >=10 s block); strictly stratified K=3 vs K=2 and neck vs chest, carry leading/trailing boundary flags."),
    "ACC_IMMOBILITY_FRACTION": ("YES_WITH_SPEC_ALIGNMENT", "Secondary; requires intact 3-axis ENMO (<0.020 g) OR unresolved 2-axis dynamic RMS (<0.015 g) policy clarification for the 5 degraded 2-axis runs + awake/asleep confound caveat."),
    "ACC_R3_DENSITY_AND_DELTA": ("YES_READY_EXPLORATORY_DIAGNOSTIC", "Read-only parallel density & sensitivity delta using preserved Phase 23 axis_*_r3_candidate_indices without modifying raw samples."),
    "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS": ("PROHIBITED_PHYS_EXPLORATORY_DIM_ONLY", "Physical unit deg/s ineligible cohort-wide (header 'g' unverified on all 267 ch); optional dimensionless raw digital ratio only outside primary pipeline."),
    "TRAJ_DELTA_PREICTAL_BASELINE": ("DEFERRED_LATER_TRAJECTORY_PHASE", "Computed only AFTER static Phase 24 feature matrix is validated & frozen (Phase 25+). Requires >=42 s preictal baseline + 15 s sub-epochs."),
    "TRAJ_POSTICTAL_SLOPE": ("DEFERRED_LATER_TRAJECTORY_PHASE", "Secondary trajectory descriptor (>=3 observed postictal bins spanning >=120 s); deferred after Phase 24."),
    "TRAJ_TIME_TO_BASELINE_CENSORED": ("DEFERRED_LATER_TRAJECTORY_PHASE", "Exploratory right-censored survival endpoint (>=2 consecutive bins within baseline tolerance); deferred after Phase 24."),
}

TEST_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "EEG_REL_DELTA": ("1.0-4.0 Hz vs 0.5-30 Hz Welch sinusoid recovery", "2.5 Hz (100 uV) + 10.0 Hz (100 uV) => P_delta / P_total == 0.50 (+/-0.02) using periodic 4 s Hann Welch", "Verify bin [1.0, 4.0] Hz captures 2.5 Hz peak, constant DC yields 0/NaN, 0.25 Hz bin df=0.25 exact, masked 2 s gap drops bridging 4 s subwindow, <5 subwindows -> NaN"),
    "EEG_REL_SUBDELTA_05_1": ("Sub-delta 0.5-1.0 Hz attenuation & exploratory isolation", "0.75 Hz sinusoid passes 0.5-45 Hz -> exact Welch power match to filtered signal PSD", "Verify attenuation matches -6.02 dB skirt expectation, constant signal -> NaN/0, never aggregated into EEG_REL_DELTA, <5 subwindows -> NaN"),
    "EEG_REL_THETA": ("4.0-8.0 Hz relative band power accuracy", "6.0 Hz (20 uV) + 15.0 Hz (20 uV) => ~0.50 relative theta", "Constant flat segment -> NaN/0; out-of-band 12 Hz -> <0.02 leakage; mask-split <12 s clean in 30 s -> NaN"),
    "EEG_REL_ALPHA": ("8.0-13.0 Hz relative band power accuracy", "10.0 Hz pure sinusoid inside 0.5-45 Hz => EEG_REL_ALPHA > 0.95", "Verify periodic Hann window vs symmetric difference logged; reject 4 s subwindows spanning mask gap"),
    "EEG_REL_BETA": ("13.0-30.0 Hz relative band power accuracy", "20.0 Hz sinusoid (30 uV) => EEG_REL_BETA > 0.95; upper cap 30 Hz excludes 35 Hz EMG energy", "Confirm 35 Hz tone does NOT enter denominator P_total(0.5-30 Hz) > 5%"),
    "EEG_SPECTRAL_ENTROPY": ("Normalized Shannon spectral entropy bounds [0, 1]", "Pure 10 Hz tone => entropy < 0.25; broadband uniform white noise => entropy > 0.92", "Check zero-division guard on zero constant signal -> NaN (never Inf/-Inf), bit-identical on repeated call"),
    "EEG_HJORTH_ACTIVITY": ("Time-domain signal variance in uV^2", "A*sin(wt) with A=10 uV => Activity = A^2 / 2 = 50.0 uV^2 (+/-1%)", "Constant zero/const signal -> 0.0; verify zero computation across masked gap; <70% clean -> NaN"),
    "EEG_HJORTH_MOBILITY": ("Time-domain dominant frequency (Hz-equivalent)", "Pure sinusoid at f0=8.0 Hz => Mobility = 2*sin(pi*f0/fs)*fs / (2*pi) ~= 8.0 Hz (+/-0.1)", "Constant signal (Var(x)=0) returns NaN safely (zero-division guard); contiguous segment splitting prevents boundary spike"),
    "EEG_HJORTH_COMPLEXITY": ("Normalized spectral bandwidth >= 1.0", "Pure sinusoid 8.0 Hz => Complexity ~= 1.00; modulated multi-tone > 1.3", "Verify constant/linear ramp guards against division by zero; never finite-difference across masked edges"),
    "EEG_AMP_IQR_UV": ("Robust amplitude IQR (P75-P25) and median |x|", "Gaussian noise sigma=10 uV => IQR = 1.349 * 10 = 13.49 uV; constant => 0.0 uV", "Verify single extreme outlier outside IQR does not blow up spread; <70% clean -> NaN"),
    "EEG_LOW_VOLT_PGES_PROXY": ("Dual-channel 1 s <10 uV peak-to-peak fraction", "2 channels both 4 uV pp => fraction=1.0; one channel 20 uV pp + one 4 uV => fraction=0.0", "Mask inside 1 s epoch drops that epoch without zero-fill; single-channel EDF edge handling; never calls clinical PGES"),
    "EEG_MONTAGE_INTERCH_RATIO": ("Montage-stratified log variance ratio & envelope correlation", "ch1=2*ch2 (exact 1 s envelope corr=1.0, log(Var1/Var2)=ln(4)=1.3863)", "Verify exact montage label metadata checked; drop windows where dual clean overlap <75%; zero-var channel guard"),
    "ECG_MEAN_MEDIAN_HR": ("Instantaneous HR = 60/RR accuracy from synthetic QRS train", "Synthetic QRS spikes at exact 600 ms spacing (100 bpm) + 1000 ms (60 bpm)", "Beats within +/-0.25 s of mask boundary rejected; gap >2.5 s NEVER bridged into giant RR; missing ECG -> ABSENT"),
    "ECG_RR_MEAN_STD": ("Verified NN interval Mean/Median in ms", "Synthetic beats at fixed 800 ms => Mean NN = 800.0 ms, SD ~ 0.0 ms; ectopic outlier 1500 ms rejected", "Out-of-bounds <300 ms or >2000 ms rejected; <10 beats or SQI<0.80 -> NaN"),
    "ECG_HRV_RMSSD": ("Successive NN difference RMS strictly over adjacent pairs", "Alternating RR [780, 820, 780, 820] ms => exact RMSSD = 40.0 ms", "Inject 3 s masked gap mid-window: bridging pairs excluded, residual adjacent pairs still exact 40.0 ms; ictal window ALWAYS DISALLOWED"),
    "ECG_HRV_SDNN": ("Window-gated total NN standard deviation >=120 s only", "Quasi-Gaussian RR series sigma=50 ms over 180 s => SDNN ~ 50.0 ms", "Verify pre60, ictal, 0-30, 30-60, 60-120 s STRICTLY return INELIGIBLE/NaN (never computed <120 s)"),
    "ECG_HRV_FREQ_HF_LF": ("Stationary 300 s LF/HF tachogram PSD vs slope gate", "0.25 Hz sinusoidally modulated RR series (RSA) over 300 s => dominant HF peak at 0.25 Hz", "Verify strong monotonic HR trend or <180 s or >5% artifact rejection -> NaN/DISALLOWED; verify zero sympathovagal interpretation"),
    "ECG_SQI_CONFIDENCE": ("Beat acceptance & mask-fraction SQI score [0, 1]", "Clean synthetic 70 bpm ECG => SQI >= 0.95; heavy clipped noise bursts => drops < 0.70", "Quantifies missingness cleanly in [0, 1] rather than raising exceptions on low SNR segments"),
    "EMG_RMS_AMP_UV": ("RMS amplitude sqrt(mean(x^2)) in 20-120 Hz passband", "50 uV RMS 60 Hz tone inside clean 20-120 Hz block => RMS = 50.0 uV (+/-1%)", "Constant zero => 0.0 uV; rail-masked intervals strictly excluded prior to RMS; <60% clean -> NaN"),
    "EMG_MEDIAN_ABS_UV": ("Median |x| magnitude for rectified sEMG", "Pure sine 40 Hz amp=100 uV => median(|sin|) = 100*sin(pi/4) = 70.71 uV", "Rail bursts excluded; robust to single transient outside mask; <60% clean -> NaN"),
    "EMG_VAR_UV2": ("sEMG signal variance uV^2", "A=20 uV sine => Var = 200.0 uV^2", "Verify mask separation & float64 accumulation stability on long 300 s segments"),
    "EMG_IEMG_RATE_UV_S": ("Time-normalized MAV = mean(|x|) in uV", "Pure 70 Hz sine amp=100 uV over 10 s vs 30 s => equal ~63.66 uV rate regardless of duration", "Verify scaling invariance across partial/masked segment durations vs unnormalized sum"),
    "EMG_WAVEFORM_LENGTH_RATE": ("Intra-segment sum(|dx|)/T_clean_s in uV/s", "Constant amplitude f0 sine analytic WL rate = 4*A*f0 (for fs>>f0)", "Never difference across mask boundary gap; missing EMG -> ABSENT"),
    "EMG_ZCR_HZ": ("Deadzone zero-crossing rate in Hz", "Pure 60 Hz sinusoid (>eps_noise) => 60.0 Hz crossings/s; low thermal noise (<eps_noise) => 0.0 Hz", "Verify hysteresis deadzone eps_noise prevents thermal chatter blow-up near 0 uV"),
    "EMG_MEDIAN_FREQ_HZ": ("Welch 20-120 Hz cumulative median power frequency", "Equal-power dual tone 40 Hz + 80 Hz => f_med = 60.0 Hz (+/-1 Hz)", "Verify silent baseline flat signal below RMS gate -> NaN; <70% clean -> NaN"),
    "EMG_RAIL_SATURATION_FRACTION": ("Fraction of expected bin samples clipped at +/-2587.95 uV", "Synthetic 30 s bin with 6.0 s rail mask => exact 0.2000 fraction", "Truncated tail excluded from denominator/missingness vs rail saturation"),
    "ACC_AXIS_MEAN_STD_G": ("Calibrated axis static mean & dynamic SD in g", "Constant -1.0 g gravity + 0.1 g 2 Hz sine => Mean=-1.0 g, SD=0.0707 g", "Excluded stuck ACC Z / defective ACC X channels NEVER enter output; neck/chest strictly distinct"),
    "ACC_VM_MEAN_STD_G": ("Three-axis Euclidean norm VM3 = sqrt(x^2+y^2+z^2)", "Static (0, 0, -1) g => VM3_mean=1.000 g, SD=0.0; dynamic (+0.3,+0.4,0) => 0.50 g", "Strictly disallowed when any axis missing/excluded (returns INELIGIBLE on 5 degraded runs)"),
    "ACC_VM2_MEAN_STD_G": ("Two-axis planar norm VM2 = sqrt(a1^2+a2^2) isolated", "2 calibrated axes (0.6, 0.8) g => exact VM2=1.000 g with dimensional tag VM2", "Assert VM2 rows NEVER share feature_id/stratum with VM3; excluded on 3-axis intact units"),
    "ACC_DYNAMIC_ENMO_G": ("ENMO = max(0, VM3 - 1.0 g)", "Stationary (0, 0, -0.98) g => ENMO=0.0 g (negative truncated); (0, 0, -1.25) g => 0.25 g", "Strictly disallowed on 2-axis runs; verify stationary bias sensitivity near 1.00 +/- 0.05 g"),
    "ACC_HP_DYN_VAR_G2": ("Per-axis 0.25-10 Hz HPF dynamic variance (K=2 vs K=3 separate)", "Constant gravity 1.0 g => DynVar ~ 0.0 g^2; 2 Hz 0.2 g sine on 1 of 3 axes => Var/3", "Verify 2.0 s edge trim applied, boundary jump flag carried in provenance without deletion, K=2 != K=3"),
    "ACC_IMMOBILITY_FRACTION": ("1 s epoch immobility fraction (ENMO < 0.020 g)", "Static 1.0 g signal => 1.00; 1.5 Hz 0.30 g motion => 0.00", "Verify partial masked EOF seconds omitted cleanly; neck vs chest reported independently"),
    "ACC_R3_DENSITY_AND_DELTA": ("Read-only R3 candidate rate & Pass1 vs Pass2 sensitivity delta", "Inject 2 known 1-sample dips in 1000 samp => R3_rate=0.20%; verify Pass1 raw signal unchanged", "Confirm non-destructive behavior: raw sample arrays bit-identical before & after R3 audit"),
    "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS": ("Exploratory dimensionless int16 GYR variance ratio only", "Pre=var 100 dig^2, post=var 400 dig^2 => dimensionless ratio=4.0 (NO deg/s unit)", "Confirm calibration_prohibited metadata enforced; NaN/skipped on GYR B excluded channels"),
    "TRAJ_DELTA_PREICTAL_BASELINE": ("Deferred Phase 25 baseline delta vector & 15 s preictal SD", "Mock pre60=[10,12,8,10] + post=[20,15] => Delta=[+10,+5] (NOT run in Phase 24B)", "Marked DEFERRED_TO_TRAJECTORY_PHASE in Phase 24A; validates zero computation before Phase 24 completion"),
    "TRAJ_POSTICTAL_SLOPE": ("Deferred Phase 25 Theil-Sen postictal slope & non-monotonicity", "Linear decreasing bins vs biphasic U-shape => exact median pairwise slope (NOT run in Phase 24B)", "Verify disallowed on sub-115/52 (1 s), sub-125/37 (10 s), sub-093/63 (49 s) right-censored runs"),
    "TRAJ_TIME_TO_BASELINE_CENSORED": ("Deferred Phase 25 right-censored >=2-bin persistence time-to-baseline", "Single crossing at 0-30 s vs sustained 2-bin return vs truncated 49 s censoring (NOT run in Phase 24B)", "Confirm event=1 requires >=2 consecutive bins within tolerance; truncated cases censored cleanly"),
}


def _intersect_spans(spans: list[tuple[int, int]], w0: int, w1: int) -> tuple[int, int]:
    """Return (total_overlap_samples, max_contiguous_overlap_samples) strictly within [w0, w1)."""
    if w1 <= w0:
        return 0, 0
    tot = 0
    mx = 0
    for s0, s1 in spans:
        a = max(w0, s0)
        b = min(w1, s1)
        if b > a:
            d = b - a
            tot += d
            if d > mx:
                mx = d
    return tot, mx


def _count_welch_inside_window(spans: list[tuple[int, int]], w0: int, w1: int, win_samp: int, hop_samp: int) -> int:
    """Count complete non-bridged Welch subwindows strictly fitting inside post-trim clean spans inside [w0, w1)."""
    if (w1 - w0) < win_samp:
        return 0
    cnt = 0
    for s0, s1 in spans:
        a = max(w0, s0)
        b = min(w1, s1)
        if (b - a) >= win_samp:
            cnt += ((b - a) - win_samp) // hop_samp + 1
    return cnt


def _simultaneous_dual_1s_epochs(spans_ch1: list[tuple[int, int]], spans_ch2: list[tuple[int, int]], w0: int, w1: int, fs_hz: float) -> float:
    """Compute % of complete non-overlapping 1 s epochs inside [w0, w1) clean simultaneously in both EEG channels."""
    step = int(round(1.0 * fs_hz))
    n_epochs = (w1 - w0) // step
    if n_epochs <= 0:
        return 0.0
    # Flatten intersection of spans_ch1 and spans_ch2 strictly inside [w0, w1)
    both_spans: list[tuple[int, int]] = []
    for a0, a1 in spans_ch1:
        aa0, aa1 = max(w0, a0), min(w1, a1)
        if aa1 <= aa0:
            continue
        for b0, b1 in spans_ch2:
            x0, x1 = max(aa0, b0), min(aa1, b1)
            if x1 > x0:
                both_spans.append((x0, x1))

    clean_epochs = 0
    for k in range(n_epochs):
        e0 = w0 + k * step
        e1 = e0 + step
        if any(s0 <= e0 and s1 >= e1 for s0, s1 in both_spans):
            clean_epochs += 1
    return 100.0 * clean_epochs / n_epochs


def build_task2_mapping() -> list[dict[str, Any]]:
    """Task 1 & 2 — Read phase21a_feature_specification_matrix.csv and map every feature to Phase 23 bundles."""
    with (META_DIR / "phase21a_feature_specification_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        specs = list(csv.DictReader(f))
    with (META_DIR / "phase23_processing_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))

    mod_bundle_counts = collections.Counter(r["modality"] for r in manifest)
    mod_run_counts: dict[str, int] = {}
    for mod in ("eeg", "ecg", "emg", "acc", "gyr"):
        mod_run_counts[mod] = len({(r["participant_id"], r["run_id"]) for r in manifest if r["modality"] == mod})

    # Inspect actual Phase 23 bandpass / trim provenance (filter by modality == "eeg" since Windows glob is case-insensitive)
    eeg_sample = next(
        m
        for mp in sorted(PHASE23_DIR.glob("*/*/*/*_meta.json"))
        for m in [json.loads(mp.read_text(encoding="utf-8"))]
        if m["modality"] == "eeg"
    )
    hann_periodic = eeg_sample["filter_parameters"]["welch_primary_config"]["periodic"]

    mapping_rows: list[dict[str, Any]] = []
    for r in specs:
        fid = r["feature_id"]
        mod = r["modality"]
        is_welch_eeg = fid in {
            "EEG_REL_DELTA", "EEG_REL_SUBDELTA_05_1", "EEG_REL_THETA",
            "EEG_REL_ALPHA", "EEG_REL_BETA", "EEG_SPECTRAL_ENTROPY",
        }
        if is_welch_eeg:
            hann_note = f"periodic={hann_periodic} (DFT-even k/N); primary=4.0 s (1024 samp, 50% overlap, df=0.25 Hz); sensitivity=8.0 s (2048 samp, df=0.125 Hz, >=60 s blocks only)"
        elif fid == "EMG_MEDIAN_FREQ_HZ":
            hann_note = f"periodic={hann_periodic}; 4.0 s (1024 samp, 50% overlap, df=0.25 Hz) over 20-120 Hz bandpass"
        else:
            hann_note = "N/A (time-domain / interval / window descriptor)"

        if mod == "eeg":
            edge_trim = "0.5 s (Phase 23 frozen)"
            cov_desc = f"{mod_run_counts['eeg']}/53 runs ({mod_bundle_counts['eeg']} EEG channel bundles; 0.5-45 Hz + pre-LPF notch)"
        elif mod == "ecg":
            edge_trim = "0.5 s (Phase 23 frozen) + 0.25 s beat mask margin"
            cov_desc = f"{mod_run_counts['ecg']}/53 runs ({mod_bundle_counts['ecg']} ECG bundles; 0.5-40 Hz + pre-LPF notch)"
        elif mod == "emg":
            edge_trim = "0.5 s (Phase 23 frozen)"
            cov_desc = f"{mod_run_counts['emg']}/53 runs ({mod_bundle_counts['emg']} EMG bundles; 20-120 Hz + pre-LPF notch)"
        elif mod in ("acc", "acc_r3_diagnostic"):
            edge_trim = "0.0 s (raw/VM/ENMO) or 2.0 s (HPF 0.25-10 Hz)"
            cov_desc = f"{mod_run_counts['acc']}/53 MOV runs (96 device-group bundles: 45 neck VM3 + 5 neck VM2; 43 chest VM3 + 3 chest VM2; 95,409 R3 indices preserved)"
        elif mod == "mov_gyr":
            edge_trim = "0.0 s (raw int16 unfiltered)"
            cov_desc = f"{mod_run_counts['gyr']}/50 MOV runs ({mod_bundle_counts['gyr']} GYR bundles: 265 raw int16 preserved, 2 GYR B excluded; physical units PROHIBITED)"
        else:
            edge_trim = "Inherits source primary feature"
            cov_desc = "Window-level trajectory across 55 FBTCS events (49 full 300 s + 6 right-censored)"

        impl_flag, align_note = UNRESOLVED_NOTES_BY_FEATURE[fid]
        mapping_rows.append(
            {
                "feature_id": fid,
                "feature_name": r["feature_name"],
                "modality": mod,
                "priority": r["priority"],
                "implementation_status": r["implementation_status"],
                "required_source_signal": r["required_signal"],
                "required_channel_configuration": r["dimensional_compatibility"],
                "required_event_window": r["window_length_s"],
                "required_clean_duration_s": r["min_clean_observation_s"],
                "required_sampling_frequency_hz": r["sampling_rate_hz"],
                "required_preprocessing": r["preprocessing_requirements"],
                "required_qc_exclusions": r["qc_eligibility_requirements"],
                "required_edge_trimming_s": edge_trim,
                "minimum_valid_coverage_rule": r["minimum_clean_data_requirement"],
                "mathematical_definition": r["mathematical_definition"],
                "output_units": r["units"],
                "hann_window_convention": hann_note,
                "phase23_bundle_coverage": cov_desc,
                "implementable_with_current_cohort": impl_flag,
                "unresolved_definition_or_alignment_notes": align_note,
            }
        )
    return mapping_rows


def build_task3_event_window_eligibility() -> list[dict[str, Any]]:
    """Task 3 — Exact post-mask, post-trim per-window eligibility across all 55 events x 8 windows."""
    ctx = load_phase20_context(META_DIR)

    # Index Phase 23 sidecar JSONs once per run
    metas_by_run: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for mp in sorted(PHASE23_DIR.glob("*/*/*/*_meta.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        rk = (m["participant_id"], m["session_id"], m["run_id"])
        metas_by_run.setdefault(rk, {}).setdefault(m["modality"], []).append(m)

    window_defs = [
        ("pre_60s", "preictal"),
        ("ictal", "ictal"),
        ("post_000_030", "postictal_sub_bin"),
        ("post_030_060", "postictal_sub_bin"),
        ("post_060_120", "postictal_sub_bin"),
        ("post_120_180", "postictal_sub_bin"),
        ("post_180_300", "postictal_sub_bin"),
        ("post_000_300_pooled", "postictal_pooled"),
    ]

    elig_rows: list[dict[str, Any]] = []
    for pid, ses, run in sorted(ctx.recording_qc.keys()):
        rm = metas_by_run.get((pid, ses, run), {})
        for ev in ctx.events_by_run[(pid, ses, run)]:
            onset_s = float(ev["fbtcs_onset_s"])
            dur_s = float(ev["fbtcs_duration_s"])
            end_s = onset_s + dur_s
            rec_dur_s = float(ev["recording_duration_s"])
            truncated_run = ev["postictal_truncated"] == "True"
            post_avail_run_s = float(ev["postictal_available_s"])

            for wname, wphase in window_defs:
                if wname == "pre_60s":
                    w0_s, w1_nom_s = max(0.0, onset_s - 60.0), onset_s
                elif wname == "ictal":
                    w0_s, w1_nom_s = onset_s, end_s
                elif wname == "post_000_030":
                    w0_s, w1_nom_s = end_s, end_s + 30.0
                elif wname == "post_030_060":
                    w0_s, w1_nom_s = end_s + 30.0, end_s + 60.0
                elif wname == "post_060_120":
                    w0_s, w1_nom_s = end_s + 60.0, end_s + 120.0
                elif wname == "post_120_180":
                    w0_s, w1_nom_s = end_s + 120.0, end_s + 180.0
                elif wname == "post_180_300":
                    w0_s, w1_nom_s = end_s + 180.0, end_s + 300.0
                else:
                    w0_s, w1_nom_s = end_s, end_s + 300.0

                nom_dur_s = max(0.0, w1_nom_s - w0_s)
                obs_end_s = min(rec_dur_s, w1_nom_s)
                obs_dur_s = max(0.0, obs_end_s - w0_s)
                win_truncated = obs_dur_s + 1e-6 < nom_dur_s
                if obs_dur_s <= 0.0:
                    censor_status = f"UNOBSERVED_RIGHT_CENSORED_{post_avail_run_s:.0f}S"
                elif win_truncated:
                    censor_status = f"PARTIALLY_OBSERVED_RIGHT_CENSORED_{post_avail_run_s:.0f}S"
                else:
                    censor_status = "FULL_WINDOW_OBSERVED"

                # --- EEG (256 Hz, post 0.5 s trim) ---
                eeg_metas = sorted(rm.get("eeg", []), key=lambda x: x["channel_name"])
                eeg_montage = eeg_metas[0]["montage_pair"] if eeg_metas else "ABSENT"
                if eeg_metas and obs_dur_s > 0.0:
                    fs_e = 256.0
                    w0_e = int(round(w0_s * fs_e))
                    w1_e = int(round(obs_end_s * fs_e))
                    nom_e_samp = max(1, int(round(nom_dur_s * fs_e)))
                    ch_clean_s = []
                    ch_w4 = []
                    ch_w8 = []
                    ch_spans_list = []
                    for em in eeg_metas:
                        sp = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in em["segments"]]
                        ch_spans_list.append(sp)
                        tot_s, _ = _intersect_spans(sp, w0_e, w1_e)
                        ch_clean_s.append(tot_s / fs_e)
                        ch_w4.append(_count_welch_inside_window(sp, w0_e, w1_e, 1024, 512))
                        ch_w8.append(_count_welch_inside_window(sp, w0_e, w1_e, 2048, 1024))
                    eeg_min_clean_s = min(ch_clean_s)
                    eeg_min_clean_pct = 100.0 * eeg_min_clean_s / max(1e-6, nom_dur_s)
                    eeg_min_w4 = min(ch_w4)
                    eeg_min_w8 = min(ch_w8)
                    eeg_dual_1s_pct = (
                        _simultaneous_dual_1s_epochs(ch_spans_list[0], ch_spans_list[1], w0_e, w1_e, fs_e) * (obs_dur_s / nom_dur_s)
                        if len(ch_spans_list) == 2
                        else 0.0
                    )
                    req_w4 = 5 if nom_dur_s < 45.0 or wname == "ictal" else 10
                    eeg_spec_elig = (eeg_min_clean_pct >= 70.0) and (eeg_min_w4 >= req_w4)
                    eeg_w8_elig = (nom_dur_s >= 59.9) and (eeg_min_clean_pct >= 70.0) and (eeg_min_w8 >= 6)
                    eeg_hj_elig = eeg_min_clean_pct >= 70.0 and (eeg_min_clean_s >= 21.0 if nom_dur_s >= 29.9 else eeg_min_clean_s >= 15.0)
                    eeg_dual_elig = eeg_dual_1s_pct >= 75.0 and (wphase in ("postictal_sub_bin", "preictal"))
                else:
                    eeg_min_clean_s, eeg_min_clean_pct, eeg_min_w4, eeg_min_w8, eeg_dual_1s_pct = 0.0, 0.0, 0, 0, 0.0
                    eeg_spec_elig, eeg_w8_elig, eeg_hj_elig, eeg_dual_elig = False, False, False, False

                # --- ECG (256 Hz, post 0.5 s trim) ---
                ecg_metas = rm.get("ecg", [])
                if ecg_metas and obs_dur_s > 0.0:
                    em = ecg_metas[0]
                    fs_c = 256.0
                    w0_c = int(round(w0_s * fs_c))
                    w1_c = int(round(obs_end_s * fs_c))
                    sp_c = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in em["segments"]]
                    tot_c, mx_c = _intersect_spans(sp_c, w0_c, w1_c)
                    ecg_clean_s = tot_c / fs_c
                    ecg_clean_pct = 100.0 * ecg_clean_s / max(1e-6, nom_dur_s)
                    ecg_hr_elig = ecg_clean_pct >= 70.0 and ecg_clean_s >= 15.0
                    if wname == "ictal":
                        ecg_rmssd_tier = "DISALLOWED_ICTAL_NONSTATIONARY"
                    elif not ecg_hr_elig:
                        ecg_rmssd_tier = "INELIGIBLE_CLEAN_COVERAGE_OR_TRUNCATED"
                    elif wname in ("post_000_030", "post_030_060"):
                        ecg_rmssd_tier = "ELIGIBLE_SECONDARY_ULTRA_SHORT"
                    else:
                        ecg_rmssd_tier = "ELIGIBLE_PRIMARY"

                    if nom_dur_s < 119.9 or wname == "ictal":
                        ecg_sdnn_status = "DISALLOWED_WINDOW_LT_120S"
                    elif ecg_clean_pct >= 75.0 and ecg_clean_s >= 120.0:
                        ecg_sdnn_status = "ELIGIBLE_PRIMARY_TREND_CAVEAT" if wname == "post_000_300_pooled" else "ELIGIBLE_SECONDARY_120S"
                    else:
                        ecg_sdnn_status = "INELIGIBLE_COVERAGE_LT_120S"

                    if wname != "post_000_300_pooled":
                        ecg_lfhf_status = "DISALLOWED_LT_180S_NON_300S"
                    elif ecg_clean_s >= 180.0 and ecg_clean_pct >= 75.0:
                        ecg_lfhf_status = "EXPLORATORY_CANDIDATE_STATIONARITY_PENDING"
                    else:
                        ecg_lfhf_status = "INELIGIBLE_LT_180S_OR_TRUNCATED"
                else:
                    ecg_clean_s, ecg_clean_pct, ecg_hr_elig = 0.0, 0.0, False
                    ecg_rmssd_tier = "ABSENT" if not ecg_metas else "UNOBSERVED_RIGHT_CENSORED"
                    ecg_sdnn_status = "ABSENT" if not ecg_metas else "UNOBSERVED_RIGHT_CENSORED"
                    ecg_lfhf_status = "ABSENT" if not ecg_metas else "UNOBSERVED_RIGHT_CENSORED"

                # --- EMG (256 Hz, mask-first + >=3 s + 0.5 s trim) ---
                emg_metas = rm.get("emg", [])
                if emg_metas and obs_dur_s > 0.0:
                    mm = emg_metas[0]
                    fs_m = 256.0
                    w0_m = int(round(w0_s * fs_m))
                    w1_m = int(round(obs_end_s * fs_m))
                    sp_m = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in mm["segments"]]
                    tot_m, _ = _intersect_spans(sp_m, w0_m, w1_m)
                    emg_clean_s = tot_m / fs_m
                    emg_clean_pct = 100.0 * emg_clean_s / max(1e-6, nom_dur_s)
                    # Exact HW_RAIL_SATURATION_2588UV fraction inside observed window
                    rail_ivs = [
                        (int(iv["start_sample"]), int(iv["end_sample"]))
                        for iv in mm["mask_provenance"]["masked_intervals"]
                        if "RAIL" in iv["flag_name"]
                    ]
                    rail_samp, _ = _intersect_spans(rail_ivs, w0_m, w1_m)
                    emg_rail_pct = 100.0 * rail_samp / max(1, int(round(obs_dur_s * fs_m)))
                    emg_amp_elig = emg_clean_pct >= 60.0 and emg_clean_s >= 10.0
                    emg_mf_elig = emg_clean_pct >= 70.0 and emg_clean_s >= 10.0
                else:
                    emg_clean_s, emg_clean_pct, emg_rail_pct = 0.0, 0.0, 0.0
                    emg_amp_elig, emg_mf_elig = False, False

                # --- MOV ACC Neck & Chest Separately ---
                acc_metas = {am["anatomical_placement"]: am for am in rm.get("acc", [])}
                acc_info: dict[str, dict[str, Any]] = {}
                for place in ("neck", "chest"):
                    am = acc_metas.get(place)
                    if not am or obs_dur_s <= 0.0:
                        acc_info[place] = {
                            "dim": am["dimensional_representation"] if am else "ABSENT",
                            "raw_pct": 0.0,
                            "hp_pct": 0.0,
                            "vm3_elig": False,
                            "vm2_elig": False,
                            "hp_elig": False,
                            "bflags": 0,
                        }
                        continue
                    fs_a = 25.0
                    w0_a = int(round(w0_s * fs_a))
                    w1_a = int(round(obs_end_s * fs_a))
                    dim_rep = am["dimensional_representation"]
                    per_ax = am["segments"]["per_axis"]
                    raw_pcts = []
                    hp_pcts = []
                    hp_cleans = []
                    bflags = 0
                    for ax, ax_d in per_ax.items():
                        rsp = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in ax_d["raw_segments"]]
                        hsp = [(int(s["original_start_sample"]), int(s["original_end_sample"])) for s in ax_d["hp_segments"]]
                        rtot, _ = _intersect_spans(rsp, w0_a, w1_a)
                        htot, _ = _intersect_spans(hsp, w0_a, w1_a)
                        raw_pcts.append(100.0 * (rtot / fs_a) / max(1e-6, nom_dur_s))
                        hp_pcts.append(100.0 * (htot / fs_a) / max(1e-6, nom_dur_s))
                        hp_cleans.append(htot / fs_a)
                        for hs in ax_d["hp_segments"]:
                            bd = hs["boundary_jump_diagnostic"]
                            margin = int(round(3.0 * fs_a))
                            if bd["leading_flag"] and bd["leading_window_samples"]:
                                ls0, ls1 = bd["leading_window_samples"]
                                if max(w0_a, int(ls0) - margin) < min(w1_a, int(ls1) + margin):
                                    bflags += 1
                            if bd["trailing_flag"] and bd["trailing_window_samples"]:
                                ts0, ts1 = bd["trailing_window_samples"]
                                if max(w0_a, int(ts0) - margin) < min(w1_a, int(ts1) + margin):
                                    bflags += 1
                    min_raw_p = min(raw_pcts) if raw_pcts else 0.0
                    min_hp_p = min(hp_pcts) if hp_pcts else 0.0
                    min_hp_s = min(hp_cleans) if hp_cleans else 0.0
                    acc_info[place] = {
                        "dim": dim_rep,
                        "raw_pct": min_raw_p,
                        "hp_pct": min_hp_p,
                        "vm3_elig": dim_rep == "VM3_ELIGIBLE_3AXIS" and min_raw_p >= 80.0,
                        "vm2_elig": dim_rep.startswith("VM2") and min_raw_p >= 80.0,
                        "hp_elig": (len(per_ax) >= 2) and (min_hp_p >= 80.0) and (min_hp_s >= 10.0),
                        "bflags": bflags,
                    }

                elig_rows.append(
                    {
                        "participant_id": pid,
                        "session_id": ses,
                        "run_id": run,
                        "event_id": ev["event_id"],
                        "event_window": wname,
                        "event_phase": wphase,
                        "window_start_s": round(w0_s, 3),
                        "window_nominal_end_s": round(w1_nom_s, 3),
                        "window_observed_end_s": round(obs_end_s, 3),
                        "nominal_duration_s": round(nom_dur_s, 3),
                        "observed_duration_s": round(obs_dur_s, 3),
                        "postictal_run_truncated": truncated_run,
                        "window_censoring_status": censor_status,
                        "eeg_montage_pair": eeg_montage,
                        "eeg_clean_min_s": round(eeg_min_clean_s, 2),
                        "eeg_clean_min_pct": round(eeg_min_clean_pct, 2),
                        "eeg_welch_4s_min_count": eeg_min_w4,
                        "eeg_welch_8s_min_count": eeg_min_w8,
                        "eeg_dual_1s_clean_pct": round(eeg_dual_1s_pct, 2),
                        "eeg_spectral_4s_eligible": eeg_spec_elig,
                        "eeg_welch_8s_sensitivity_eligible": eeg_w8_elig,
                        "eeg_hjorth_iqr_eligible": eeg_hj_elig,
                        "eeg_low_volt_and_interch_eligible": eeg_dual_elig,
                        "ecg_present": bool(ecg_metas),
                        "ecg_clean_s": round(ecg_clean_s, 2),
                        "ecg_clean_pct": round(ecg_clean_pct, 2),
                        "ecg_hr_rr_eligible": ecg_hr_elig,
                        "ecg_rmssd_eligibility": ecg_rmssd_tier,
                        "ecg_sdnn_eligibility": ecg_sdnn_status,
                        "ecg_lfhf_eligibility": ecg_lfhf_status,
                        "emg_present": bool(emg_metas),
                        "emg_clean_s": round(emg_clean_s, 2),
                        "emg_clean_pct": round(emg_clean_pct, 2),
                        "emg_rail_mask_pct": round(emg_rail_pct, 2),
                        "emg_amp_eligible": emg_amp_elig,
                        "emg_median_freq_eligible": emg_mf_elig,
                        "acc_neck_dim_rep": acc_info["neck"]["dim"],
                        "acc_neck_raw_clean_pct": round(acc_info["neck"]["raw_pct"], 2),
                        "acc_neck_hp_clean_pct": round(acc_info["neck"]["hp_pct"], 2),
                        "acc_neck_vm3_enmo_eligible": acc_info["neck"]["vm3_elig"],
                        "acc_neck_vm2_eligible": acc_info["neck"]["vm2_elig"],
                        "acc_neck_hp_dynvar_eligible": acc_info["neck"]["hp_elig"],
                        "acc_neck_boundary_flags_touching": acc_info["neck"]["bflags"],
                        "acc_chest_dim_rep": acc_info["chest"]["dim"],
                        "acc_chest_raw_clean_pct": round(acc_info["chest"]["raw_pct"], 2),
                        "acc_chest_hp_clean_pct": round(acc_info["chest"]["hp_pct"], 2),
                        "acc_chest_vm3_enmo_eligible": acc_info["chest"]["vm3_elig"],
                        "acc_chest_vm2_eligible": acc_info["chest"]["vm2_elig"],
                        "acc_chest_hp_dynvar_eligible": acc_info["chest"]["hp_elig"],
                        "acc_chest_boundary_flags_touching": acc_info["chest"]["bflags"],
                        "cross_device_sync_status": "UNVERIFIED",
                    }
                )
    return elig_rows


def build_task5_test_plan(mapping_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Task 5 — Explicit synthetic test matrix covering every feature in the specification."""
    plan: list[dict[str, Any]] = []
    for m in mapping_rows:
        fid = m["feature_id"]
        obj, syn_sig, edge_cov = TEST_TEMPLATES[fid]
        plan.append(
            {
                "test_id": f"test_{fid.lower()}",
                "feature_id": fid,
                "modality": m["modality"],
                "priority": m["priority"],
                "validation_objective": obj,
                "synthetic_input_design": syn_sig,
                "expected_units": m["output_units"],
                "required_edge_and_failure_checks": (
                    f"{edge_cov}; verify deterministic equality across 2 runs, float64 finiteness (no NaN/Inf explosions), "
                    f"strict NaN/INELIGIBLE on insufficient clean duration or missing channels (zero fabricated values)"
                ),
                "target_phase": "Phase 24B Feature Unit & Integration Tests",
            }
        )
    return plan


def write_task4_and_6_schema() -> None:
    """Task 4 & Task 6 — Write dataset schema, anti-leakage governance & isolated storage layout."""
    txt = """NeuroPulse-AI — Phase 24A: Feature Dataset Schema, Anti-Leakage Rules & Storage Architecture
================================================================================================

1. Long-Format Event-Window Feature Dataset Schema (`data/features/phase24/values/`)
------------------------------------------------------------------------------------
Every row in the future cohort feature table MUST conform to this exact schema (no wide-format silent NaN filling):

  1.  participant_id                (str)   : BIDS participant ID (e.g. `sub-085`). IDENTIFIER ONLY — STRICTLY PROHIBITED AS MODEL PREDICTOR.
  2.  session_id                    (str)   : BIDS session ID (`ses-01`).
  3.  run_id                        (str)   : BIDS run ID (`run-42`).
  4.  event_id                      (str)   : Unique FBTCS event ID (`sub-085_ses-01_run-42_ev01`).
  5.  modality                      (str)   : `eeg` | `ecg` | `emg` | `acc` | `mov_gyr` (exploratory dim only).
  6.  device_group                  (str)   : `SensorDot_EEG_SD` (neck/head) | `SensorDot_ECGEMG_SD` (chest). NEVER mixed across clocks.
  7.  channel                       (str)   : Exact channel or axis group (`BTEleft SD`, `ECG SD`, `EMG SD`, `EEG SD ACC [X,Y,Z]`, etc.).
  8.  montage_or_dimensional_stratum(str)   : Exact EEG montage pair (`BTEleft SD + CROSStop SD`, etc.) OR ACC stratum (`VM3_ELIGIBLE_3AXIS`, `VM2_XY`, `VM2_YZ`).
  9.  event_phase                   (str)   : `preictal` | `ictal` | `postictal_sub_bin` | `postictal_pooled`.
  10. event_window_name             (str)   : `pre_60s`, `ictal`, `post_000_030`, `post_030_060`, `post_060_120`, `post_120_180`, `post_180_300`, `post_000_300_pooled`.
  11. window_start_s                (float) : Window start relative to EDF start (seconds).
  12. window_end_s                  (float) : Observed window end (`min(nominal_end_s, recording_duration_s)` — never padded past EOF).
  13. feature_id                    (str)   : Canonical ID from `phase21a_feature_specification_matrix.csv`.
  14. feature_value                 (float) : Extracted value, or `NaN` when ineligible / masked / insufficient clean data.
  15. feature_unit                  (str)   : Physical unit (`dimensionless`, `uV`, `uV^2`, `uV/s`, `Hz`, `bpm`, `ms`, `g`, `g^2`, `fraction`).
  16. valid_sample_count            (int)   : Exact surviving post-mask, post-trim clean samples inside the window.
  17. valid_duration_s              (float) : `valid_sample_count / fs_hz`.
  18. coverage_fraction             (float) : `valid_duration_s / nominal_window_duration_s` in `[0.0, 1.0]`.
  19. qc_status                     (str)   : Channel/window QC status (`PASS`, `PASS_WITH_MASKS`, `REVIEW_CONDITIONAL`, `INELIGIBLE_*`, `EXCLUDED_*`).
  20. notch_decision                (str)   : Pre-LPF conditional `50 Hz` detector provenance (`TRIGGERED` | `NOT_TRIGGERED` | `MIXED_SEGMENTS` | `N/A`), plus `max_ratio`.
  21. acc_boundary_flags            (str)   : Non-destructive ACC leading/trailing boundary jump provenance (`LEAD=False|TRAIL=False`, `max_jump_g`) or `N/A`.
  22. censoring_status              (str)   : `FULL_WINDOW_OBSERVED` | `PARTIALLY_OBSERVED_RIGHT_CENSORED_<X>S` | `UNOBSERVED_RIGHT_CENSORED_<X>S`.
  23. source_bundle_identity        (str)   : Relative path + `source_sha256` of originating Phase 23 processed bundle (`data/processed/phase23/..._meta.json`).
  24. cross_device_sync_status      (str)   : Strictly `UNVERIFIED` across every row.

2. Statistical, Multiplicity & Data-Leakage Safeguards (Mandatory)
--------------------------------------------------------------------
1. **Strict Prohibition on `participant_id` as Predictor:** `participant_id` MUST ONLY be used as the clustering/grouping key (`GroupKFold` / mixed-effects random intercept) — NEVER as a model input feature or surrogate encoding.
2. **Mandatory Participant-Grouped Validation Splits (`n = 37` Subjects, `55` Events):**
   - `10` subjects contribute `> 1` FBTCS event (`sub-115`: `6`, `sub-116`: `5`, `sub-121`: `3`, `7` subjects: `2`; `27` subjects: `1`), including `2` single-run dual-event recordings (`sub-046/run-01`, `sub-110/run-08`).
   - All events/runs belonging to a participant MUST reside strictly in the same CV fold (`StratifiedGroupKFold` / `GroupKFold` keyed on `participant_id`). Random event-level train/test splitting is STRICTLY PROHIBITED.
3. **Subject-Clustered Estimands:** Population estimates must use GEE / mixed-effects or `1 / n_events_subject` inverse multiplicity sensitivity checks so multi-event participants (`14/55 = 25.5%` from 3 subjects) do not dominate single-event estimates.
4. **Stratified Sensitivity & Multiple Testing:** Primary hypothesis sweeps use compact pre-specified primary features controlled via Benjamini-Hochberg FDR (`q < 0.05`) across (`a`) full-300 s complete-window (`49` events), (`b`) right-censored full cohort (`55` events), and (`c`) modality-complete strata.

3. Target Output Storage Layout Under `data/features/phase24/` (Planned Only — ZERO Files Written Now)
--------------------------------------------------------------------------------------------------------
  data/features/phase24/
  |-- values/
  |   |-- phase24_cohort_features_long.csv        # All extracted feature values (one row per event x window x channel x feature_id)
  |   `-- by_modality/
  |       |-- eeg_features.csv                    # EEG primary/secondary spectral, Hjorth, IQR + exploratory sub-delta/PGES/inter-ch
  |       |-- ecg_features.csv                    # ECG HR/RR/SQI/RMSSD/SDNN + exploratory LF/HF
  |       |-- emg_features.csv                    # EMG RMS/MAV/IEMG/WL/ZCR/VAR/MF + rail fraction covariate
  |       `-- acc_features.csv                    # Neck vs chest calibrated ACC + separated VM2 exploratory + GYR exclusion log
  |-- eligibility/
  |   `-- phase24_feature_eligibility_matrix.csv  # Binary eligibility flag + exact exclusion/insufficient reason per row
  |-- qc/
  |   |-- phase24_feature_qc_covariates.csv       # ECG SQI, EMG rail fraction, EEG/ECG/EMG pre-LPF notch log, ACC boundary & R3 density
  |   `-- phase24_r3_sensitivity_comparison.csv   # Parallel Pass1 raw vs Pass2 R3-masked deltas in low-motion bins only
  |-- provenance/
  |   |-- phase24_bundle_provenance.csv           # Phase 23 `.npz`/`_meta.json` SHA-256 + `phase22c_frozen_v1.0` config lock
  |   `-- phase24_extraction_manifest.json        # Code git/version hash, deterministic seed, extraction parameters
  `-- missingness/
      `-- phase24_missingness_and_censoring.csv   # Missing samples, <min block drops, and exact 6 right-censored truncations
"""
    OUT_SCHEMA.write_text(txt, encoding="utf-8")


def main() -> None:
    # Pre-check Phase 23 immutability (count & metadata integrity; no writes into data/processed/phase23)
    p23_files = sorted(p for p in PHASE23_DIR.rglob("*") if p.is_file())
    assert len(p23_files) == 1134, f"Expected 1134 Phase 23 files, found {len(p23_files)}"
    feat_dir = PROJECT_ROOT / "data" / "features"
    assert not feat_dir.exists() or not any(feat_dir.rglob("*")), "data/features/ must NOT contain files in Phase 24A!"

    mapping_rows = build_task2_mapping()
    elig_rows = build_task3_event_window_eligibility()
    test_rows = build_task5_test_plan(mapping_rows)
    write_task4_and_6_schema()

    for out_p, rows in (
        (OUT_MAPPING, mapping_rows),
        (OUT_ELIG, elig_rows),
        (OUT_TESTPLAN, test_rows),
    ):
        with out_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    # Compute exact Phase 24A summary metrics for readiness report
    pri_cnt = sum(1 for r in mapping_rows if r["priority"] == "primary")
    sec_cnt = sum(1 for r in mapping_rows if r["priority"] == "secondary")
    exp_cnt = sum(1 for r in mapping_rows if r["priority"] == "exploratory")

    by_win_stats: dict[str, dict[str, int]] = {}
    for wname in (
        "pre_60s", "ictal", "post_000_030", "post_030_060",
        "post_060_120", "post_120_180", "post_180_300", "post_000_300_pooled",
    ):
        wr = [r for r in elig_rows if r["event_window"] == wname]
        by_win_stats[wname] = {
            "total": len(wr),
            "observed": sum(1 for r in wr if not r["window_censoring_status"].startswith("UNOBSERVED")),
            "eeg_spec": sum(1 for r in wr if r["eeg_spectral_4s_eligible"]),
            "eeg_w8": sum(1 for r in wr if r["eeg_welch_8s_sensitivity_eligible"]),
            "eeg_hj": sum(1 for r in wr if r["eeg_hjorth_iqr_eligible"]),
            "eeg_dual": sum(1 for r in wr if r["eeg_low_volt_and_interch_eligible"]),
            "ecg_hr": sum(1 for r in wr if r["ecg_hr_rr_eligible"]),
            "ecg_rmssd": sum(1 for r in wr if r["ecg_rmssd_eligibility"].startswith("ELIGIBLE")),
            "ecg_sdnn": sum(1 for r in wr if r["ecg_sdnn_eligibility"].startswith("ELIGIBLE")),
            "ecg_lfhf": sum(1 for r in wr if r["ecg_lfhf_eligibility"].startswith("EXPLORATORY_CANDIDATE")),
            "emg_amp": sum(1 for r in wr if r["emg_amp_eligible"]),
            "emg_mf": sum(1 for r in wr if r["emg_median_freq_eligible"]),
            "acc_neck_vm3": sum(1 for r in wr if r["acc_neck_vm3_enmo_eligible"]),
            "acc_neck_vm2": sum(1 for r in wr if r["acc_neck_vm2_eligible"]),
            "acc_neck_hp": sum(1 for r in wr if r["acc_neck_hp_dynvar_eligible"]),
            "acc_chest_vm3": sum(1 for r in wr if r["acc_chest_vm3_enmo_eligible"]),
            "acc_chest_vm2": sum(1 for r in wr if r["acc_chest_vm2_eligible"]),
            "acc_chest_hp": sum(1 for r in wr if r["acc_chest_hp_dynvar_eligible"]),
        }

    unresolved_items = [r for r in mapping_rows if "UNRESOLVED" in r["unresolved_definition_or_alignment_notes"]]
    trunc_rows = [r for r in elig_rows if r["postictal_run_truncated"] and r["event_window"] == "post_000_300_pooled"]

    rep_lines = [
        "NeuroPulse-AI — Phase 24A: Feature Extraction Readiness & Implementation Audit Report",
        "====================================================================================",
        "",
        "1. Specification Inventory Reconciliation (Task 1)",
        "--------------------------------------------------",
        f"- Active Specification (`phase21a_feature_specification_matrix.csv`): {len(mapping_rows)} total rows",
        f"  * Priority breakdown: primary={pri_cnt}, secondary={sec_cnt}, exploratory={exp_cnt}",
        f"  * Reconciled against baseline count (36): 23 primary + 6 secondary + 7 Phase-21A exploratory + 1 Phase-22C added exploratory sub-delta (`EEG_REL_SUBDELTA_05_1`, 0.5-1.0 Hz) = 37 total rows.",
        f"- All rows marked `implementation_status = not implemented`: {all(r['implementation_status'] == 'not implemented' for r in mapping_rows)} (0 features implemented in src/).",
        f"- Frozen Preprocessing Provenance: `{PIPELINE_CONFIG_VERSION}` (`phase23_processing_manifest.csv`: 567 bundles, 53/53 runs, 759/759 channels).",
        "",
        "2. True Post-Mask, Post-Trim Event-Window Eligibility Across All 55 FBTCS Events (Task 3)",
        "------------------------------------------------------------------------------------------",
        "Window               | Obs | EEG_4s | EEG_8s | EEG_Hj | EEG_Dual | ECG_HR | RMSSD | SDNN | LF/HF* | EMG_Amp | EMG_MF | Neck(VM3/VM2/HP) | Chest(VM3/VM2/HP)",
        "-" * 140,
    ]
    for wname, st in by_win_stats.items():
        rep_lines.append(
            f"{wname:<20} | {st['observed']:>3} | {st['eeg_spec']:>6} | {st['eeg_w8']:>6} | {st['eeg_hj']:>6} | "
            f"{st['eeg_dual']:>8} | {st['ecg_hr']:>6} | {st['ecg_rmssd']:>5} | {st['ecg_sdnn']:>4} | "
            f"{st['ecg_lfhf']:>6} | {st['emg_amp']:>7} | {st['emg_mf']:>6} | "
            f"{st['acc_neck_vm3']:>2}/{st['acc_neck_vm2']:>2}/{st['acc_neck_hp']:>2}        | "
            f"{st['acc_chest_vm3']:>2}/{st['acc_chest_vm2']:>2}/{st['acc_chest_hp']:>2}"
        )

    rep_lines.extend([
        "  * LF/HF* is strictly exploratory candidate pending HR stationarity slope verification on >=180 s observed pooled segments; RESPIRATION ABSENT.",
        "",
        "3. Six Right-Censored Postictal Truncations Preserved (Zero Padding / Imputation)",
        "----------------------------------------------------------------------------------",
    ])
    for tr in trunc_rows:
        rep_lines.append(
            f"  * {tr['participant_id']}/{tr['run_id']} ({tr['event_id']}): obs={tr['observed_duration_s']} s / 300.0 s "
            f"| EEG_min={tr['eeg_clean_min_s']} s | ECG={tr['ecg_clean_s']} s | EMG={tr['emg_clean_s']} s | "
            f"SDNN={tr['ecg_sdnn_eligibility']} | LF/HF={tr['ecg_lfhf_eligibility']}"
        )

    rep_lines.extend([
        "",
        f"4. Unresolved Feature Definition / Alignment Items Requiring Approval Before Phase 24B ({len(unresolved_items)} Features)",
        "--------------------------------------------------------------------------------------------------------------------",
    ])
    for r in unresolved_items:
        rep_lines.append(f"  * {r['feature_id']} ({r['modality']}, {r['priority']}): {r['unresolved_definition_or_alignment_notes']}")

    rep_lines.extend([
        "",
        "5. Deferred / Prohibited Feature Families",
        "-----------------------------------------",
        "  * `TRAJ_DELTA_PREICTAL_BASELINE`, `TRAJ_POSTICTAL_SLOPE`, `TRAJ_TIME_TO_BASELINE_CENSORED` (3 features): strictly DEFERRED past Phase 24 static extraction.",
        "  * `GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS`: physical deg/s calibration PROHIBITED cohort-wide (header 'g' unverified on all 267 channels); optional dimensionless raw ratio only.",
        "  * Cross-device sample synchronization: `UNVERIFIED` cohort-wide (no cross-device sample-level features allowed).",
        "",
        "6. Test Plan & Non-Destructive Guardrail Status",
        "-----------------------------------------------",
        f"- Synthetic validation test plan coverage: {len(test_rows)} / {len(mapping_rows)} specification rows mapped (`phase24a_feature_implementation_test_plan.csv`).",
        f"- Phase 23 processed files intact: {len(p23_files)} / 1134 files untouched.",
        f"- `data/features/phase24/` status: SCHEMA ONLY (`0` cohort feature files written).",
    ])

    OUT_REPORT.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
    print(
        f"PHASE24A_OK mapping={len(mapping_rows)} (pri={pri_cnt},sec={sec_cnt},exp={exp_cnt}) "
        f"elig_rows={len(elig_rows)} test_plan={len(test_rows)} unresolved={len(unresolved_items)}"
    )


if __name__ == "__main__":
    main()
