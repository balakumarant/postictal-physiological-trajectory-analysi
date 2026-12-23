"""Phase 24C — Comprehensive Synthetic & Integration Verification Suite for All 34 FROZEN_READY Features."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from scripts.run_phase24b_validation import make_synthetic_ecg
from src.features.acc_features import (
    extract_acc_axis_feature,
    extract_acc_hp_dynamic_variance,
    extract_acc_multiaxis_features,
    extract_acc_r3_diagnostic,
    extract_gyr_dimensionless_ratio,
)
from src.features.common import FeatureResult, format_notch_provenance
from src.features.ecg_features import extract_ecg_features
from src.features.eeg_features import (
    apply_eeg_secondary_lowpass,
    extract_eeg_hjorth_and_iqr_features,
    extract_eeg_low_volt_indicator,
    extract_eeg_montage_interch_ratio,
    extract_eeg_spectral_features,
)
from src.features.emg_features import extract_emg_features
from src.preprocessing.filters import zero_phase_butterworth_bandpass


def _assert_result_contract(res: FeatureResult, expect_eligible: bool = True) -> None:
    required_attrs = (
        "feature_id",
        "feature_name",
        "feature_value",
        "feature_unit",
        "eligibility_status",
        "missing_reason",
        "valid_sample_count",
        "valid_duration_s",
        "coverage_fraction",
        "source_modality",
        "source_channel",
        "device_group",
        "event_window",
        "filter_provenance",
        "notch_decision",
        "qc_flags",
        "censoring_status",
    )
    for attr in required_attrs:
        assert hasattr(res, attr)
    if expect_eligible:
        assert res.eligibility_status == "ELIGIBLE"
        assert math.isfinite(res.feature_value)
        assert res.missing_reason == ""
    else:
        assert res.eligibility_status != "ELIGIBLE"
        assert math.isnan(res.feature_value)
        assert len(res.missing_reason) > 0


def test_eeg_spectral_6_features_known_tones_and_gates():
    fs = 256.0
    t = np.arange(int(60.0 * fs)) / fs
    # Strong 2.0 Hz delta (40 uV) + moderate 10.0 Hz alpha (10 uV) + tiny 6 Hz/20 Hz
    raw = (
        40.0 * np.sin(2.0 * math.pi * 2.0 * t)
        + 10.0 * np.sin(2.0 * math.pi * 10.0 * t)
        + 4.0 * np.sin(2.0 * math.pi * 6.0 * t)
        + 4.0 * np.sin(2.0 * math.pi * 20.0 * t)
    )
    p23 = zero_phase_butterworth_bandpass(raw, fs=fs, low_hz=0.5, high_hz=45.0)
    orig = p23.copy()
    out = extract_eeg_spectral_features(
        [(0, p23)],
        channel_name="BTEleft SD",
        event_window="pre_60s",
        window_start_s=0.0,
        window_end_s=60.0,
        nominal_window_duration_s=60.0,
        notch_decision="NOT_TRIGGERED (max_ratio=1.10)",
    )
    assert np.array_equal(p23, orig)
    assert set(out.keys()) == {
        "EEG_REL_DELTA",
        "EEG_REL_SUBDELTA_05_1",
        "EEG_REL_THETA",
        "EEG_REL_ALPHA",
        "EEG_REL_BETA",
        "EEG_SPECTRAL_ENTROPY",
    }
    for r in out.values():
        _assert_result_contract(r, True)

    band_sum = sum(
        out[k].feature_value
        for k in ("EEG_REL_SUBDELTA_05_1", "EEG_REL_DELTA", "EEG_REL_THETA", "EEG_REL_ALPHA", "EEG_REL_BETA")
    )
    assert abs(band_sum - 1.0) < 1e-4
    assert out["EEG_REL_DELTA"].feature_value > 0.75
    assert out["EEG_REL_ALPHA"].feature_value > out["EEG_REL_THETA"].feature_value
    assert "EEG_0.5HZ_HPF_ATTENUATION_CAVEAT_EXPLORATORY" in out["EEG_REL_SUBDELTA_05_1"].qc_flags
    assert out["EEG_SPECTRAL_ENTROPY"].feature_value < 0.65

    # White noise has higher spectral entropy than pure tone
    rng = np.random.default_rng(11)
    wn = zero_phase_butterworth_bandpass(rng.normal(0.0, 20.0, size=t.size), fs=fs, low_hz=0.5, high_hz=45.0)
    out_wn = extract_eeg_spectral_features(
        [(0, wn)], channel_name="BTEleft SD", event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    assert out_wn["EEG_SPECTRAL_ENTROPY"].feature_value > 0.85

    # 8s Welch disallowed in 30s bin, allowed in 60s bin
    dis_8s = extract_eeg_spectral_features(
        [(0, p23)], channel_name="BTEleft SD", event_window="post_000_030",
        window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0, win_s=8.0,
    )
    _assert_result_contract(dis_8s["EEG_REL_DELTA"], False)
    assert dis_8s["EEG_REL_DELTA"].eligibility_status == "INELIGIBLE"

    ok_8s = extract_eeg_spectral_features(
        [(0, p23)], channel_name="BTEleft SD", event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0, win_s=8.0,
    )
    _assert_result_contract(ok_8s["EEG_REL_DELTA"], True)

    # Low coverage & unobserved right-censored
    low_cov = extract_eeg_spectral_features(
        [(0, p23[: int(10.0 * fs)])], channel_name="BTEleft SD", event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(low_cov["EEG_REL_DELTA"], False)
    assert low_cov["EEG_REL_DELTA"].eligibility_status == "INSUFFICIENT_COVERAGE"

    rc = extract_eeg_spectral_features(
        [(0, p23)], channel_name="BTEleft SD", event_window="post_180_300",
        window_start_s=180.0, window_end_s=180.0, nominal_window_duration_s=120.0,
        censoring_status="UNOBSERVED_RIGHT_CENSORED",
    )
    _assert_result_contract(rc["EEG_REL_DELTA"], False)
    assert rc["EEG_REL_DELTA"].eligibility_status == "RIGHT_CENSORED"


def test_eeg_hjorth_iqr_low_volt_and_montage_6_features():
    fs = 256.0
    t = np.arange(int(30.0 * fs)) / fs
    s10 = zero_phase_butterworth_bandpass(25.0 * np.sin(2.0 * math.pi * 10.0 * t), fs=fs, low_hz=0.5, high_hz=45.0)
    s22 = zero_phase_butterworth_bandpass(25.0 * np.sin(2.0 * math.pi * 22.0 * t), fs=fs, low_hz=0.5, high_hz=45.0)
    smix = zero_phase_butterworth_bandpass(
        20.0 * np.sin(2.0 * math.pi * 4.0 * t) + 15.0 * np.sin(2.0 * math.pi * 22.0 * t),
        fs=fs, low_hz=0.5, high_hz=45.0,
    )

    h10 = extract_eeg_hjorth_and_iqr_features(
        [(0, s10)], channel_name="BTEleft SD", event_window="post_000_030",
        window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    h22 = extract_eeg_hjorth_and_iqr_features(
        [(0, s22)], channel_name="BTEleft SD", event_window="post_000_030",
        window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    hmix = extract_eeg_hjorth_and_iqr_features(
        [(0, smix)], channel_name="BTEleft SD", event_window="post_000_030",
        window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    for res_dict in (h10, h22, hmix):
        for r in res_dict.values():
            _assert_result_contract(r, True)

    assert h22["EEG_HJORTH_MOBILITY"].feature_value > h10["EEG_HJORTH_MOBILITY"].feature_value
    assert abs(h10["EEG_HJORTH_COMPLEXITY"].feature_value - 1.0) < 0.05
    assert hmix["EEG_HJORTH_COMPLEXITY"].feature_value > 1.25
    assert 28.0 < h10["EEG_AMP_IQR_UV"].feature_value < 38.0  # sqrt(2) * 25 ≈ 35.35 uV

    # Flatline zero variance rejects cleanly
    hflat = extract_eeg_hjorth_and_iqr_features(
        [(0, np.zeros_like(s10))], channel_name="BTEleft SD", event_window="post_000_030",
        window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(hflat["EEG_HJORTH_ACTIVITY"], False)
    assert hflat["EEG_HJORTH_ACTIVITY"].eligibility_status == "INVALID_SIGNAL"

    # Secondary LPF non-destructive check
    orig_s10 = s10.copy()
    y30, a0, a1 = apply_eeg_secondary_lowpass(s10, 500, high_hz=30.0)
    assert np.array_equal(s10, orig_s10)
    assert a0 == 564 and a1 == 500 + s10.size - 64 and y30.size == s10.size - 128

    # Low-voltage BTE indicator (<10 uV p2p -> fraction=1.0; high amplitude -> 0.0)
    low_sig = zero_phase_butterworth_bandpass(2.5 * np.sin(2.0 * math.pi * 6.0 * t), fs=fs, low_hz=0.5, high_hz=45.0)
    lv_hi = extract_eeg_low_volt_indicator(
        [(0, low_sig)], [(0, low_sig)], montage_label="BTEleft SD + CROSStop SD",
        event_window="post_000_030", window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(lv_hi, True)
    assert lv_hi.feature_value == 1.0
    assert lv_hi.details["confirmed_pges"] is False
    assert "NON_PGES_WEARABLE_BTE_INDICATOR_ONLY" in lv_hi.qc_flags

    lv_zero = extract_eeg_low_volt_indicator(
        [(0, s10)], [(0, low_sig)], montage_label="BTEleft SD + CROSStop SD",
        event_window="post_000_030", window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(lv_zero, True)
    assert lv_zero.feature_value == 0.0

    # Montage asymmetry log(Var(2*s)/Var(s)) = log(4) ≈ 1.386
    mod_env = 1.0 + 0.4 * np.sin(2.0 * math.pi * 0.2 * t)
    c1 = zero_phase_butterworth_bandpass(20.0 * mod_env * np.sin(2.0 * math.pi * 8.0 * t), fs=fs, low_hz=0.5, high_hz=45.0)
    c2 = zero_phase_butterworth_bandpass(10.0 * mod_env * np.sin(2.0 * math.pi * 8.0 * t), fs=fs, low_hz=0.5, high_hz=45.0)
    mr = extract_eeg_montage_interch_ratio(
        [(0, c1)], [(0, c2)], montage_pair="BTEleft SD + BTEright SD",
        event_window="pre_60s", window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(mr, True)
    assert abs(mr.feature_value - math.log(4.0)) < 0.05
    assert mr.details["envelope_pearson_r"] > 0.90
    assert mr.details["envelope_spearman_r"] > 0.85

    # Missing 2nd channel rejected
    mr_miss = extract_eeg_montage_interch_ratio(
        [(0, c1)], None, montage_pair="BTEleft SD + BTEright SD",
        event_window="pre_60s", window_start_s=0.0, window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(mr_miss, False)
    assert mr_miss.eligibility_status == "MISSING_CHANNEL"


def test_ecg_6_features_ground_truth_and_stationarity_gates():
    fs = 256.0
    # 1. Clean 300 s stationary RSA ECG (beats every ~0.8 s +/- RSA modulation)
    t_b = 1.0
    beats = []
    while t_b < 299.0:
        beats.append(t_b)
        rr = 0.80 + 0.045 * math.sin(2.0 * math.pi * 0.10 * t_b) + 0.025 * math.sin(2.0 * math.pi * 0.25 * t_b)
        t_b += rr
    ecg300 = make_synthetic_ecg(beats, 300.0, fs)
    res300 = extract_ecg_features(
        [(0, ecg300)], event_window="post_000_300_pooled", window_start_s=0.0,
        window_end_s=300.0, nominal_window_duration_s=300.0, notch_decision="NOT_TRIGGERED",
    )
    assert set(res300.keys()) == {
        "ECG_MEAN_MEDIAN_HR",
        "ECG_RR_MEAN_STD",
        "ECG_HRV_RMSSD",
        "ECG_HRV_SDNN",
        "ECG_HRV_FREQ_HF_LF",
        "ECG_SQI_CONFIDENCE",
    }
    for r in res300.values():
        _assert_result_contract(r, True)
    assert abs(res300["ECG_MEAN_MEDIAN_HR"].feature_value - 75.0) < 1.5
    assert abs(res300["ECG_RR_MEAN_STD"].feature_value - 800.0) < 15.0
    assert res300["ECG_HRV_RMSSD"].feature_value > 5.0
    assert res300["ECG_HRV_SDNN"].feature_value > 15.0
    assert res300["ECG_SQI_CONFIDENCE"].feature_value >= 0.90
    assert res300["ECG_SQI_CONFIDENCE"].details["clinical_diagnostic_confidence"] is False
    assert res300["ECG_HRV_FREQ_HF_LF"].details["tier"] == "EXPLORATORY_300S_CONVENTIONAL"
    assert res300["ECG_HRV_FREQ_HF_LF"].details["sympathovagal_interpretation_prohibited"] is True

    # 2. Disallow SDNN in <120 s & RMSSD/LFHF in ictal & pre_60s
    res_pre60 = extract_ecg_features(
        [(0, ecg300)], event_window="pre_60s", window_start_s=0.0,
        window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(res_pre60["ECG_MEAN_MEDIAN_HR"], True)
    _assert_result_contract(res_pre60["ECG_HRV_SDNN"], False)
    _assert_result_contract(res_pre60["ECG_HRV_FREQ_HF_LF"], False)

    res_ictal = extract_ecg_features(
        [(0, ecg300)], event_window="ictal", window_start_s=0.0,
        window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(res_ictal["ECG_HRV_RMSSD"], False)
    assert res_ictal["ECG_HRV_RMSSD"].missing_reason == "DISALLOWED_ICTAL_NONSTATIONARY"

    # 3. Non-stationary postictal deceleration (-4 bpm/min over 300 s) rejects LF/HF
    tb_ns = 1.0
    beats_ns = []
    while tb_ns < 299.0:
        beats_ns.append(tb_ns)
        hr_t = 90.0 - 4.0 * (tb_ns / 60.0)
        tb_ns += (60.0 / hr_t) + 0.02 * math.sin(2.0 * math.pi * 0.20 * tb_ns)
    ecg_ns = make_synthetic_ecg(beats_ns, 300.0, fs)
    res_ns = extract_ecg_features(
        [(0, ecg_ns)], event_window="post_000_300_pooled", window_start_s=0.0,
        window_end_s=300.0, nominal_window_duration_s=300.0,
    )
    _assert_result_contract(res_ns["ECG_HRV_FREQ_HF_LF"], False)
    assert res_ns["ECG_HRV_FREQ_HF_LF"].missing_reason == "NON_STATIONARY_HR_TREND"

    # 4. Masked gap breaks LF/HF without bridging beats
    res_gap = extract_ecg_features(
        [(0, ecg300[: int(140.0 * fs)]), (int(150.0 * fs), ecg300[int(150.0 * fs) :])],
        event_window="post_000_300_pooled", window_start_s=0.0,
        window_end_s=300.0, nominal_window_duration_s=300.0,
    )
    _assert_result_contract(res_gap["ECG_HRV_FREQ_HF_LF"], False)
    assert res_gap["ECG_HRV_FREQ_HF_LF"].missing_reason == "GAP_GT_2.5S_NO_BRIDGING"


def test_emg_8_features_sinusoids_noise_floor_clipping_and_gaps():
    fs = 256.0
    t = np.arange(int(30.0 * fs)) / fs
    # 60 Hz sinusoid lies cleanly inside 20-120 Hz passband (gain ~0.988), whereas 25 Hz sits on 20 Hz HPF skirt (~0.71)
    s60 = zero_phase_butterworth_bandpass(21.213 * np.sin(2.0 * math.pi * 60.0 * t), fs=fs, low_hz=20.0, high_hz=120.0)
    expected_rms = float(np.sqrt(np.mean(s60**2)))
    res_ok = extract_emg_features(
        [(0, s60)], event_window="post_000_030", window_start_s=0.0,
        window_end_s=30.0, nominal_window_duration_s=30.0,
        notch_decision="NOT_TRIGGERED (max_ratio=1.05)",
        rail_intervals=[(int(2.0 * fs), int(5.0 * fs))],
    )
    assert set(res_ok.keys()) == {
        "EMG_RMS_AMP_UV",
        "EMG_MEDIAN_ABS_UV",
        "EMG_VAR_UV2",
        "EMG_IEMG_RATE_UV_S",
        "EMG_WAVEFORM_LENGTH_RATE",
        "EMG_ZCR_HZ",
        "EMG_MEDIAN_FREQ_HZ",
        "EMG_RAIL_SATURATION_FRACTION",
    }
    for r in res_ok.values():
        _assert_result_contract(r, True)

    assert abs(res_ok["EMG_RMS_AMP_UV"].feature_value - expected_rms) < 1e-6
    assert abs(res_ok["EMG_IEMG_RATE_UV_S"].feature_value - float(np.mean(np.abs(s60)))) < 1e-6
    assert abs(res_ok["EMG_VAR_UV2"].feature_value - float(np.var(s60, ddof=1))) < 1e-6
    assert res_ok["EMG_WAVEFORM_LENGTH_RATE"].feature_value > 3000.0
    assert abs(res_ok["EMG_ZCR_HZ"].feature_value - 60.0) < 0.5
    assert abs(res_ok["EMG_MEDIAN_FREQ_HZ"].feature_value - 60.0) < 0.5
    assert abs(res_ok["EMG_RAIL_SATURATION_FRACTION"].feature_value - (3.0 / 30.0)) < 1e-6

    # Quiet thermal floor (~4.3 uV): ZCR stays <2.0 Hz via +/-12 uV Schmitt; MF rejected BELOW_NOISE_FLOOR
    rng = np.random.default_rng(101)
    wn = zero_phase_butterworth_bandpass(rng.normal(0.0, 4.9, size=t.size), fs=fs, low_hz=20.0, high_hz=120.0)
    wn = wn * (4.3 / float(np.sqrt(np.mean(wn**2))))
    res_q = extract_emg_features(
        [(0, wn)], event_window="post_030_060", window_start_s=0.0,
        window_end_s=30.0, nominal_window_duration_s=30.0,
    )
    _assert_result_contract(res_q["EMG_ZCR_HZ"], True)
    assert res_q["EMG_ZCR_HZ"].feature_value < 2.0
    _assert_result_contract(res_q["EMG_MEDIAN_FREQ_HZ"], False)
    assert res_q["EMG_MEDIAN_FREQ_HZ"].eligibility_status == "BELOW_NOISE_FLOOR"

    # Insufficient 8 s duration rejects signal features but still reports rail fraction
    res_short = extract_emg_features(
        [(0, s60[: int(8.0 * fs)])], event_window="post_000_030", window_start_s=0.0,
        window_end_s=30.0, nominal_window_duration_s=30.0,
        rail_intervals=[(0, int(15.0 * fs))],
    )
    _assert_result_contract(res_short["EMG_RMS_AMP_UV"], False)
    _assert_result_contract(res_short["EMG_RAIL_SATURATION_FRACTION"], True)
    assert abs(res_short["EMG_RAIL_SATURATION_FRACTION"].feature_value - 0.5) < 1e-6


def test_acc_r3_and_gyr_8_features_separation_and_safety():
    fs = 25.0
    n = int(60.0 * fs)
    t = np.arange(n) / fs

    # Upright static gravity + periodic sinusoidal motion in second half
    xyz = np.zeros((3, n), dtype=np.float64)
    xyz[2, :] = 1.0
    xyz[0, n // 2 :] = 0.25 * np.sin(2.0 * math.pi * 1.5 * t[n // 2 :])
    xyz[2, n // 2 :] = 1.0 + 0.15 * np.sin(2.0 * math.pi * 1.5 * t[n // 2 :])

    # 1. Per-axis & excluded axis check
    ax_z = extract_acc_axis_feature(
        [(0, xyz[2])], axis="Z", anatomical_placement="neck", event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(ax_z, True)
    assert abs(ax_z.feature_value - 1.0) < 0.01
    ax_bad = extract_acc_axis_feature(
        [(0, xyz[2])], axis="Z", anatomical_placement="neck", event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0, axis_excluded=True,
    )
    _assert_result_contract(ax_bad, False)
    assert ax_bad.eligibility_status == "INVALID_SIGNAL"

    # 2. Intact VM3 vs planar VM2 mutual exclusion
    ma3 = extract_acc_multiaxis_features(
        [(0, xyz)], calibrated_axes=["X", "Y", "Z"], anatomical_placement="neck",
        event_window="post_060_120", window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(ma3["ACC_VM_MEAN_STD_G"], True)
    _assert_result_contract(ma3["ACC_DYNAMIC_ENMO_G"], True)
    _assert_result_contract(ma3["ACC_IMMOBILITY_FRACTION"], True)
    _assert_result_contract(ma3["ACC_VM2_MEAN_STD_G"], False)
    assert abs(ma3["ACC_IMMOBILITY_FRACTION"].feature_value - 0.5) < 0.05

    ma2 = extract_acc_multiaxis_features(
        [(0, xyz[:2])], calibrated_axes=["X", "Y"], anatomical_placement="chest",
        event_window="post_060_120", window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    _assert_result_contract(ma2["ACC_VM2_MEAN_STD_G"], True)
    _assert_result_contract(ma2["ACC_VM_MEAN_STD_G"], False)
    _assert_result_contract(ma2["ACC_DYNAMIC_ENMO_G"], False)
    _assert_result_contract(ma2["ACC_IMMOBILITY_FRACTION"], False)
    assert ma2["ACC_IMMOBILITY_FRACTION"].missing_reason == "EXCLUDED_FROM_ACC_IMMOBILITY_FRACTION"

    # 3. HPF dynamic variance removes constant 1.0 g gravity, keeps boundary flags
    hpv = extract_acc_hp_dynamic_variance(
        {"X": [(0, xyz[0])], "Y": [(0, xyz[1])], "Z": [(0, xyz[2])]},
        anatomical_placement="neck", already_hpf_trimmed=False,
        event_window="pre_60s", window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
        boundary_flags={"leading_flag": True, "trailing_flag": False},
    )
    _assert_result_contract(hpv, True)
    assert hpv.feature_value > 0.005
    assert "ACC_BOUNDARY_JUMP_LEAD_FLAG" in hpv.qc_flags

    # 4. Read-only R3 diagnostic preserves raw signal & reports density & sensitivity delta
    xyz_tick = xyz[2].copy()
    r3_idx = np.arange(100, 1400, 100, dtype=np.int64)
    xyz_tick[r3_idx] = 0.05
    orig_tick = xyz_tick.copy()
    r3_res = extract_acc_r3_diagnostic(
        [(0, xyz_tick)], r3_idx, axis="Z", anatomical_placement="neck",
        event_window="pre_60s", window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )
    assert np.array_equal(xyz_tick, orig_tick)
    _assert_result_contract(r3_res, True)
    assert abs(r3_res.feature_value - (100.0 * r3_idx.size / n)) < 1e-6
    assert r3_res.details["delta_raw_var_rel"] > 0.10

    # 5. GYR dimensionless ratio allowed; physical angular velocity conversion strictly prohibited
    rng = np.random.default_rng(7)
    g_pre = rng.normal(0.0, 50.0, size=n).astype(np.int16)
    g_win = (2.0 * g_pre).astype(np.int16)
    gyr_ok = extract_gyr_dimensionless_ratio(
        [(n, g_win)], [(0, g_pre)], channel_name="EEG SD GYR A", anatomical_placement="neck",
        event_window="post_060_120", window_start_s=60.0, window_end_s=120.0,
        nominal_window_duration_s=60.0, pre60_start_s=0.0, pre60_end_s=60.0,
    )
    _assert_result_contract(gyr_ok, True)
    assert 3.5 < gyr_ok.feature_value < 4.5
    assert gyr_ok.details["deg_s_conversion_applied"] is False

    gyr_phys = extract_gyr_dimensionless_ratio(
        [(n, g_win)], [(0, g_pre)], channel_name="EEG SD GYR A", anatomical_placement="neck",
        event_window="post_060_120", window_start_s=60.0, window_end_s=120.0,
        nominal_window_duration_s=60.0, pre60_start_s=0.0, pre60_end_s=60.0,
        physical_units_requested=True,
    )
    _assert_result_contract(gyr_phys, False)
    assert gyr_phys.eligibility_status == "INELIGIBLE"


def test_task8_multimodal_integration_and_phase23_metadata_schema_compatibility():
    # Read ONLY Phase 23 metadata JSON files from one pilot run to verify schema alignment (ZERO .npz loads!)
    run_dir = pathlib.Path("data/processed/phase23/sub-085/ses-01/run-42")
    eeg_meta = json.loads(sorted(run_dir.glob("*run-42_eeg_*_meta.json"))[0].read_text(encoding="utf-8"))
    ecg_meta = json.loads(sorted(run_dir.glob("*run-42_ecg_*_meta.json"))[0].read_text(encoding="utf-8"))
    emg_meta = json.loads(sorted(run_dir.glob("*run-42_emg_*_meta.json"))[0].read_text(encoding="utf-8"))
    acc_meta = json.loads(sorted(run_dir.glob("*run-42_acc_*_meta.json"))[0].read_text(encoding="utf-8"))

    for m in (eeg_meta, ecg_meta, emg_meta, acc_meta):
        assert m["cross_device_sync_status"] == "UNVERIFIED"
        assert "segments" in m and "filter_parameters" in m

    notch_eeg = format_notch_provenance(eeg_meta["segments"])
    notch_ecg = format_notch_provenance(ecg_meta["segments"])
    notch_emg = format_notch_provenance(emg_meta["segments"])
    assert all("ratio=" in s for s in (notch_eeg, notch_ecg, notch_emg))

    # Synthetic multimodal integration passing EEG, ECG, EMG & ACC through shared FeatureResult schema
    t_256 = np.arange(int(60.0 * 256.0)) / 256.0
    eeg_sig = zero_phase_butterworth_bandpass(30.0 * np.sin(2.0 * math.pi * 2.5 * t_256), fs=256.0, low_hz=0.5, high_hz=45.0)
    eeg_res = extract_eeg_spectral_features(
        [(0, eeg_sig)], channel_name=eeg_meta["channel_name"], event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
        notch_decision=notch_eeg, qc_flags=(eeg_meta["qc_eligibility"]["production_qc_classification"],),
    )
    ecg_sig = make_synthetic_ecg([1.0 + 0.8 * k for k in range(73)], 60.0, 256.0)
    ecg_res = extract_ecg_features(
        [(0, ecg_sig)], channel_name=ecg_meta["channel_name"], event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
        notch_decision=notch_ecg, qc_flags=(ecg_meta["qc_eligibility"]["production_qc_classification"],),
    )
    emg_sig = zero_phase_butterworth_bandpass(21.213 * np.sin(2.0 * math.pi * 60.0 * t_256), fs=256.0, low_hz=20.0, high_hz=120.0)
    emg_res = extract_emg_features(
        [(0, emg_sig)], channel_name=emg_meta["channel_name"], event_window="pre_60s",
        window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
        notch_decision=notch_emg, qc_flags=(emg_meta["qc_eligibility"]["production_qc_classification"],),
    )
    acc_mat = np.zeros((3, int(60.0 * 25.0)), dtype=np.float64)
    acc_mat[2, :] = 1.0
    acc_res = extract_acc_multiaxis_features(
        [(0, acc_mat)], calibrated_axes=acc_meta["calibrated_axes"], anatomical_placement=acc_meta["anatomical_placement"],
        event_window="pre_60s", window_start_s=0.0, window_end_s=60.0, nominal_window_duration_s=60.0,
    )

    # Verify deterministic repeatability + schema consistency across modalities
    for res_map in (eeg_res, {"ECG_MEAN_MEDIAN_HR": ecg_res["ECG_MEAN_MEDIAN_HR"]}, emg_res, {"ACC_VM_MEAN_STD_G": acc_res["ACC_VM_MEAN_STD_G"]}):
        for r in res_map.values():
            _assert_result_contract(r, True)
    _assert_result_contract(ecg_res["ECG_HRV_SDNN"], False)
    _assert_result_contract(acc_res["ACC_VM2_MEAN_STD_G"], False)


def test_phase24c_deliverables_matrix_and_immutability_guardrails():
    import csv

    meta = pathlib.Path("data/metadata")
    expected_files = (
        "phase24c_feature_implementation_matrix.csv",
        "phase24c_eeg_validation_report.txt",
        "phase24c_ecg_validation_report.txt",
        "phase24c_emg_validation_report.txt",
        "phase24c_acc_validation_report.txt",
        "phase24c_synthetic_test_results.csv",
        "phase24c_integration_validation_report.txt",
        "phase24c_integrity_report.txt",
        "phase24c_validation_report.txt",
    )
    for fname in expected_files:
        assert (meta / fname).is_file(), f"Missing Phase 24C deliverable: {fname}"

    with (meta / "phase24c_feature_implementation_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        mat = list(csv.DictReader(f))
    assert len(mat) == 37
    impl = [r for r in mat if r["implementation_status"] == "implemented"]
    defr = [r for r in mat if r["implementation_status"] == "not implemented"]
    assert len(impl) == 34 and len(defr) == 3
    assert all(r["feature_id"].startswith("TRAJ_") for r in defr)

    with (meta / "phase24c_synthetic_test_results.csv").open("r", encoding="utf-8", newline="") as f:
        syn = list(csv.DictReader(f))
    assert len(syn) == 38 and all(r["passed"] == "True" for r in syn)

    # Zero Pandas imports in src/features/
    for pyf in pathlib.Path("src/features").glob("*.py"):
        assert "pandas" not in pyf.read_text(encoding="utf-8").lower()

    assert len(list(pathlib.Path("data/raw").rglob("*.edf"))) == 201
    assert len([p for p in pathlib.Path("data/processed/phase22").rglob("*") if p.is_file()]) == 152
    assert len([p for p in pathlib.Path("data/processed/phase23").rglob("*") if p.is_file()]) == 1134
    assert len(list(meta.glob("phase20_*"))) == 11


def test_phase24d_full_cohort_dataset_integrity_and_censoring():
    import csv

    meta = pathlib.Path("data/metadata")
    fdir = pathlib.Path("data/features/phase24")
    for fn in ("phase24d_feature_values.csv", "phase24d_feature_eligibility.csv", "phase24d_feature_qc.csv", "phase24d_feature_provenance.csv"):
        assert (fdir / fn).is_file(), f"Missing dataset CSV: {fn}"
    for fn in ("phase24d_readiness_report.txt", "phase24d_missingness_summary.csv", "phase24d_event_window_summary.csv", "phase24d_modality_summary.csv", "phase24d_integrity_report.txt", "phase24d_validation_report.txt"):
        assert (meta / fn).is_file(), f"Missing metadata deliverable: {fn}"

    with (fdir / "phase24d_feature_values.csv").open("r", encoding="utf-8", newline="") as f:
        vals = list(csv.DictReader(f))
    assert len(vals) == 27288
    fids = {r["feature_id"] for r in vals}
    assert len(fids) == 34
    assert not any(fid.startswith("TRAJ_") for fid in fids)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in vals)
    assert all(
        (r["eligibility_status"] == "ELIGIBLE" and math.isfinite(float(r["feature_value"])))
        or (r["eligibility_status"] != "ELIGIBLE" and r["feature_value"] == "NaN" and len(r["missing_reason"]) > 0)
        for r in vals
    )
    assert not any(r["feature_id"] == "ACC_IMMOBILITY_FRACTION" and "VM2" in r["axis_configuration"] and r["eligibility_status"] == "ELIGIBLE" for r in vals)
    assert not any(r["feature_id"] == "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS" and ("deg/s" in r["feature_unit"] or "rad/s" in r["feature_unit"]) for r in vals)

    # Confirm all 6 right-censored events retain UNOBSERVED_RIGHT_CENSORED on post_180_300 where < 180 s
    with (meta / "phase24d_event_window_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ews = list(csv.DictReader(f))
    assert len(ews) == 440
    sev_rc = [r for r in ews if (r["participant_id"], r["run_id"]) in {("sub-115", "run-52"), ("sub-125", "run-37"), ("sub-093", "run-63")} and r["event_window"] == "post_180_300"]
    assert len(sev_rc) == 3 and all(float(r["observed_duration_s"]) == 0.0 for r in sev_rc)


def test_phase25a_trajectory_methodology_deliverables_and_synthetics():
    import csv
    from scripts.run_phase25a_audit import eval_synthetic_trajectory

    meta = pathlib.Path("data/metadata")
    expected_25a = (
        "phase25a_trajectory_feature_audit.csv",
        "phase25a_baseline_methodology.txt",
        "phase25a_normalization_specification.txt",
        "phase25a_temporal_trajectory_specification.txt",
        "phase25a_censoring_methodology.txt",
        "phase25a_modality_feasibility.csv",
        "phase25a_synthetic_validation_plan.csv",
        "phase25a_frozen_trajectory_specification.csv",
        "phase25a_validation_report.txt",
    )
    for fn in expected_25a:
        assert (meta / fn).is_file(), f"Missing Phase 25A deliverable: {fn}"

    with (meta / "phase25a_trajectory_feature_audit.csv").open("r", encoding="utf-8", newline="") as f:
        audit = list(csv.DictReader(f))
    assert [r["feature_id"] for r in audit] == [
        "TRAJ_DELTA_PREICTAL_BASELINE",
        "TRAJ_POSTICTAL_SLOPE",
        "TRAJ_TIME_TO_BASELINE_CENSORED",
    ]
    assert all(r["implementation_status"] == "not implemented" for r in audit)

    with (meta / "phase25a_synthetic_validation_plan.csv").open("r", encoding="utf-8", newline="") as f:
        syn = list(csv.DictReader(f))
    assert len(syn) == 10

    # Verify adjacent 2-bin persistence & gap non-bridging directly on synthetic evaluation helper
    r_gap = eval_synthetic_trajectory(
        [0.30, 0.31, 0.29, 0.30],
        {"post_000_030": 0.65, "post_030_060": 0.31, "post_060_120": None, "post_120_180": 0.30, "post_180_300": 0.31},
    )
    assert r_gap["t_stat_ret_s"] == 150.0 and r_gap["event_observed"] == 1
    r_49 = eval_synthetic_trajectory(
        [0.30, 0.31, 0.29, 0.32],
        {"post_000_030": 0.75, "post_030_060": None, "post_060_120": None, "post_120_180": None, "post_180_300": None},
        observed_end_s=49.0,
    )
    assert r_49["slope_status"] == "RIGHT_CENSORED" and r_49["censor_time_s"] == 49.0 and r_49["event_observed"] == 0


def test_phase25a_rmssd_and_hjorth_15s_subepoch_duration_gate():
    import csv
    from scripts.run_phase25a_audit import eval_synthetic_trajectory

    fs = 256.0
    # 1. A 15-second ECG subepoch MUST fail RMSSD's 30 s minimum requirement, while HR/RR stay ELIGIBLE
    beats = [1.0 + 0.8 * k for k in range(18)]  # ~17 beats inside [1.0..14.6 s] -> >=10 NN intervals at 75 bpm
    ecg15 = make_synthetic_ecg(beats, 15.0, fs)
    res15 = extract_ecg_features(
        [(0, ecg15)], event_window="pre_15s_sub0", window_start_s=0.0,
        window_end_s=15.0, nominal_window_duration_s=15.0,
    )
    _assert_result_contract(res15["ECG_MEAN_MEDIAN_HR"], True)
    _assert_result_contract(res15["ECG_RR_MEAN_STD"], True)
    _assert_result_contract(res15["ECG_HRV_RMSSD"], False)
    assert res15["ECG_HRV_RMSSD"].eligibility_status == "INSUFFICIENT_DURATION"
    assert res15["ECG_HRV_RMSSD"].missing_reason == "RMSSD_DISALLOWED_WINDOW_LT_30S"

    # 2. Same 15 s subepoch also rejects EEG Hjorth/Amp IQR because 0.25 s/end 40Hz trim leaves 14.5 s < 15.0 s
    t15 = np.arange(int(15.0 * fs)) / fs
    eeg15 = zero_phase_butterworth_bandpass(25.0 * np.sin(2.0 * math.pi * 10.0 * t15), fs=fs, low_hz=0.5, high_hz=45.0)
    h15 = extract_eeg_hjorth_and_iqr_features(
        [(0, eeg15)], channel_name="BTEleft SD", event_window="pre_15s_sub0",
        window_start_s=0.0, window_end_s=15.0, nominal_window_duration_s=15.0,
    )
    for fid in ("EEG_HJORTH_ACTIVITY", "EEG_HJORTH_MOBILITY", "EEG_HJORTH_COMPLEXITY", "EEG_AMP_IQR_UV"):
        _assert_result_contract(h15[fid], False)
        assert h15[fid].eligibility_status == "INSUFFICIENT_DURATION"

    # Meanwhile unaffected 15 s EEG spectral baseline retains ELIGIBLE (>=5 complete 4 s Welch windows inside 15 s)
    s15 = extract_eeg_spectral_features(
        [(0, eeg15)], channel_name="BTEleft SD", event_window="pre_15s_sub0",
        window_start_s=0.0, window_end_s=15.0, nominal_window_duration_s=15.0,
    )
    _assert_result_contract(s15["EEG_REL_DELTA"], True)

    # 3. Aggregate pre_60s=True CANNOT override 15 s subepoch duration failure for RMSSD
    rmssd_traj = eval_synthetic_trajectory(
        [25.0, 26.0, 24.0, 25.5],
        {"post_000_030": 15.0, "post_030_060": 18.0, "post_060_120": 24.0, "post_120_180": 25.0, "post_180_300": 25.0},
        norm_mode="LOG10_RATIO",
        subepoch_dur_s=15.0,
        feature_min_window_s=30.0,
        aggregate_pre60_eligible=True,
    )
    assert rmssd_traj["baseline_status"] == "INELIGIBLE"
    assert rmssd_traj["traj_delta_status"] == "INELIGIBLE"
    assert math.isnan(rmssd_traj["slope_per_min"]) and math.isnan(rmssd_traj["t_stat_ret_s"])
    assert "30.0S" in rmssd_traj["missing_reason"]

    # 4. Verify corrected phase25a_modality_feasibility.csv counts
    with pathlib.Path("data/metadata/phase25a_modality_feasibility.csv").open("r", encoding="utf-8", newline="") as f:
        feas = {(r["modality_device_stratum"], r["source_feature"]): r for r in csv.DictReader(f)}

    rmssd_row = feas[("ecg", "ECG_HRV_RMSSD")]
    assert rmssd_row["subepoch_15s_feasibility"] == "DISALLOWED_15S_SUBEPOCH_LT_30S"
    assert rmssd_row["standalone_pre60_eligible_of_55"] == "46"
    assert rmssd_row["events_pre60_traj_baseline_eligible_of_55"] == "0"
    assert rmssd_row["events_traj_delta_ge1_bin_of_55"] == "0"
    assert rmssd_row["events_traj_slope_ge120s_of_55"] == "0"
    assert rmssd_row["all_5_bins_have_eligible_observation"] == "0"
    assert rmssd_row["complete_300s_observation"] == "0"
    assert rmssd_row["partial_final_bin_observations"] == "0"

    for hj_id in ("EEG_HJORTH_ACTIVITY", "EEG_HJORTH_MOBILITY", "EEG_AMP_IQR_UV"):
        hr = feas[("eeg", hj_id)]
        assert hr["subepoch_15s_feasibility"] == "DISALLOWED_15S_POST_TRIM_LT_15S"
        assert hr["standalone_pre60_eligible_of_55"] == "55"
        assert hr["events_pre60_traj_baseline_eligible_of_55"] == "0"


def test_phase25a_277s_partial_final_bin_vs_complete_300s():
    import csv
    from scripts.run_phase25a_audit import POSTICTAL_BINS, classify_5bin_coverage_vs_complete_300s

    # 1. Synthetic / rule test for a 277 s right-censored event (97 s in post_180_300 -> >=70% ELIGIBLE, yet truncated)
    c_277 = classify_5bin_coverage_vs_complete_300s(
        has_pre_agg=True,
        obs_post=list(POSTICTAL_BINS),
        post_180_300_censoring_status="PARTIALLY_OBSERVED_RIGHT_CENSORED",
    )
    assert c_277["all_5_bins_have_eligible_observation"] == 1
    assert c_277["partial_final_bin_observations"] == 1
    assert c_277["complete_300s_observation"] == 0, "277s event MUST NOT be counted as complete_300s_observation"

    # Full 300 s event counts toward both 5-bin coverage and complete_300s_observation
    c_300 = classify_5bin_coverage_vs_complete_300s(
        has_pre_agg=True,
        obs_post=list(POSTICTAL_BINS),
        post_180_300_censoring_status="FULL_WINDOW_OBSERVED",
    )
    assert c_300 == {
        "all_5_bins_have_eligible_observation": 1,
        "complete_300s_observation": 1,
        "partial_final_bin_observations": 0,
    }

    # 2. Verify actual Phase 24D sub-025/run-04 (277 s postictal) & reconciled Phase 25A CSV counts
    with pathlib.Path("data/metadata/phase24d_event_window_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ew = {(r["event_id"], r["event_window"]): r for r in csv.DictReader(f)}
    sub025_bin5 = ew[("sub-025_ses-01_run-04_ev01", "post_180_300")]
    assert math.isclose(float(sub025_bin5["observed_duration_s"]), 97.0, abs_tol=0.01)
    assert "PARTIALLY_OBSERVED" in sub025_bin5["censoring_status"]

    with pathlib.Path("data/features/phase24/phase24d_feature_eligibility.csv").open("r", encoding="utf-8", newline="") as f:
        sub025_eeg_bins = [
            r for r in csv.DictReader(f)
            if r["event_id"] == "sub-025_ses-01_run-04_ev01"
            and r["feature_id"] == "EEG_REL_DELTA"
            and r["event_window"] in POSTICTAL_BINS
            and r["eligibility_status"] == "ELIGIBLE"
        ]
    assert {r["event_window"] for r in sub025_eeg_bins} == set(POSTICTAL_BINS)
    assert classify_5bin_coverage_vs_complete_300s(True, list(POSTICTAL_BINS), sub025_bin5["censoring_status"]) == {
        "all_5_bins_have_eligible_observation": 1,
        "complete_300s_observation": 0,
        "partial_final_bin_observations": 1,
    }

    with pathlib.Path("data/metadata/phase25a_modality_feasibility.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    feas = {(r["modality_device_stratum"], r["source_feature"]): r for r in rows}

    for r in rows:
        a5 = int(r["all_5_bins_have_eligible_observation"])
        c300 = int(r["complete_300s_observation"])
        pfb = int(r["partial_final_bin_observations"])
        assert a5 == c300 + pfb
        assert c300 <= 49, f"{r['source_feature']} complete_300s={c300} exceeds structural 49/55 bound"

    eeg_d = feas[("eeg", "EEG_REL_DELTA")]
    assert (eeg_d["all_5_bins_have_eligible_observation"], eeg_d["complete_300s_observation"], eeg_d["partial_final_bin_observations"]) == ("52", "49", "3")
    ecg_hr = feas[("ecg", "ECG_MEAN_MEDIAN_HR")]
    assert (ecg_hr["all_5_bins_have_eligible_observation"], ecg_hr["complete_300s_observation"], ecg_hr["partial_final_bin_observations"]) == ("21", "20", "1")
    emg_r = feas[("emg", "EMG_RMS_AMP_UV")]
    assert (emg_r["all_5_bins_have_eligible_observation"], emg_r["complete_300s_observation"], emg_r["partial_final_bin_observations"]) == ("42", "39", "3")
    assert (feas[("acc_neck", "ACC_HP_DYN_VAR_G2")]["all_5_bins_have_eligible_observation"], feas[("acc_neck", "ACC_HP_DYN_VAR_G2")]["complete_300s_observation"], feas[("acc_neck", "ACC_HP_DYN_VAR_G2")]["partial_final_bin_observations"]) == ("48", "47", "1")
    assert (feas[("acc_chest", "ACC_HP_DYN_VAR_G2")]["all_5_bins_have_eligible_observation"], feas[("acc_chest", "ACC_HP_DYN_VAR_G2")]["complete_300s_observation"], feas[("acc_chest", "ACC_HP_DYN_VAR_G2")]["partial_final_bin_observations"]) == ("44", "43", "1")

    assert feas[("eeg", "EEG_REL_DELTA")]["events_pre60_traj_baseline_eligible_of_55"] == "55"
    assert feas[("ecg", "ECG_MEAN_MEDIAN_HR")]["events_pre60_traj_baseline_eligible_of_55"] == "46"
    assert feas[("emg", "EMG_RMS_AMP_UV")]["events_pre60_traj_baseline_eligible_of_55"] == "51"
    assert feas[("acc_neck", "ACC_HP_DYN_VAR_G2")]["events_pre60_traj_baseline_eligible_of_55"] == "52"
    assert feas[("acc_chest", "ACC_HP_DYN_VAR_G2")]["events_pre60_traj_baseline_eligible_of_55"] == "48"
