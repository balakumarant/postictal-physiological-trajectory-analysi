"""Comprehensive verification tests for Phase 22 non-destructive preprocessing infrastructure."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from src.preprocessing.acc import preprocess_acc_device_group, preserve_gyr_raw_digital
from src.preprocessing.ecg import preprocess_ecg_channel
from src.preprocessing.eeg import preprocess_eeg_channel
from src.preprocessing.emg import preprocess_emg_channel
from src.preprocessing.filters import (
    detect_50hz_line_interference,
    hann_window,
    zero_phase_butterworth_bandpass,
    zero_phase_iir_notch,
)
from src.preprocessing.loader import (
    build_valid_sample_mask,
    compute_file_sha256,
    load_phase20_context,
    split_contiguous_valid_segments,
)
from src.preprocessing.storage import save_processed_bundle


def _mock_run_info(pid: str = "sub-test", run: str = "run-99") -> dict:
    return {
        "participant_id": pid,
        "session": "ses-01",
        "run": run,
        "event_ids": [f"{pid}_ses-01_{run}_ev01"],
    }


def _mock_mod_meta(mod: str, fs_clock: str = "01.01.00 00.00.00") -> dict:
    return {
        "modality": mod,
        "edf_path": f"data/raw/sub-test/ses-01/run-99/sub-test_ses-01_task-szMonitoring_run-99_{mod}.edf",
        "source_sha256": "0" * 64,
        "edf_clock_start": fs_clock,
    }


def test_mask_application_no_gap_bridging_and_sample_indices() -> None:
    fs = 256.0
    n = int(20.0 * fs)
    t = np.arange(n, dtype=np.float64) / fs
    phys = 30.0 * np.sin(2.0 * math.pi * 6.0 * t)
    # Inject a 2.0 s rail gap right in the middle: [8.0 s, 10.0 s) = [2048, 2560)
    ivs = [{"start_sample": "2048", "end_sample": "2560", "severity": "HIGH", "flag_name": "HW_RAIL_SATURATION_2588UV"}]
    valid_mask, masked_cnt = build_valid_sample_mask(n, ivs)
    assert masked_cnt == 512
    assert not np.any(valid_mask[2048:2560])

    ch_data = {
        "channel_label": "BTEleft SD",
        "fs_hz": fs,
        "physical_dimension": "uV",
        "phys_1d": phys,
        "dig_1d": np.zeros(n, dtype=np.int16),
        "valid_mask": valid_mask,
        "masked_sample_count": masked_cnt,
        "eligibility": {
            "production_qc_classification": "PASS_WITH_MASKS",
            "qc_eligible_for_pipeline": "True",
            "feature_family_eligibility": "EEG_INTERVAL_MASKED",
        },
    }
    res = preprocess_eeg_channel(ch_data, _mock_mod_meta("eeg"), _mock_run_info(), montage_label="BTEleft SD + CROSStop SD")
    segs = res["meta"]["segments"]
    # Must produce 2 strictly disjoint segments, NEVER bridged across [2048, 2560)
    assert len(segs) == 2
    assert segs[0]["original_start_sample"] == 128  # 0 + 0.5 s trim
    assert segs[0]["original_end_sample"] == 2048 - 128
    assert segs[1]["original_start_sample"] == 2560 + 128
    assert segs[1]["original_end_sample"] == n - 128
    assert abs(segs[0]["original_start_time_s"] - 0.5) < 1e-6
    assert abs(segs[1]["original_end_time_s"] - (20.0 - 0.5)) < 1e-6
    assert res["meta"]["cross_device_sync_status"] == "UNVERIFIED"


def test_emg_min_duration_edge_trim_and_conditional_notch() -> None:
    fs = 256.0
    n = int(20.0 * fs)
    rng = np.random.default_rng(42)
    t = np.arange(n, dtype=np.float64) / fs
    # Broadband myogenic-like signal (35-95 Hz band) WITHOUT 50 Hz mains line
    raw_noise = rng.normal(0.0, 25.0, size=n)
    base_emg = zero_phase_butterworth_bandpass(raw_noise, fs=fs, low_hz=35.0, high_hz=95.0)
    # Zero out [512, 1280) so leading 2.0 s [0, 512) is < 3.0 s minimum (rejected!),
    # followed by clean block [1280, 5120) = 15.0 s (>= 3.0 s accepted!)
    valid_mask = np.ones(n, dtype=bool)
    valid_mask[512:1280] = False

    ch_clean = {
        "channel_label": "EMG SD",
        "fs_hz": fs,
        "physical_dimension": "uV",
        "phys_1d": base_emg,
        "dig_1d": np.zeros(n, dtype=np.int16),
        "valid_mask": valid_mask,
        "masked_sample_count": 768,
        "eligibility": {
            "production_qc_classification": "PASS_WITH_MASKS",
            "qc_eligible_for_pipeline": "True",
            "feature_family_eligibility": "EMG_INTERVAL_MASKED",
        },
    }
    res_no_notch = preprocess_emg_channel(ch_clean, _mock_mod_meta("emg"), _mock_run_info())
    assert res_no_notch["meta"]["rejected_short_segments_count"] == 1
    assert res_no_notch["meta"]["rejected_short_samples_count"] == 512
    assert len(res_no_notch["meta"]["segments"]) == 1
    seg0 = res_no_notch["meta"]["segments"][0]
    assert seg0["original_start_sample"] == 1280 + 128  # trimmed 0.5 s from left
    assert seg0["original_end_sample"] == n - 128  # trimmed 0.5 s from right
    assert seg0["notch_applied"] is False  # Clean broadband EMG must NOT blindly trigger 50 Hz notch

    # Now inject strong 50 Hz mains interference into same signal -> conditional notch MUST fire!
    noisy_emg = base_emg + 80.0 * np.sin(2.0 * math.pi * 50.0 * t)
    ch_noisy = dict(ch_clean)
    ch_noisy["phys_1d"] = noisy_emg
    res_with_notch = preprocess_emg_channel(ch_noisy, _mock_mod_meta("emg"), _mock_run_info())
    assert res_with_notch["meta"]["filter_parameters"]["notch_applied_segments_count"] == 1
    assert res_with_notch["meta"]["segments"][0]["notch_applied"] is True
    assert res_with_notch["meta"]["segments"][0]["notch_50hz_ratio"] >= 4.0

    # Verify determinism
    res_repeat = preprocess_emg_channel(ch_noisy, _mock_mod_meta("emg"), _mock_run_info())
    assert np.array_equal(res_with_notch["arrays"]["seg_0000"], res_repeat["arrays"]["seg_0000"])
    assert res_with_notch["meta"] == res_repeat["meta"]


def test_ecg_no_bridging_and_guard_metadata() -> None:
    fs = 256.0
    n = int(16.0 * fs)
    t = np.arange(n, dtype=np.float64) / fs
    phys = 200.0 * np.sin(2.0 * math.pi * 1.2 * t)
    valid = np.ones(n, dtype=bool)
    valid[1792:2048] = False  # 1.0 s flatline gap [7, 8 s)
    ch = {
        "channel_label": "ECG SD",
        "fs_hz": fs,
        "physical_dimension": "uV",
        "phys_1d": phys,
        "dig_1d": np.zeros(n, dtype=np.int16),
        "valid_mask": valid,
        "masked_sample_count": 256,
        "eligibility": {
            "production_qc_classification": "REVIEW_REQUIRED",
            "qc_eligible_for_pipeline": "REVIEW_CONDITIONAL",
            "feature_family_eligibility": "ECG_INTERVAL_MASKED_FLATLINE",
        },
    }
    res = preprocess_ecg_channel(ch, _mock_mod_meta("ecg"), _mock_run_info())
    assert res["meta"]["segment_count"] == 2
    assert res["meta"]["signal_quality_metadata"]["no_rr_gap_bridging"] is True
    assert res["meta"]["signal_quality_metadata"]["r_peaks_computed"] is False
    assert all(s["gap_bridging_prohibited"] for s in res["meta"]["segments"])


def test_acc_exclusions_vm2_vm3_separation_r3_and_gyr_safeguards() -> None:
    fs = 25.0
    n = int(40.0 * fs)  # 1000 samples
    t = np.arange(n, dtype=np.float64) / fs
    valid = np.ones(n, dtype=bool)
    # Inject two periodic 1-sample R3 dips toward 0.0 g on EEG SD ACC Y (stationary ~ -0.95 g)
    acc_y = np.full(n, -0.95, dtype=np.float64)
    acc_y[200] = -0.05
    acc_y[400] = -0.04
    acc_z = np.full(n, 0.25, dtype=np.float64) + 0.02 * np.sin(2.0 * math.pi * 0.5 * t)

    def _mk_mov_ch(lbl: str, phys: np.ndarray, qc_cat: str = "PASS", cal: bool = True) -> dict:
        return {
            "channel_label": lbl,
            "fs_hz": fs,
            "physical_dimension": "g",
            "phys_1d": phys,
            "dig_1d": np.arange(n, dtype=np.int16),
            "valid_mask": valid,
            "masked_sample_count": 0,
            "eligibility": {
                "production_qc_classification": qc_cat,
                "physical_calibration_defensible": "True" if cal else "False",
                "qc_eligible_for_pipeline": "True" if cal else "False_PENDING_RECALIBRATION",
                "feature_family_eligibility": "MOV_ACC_CALIBRATED" if cal else "MOV_ACC_UNSCALED_REVIEW",
                "exclusion_or_masking_reason": "NONE" if cal else "DEFECTIVE_PHYS_BOUNDS",
            },
        }

    mov_channels = {
        # Neck EEG SD has defective ACC X (excluded from calibrated 'g') -> leaves Y, Z -> VM2!
        "EEG SD ACC X": _mk_mov_ch("EEG SD ACC X", np.zeros(n), qc_cat="REVIEW_REQUIRED", cal=False),
        "EEG SD ACC Y": _mk_mov_ch("EEG SD ACC Y", acc_y),
        "EEG SD ACC Z": _mk_mov_ch("EEG SD ACC Z", acc_z),
        # Chest ECGEMG SD has all 3 calibrated axes -> VM3!
        "ECGEMG SD ACC X": _mk_mov_ch("ECGEMG SD ACC X", np.full(n, 0.10)),
        "ECGEMG SD ACC Y": _mk_mov_ch("ECGEMG SD ACC Y", np.full(n, -0.98)),
        "ECGEMG SD ACC Z": _mk_mov_ch("ECGEMG SD ACC Z", np.full(n, 0.05)),
        # Defective GYR B + valid raw GYR A
        "EEG SD GYR A": _mk_mov_ch("EEG SD GYR A", np.zeros(n), qc_cat="PASS", cal=False),
        "EEG SD GYR B": _mk_mov_ch("EEG SD GYR B", np.zeros(n), qc_cat="CHANNEL_EXCLUSION_RECOMMENDED", cal=False),
    }
    mod_meta = _mock_mod_meta("mov", "20.02.25 18.00.00")
    r_info = _mock_run_info()

    neck = preprocess_acc_device_group("EEG SD", mov_channels, mod_meta, r_info)
    chest = preprocess_acc_device_group("ECGEMG SD", mov_channels, mod_meta, r_info)
    assert neck is not None and chest is not None
    assert neck["meta"]["calibrated_axes"] == ["Y", "Z"]
    assert "X" in neck["meta"]["excluded_axes"]
    assert neck["meta"]["dimensional_representation"].startswith("VM2_DEGRADED_2AXIS_SEPARATE_YZ")
    assert chest["meta"]["calibrated_axes"] == ["X", "Y", "Z"]
    assert chest["meta"]["dimensional_representation"] == "VM3_ELIGIBLE_3AXIS"
    # Verify stacked array shapes reflect 2 vs 3 axes (never mixed!)
    neck_k = neck["meta"]["segments"]["multiaxis_aligned_segments"][0]["segment_key"]
    chest_k = chest["meta"]["segments"]["multiaxis_aligned_segments"][0]["segment_key"]
    assert neck["arrays"][neck_k].shape[0] == 2
    assert chest["arrays"][chest_k].shape[0] == 3
    # Verify R3 indices preserved read-only and original raw samples kept intact!
    assert 200 in neck["arrays"]["axis_Y_r3_candidate_indices"]
    assert 400 in neck["arrays"]["axis_Y_r3_candidate_indices"]
    assert abs(float(neck["arrays"]["axis_Y_raw_0000"][200]) - (-0.05)) < 1e-5

    # GYR safeguards: unfiltered raw int16 preserved for A; defective GYR B excluded
    gyr_a = preserve_gyr_raw_digital(mov_channels["EEG SD GYR A"], mod_meta, r_info)
    gyr_b = preserve_gyr_raw_digital(mov_channels["EEG SD GYR B"], mod_meta, r_info)
    assert gyr_a["arrays"]["gyr_raw_dig_0000"].dtype == np.int16
    assert gyr_a["meta"]["filter_parameters"]["filtering_applied"] is False
    assert gyr_a["meta"]["calibration_status"] == "UNVERIFIED_PHYSICAL_UNIT_G_CALIBRATION_PROHIBITED"
    assert gyr_b["meta"]["processing_status"] == "EXCLUDED_GYR_DEFECTIVE"
    assert len(gyr_b["arrays"]) == 0


def test_real_cohort_manifest_raw_immutability_and_representative_coverage() -> None:
    manifest_path = pathlib.Path("data/metadata/phase22_processing_manifest.csv")
    assert manifest_path.exists(), "Run scripts/run_phase22_preprocessing.py before running full suite"
    import csv

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    # 6 four-modality runs + 1 non-MOV (3-mod) run: verify exact runs & invariants
    runs = {(r["participant_id"], r["run_id"]) for r in rows}
    assert runs == {
        ("sub-085", "run-42"),
        ("sub-093", "run-63"),
        ("sub-125", "run-37"),
        ("sub-124", "run-47"),
        ("sub-070", "run-12"),
        ("sub-116", "run-27"),
        ("sub-121", "run-64"),
    }

    for r in rows:
        # Synchronization safeguard
        assert r["cross_device_sync_status"] == "UNVERIFIED"
        # Output files never live inside data/raw/
        assert not r["processed_npz_path"].startswith("data/raw")
        assert pathlib.Path(r["processed_npz_path"]).exists()
        assert pathlib.Path(r["processed_meta_path"]).exists()
        # Source EDF hash remains unchanged right now
        src_edf = pathlib.Path(r["source_edf_path"])
        assert compute_file_sha256(src_edf) == r["source_sha256"]

    # Check VM2 vs VM3 separation on sub-093/run-63 and sub-125/run-37
    by_key = {(r["participant_id"], r["run_id"], r["modality"], r["channel_name"]): r for r in rows}
    assert by_key[("sub-093", "run-63", "acc", "EEG SD ACC [Y,Z]")]["dimensional_or_montage_info"].startswith("VM2")
    assert by_key[("sub-093", "run-63", "acc", "ECGEMG SD ACC [X,Y,Z]")]["dimensional_or_montage_info"] == "VM3_ELIGIBLE_3AXIS"
    assert by_key[("sub-125", "run-37", "acc", "EEG SD ACC [X,Y]")]["dimensional_or_montage_info"].startswith("VM2")
    assert by_key[("sub-125", "run-37", "acc", "ECGEMG SD ACC [X,Y]")]["dimensional_or_montage_info"].startswith("VM2")
    # Defective GYR B excluded
    assert by_key[("sub-124", "run-47", "gyr", "EEG SD GYR B")]["processing_status"] == "EXCLUDED_GYR_DEFECTIVE"
    # Periodic R3 candidates preserved read-only on sub-070/run-12
    assert int(by_key[("sub-070", "run-12", "acc", "EEG SD ACC [X,Y,Z]")]["r3_candidate_annotations_preserved"]) > 200
    # Metadata JSON check on hann periodic flag & zero raw write guard
    eeg_meta = json.loads(pathlib.Path(by_key[("sub-085", "run-42", "eeg", "BTEright SD")]["processed_meta_path"]).read_text(encoding="utf-8"))
    assert eeg_meta["filter_parameters"]["welch_primary_config"]["periodic"] is True
    assert eeg_meta["filter_parameters"]["welch_primary_config"]["df_hz"] == 0.25
    assert eeg_meta["filter_parameters"]["welch_exploratory_sensitivity_config"]["df_hz"] == 0.125


def test_phase22a_independent_time_domain_iir_reference_and_zero_phase() -> None:
    """Compare SUT zero-phase filters directly against independent time-domain direct-form IIR filtfilt."""
    from scripts.run_phase22a_validation import independent_time_domain_filtfilt

    fs = 256.0
    t = np.arange(int(12.0 * fs), dtype=np.float64) / fs
    x = 12.0 * np.cos(2.0 * math.pi * 8.0 * t) + 15.0 * np.cos(2.0 * math.pi * 50.0 * t)
    y_sut = zero_phase_iir_notch(zero_phase_butterworth_bandpass(x, fs=fs, low_hz=0.5, high_hz=45.0), fs=fs, f0_hz=50.0, q=35.0)
    y_ref = independent_time_domain_filtfilt(x, fs=fs, low_hz=0.5, high_hz=45.0, notch_hz=50.0, q=35.0)
    trim = int(2.0 * fs)
    rms_diff = float(np.sqrt(np.mean((y_sut[trim:-trim] - y_ref[trim:-trim]) ** 2)))
    assert rms_diff < 1e-4


def test_phase22a_frequency_response_notch_and_delta_audit() -> None:
    """Verify audited frequency-response CSV bounds (cutoff -6 dB, 50 Hz EEG/ECG attenuation, 0.5 Hz delta loss)."""
    import csv

    with pathlib.Path("data/metadata/phase22a_frequency_response_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = {(r["filter_name"], float(r["test_freq_hz"])): r for r in csv.DictReader(f)}

    assert len(rows) == 74
    # Exact -6.02 dB (gain = 0.500) at cutoffs & zero-phase alignment
    assert abs(float(rows[("EEG_BP_0.5_45", 0.5)]["measured_gain_sut"]) - 0.5) < 1e-4
    assert abs(float(rows[("EMG_BP_20_120", 20.0)]["measured_gain_sut"]) - 0.5) < 1e-4
    assert float(rows[("EEG_BP_0.5_45", 50.0)]["gain_db_sut"]) > -9.0  # Passes ~37% (-8.65 dB) without notch!
    assert float(rows[("EEG_BP_0.5_45_NOTCH50", 50.0)]["gain_db_sut"]) < -150.0
    assert float(rows[("ECG_BP_0.5_40", 50.0)]["gain_db_sut"]) > -12.5  # Passes ~25% (-12.07 dB) without notch!
    assert float(rows[("ECG_BP_0.5_40_NOTCH50", 50.0)]["gain_db_sut"]) < -150.0
    assert all(float(r["phase_shift_rad_sut"]) < 1e-4 for r in rows.values())


def test_phase22a_mask_segmentation_and_determinism_artifacts() -> None:
    """Verify all Phase 22A segmentation validation cases & determinism report."""
    import csv

    with pathlib.Path("data/metadata/phase22a_mask_segmentation_validation.csv").open("r", encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))
    assert len(srows) == 4
    assert all(r["passed"] == "True" for r in srows)

    det_txt = pathlib.Path("data/metadata/phase22a_determinism_report.txt").read_text(encoding="utf-8")
    assert "262 / 262" in det_txt
    assert "all unchanged = True" in det_txt


def test_phase22b_acc_boundary_flag_behaviour() -> None:
    """Verify non-destructive ACC boundary jump detector catches edge steps without flagging smooth motion."""
    import math
    import numpy as np
    import sys

    sys.path.insert(0, str(pathlib.Path("scripts").resolve()))
    from run_phase22b_experiments import evaluate_acc_boundary_flag

    fs = 25.0
    n = int(15.0 * fs)
    t = np.arange(n, dtype=np.float64) / fs

    # Abrupt 0.50 g edge step triggers flag
    step_sig = np.zeros(n, dtype=np.float64)
    step_sig[: int(0.5 * fs)] = 0.50
    flagged, jump = evaluate_acc_boundary_flag(step_sig, fs=fs)
    assert flagged is True
    assert abs(jump - 0.50) < 1e-4

    # Smooth 1.5 Hz 0.30 g periodic motion and constant 1.0 g do NOT trigger false boundary flags
    periodic = 0.95 + 0.30 * np.sin(2.0 * math.pi * 1.5 * t)
    flg_p, jmp_p = evaluate_acc_boundary_flag(periodic, fs=fs)
    assert flg_p is False
    assert jmp_p < 0.25

    const = np.ones(n, dtype=np.float64)
    flg_c, jmp_c = evaluate_acc_boundary_flag(const, fs=fs)
    assert flg_c is False
    assert jmp_c == 0.0


def test_phase22b_decision_artifacts_and_pilot_untouched() -> None:
    """Verify all Phase 22B artifacts, zero-FP 50 Hz detector matrix, ACC retention table, and pilot manifest."""
    import csv

    with pathlib.Path("data/metadata/phase22b_line_interference_detector_validation.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        det_rows = list(csv.DictReader(f))
    assert len(det_rows) == 21
    non_hum = [r for r in det_rows if r["expected_50hz_present"] == "False"]
    assert len(non_hum) == 11
    assert all(r["pre_lpf_triggered"] == "False" and r["post_bp_triggered"] == "False" for r in non_hum)

    with pathlib.Path("data/metadata/phase22b_acc_boundary_transient_results.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        acc_rows = list(csv.DictReader(f))
    assert len(acc_rows) == 20
    clean_rows = [r for r in acc_rows if r["scenario_type"].startswith("CLEAN_")]
    assert all(r["boundary_flag_triggered"] == "False" for r in clean_rows)
    step_rows = [r for r in acc_rows if r["scenario_type"] == "BOUNDARY_STEP_0.5S_FROM_EDGE"]
    assert len(step_rows) == 12
    assert all(r["boundary_flag_triggered"] == "True" for r in step_rows)

    with pathlib.Path("data/metadata/phase22b_final_preprocessing_decision_matrix.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        dec_rows = list(csv.DictReader(f))
    assert len(dec_rows) == 11
    allowed_statuses = {"APPROVED", "APPROVED WITH LIMITATIONS", "NOT APPROVED"}
    assert all(r["decision_status"] in allowed_statuses for r in dec_rows)

    with pathlib.Path("data/metadata/phase22_processing_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        pilot_rows = list(csv.DictReader(f))
    assert len(pilot_rows) == 76


def test_phase22c_delta_definition_integration() -> None:
    """Task 1: Verify primary 1.0-4.0 Hz delta & exploratory 0.5-1.0 Hz sub-delta across specs and EEG bundles."""
    import csv
    import re

    with pathlib.Path("data/metadata/phase21a_feature_specification_matrix.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        raw_rows = list(csv.DictReader(f))
    assert all(None not in r and len(r) == 25 for r in raw_rows)
    rows = {r["feature_id"]: r for r in raw_rows}

    assert "1.0-4.0 Hz" in rows["EEG_REL_DELTA"]["feature_name"]
    assert rows["EEG_REL_DELTA"]["priority"] == "primary"
    assert "EEG_REL_SUBDELTA_05_1" in rows
    assert "0.5-1.0 Hz" in rows["EEG_REL_SUBDELTA_05_1"]["feature_name"]
    assert rows["EEG_REL_SUBDELTA_05_1"]["priority"] == "exploratory"

    # No feature spec file still describes 0.5-4.0 Hz as unqualified primary delta
    pat = re.compile(r"0\.5\s*[-–,to]+\s*4(\.0)?\s*Hz", re.IGNORECASE)
    for spec_p in sorted(pathlib.Path("data/metadata").glob("phase21*.csv")) + sorted(
        pathlib.Path("data/metadata").glob("phase21*.txt")
    ):
        txt = spec_p.read_text(encoding="utf-8")
        assert not pat.search(txt), f"Unqualified 0.5-4 Hz pattern found in {spec_p}"


def test_phase22c_pre_lpf_50hz_detection_all_scenarios() -> None:
    """Task 2: Test pre-LPF 50 Hz conditional detection across all 7 scenarios and compare vs post-BP."""
    from src.preprocessing.acc import evaluate_acc_boundary_jump  # noqa: F401
    from src.preprocessing.config import NOTCH_DETECTOR_PLACEMENT

    fs = 256.0
    n = int(20.0 * fs)
    t = np.arange(n, dtype=np.float64) / fs

    def _bg(seed: int, rms: float, f_hi: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        scale = 1.0 / np.maximum(freqs, 0.5) ** 0.75
        scale[freqs > f_hi] *= 0.1
        scale[0] = 0.0
        s = np.fft.irfft(np.fft.rfft(rng.normal(0.0, 1.0, size=n)) * scale, n=n)
        return s * (rms / max(1e-9, float(np.std(s))))

    def _band(seed: int, f1: float, f2: float, rms: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        s = zero_phase_butterworth_bandpass(rng.normal(0.0, 1.0, size=n), fs=fs, low_hz=f1, high_hz=f2)
        return s * (rms / max(1e-9, float(np.std(s))))

    def _mk(lbl: str, sig: np.ndarray) -> dict:
        return {
            "channel_label": lbl,
            "fs_hz": fs,
            "physical_dimension": "uV",
            "phys_1d": sig,
            "dig_1d": np.zeros(n, dtype=np.int16),
            "valid_mask": np.ones(n, dtype=bool),
            "masked_sample_count": 0,
            "intervals": [],
            "eligibility": {
                "production_qc_classification": "PASS",
                "qc_eligible_for_pipeline": "True",
                "feature_family_eligibility": "ELIGIBLE",
            },
        }

    eeg_bg = _bg(101, 15.0, 30.0)
    ecg_bg = _bg(202, 120.0, 35.0)
    emg_bg = _band(303, 35.0, 95.0, 25.0)

    # 1. Clean EEG and ECG -> no notch
    r_eeg_clean = preprocess_eeg_channel(_mk("BTEleft SD", eeg_bg), _mock_mod_meta("eeg"), _mock_run_info(), "BTEleft SD")
    r_ecg_clean = preprocess_ecg_channel(_mk("ECG SD", ecg_bg), _mock_mod_meta("ecg"), _mock_run_info())
    assert r_eeg_clean["meta"]["segments"][0]["notch_applied"] is False
    assert r_ecg_clean["meta"]["segments"][0]["notch_applied"] is False

    # 2. Strong 50 Hz interference on EEG and ECG -> notch fires
    r_eeg_hum = preprocess_eeg_channel(
        _mk("BTEleft SD", eeg_bg + 15.0 * np.sin(2.0 * math.pi * 50.0 * t)),
        _mock_mod_meta("eeg"),
        _mock_run_info(),
        "BTEleft SD",
    )
    r_ecg_hum = preprocess_ecg_channel(
        _mk("ECG SD", ecg_bg + 30.0 * np.sin(2.0 * math.pi * 50.0 * t)),
        _mock_mod_meta("ecg"),
        _mock_run_info(),
    )
    assert r_eeg_hum["meta"]["segments"][0]["notch_applied"] is True
    assert r_ecg_hum["meta"]["segments"][0]["notch_applied"] is True

    # 3. Weak 5 uV 50 Hz + strong 45-48 Hz burst -> preserved 4.0x threshold leaves un-notched
    s_weak_mix = eeg_bg + 5.0 * np.sin(2.0 * math.pi * 50.0 * t) + _band(404, 45.0, 48.0, 15.0)
    r_weak_mix = preprocess_eeg_channel(_mk("BTEleft SD", s_weak_mix), _mock_mod_meta("eeg"), _mock_run_info(), "BTEleft SD")
    assert r_weak_mix["meta"]["segments"][0]["notch_50hz_ratio"] < 4.0
    assert r_weak_mix["meta"]["segments"][0]["notch_applied"] is False

    # 4 & 5. Strong 45-48 Hz clean & strong 52-55 Hz clean -> no false triggers
    r_flank_l = preprocess_eeg_channel(
        _mk("BTEleft SD", eeg_bg + _band(505, 45.0, 48.0, 20.0)), _mock_mod_meta("eeg"), _mock_run_info(), "BTEleft SD"
    )
    r_flank_r = preprocess_eeg_channel(
        _mk("BTEleft SD", eeg_bg + _band(606, 52.0, 55.0, 20.0)), _mock_mod_meta("eeg"), _mock_run_info(), "BTEleft SD"
    )
    assert r_flank_l["meta"]["segments"][0]["notch_applied"] is False
    assert r_flank_r["meta"]["segments"][0]["notch_applied"] is False

    # 6. Mixed neighbouring HF + 50 Hz on ECG AND verify pre-LPF placement matches HPF-only ratio (NOT LPF-tilted BP)
    s_ecg_mix = ecg_bg + 15.0 * np.sin(2.0 * math.pi * 50.0 * t) + _band(707, 25.0, 110.0, 35.0)
    r_ecg_mix = preprocess_ecg_channel(_mk("ECG SD", s_ecg_mix), _mock_mod_meta("ecg"), _mock_run_info())
    hp_only = zero_phase_butterworth_bandpass(s_ecg_mix, fs=fs, low_hz=0.5, high_hz=None, order_hp=2)
    bp_only = zero_phase_butterworth_bandpass(s_ecg_mix, fs=fs, low_hz=0.5, high_hz=40.0, order_hp=2, order_lp=2)
    _, d_pre = detect_50hz_line_interference(hp_only, fs=fs, ratio_thresh=4.0)
    _, d_post = detect_50hz_line_interference(bp_only, fs=fs, ratio_thresh=4.0)
    seg_mix = r_ecg_mix["meta"]["segments"][0]
    assert seg_mix["notch_applied"] is True
    assert seg_mix["notch_detector_placement"] == NOTCH_DETECTOR_PLACEMENT
    assert abs(seg_mix["notch_50hz_ratio"] - d_pre["ratio_50hz"]) < 1e-6
    assert abs(seg_mix["notch_50hz_ratio"] - d_post["ratio_50hz"]) > 0.05  # Production uses pre-LPF, not LPF-tilted post-BP!

    # 7. EMG conditional notch with pre-LPF placement logged
    r_emg_hum = preprocess_emg_channel(
        _mk("EMG SD", emg_bg + 80.0 * np.sin(2.0 * math.pi * 50.0 * t)), _mock_mod_meta("emg"), _mock_run_info()
    )
    assert r_emg_hum["meta"]["segments"][0]["notch_applied"] is True
    assert r_emg_hum["meta"]["filter_parameters"]["notch_detector_placement"] == NOTCH_DETECTOR_PLACEMENT


def test_phase22c_acc_boundary_jump_integration_and_provenance() -> None:
    """Task 3 & 4: Verify ACC leading/trailing diagnostics (0.25-2.0 g + VM2/VM3) & all 12 provenance fields."""
    from src.preprocessing.acc import evaluate_acc_boundary_jump

    fs = 25.0
    n = int(20.0 * fs)
    t = np.arange(n, dtype=np.float64) / fs

    # Stationary clean & smooth periodic movement must not flag either edge
    d_stat = evaluate_acc_boundary_jump(np.ones(n, dtype=np.float64), fs=fs, segment_start_sample=50)
    d_per = evaluate_acc_boundary_jump(0.95 + 0.30 * np.sin(2.0 * math.pi * 1.5 * t), fs=fs, segment_start_sample=50)
    assert not d_stat["any_boundary_flag"] and not d_stat["leading_flag"] and not d_stat["trailing_flag"]
    assert not d_per["any_boundary_flag"] and d_per["max_edge_jump_g"] < 0.25

    # Leading-only, trailing-only, and dual-edge across 0.25, 0.5, 1.0, 2.0 g
    for jmp in (0.25, 0.50, 1.00, 2.00):
        x_lead = np.zeros(n, dtype=np.float64)
        x_lead[: int(0.5 * fs)] = jmp
        dl = evaluate_acc_boundary_jump(x_lead, fs=fs, segment_start_sample=200)
        assert dl["leading_flag"] is True and dl["trailing_flag"] is False
        assert abs(dl["leading_jump_g"] - jmp) < 1e-4
        assert dl["leading_max_jump_sample_pair"][0] >= 200

        x_trail = np.zeros(n, dtype=np.float64)
        x_trail[int((20.0 - 0.5) * fs) :] = jmp
        dt = evaluate_acc_boundary_jump(x_trail, fs=fs, segment_start_sample=200)
        assert dt["leading_flag"] is False and dt["trailing_flag"] is True
        assert abs(dt["trailing_jump_g"] - jmp) < 1e-4

        x_both = x_lead + x_trail
        db = evaluate_acc_boundary_jump(x_both, fs=fs, segment_start_sample=200)
        assert db["leading_flag"] is True and db["trailing_flag"] is True

    # Full VM2 (neck) & VM3 (chest) integration check: preserves 2.0 s trim, non-destructive, full provenance
    def _mk_acc(lbl: str, phys: np.ndarray, cal: bool = True) -> dict:
        return {
            "channel_label": lbl,
            "fs_hz": fs,
            "physical_dimension": "g",
            "phys_1d": phys,
            "dig_1d": np.arange(n, dtype=np.int16),
            "valid_mask": np.ones(n, dtype=bool),
            "masked_sample_count": 0,
            "intervals": [],
            "eligibility": {
                "production_qc_classification": "PASS" if cal else "REVIEW_REQUIRED",
                "physical_calibration_defensible": "True" if cal else "False",
                "qc_eligible_for_pipeline": "True" if cal else "False_PENDING_RECALIBRATION",
                "feature_family_eligibility": "MOV_ACC_CALIBRATED" if cal else "MOV_ACC_UNSCALED_REVIEW",
                "exclusion_or_masking_reason": "NONE" if cal else "DEFECTIVE_PHYS_BOUNDS",
            },
        }

    step_sig = np.zeros(n, dtype=np.float64)
    step_sig[: int(0.5 * fs)] = 1.0  # leading 1.0 g step only
    mov_chs = {
        "EEG SD ACC X": _mk_acc("EEG SD ACC X", np.zeros(n), cal=False),  # Excluded -> VM2!
        "EEG SD ACC Y": _mk_acc("EEG SD ACC Y", step_sig),
        "EEG SD ACC Z": _mk_acc("EEG SD ACC Z", np.ones(n)),
        "ECGEMG SD ACC X": _mk_acc("ECGEMG SD ACC X", np.zeros(n)),
        "ECGEMG SD ACC Y": _mk_acc("ECGEMG SD ACC Y", np.ones(n)),
        "ECGEMG SD ACC Z": _mk_acc("ECGEMG SD ACC Z", 0.95 + 0.30 * np.sin(2.0 * math.pi * 1.5 * t)),
    }
    neck = preprocess_acc_device_group("EEG SD", mov_chs, _mock_mod_meta("mov", "20.02.25 00.00.00"), _mock_run_info())
    chest = preprocess_acc_device_group("ECGEMG SD", mov_chs, _mock_mod_meta("mov", "20.02.25 00.00.00"), _mock_run_info())
    assert neck is not None and chest is not None
    assert neck["meta"]["dimensional_representation"].startswith("VM2")
    assert chest["meta"]["dimensional_representation"] == "VM3_ELIGIBLE_3AXIS"

    # Flagged segment is NOT removed (20 s minus 2*2 s = 16 s = 400 samples!) & separate L/T stored
    hp_y_seg = neck["meta"]["segments"]["per_axis"]["Y"]["hp_segments"][0]
    assert hp_y_seg["sample_count"] == int((20.0 - 4.0) * fs)
    assert hp_y_seg["boundary_jump_diagnostic"]["leading_flag"] is True
    assert hp_y_seg["boundary_jump_diagnostic"]["trailing_flag"] is False
    assert hp_y_seg["boundary_jump_diagnostic"]["non_destructive"] is True
    assert chest["meta"]["boundary_jump_diagnostics_summary"]["Z"]["leading_flagged_segments_count"] == 0

    # Shared Task 4 provenance keys present on both neck and chest bundles
    for b in (neck, chest):
        pp = b["meta"]["pipeline_config_provenance"]
        assert pp["eeg"]["primary_delta_hz"] == [1.0, 4.0]
        assert pp["eeg"]["exploratory_sub_delta_hz"] == [0.5, 1.0]
        assert pp["conditional_notch"]["detector_placement"] == "pre_low_pass_post_high_pass"
        assert b["meta"]["cross_device_sync_status"] == "UNVERIFIED"
        assert len(b["meta"]["source_sha256"]) == 64


def test_phase22c_provenance_and_determinism_artifacts() -> None:
    """Task 4 & 5: Verify 76-bundle provenance CSV, determinism report, and baseline pilot immutability."""
    import csv

    with pathlib.Path("data/metadata/phase22c_provenance_validation.csv").open("r", encoding="utf-8", newline="") as f:
        prows = list(csv.DictReader(f))
    assert len(prows) == 76
    assert all(r["all_provenance_checks_passed"] == "True" for r in prows)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in prows)

    det_txt = pathlib.Path("data/metadata/phase22c_determinism_report.txt").read_text(encoding="utf-8")
    assert "262 / 262" in det_txt
    assert "76 / 76" in det_txt
    assert "201 / 201 all unchanged = True" in det_txt
    assert "152 / 152 files + manifest unchanged = True" in det_txt


def test_phase23_full_cohort_outputs_integrity_and_censoring() -> None:
    """Verify full 53-run Phase 23 preprocessing outputs, exclusions, truncations, and immutability."""
    import csv

    with pathlib.Path("data/metadata/phase23_recording_summary.csv").open("r", encoding="utf-8", newline="") as f:
        rec = list(csv.DictReader(f))
    assert len(rec) == 53
    assert all(r["processing_status"] == "COMPLETED" for r in rec)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in rec)

    with pathlib.Path("data/metadata/phase23_channel_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ch = list(csv.DictReader(f))
    assert len(ch) == 759
    assert sum(1 for r in ch if r["phase20_qc_classification"] == "CHANNEL_EXCLUSION_RECOMMENDED") == 8
    assert sum(1 for r in ch if r["phase20_qc_classification"] == "REVIEW_REQUIRED") == 6

    with pathlib.Path("data/metadata/phase23_event_window_coverage.csv").open("r", encoding="utf-8", newline="") as f:
        ev = list(csv.DictReader(f))
    assert len(ev) == 55
    trunc = {(r["participant_id"], r["run"]): float(r["postictal_available_s"]) for r in ev if r["postictal_300s_truncated"] == "True"}
    assert trunc == {
        ("sub-115", "run-52"): 1.0,
        ("sub-125", "run-37"): 10.0,
        ("sub-093", "run-63"): 49.0,
        ("sub-025", "run-04"): 277.0,
        ("sub-116", "run-24"): 297.0,
        ("sub-121", "run-80"): 299.0,
    }

    with pathlib.Path("data/metadata/phase23_processing_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    assert len(man) == 567
    assert all(r["processed_npz_path"].startswith("data/processed/phase23/") for r in man)
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in man)

    int_txt = pathlib.Path("data/metadata/phase23_integrity_report.txt").read_text(encoding="utf-8")
    assert "Overall Integrity Status        : PASS" in int_txt
    assert "201 / 201 all unchanged = True" in int_txt
    assert "11 files unchanged = True" in int_txt
    assert "152 / 152 files + manifest unchanged = True" in int_txt
    assert "VM2 vs VM3 Pooling Violations   : 0" in int_txt


def test_phase24a_feature_mapping_eligibility_schema_and_zero_extracted_features() -> None:
    """Verify Phase 24A audit outputs, 37-row mapping, 55-event x 8-window matrix, and zero data/features/ writes."""
    import csv

    with pathlib.Path("data/metadata/phase24a_feature_to_signal_mapping.csv").open("r", encoding="utf-8", newline="") as f:
        mp = list(csv.DictReader(f))
    assert len(mp) == 37
    assert sum(1 for r in mp if r["priority"] == "primary") == 23
    assert sum(1 for r in mp if r["priority"] == "secondary") == 6
    assert sum(1 for r in mp if r["priority"] == "exploratory") == 8
    assert all(r["implementation_status"] == "not implemented" for r in mp)

    with pathlib.Path("data/metadata/phase24a_event_window_eligibility.csv").open("r", encoding="utf-8", newline="") as f:
        el = list(csv.DictReader(f))
    assert len(el) == 440  # 55 events x 8 windows
    assert all(r["cross_device_sync_status"] == "UNVERIFIED" for r in el)
    # Verify SDNN is never eligible in <120 s windows (or absent/censored windows) cohort-wide
    short_sdnn = [
        r for r in el
        if r["event_window"] in ("pre_60s", "ictal", "post_000_030", "post_030_060", "post_060_120")
    ]
    assert all(
        r["ecg_sdnn_eligibility"] in {"DISALLOWED_WINDOW_LT_120S", "ABSENT", "UNOBSERVED_RIGHT_CENSORED"}
        for r in short_sdnn
    )

    with pathlib.Path("data/metadata/phase24a_feature_implementation_test_plan.csv").open("r", encoding="utf-8", newline="") as f:
        tp = list(csv.DictReader(f))
    assert len(tp) == 37

    schema_txt = pathlib.Path("data/metadata/phase24a_feature_dataset_schema.txt").read_text(encoding="utf-8")
    assert "STRICTLY PROHIBITED AS MODEL PREDICTOR" in schema_txt
    assert "GroupKFold" in schema_txt


def test_phase24b_eeg_secondary_filters_and_determinism():
    from scripts.phase24b_reference_defs import apply_eeg_secondary_lowpass
    from scripts.run_phase24b_validation import validate_eeg_secondary_filters

    res = validate_eeg_secondary_filters()
    assert res["max_err_40"] < 1e-3
    assert res["max_err_30"] < 1e-3
    assert res["step_peak_after_025s_trim_uv"] < 1e-6
    assert res["deterministic"] is True
    assert res["short_rejected"] is True

    # Verify non-destructive array slicing and exact EDF index preservation
    x = np.sin(np.linspace(0, 20.0 * math.pi, 2560))
    orig = x.copy()
    y, s0, s1 = apply_eeg_secondary_lowpass(x, start_sample=1024, fs_hz=256.0, high_hz=30.0)
    assert np.array_equal(x, orig)
    assert s0 == 1024 + 64 and s1 == 1024 + 2560 - 64 and y.size == 2560 - 128


def test_phase24b_ecg_qrs_sqi_and_hrv_synthetic_suites():
    from scripts.phase24b_reference_defs import apply_five_beat_nn_outlier_filter, compute_ecg_sqi, evaluate_lfhf_exploratory
    from scripts.run_phase24b_validation import validate_ecg_hrv_and_lfhf, validate_ecg_qrs_suite, validate_ecg_sqi_suite

    qrs_cases = validate_ecg_qrs_suite()
    assert len(qrs_cases) == 8
    assert all(c["passed"] for c in qrs_cases), f"QRS case failure: {qrs_cases}"

    sqi_cases = validate_ecg_sqi_suite()
    assert all(c["sqi_pass"] == c["expected_pass"] for c in sqi_cases)
    assert all(c["clinical_diagnostic_confidence"] is False for c in sqi_cases)
    assert compute_ecg_sqi(7680, 7680, 0, 0, np.array([]))["sqi_pass"] is False

    # Check consecutive pair mask blocks bridging across rejected PVC
    rr = np.array([1.0, 1.0, 1.0, 0.55, 1.45, 1.0, 1.0, 1.0], dtype=np.float64)
    _, valid, consec = apply_five_beat_nn_outlier_filter(rr)
    assert valid.tolist() == [True, True, True, False, False, True, True, True]
    assert consec.tolist() == [True, True, False, False, False, True, True]

    hrv = validate_ecg_hrv_and_lfhf()
    assert hrv["lfhf_300s_stationary"]["tier"] == "EXPLORATORY_300S_CONVENTIONAL"
    assert hrv["lfhf_300s_stationary"]["sympathovagal_interpretation_prohibited"] is True
    assert hrv["lfhf_220s_stationary"]["tier"] == "EXPLORATORY_180_299S_SENSITIVITY"
    assert hrv["lfhf_120s_rejected"]["reason"] == "DISALLOWED_DURATION_OR_BEATS"
    assert hrv["lfhf_300s_nonstationary_rejected"]["reason"] == "NON_STATIONARY_HR_TREND"
    assert hrv["lfhf_300s_gap_gt_2.5s_rejected"]["reason"] == "GAP_GT_2.5S_NO_BRIDGING"

    # Synthetic short-circuit check for >5% rejected NN fraction
    r_bad = np.arange(0.0, 200.0, 1.0)
    bad_mask = np.ones(r_bad.size - 1, dtype=bool)
    bad_mask[:20] = False
    assert evaluate_lfhf_exploratory(r_bad, bad_mask, np.diff(r_bad), 200.0)["reason"] == "REJECTED_BEATS_GT_5PCT"


def test_phase24b_emg_quiet_floor_and_acc_vm3_exclusion():
    from scripts.run_phase24b_validation import validate_acc_suite, validate_emg_suite

    emg = {e["signal"]: e for e in validate_emg_suite()}
    assert emg["thermal_floor_4.3uV"]["schmitt_zcr_hz"] < 2.0
    assert math.isnan(emg["thermal_floor_4.3uV"]["mf_hz"])
    assert emg["thermal_floor_4.3uV"]["mf_status"] == "BELOW_THERMAL_RMS_FLOOR_6.0UV"
    assert abs(emg["tonal_25Hz_15uV"]["schmitt_zcr_hz"] - 25.0) < 1.0
    assert abs(emg["tonal_25Hz_15uV"]["mf_hz"] - 25.0) < 0.5
    assert abs(emg["tonal_60Hz_15uV"]["schmitt_zcr_hz"] - 60.0) < 1.0

    acc = {a["case"]: a for a in validate_acc_suite()}
    assert acc["vm3_upright_stationary"]["immobility_fraction"] == 1.0
    assert acc["vm3_tilted_stationary"]["immobility_fraction"] == 1.0
    assert acc["vm3_half_immobile"]["immobility_fraction"] == 0.5
    assert acc["vm2_excluded_planar"]["eligible"] is False
    assert math.isnan(acc["vm2_excluded_planar"]["immobility_fraction"])
    assert acc["vm2_excluded_planar"]["reason"] == "EXCLUDED_FROM_ACC_IMMOBILITY_FRACTION"


def test_phase24b_frozen_matrix_and_immutability_guardrails():
    import csv

    with pathlib.Path("data/metadata/phase24b_frozen_feature_specification_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37
    assert all(r["implementation_status"] == "not implemented" for r in rows)
    frozen = [r for r in rows if r["phase24b_resolution_status"] == "FROZEN_READY"]
    deferred = [r for r in rows if r["phase24b_resolution_status"] == "DEFERRED_RECOVERY_TRAJECTORY"]
    assert len(frozen) == 34 and len(deferred) == 3
    assert all(r["feature_id"].startswith("TRAJ_") for r in deferred)

    acc_imm = next(r for r in rows if r["feature_id"] == "ACC_IMMOBILITY_FRACTION")
    assert "VM2 EXCLUDED" in acc_imm["dimensional_compatibility"]

    assert len(list(pathlib.Path("data/raw").rglob("*.edf"))) == 201
    assert len([p for p in pathlib.Path("data/processed/phase22").rglob("*") if p.is_file()]) == 152
    assert len([p for p in pathlib.Path("data/processed/phase23").rglob("*") if p.is_file()]) == 1134
