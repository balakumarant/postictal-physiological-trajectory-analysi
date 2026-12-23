"""Automated pytest suite for Phase 17 non-destructive EDF QC pipeline.

Uses purely synthetic binary EDF/EDF+ fixtures in tmp_path (never touches original data/raw EDFs).
Covers all 12 test areas required in Phase 17 Task 8.
"""

from __future__ import annotations

import pathlib
import struct
import sys

import numpy as np
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.qc_config import get_default_qc_config  # noqa: E402
import qc_edf_header  # noqa: E402
import qc_signal_quality  # noqa: E402
import qc_event_windows  # noqa: E402


def _pad(text: str, width: int) -> bytes:
    return text.encode("ascii")[:width].ljust(width, b" ")


def build_synthetic_edf(
    path: pathlib.Path,
    signals: list[dict],
    num_records: int,
    rec_duration_s: float = 1.0,
    reserved: str = "EDF+C",
    tal_onsets: list[float] | None = None,
    startdate: str = "01.01.00",
    starttime: str = "00.00.00",
) -> None:
    """Write a compliant synthetic EDF/EDF+ binary file for unit testing."""
    num_signals = len(signals)
    header_bytes = 256 * (1 + num_signals)
    main = b"".join(
        [
            _pad("0", 8),
            _pad("test_pat", 80),
            _pad("test_rec", 80),
            _pad(startdate, 8),
            _pad(starttime, 8),
            _pad(str(header_bytes), 8),
            _pad(reserved, 44),
            _pad(str(num_records), 8),
            _pad(f"{rec_duration_s:g}", 8),
            _pad(str(num_signals), 4),
        ]
    )
    assert len(main) == 256

    fields = [
        ("label", 16),
        ("transducer", 80),
        ("phys_dim", 8),
        ("phys_min", 8),
        ("phys_max", 8),
        ("dig_min", 8),
        ("dig_max", 8),
        ("prefilter", 80),
        ("spr", 8),
        ("reserved", 32),
    ]
    sig_hdr = bytearray()
    for key, width in fields:
        for s in signals:
            sig_hdr.extend(_pad(str(s[key]), width))
    assert len(sig_hdr) == num_signals * 256

    payload = bytearray()
    for rec_i in range(num_records):
        for s_idx, s in enumerate(signals):
            spr = int(s["spr"])
            if s["label"] == "EDF Annotations":
                onset = tal_onsets[rec_i] if tal_onsets is not None else rec_i * rec_duration_s
                tal = f"+{onset:.4f}\x14\x14\x00".encode("ascii")
                raw = tal[: spr * 2].ljust(spr * 2, b"\x00")
                payload.extend(raw)
            else:
                arr = s["data"][rec_i * spr : (rec_i + 1) * spr]
                payload.extend(arr.astype("<i2").tobytes())

    path.write_bytes(main + bytes(sig_hdr) + bytes(payload))


def test_edf_header_byte_count_scaling_and_int16(tmp_path: pathlib.Path) -> None:
    """Verify EDF header parsing, record byte counts, signed int16 decoding, and scaling."""
    edf_path = tmp_path / "sub-999_ses-01_task-szMonitoring_run-01_eeg.edf"
    num_rec, spr = 4, 256
    # Asymmetric scaling [phys_min=-100.0, phys_max=300.0], dig=[-32768, 32767]
    ramp = np.linspace(-32768, 32767, num_rec * spr, dtype="<i2")
    signals = [
        {
            "label": "BTEleft SD",
            "transducer": "Ag/AgCl",
            "phys_dim": "uV",
            "phys_min": "-100",
            "phys_max": "300",
            "dig_min": "-32768",
            "dig_max": "32767",
            "prefilter": "none",
            "spr": spr,
            "reserved": "",
            "data": ramp,
        },
        {
            "label": "EDF Annotations",
            "transducer": "",
            "phys_dim": "",
            "phys_min": "-1",
            "phys_max": "1",
            "dig_min": "-32768",
            "dig_max": "32767",
            "prefilter": "",
            "spr": 20,
            "reserved": "",
        },
    ]
    build_synthetic_edf(edf_path, signals, num_rec)
    res = qc_edf_header.validate_and_decode_edf(edf_path)

    assert res["structural_ok"] is True
    assert res["header"]["file_size_matches_header"] is True
    assert res["header"]["expected_file_size_bytes"] == 256 * 3 + num_rec * (spr + 20) * 2
    ch = res["channels"][0]
    assert np.array_equal(ch["dig_1d"], ramp)
    assert np.isclose(ch["phys_1d"][0], -100.0, atol=1e-9)
    assert np.isclose(ch["phys_1d"][-1], 300.0, atol=1e-9)


def test_edf_truncated_file_triggers_structural_failure(tmp_path: pathlib.Path) -> None:
    """Verify byte-count mismatch fails structural validation cleanly."""
    edf_path = tmp_path / "bad.edf"
    signals = [
        {
            "label": "EEG1",
            "transducer": "",
            "phys_dim": "uV",
            "phys_min": "-100",
            "phys_max": "100",
            "dig_min": "-32768",
            "dig_max": "32767",
            "prefilter": "",
            "spr": 256,
            "reserved": "",
            "data": np.zeros(512, dtype="<i2"),
        }
    ]
    build_synthetic_edf(edf_path, signals, num_records=2)
    raw = edf_path.read_bytes()
    edf_path.write_bytes(raw[:-10])
    res = qc_edf_header.validate_and_decode_edf(edf_path)
    assert res["structural_ok"] is False
    assert any("FILE_SIZE_MISMATCH" in e for e in res["structural_errors"])


def test_tal_timing_detects_discontinuity(tmp_path: pathlib.Path) -> None:
    """Verify TAL discontinuity detection on synthetic EDF+D timing jump."""
    edf_path = tmp_path / "tal_jump.edf"
    num_rec, spr = 3, 256
    signals = [
        {
            "label": "EEG1",
            "transducer": "",
            "phys_dim": "uV",
            "phys_min": "-500",
            "phys_max": "500",
            "dig_min": "-32768",
            "dig_max": "32767",
            "prefilter": "",
            "spr": spr,
            "reserved": "",
            "data": np.zeros(num_rec * spr, dtype="<i2"),
        },
        {
            "label": "EDF Annotations",
            "transducer": "",
            "phys_dim": "",
            "phys_min": "-1",
            "phys_max": "1",
            "dig_min": "-32768",
            "dig_max": "32767",
            "prefilter": "",
            "spr": 20,
            "reserved": "",
        },
    ]
    build_synthetic_edf(edf_path, signals, num_rec, reserved="EDF+D", tal_onsets=[0.0, 1.0, 15.0])
    res = qc_edf_header.validate_and_decode_edf(edf_path)
    assert res["structural_ok"] is False
    assert res["header"]["tal_summary"]["discontinuity_count"] == 1
    assert "EDF_PLUS_D_DISCONTINUOUS_CONTAINER" in res["structural_errors"]


def test_hardware_rail_detection_with_lsb_dither_and_mov_exemption(tmp_path: pathlib.Path) -> None:
    """Verify +/-2588 uV hardware rail catches LSB dither in EEG and ignores MOV."""
    cfg = get_default_qc_config()
    fs = 256
    n = 10 * fs
    pmin, pmax, dmin, dmax = -5000.0, 5000.0, -32768, 32767
    gain = (pmax - pmin) / float(dmax - dmin)

    # Normal sine wave then 3 s pinned around +2587.95 uV with +/-1 LSB dither
    t = np.arange(n) / fs
    phys = 50.0 * np.sin(2 * np.pi * 5 * t)
    phys[2 * fs : 5 * fs] = 2587.95 + np.tile([0.0, 0.25, -0.25, 0.15], 3 * fs // 4)
    dig = np.round((phys - pmin) / gain + dmin).astype(np.int16)

    edf_path = tmp_path / "rail_eeg.edf"
    build_synthetic_edf(
        edf_path,
        [
            {
                "label": "BTEleft SD",
                "transducer": "",
                "phys_dim": "uV",
                "phys_min": str(pmin),
                "phys_max": str(pmax),
                "dig_min": str(dmin),
                "dig_max": str(dmax),
                "prefilter": "",
                "spr": fs,
                "reserved": "",
                "data": dig,
            }
        ],
        num_records=10,
    )
    dec = qc_edf_header.validate_and_decode_edf(edf_path)
    qc = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "eeg", dec["channels"][0], dec["header"], cfg, [(0.0, 1.0)]
    )
    assert "HW_RAIL_SATURATION_2588UV" in qc["flags"]
    assert float(qc["summary_row"]["hw_rail_total_s"]) == pytest.approx(3.0, abs=0.05)

    # Same numeric value in MOV must NOT trigger HW_RAIL_SATURATION_2588UV
    qc_mov = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", dec["channels"][0], dec["header"], cfg, []
    )
    assert "HW_RAIL_SATURATION_2588UV" not in qc_mov["flags"]


def test_near_bound_pinning_vs_single_boundary_sample(tmp_path: pathlib.Path) -> None:
    """Verify NEAR_BOUND_PINNING ignores single auto-scaled extrema but flags sustained pinning."""
    cfg = get_default_qc_config()
    fs = 25
    n = 10 * fs
    # Healthy auto-scaled signal touching -32768 and +32767 for 1 sample each
    dig_ok = np.tile(np.arange(-1000, 1000, 10, dtype=np.int16), 2)[:n]
    dig_ok[10] = -32768
    dig_ok[50] = 32767

    edf_ok = tmp_path / "ok_mov.edf"
    build_synthetic_edf(
        edf_ok,
        [
            {
                "label": "EEG SD ACC X",
                "transducer": "",
                "phys_dim": "g",
                "phys_min": "-1.0",
                "phys_max": "1.0",
                "dig_min": "-32768",
                "dig_max": "32767",
                "prefilter": "",
                "spr": fs,
                "reserved": "",
                "data": dig_ok,
            }
        ],
        num_records=10,
    )
    d_ok = qc_edf_header.validate_and_decode_edf(edf_ok)
    q_ok = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", d_ok["channels"][0], d_ok["header"], cfg, []
    )
    assert "NEAR_BOUND_PINNING" not in q_ok["flags"]

    # Pinned at dig_min+1 (-32767) for 80% of run (mirrors sub-125 EEG SD ACC Z)
    dig_bad = np.full(n, -32767, dtype=np.int16)
    dig_bad[200:] = np.arange(-10000, 10000, 400, dtype=np.int16)[:50]
    edf_bad = tmp_path / "bad_mov.edf"
    build_synthetic_edf(
        edf_bad,
        [
            {
                "label": "EEG SD ACC Z",
                "transducer": "",
                "phys_dim": "g",
                "phys_min": "-32.768",
                "phys_max": "22.0",
                "dig_min": "-32768",
                "dig_max": "32767",
                "prefilter": "",
                "spr": fs,
                "reserved": "",
                "data": dig_bad,
            }
        ],
        num_records=10,
    )
    d_bad = qc_edf_header.validate_and_decode_edf(edf_bad)
    q_bad = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", d_bad["channels"][0], d_bad["header"], cfg, []
    )
    assert "NEAR_BOUND_PINNING" in q_bad["flags"]
    assert "STUCK_QUANTIZED_CHANNEL" in q_bad["flags"]
    assert q_bad["channel_category"] == "CHANNEL_EXCLUSION_RECOMMENDED"


def test_eof_padding_and_stuck_gyr_b(tmp_path: pathlib.Path) -> None:
    """Verify benign vs non-benign EOF padding and sub-124 GYR B fault pattern."""
    cfg = get_default_qc_config()
    fs = 256
    n = 10 * fs
    # Asymmetric bounds so 0.0 uV maps to dig = -125
    pmin, pmax, dmin, dmax = -5212.0, 5252.0, -32768, 32767
    gain = (pmax - pmin) / float(dmax - dmin)
    zero_dig = int(round((0.0 - pmin) / gain + dmin))

    dig = (np.sin(np.arange(n) / 10.0) * 1000).astype(np.int16)
    dig[-int(1.2 * fs) :] = zero_dig  # 1.2 s physical-zero tail -> benign outside FBTCS
    edf_p = tmp_path / "eof_short.edf"
    build_synthetic_edf(
        edf_p,
        [
            {
                "label": "BTEleft SD",
                "transducer": "",
                "phys_dim": "uV",
                "phys_min": str(pmin),
                "phys_max": str(pmax),
                "dig_min": str(dmin),
                "dig_max": str(dmax),
                "prefilter": "",
                "spr": fs,
                "reserved": "",
                "data": dig,
            }
        ],
        num_records=10,
    )
    dec = qc_edf_header.validate_and_decode_edf(edf_p)
    q_benign = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "eeg", dec["channels"][0], dec["header"], cfg, [(1.0, 5.0)]
    )
    assert "EOF_SHORT_PAD_BENIGN" in q_benign["flags"]
    assert q_benign["channel_category"] == "PASS"

    # Overlapping FBTCS window makes same 1.2 s tail non-benign EOF_PHYSICAL_ZERO_PAD
    q_ov = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "eeg", dec["channels"][0], dec["header"], cfg, [(8.0, 10.0)]
    )
    assert "EOF_PHYSICAL_ZERO_PAD" in q_ov["flags"]
    assert q_ov["channel_category"] == "PASS_WITH_MASKS"

    # Defective GYR B [-1.0, 0.0] with 8 quantized levels + EOF zero pad at 32767
    gyr_dig = np.tile(np.array([28507, 28572, 28638, 28703, 28769, 28834, 28441, 28900], dtype=np.int16), 35)[:250]
    gyr_dig[-10:] = 32767
    edf_gyr = tmp_path / "gyr_b.edf"
    build_synthetic_edf(
        edf_gyr,
        [
            {
                "label": "EEG SD GYR B",
                "transducer": "",
                "phys_dim": "g",
                "phys_min": "-1.0",
                "phys_max": "0.0",
                "dig_min": "-32768",
                "dig_max": "32767",
                "prefilter": "",
                "spr": 25,
                "reserved": "",
                "data": gyr_dig,
            }
        ],
        num_records=10,
    )
    d_gyr = qc_edf_header.validate_and_decode_edf(edf_gyr)
    q_gyr = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", d_gyr["channels"][0], d_gyr["header"], cfg, []
    )
    assert "DEFECTIVE_PHYS_BOUNDS" in q_gyr["flags"]
    assert "STUCK_QUANTIZED_CHANNEL" in q_gyr["flags"]
    assert q_gyr["channel_category"] == "CHANNEL_EXCLUSION_RECOMMENDED"


def test_stationary_mov_exemption_and_event_window_multievent(tmp_path: pathlib.Path) -> None:
    """Verify VALID_STATIONARY_MOV_OK exemption and multi-event window overlap accounting."""
    cfg = get_default_qc_config()
    fs_m = 25
    n_m = 600 * fs_m
    # Rich unique levels (>=50) overall, with 3-second stationary constant segments
    mov_dig = np.tile(np.arange(-5000, 5000, 100, dtype=np.int16), n_m // 100 + 1)[:n_m]
    mov_dig[50 * fs_m : 55 * fs_m] = 1234  # 5 s constant non-zero stationary rest
    edf_m = tmp_path / "stat_mov.edf"
    build_synthetic_edf(
        edf_m,
        [
            {
                "label": "EEG SD ACC X",
                "transducer": "",
                "phys_dim": "g",
                "phys_min": "-1.0",
                "phys_max": "1.0",
                "dig_min": "-32768",
                "dig_max": "32767",
                "prefilter": "",
                "spr": fs_m,
                "reserved": "",
                "data": mov_dig,
            }
        ],
        num_records=600,
    )
    d_m = qc_edf_header.validate_and_decode_edf(edf_m)
    q_m = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", d_m["channels"][0], d_m["header"], cfg, [(100.0, 150.0)]
    )
    assert "VALID_STATIONARY_MOV_OK" in q_m["flags"]
    assert q_m["channel_category"] == "PASS"

    # Sleeping zero-dominant GYR (90% middle rest zeros + active start/end)
    gyr_sleep = np.zeros(n_m, dtype=np.int16)
    active = np.tile(np.arange(-3000, 3000, 33, dtype=np.int16), 10)
    gyr_sleep[:750] = active[:750]
    gyr_sleep[-750:] = active[:750]
    edf_gs = tmp_path / "sleep_gyr.edf"
    build_synthetic_edf(
        edf_gs,
        [
            {
                "label": "EEG SD GYR A",
                "transducer": "",
                "phys_dim": "g",
                "phys_min": "-1.0",
                "phys_max": "1.0",
                "dig_min": "-32768",
                "dig_max": "32767",
                "prefilter": "",
                "spr": fs_m,
                "reserved": "",
                "data": gyr_sleep,
            }
        ],
        num_records=600,
    )
    d_gs = qc_edf_header.validate_and_decode_edf(edf_gs)
    q_gs = qc_signal_quality.assess_channel_quality(
        "sub-999", "ses-01", "run-01", "mov", d_gs["channels"][0], d_gs["header"], cfg, []
    )
    assert "VALID_STATIONARY_MOV_OK" in q_gs["flags"]
    assert "STUCK_QUANTIZED_CHANNEL" not in q_gs["flags"]
    assert q_gs["channel_category"] == "PASS"

    # Multi-event test: Ev1 [100, 150) postictal [150, 450) overlaps Ev2 [300, 350) preictal [240, 300)
    events = [
        {"onset_s": 100.0, "duration_s": 50.0, "end_s": 150.0},
        {"onset_s": 300.0, "duration_s": 50.0, "end_s": 350.0},
    ]
    wrows = qc_event_windows.evaluate_run_event_windows(
        "sub-999",
        "ses-01",
        "run-01",
        events,
        [{"modality": "mov", "channel": d_m["channels"][0], "qc": q_m}],
        "UNVERIFIED (test)",
        cfg,
    )
    assert len(wrows) == 6
    assert all(r["overlaps_other_event_window"] is True for r in wrows)
    assert all(r["event_count_in_run"] == 2 for r in wrows)
    pre_rows = [r for r in wrows if r["window_name"] == "preictal_60s"]
    assert all(r["expected_samples"] == 60 * fs_m and r["usable_samples"] == 60 * fs_m for r in pre_rows)


def _make_mov_array(n: int, active_amp: int = 4000) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    return (active_amp * np.sin(0.7 * t) + 500 * np.cos(0.19 * t)).astype(np.int16)


def test_phase18_mov_eof_distinctions_and_staggered_devices(tmp_path: pathlib.Path) -> None:
    """Phase 18 Task 5 regression tests 1-8 using purely synthetic EDF fixtures."""
    cfg = get_default_qc_config()

    # Run A: Test 1 (stationary GYR zero EOF), Test 2 (stationary non-zero ACC EOF), Test 8 (mid-recording stationary MOV)
    run_a = tmp_path / "sub-901" / "ses-01" / "run-01"
    run_a.mkdir(parents=True)
    fs_e, fs_m, rec_s = 256, 25, 100
    n_e, n_m = rec_s * fs_e, rec_s * fs_m
    eeg_ok = (1000.0 * np.sin(np.arange(n_e) * 0.1)).astype(np.int16)
    acc_stat_nonzero = _make_mov_array(n_m)
    acc_stat_nonzero[20 * fs_m : 30 * fs_m] = 3500  # Test 8: mid-recording stationary
    acc_stat_nonzero[-30 * fs_m :] = 12000  # Test 2: non-zero stationary ACC at EOF (+0.366 g)
    gyr_stat_zero = _make_mov_array(n_m)
    gyr_stat_zero[-25 * fs_m - 12 : -25 * fs_m] = np.linspace(300, 2, 12, dtype=np.int16)  # Decelerate smoothly to rest
    gyr_stat_zero[-25 * fs_m :] = 0

    build_synthetic_edf(
        run_a / "sub-901_ses-01_task-szMonitoring_run-01_eeg.edf",
        [{"label": "BTEleft SD", "transducer": "", "phys_dim": "uV", "phys_min": "-500", "phys_max": "500", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_e, "reserved": "", "data": eeg_ok}],
        num_records=rec_s,
    )
    build_synthetic_edf(
        run_a / "sub-901_ses-01_task-szMonitoring_run-01_mov.edf",
        [
            {"label": "EEG SD ACC X", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": acc_stat_nonzero},
            {"label": "EEG SD GYR A", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": gyr_stat_zero},
        ],
        num_records=rec_s,
    )
    info_a = qc_edf_header.inspect_run_modalities(run_a)
    qcs_a = []
    for mod, mres in info_a["mod_data"].items():
        for c in mres["channels"]:
            qcs_a.append({"modality": mod, "channel": c, "qc": qc_signal_quality.assess_channel_quality("sub-901", "ses-01", "run-01", mod, c, mres["header"], cfg, [(5.0, 15.0)])})
    qc_signal_quality.resolve_run_eof_classifications(qcs_a, cfg, [(5.0, 15.0)])
    assert all(x["qc"]["channel_category"] == "PASS" for x in qcs_a)
    for x in qcs_a:
        if x["modality"] == "mov":
            assert "VALID_STATIONARY_MOV_OK" in x["qc"]["flags"]
            assert "EOF_PHYSICAL_ZERO_PAD" not in x["qc"]["flags"]
            assert "EOF_NONZERO_CONSTANT_TAIL" not in x["qc"]["flags"]

    # Run B: Test 3 (genuine multi-channel physical-zero EOF), Test 5 (staggered multi-device termination), Test 7 (rail before EOF)
    run_b = tmp_path / "sub-902" / "ses-01" / "run-01"
    run_b.mkdir(parents=True)
    # Device 1 (eeg_sd) stops at -12 s; Device 2 (ecgemg_sd) hits +2588 uV rail [-28s,-20s] then stops at -20 s
    eeg_b = (1000.0 * np.sin(np.arange(n_e) * 0.1)).astype(np.int16)
    eeg_b[-12 * fs_e :] = 0
    acc_eeg_b = _make_mov_array(n_m)
    acc_eeg_b[-12 * fs_m :] = 0
    gyr_eeg_b = _make_mov_array(n_m)
    gyr_eeg_b[-30 * fs_m - 12 : -30 * fs_m] = np.linspace(300, 2, 12, dtype=np.int16)  # Smooth rest-zero entry
    gyr_eeg_b[-30 * fs_m :] = 0  # Stationary zero for 18 s BEFORE the 12 s coordinated EOF pad!

    pmin, pmax, dmin, dmax = -5000.0, 5000.0, -32768, 32767
    gain = (pmax - pmin) / float(dmax - dmin)
    ecg_phys = 50.0 * np.sin(np.arange(n_e) * 0.05)
    ecg_phys[-28 * fs_e : -20 * fs_e] = 2587.95 + np.tile([0.0, 0.2, -0.2, 0.1], 8 * fs_e // 4)
    ecg_phys[-20 * fs_e :] = 0.0
    ecg_dig = np.round((ecg_phys - pmin) / gain + dmin).astype(np.int16)
    acc_ch_b = _make_mov_array(n_m)
    acc_ch_b[-20 * fs_m :] = 0

    build_synthetic_edf(
        run_b / "sub-902_ses-01_task-szMonitoring_run-01_eeg.edf",
        [{"label": "BTEleft SD", "transducer": "", "phys_dim": "uV", "phys_min": "-5000", "phys_max": "5000", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_e, "reserved": "", "data": eeg_b}],
        num_records=rec_s,
    )
    build_synthetic_edf(
        run_b / "sub-902_ses-01_task-szMonitoring_run-01_ecg.edf",
        [{"label": "ECG SD", "transducer": "", "phys_dim": "uV", "phys_min": "-5000", "phys_max": "5000", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_e, "reserved": "", "data": ecg_dig}],
        num_records=rec_s,
    )
    build_synthetic_edf(
        run_b / "sub-902_ses-01_task-szMonitoring_run-01_mov.edf",
        [
            {"label": "EEG SD ACC X", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": acc_eeg_b},
            {"label": "EEG SD GYR A", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": gyr_eeg_b},
            {"label": "ECGEMG SD ACC X", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": acc_ch_b},
        ],
        num_records=rec_s,
    )
    info_b = qc_edf_header.inspect_run_modalities(run_b)
    qcs_b = []
    for mod, mres in info_b["mod_data"].items():
        for c in mres["channels"]:
            qcs_b.append({"modality": mod, "channel": c, "qc": qc_signal_quality.assess_channel_quality("sub-902", "ses-01", "run-01", mod, c, mres["header"], cfg, [(5.0, 15.0)])})
    qc_signal_quality.resolve_run_eof_classifications(qcs_b, cfg, [(5.0, 15.0)])
    by_lbl_b = {x["channel"]["label"]: x["qc"] for x in qcs_b}
    assert "EOF_PHYSICAL_ZERO_PAD" in by_lbl_b["BTEleft SD"]["flags"]
    assert "EOF_PHYSICAL_ZERO_PAD" in by_lbl_b["EEG SD ACC X"]["flags"]
    assert float(by_lbl_b["EEG SD GYR A"]["summary_row"]["eof_padding_s"]) == pytest.approx(12.0, abs=0.1)
    assert "VALID_STATIONARY_MOV_OK" in by_lbl_b["EEG SD GYR A"]["flags"]
    assert "HW_RAIL_SATURATION_2588UV" in by_lbl_b["ECG SD"]["flags"]
    assert "EOF_PHYSICAL_ZERO_PAD" in by_lbl_b["ECG SD"]["flags"]
    assert "EOF_PHYSICAL_ZERO_PAD" in by_lbl_b["ECGEMG SD ACC X"]["flags"]

    # Run C: Test 4 (ambiguous single-channel abrupt terminal zero interval -> REVIEW_REQUIRED) & Test 6 (short physio EOF pad)
    run_c = tmp_path / "sub-903" / "ses-01" / "run-01"
    run_c.mkdir(parents=True)
    eeg_short = (1000.0 * np.sin(np.arange(n_e) * 0.1)).astype(np.int16)
    eeg_short[-int(1.31 * fs_e) :] = 0
    acc_ambig = _make_mov_array(n_m)
    acc_ambig[-15 * fs_m :] = 0  # Abrupt single-channel drop to 0 while sibling ACC Y stays active
    acc_active = _make_mov_array(n_m)
    build_synthetic_edf(
        run_c / "sub-903_ses-01_task-szMonitoring_run-01_eeg.edf",
        [
            {"label": "BTEleft SD", "transducer": "", "phys_dim": "uV", "phys_min": "-500", "phys_max": "500", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_e, "reserved": "", "data": eeg_short},
            {"label": "CROSStop SD", "transducer": "", "phys_dim": "uV", "phys_min": "-500", "phys_max": "500", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_e, "reserved": "", "data": eeg_short},
        ],
        num_records=rec_s,
    )
    build_synthetic_edf(
        run_c / "sub-903_ses-01_task-szMonitoring_run-01_mov.edf",
        [
            {"label": "ECGEMG SD ACC X", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": acc_ambig},
            {"label": "ECGEMG SD ACC Y", "transducer": "", "phys_dim": "g", "phys_min": "-1.0", "phys_max": "1.0", "dig_min": "-32768", "dig_max": "32767", "prefilter": "", "spr": fs_m, "reserved": "", "data": acc_active},
        ],
        num_records=rec_s,
    )
    info_c = qc_edf_header.inspect_run_modalities(run_c)
    qcs_c = []
    for mod, mres in info_c["mod_data"].items():
        for c in mres["channels"]:
            qcs_c.append({"modality": mod, "channel": c, "qc": qc_signal_quality.assess_channel_quality("sub-903", "ses-01", "run-01", mod, c, mres["header"], cfg, [(5.0, 15.0)])})
    qc_signal_quality.resolve_run_eof_classifications(qcs_c, cfg, [(5.0, 15.0)])
    by_lbl_c = {x["channel"]["label"]: x["qc"] for x in qcs_c}
    assert "EOF_SHORT_PAD_BENIGN" in by_lbl_c["BTEleft SD"]["flags"]
    assert by_lbl_c["BTEleft SD"]["channel_category"] == "PASS"
    assert "EOF_TERMINAL_CONSTANT_REVIEW" in by_lbl_c["ECGEMG SD ACC X"]["flags"]
    assert by_lbl_c["ECGEMG SD ACC X"]["channel_category"] == "REVIEW_REQUIRED"
    assert by_lbl_c["ECGEMG SD ACC Y"]["channel_category"] == "PASS"
