"""Phase 24D — Full-Cohort Feature Extraction Runner (53 runs, 55 events, 34 FROZEN_READY features).

Executes:
- Task 1: Pre-extraction readiness audit (`phase24d_readiness_report.txt`).
- Tasks 2-7: Deterministic read-only feature extraction from `data/processed/phase23/` across all
  34 FROZEN_READY features and 8 event windows -> saved under `data/features/phase24/`.
- Tasks 8-9: Missingness, event-window, modality summaries and strict integrity checks saved under
  `data/metadata/` without altering Phase 23, Phase 22, Phase 20, or raw EDF files.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import shutil
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.acc_features import (
    extract_acc_axis_feature,
    extract_acc_hp_dynamic_variance,
    extract_acc_multiaxis_features,
    extract_acc_r3_diagnostic,
    extract_gyr_dimensionless_ratio,
)
from src.features.common import FeatureResult, build_feature_result, format_notch_provenance
from src.features.ecg_features import extract_ecg_features
from src.features.eeg_features import (
    extract_eeg_hjorth_and_iqr_features,
    extract_eeg_low_volt_indicator,
    extract_eeg_montage_interch_ratio,
    extract_eeg_spectral_features,
)
from src.features.emg_features import extract_emg_features

META_DIR = ROOT / "data" / "metadata"
FEAT_DIR = ROOT / "data" / "features" / "phase24"

IMPLEMENTED_FEATURE_IDS = (
    "EEG_REL_DELTA",
    "EEG_REL_SUBDELTA_05_1",
    "EEG_REL_THETA",
    "EEG_REL_ALPHA",
    "EEG_REL_BETA",
    "EEG_SPECTRAL_ENTROPY",
    "EEG_HJORTH_ACTIVITY",
    "EEG_HJORTH_MOBILITY",
    "EEG_HJORTH_COMPLEXITY",
    "EEG_AMP_IQR_UV",
    "EEG_LOW_VOLT_PGES_PROXY",
    "EEG_MONTAGE_INTERCH_RATIO",
    "ECG_MEAN_MEDIAN_HR",
    "ECG_RR_MEAN_STD",
    "ECG_HRV_RMSSD",
    "ECG_HRV_SDNN",
    "ECG_HRV_FREQ_HF_LF",
    "ECG_SQI_CONFIDENCE",
    "EMG_RMS_AMP_UV",
    "EMG_MEDIAN_ABS_UV",
    "EMG_VAR_UV2",
    "EMG_IEMG_RATE_UV_S",
    "EMG_WAVEFORM_LENGTH_RATE",
    "EMG_ZCR_HZ",
    "EMG_MEDIAN_FREQ_HZ",
    "EMG_RAIL_SATURATION_FRACTION",
    "ACC_AXIS_MEAN_STD_G",
    "ACC_VM_MEAN_STD_G",
    "ACC_VM2_MEAN_STD_G",
    "ACC_DYNAMIC_ENMO_G",
    "ACC_HP_DYN_VAR_G2",
    "ACC_IMMOBILITY_FRACTION",
    "ACC_R3_DENSITY_AND_DELTA",
    "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS",
)

RIGHT_CENSORED_EXPECTED = {
    ("sub-115", "run-52"): 1.0,
    ("sub-125", "run-37"): 10.0,
    ("sub-093", "run-63"): 49.0,
    ("sub-025", "run-04"): 277.0,
    ("sub-116", "run-24"): 297.0,
    ("sub-121", "run-80"): 299.0,
}

SPEC_META_BY_ID: dict[str, tuple[str, str]] = {}


def run_task1_readiness_audit() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Task 1 — Verify all specifications, tests, manifests, bundles, and disk space before extraction."""
    with (META_DIR / "phase24c_feature_implementation_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        mat = list(csv.DictReader(f))
    impl = [r for r in mat if r["implementation_status"] == "implemented"]
    defr = [r for r in mat if r["implementation_status"] == "not implemented"]
    for r in mat:
        SPEC_META_BY_ID[r["feature_id"]] = (r["feature_name"], r["units"])

    test_src = (ROOT / "tests" / "test_phase24c_features.py").read_text(encoding="utf-8")
    all_mapped = all(
        (r["phase24c_test_case"] in test_src) and (r["feature_id"] in IMPLEMENTED_FEATURE_IDS)
        for r in impl
    )

    with (META_DIR / "phase24a_event_window_eligibility.csv").open("r", encoding="utf-8", newline="") as f:
        ew_rows = list(csv.DictReader(f))
    unique_events = {r["event_id"] for r in ew_rows}

    with (META_DIR / "phase23_processing_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        p23_manifest = list(csv.DictReader(f))
    missing_p23 = [
        r for r in p23_manifest
        if not (ROOT / r["processed_npz_path"]).is_file() or not (ROOT / r["processed_meta_path"]).is_file()
    ]

    with (META_DIR / "phase20_cohort_interval_qc.csv").open("r", encoding="utf-8", newline="") as f:
        p20_intervals = list(csv.DictReader(f))

    raw_edfs = len(list((ROOT / "data" / "raw").rglob("*.edf")))
    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    p24b_reports = len(list(META_DIR.glob("phase24b_*")))
    p24c_reports = len(list(META_DIR.glob("phase24c_*")))

    checks = [
        ("matrix_total_37", len(mat) == 37, f"{len(mat)}"),
        ("matrix_frozen_ready_34_implemented", len(impl) == 34, f"{len(impl)}"),
        ("matrix_deferred_3_traj_unimplemented", len(defr) == 3 and all(r["feature_id"].startswith("TRAJ_") for r in defr), f"{len(defr)}"),
        ("phase24c_all_34_mapped_to_tests", all_mapped, str(all_mapped)),
        ("event_windows_55_events_440_rows", len(unique_events) == 55 and len(ew_rows) == 440, f"{len(unique_events)} events / {len(ew_rows)} rows"),
        ("phase23_567_bundles_readable", len(p23_manifest) == 567 and len(missing_p23) == 0, f"{len(p23_manifest)} bundles, missing={len(missing_p23)}"),
        ("raw_201_edfs_present", raw_edfs == 201, f"{raw_edfs}"),
        ("phase24b_and_24c_deliverables_present", p24b_reports == 9 and p24c_reports == 9, f"p24b={p24b_reports}, p24c={p24c_reports}"),
        ("disk_space_ge_5gib", free_gib >= 5.0, f"{free_gib:.2f} GiB free"),
    ]

    lines = [
        "NeuroPulse-AI Phase 24D — Pre-Extraction Readiness Audit Report",
        "================================================================",
        "",
    ]
    for name, ok, detail in checks:
        lines.append(f"- {name}: PASS={ok} ({detail})")
    lines.append(f"\nOverall Readiness Status: {'READY_FOR_COHORT_EXTRACTION' if all(c[1] for c in checks) else 'BLOCKED'}")
    (META_DIR / "phase24d_readiness_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not all(c[1] for c in checks):
        raise RuntimeError(f"Phase 24D readiness gate failed: {[c for c in checks if not c[1]]}")

    return ew_rows, p23_manifest, p20_intervals, mat


def _load_bundle_for_spans(
    npz_path: pathlib.Path,
    meta_path: pathlib.Path,
    need_spans_s: list[tuple[float, float]],
) -> tuple[dict[str, Any], list[tuple[int, np.ndarray]]]:
    """Load Phase 23 metadata JSON and ONLY overlapping NPZ arrays inside need_spans_s (zero wasted reads)."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    segs_meta: list[dict[str, Any]] = meta.get("segments", [])
    want_keys = [
        s["segment_key"]
        for s in segs_meta
        if any(float(s["original_end_time_s"]) > w0 and float(s["original_start_time_s"]) < w1 for w0, w1 in need_spans_s)
    ]
    loaded: list[tuple[int, np.ndarray]] = []
    if want_keys:
        with np.load(npz_path, allow_pickle=False) as z:
            for s in segs_meta:
                if s["segment_key"] in want_keys and s["segment_key"] in z.files:
                    loaded.append((int(s["original_start_sample"]), np.asarray(z[s["segment_key"]], dtype=np.float64)))
    return meta, loaded


def _load_acc_bundle_for_spans(
    npz_path: pathlib.Path,
    meta_path: pathlib.Path,
    need_spans_s: list[tuple[float, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load Phase 23 ACC metadata and overlapping per-axis raw, per-axis HP, multiaxis, and R3 arrays."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    segs = meta.get("segments", {})
    multi_meta = segs.get("multiaxis_aligned_segments", [])
    per_axis_meta = segs.get("per_axis", {})

    def _overlaps(seg: dict[str, Any]) -> bool:
        s0, s1 = float(seg["original_start_time_s"]), float(seg["original_end_time_s"])
        return any(s1 > w0 and s0 < w1 for w0, w1 in need_spans_s)

    want_multi = [s for s in multi_meta if _overlaps(s)]
    out: dict[str, Any] = {
        "multiaxis_raw": [],
        "per_axis_raw": defaultdict(list),
        "per_axis_hp": defaultdict(list),
        "per_axis_bflags": defaultdict(list),
        "r3_idx": {},
    }
    with np.load(npz_path, allow_pickle=False) as z:
        for s in want_multi:
            k = s["segment_key"]
            if k in z.files:
                out["multiaxis_raw"].append((int(s["original_start_sample"]), np.asarray(z[k], dtype=np.float64)))
        for ax, ax_info in per_axis_meta.items():
            for s in ax_info.get("raw_segments", []):
                if _overlaps(s) and s["segment_key"] in z.files:
                    out["per_axis_raw"][ax].append((int(s["original_start_sample"]), np.asarray(z[s["segment_key"]], dtype=np.float64)))
            for s in ax_info.get("hp_segments", []):
                if _overlaps(s) and s["segment_key"] in z.files:
                    out["per_axis_hp"][ax].append((int(s["original_start_sample"]), np.asarray(z[s["segment_key"]], dtype=np.float64)))
                    out["per_axis_bflags"][ax].append(s.get("boundary_jump_diagnostic", {}))
            r3k = f"axis_{ax}_r3_candidate_indices"
            out["r3_idx"][ax] = np.asarray(z[r3k], dtype=np.int64) if r3k in z.files else np.array([], dtype=np.int64)
    return meta, out


def _empty_result(
    *,
    feature_id: str,
    modality: str,
    source_channel: str,
    device_group: str,
    event_window: str,
    fs_hz: float,
    nominal_dur_s: float,
    eligibility_status: str,
    missing_reason: str,
    filter_provenance: str,
    censoring_status: str,
    qc_flags: tuple[str, ...] = (),
) -> FeatureResult:
    fname, funit = SPEC_META_BY_ID[feature_id]
    return build_feature_result(
        feature_id=feature_id,
        feature_name=fname,
        feature_value=float("nan"),
        feature_unit=funit,
        eligibility_status=eligibility_status,
        missing_reason=missing_reason,
        valid_sample_count=0,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_dur_s,
        source_modality=modality,
        source_channel=source_channel,
        device_group=device_group,
        event_window=event_window,
        filter_provenance=filter_provenance,
        notch_decision="N/A",
        qc_flags=qc_flags,
        censoring_status=censoring_status,
    )


def extract_full_cohort(
    ew_rows: list[dict[str, str]],
    p23_manifest: list[dict[str, str]],
    p20_intervals: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run full-cohort extraction grouped by (participant_id, session_id, run_id) cleanly."""
    events_by_run: dict[tuple[str, str, str], dict[str, dict[str, dict[str, str]]]] = defaultdict(lambda: defaultdict(dict))
    for r in ew_rows:
        rk = (r["participant_id"], r["session_id"], r["run_id"])
        events_by_run[rk][r["event_id"]][r["event_window"]] = r

    bundles_by_run: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for b in p23_manifest:
        bundles_by_run[(b["participant_id"], b["session_id"], b["run_id"])].append(b)

    rail_by_run: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for iv in p20_intervals:
        if iv["modality"] == "emg" and iv["flag_name"] == "HW_RAIL_SATURATION_2588UV":
            rail_by_run[(iv["participant_id"], iv["session"], iv["run"])].append(
                (int(iv["start_sample"]), int(iv["end_sample"]))
            )

    # Load excluded channel map from phase20_channel_eligibility_matrix.csv for complete accounting
    with (META_DIR / "phase20_channel_eligibility_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        p20_ch_rows = list(csv.DictReader(f))
    excluded_gyr_by_run: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for c in p20_ch_rows:
        if c["modality"] == "mov" and "GYR" in c["channel_label"] and c["production_qc_classification"] == "CHANNEL_EXCLUSION_RECOMMENDED":
            excluded_gyr_by_run[(c["participant_id"], c["session"], c["run"])].append(c["channel_label"])

    all_records: list[dict[str, Any]] = []
    window_summaries: list[dict[str, Any]] = []

    for idx_run, rk in enumerate(sorted(events_by_run.keys()), 1):
        pid, sid, rid = rk
        run_events = events_by_run[rk]
        run_bundles = bundles_by_run[rk]
        need_spans = [
            (float(wr["window_start_s"]), max(float(wr["window_observed_end_s"]), float(wr["window_start_s"]) + 1.0))
            for ev_map in run_events.values()
            for wr in ev_map.values()
        ]

        # Organize Phase 23 bundles for this run
        eeg_bundles: list[tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]]] = []
        ecg_bundle: tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]] | None = None
        emg_bundle: tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]] | None = None
        acc_bundles: dict[str, tuple[dict[str, str], dict[str, Any], dict[str, Any]]] = {}
        gyr_bundles: list[tuple[dict[str, str], dict[str, Any], list[tuple[int, np.ndarray]]]] = []

        for b in run_bundles:
            mod = b["modality"]
            npz_p, meta_p = ROOT / b["processed_npz_path"], ROOT / b["processed_meta_path"]
            if mod == "eeg":
                meta, segs = _load_bundle_for_spans(npz_p, meta_p, need_spans)
                eeg_bundles.append((b, meta, segs))
            elif mod == "ecg":
                meta, segs = _load_bundle_for_spans(npz_p, meta_p, need_spans)
                ecg_bundle = (b, meta, segs)
            elif mod == "emg":
                meta, segs = _load_bundle_for_spans(npz_p, meta_p, need_spans)
                emg_bundle = (b, meta, segs)
            elif mod == "acc":
                meta, acc_data = _load_acc_bundle_for_spans(npz_p, meta_p, need_spans)
                acc_bundles[meta["anatomical_placement"]] = (b, meta, acc_data)
            elif mod == "gyr":
                meta, segs = _load_bundle_for_spans(npz_p, meta_p, need_spans)
                gyr_bundles.append((b, meta, segs))

        eeg_bundles.sort(key=lambda item: item[1]["channel_name"])
        gyr_bundles.sort(key=lambda item: item[1]["channel_name"])

        def _emit(
            res: FeatureResult,
            *,
            ev_id: str,
            wr: dict[str, str],
            axis_cfg: str,
            bundle_id: str,
            notch_ov: str | None = None,
            acc_bflag_str: str = "N/A",
            rail_cov: float | None = None,
            welch_8s_sens: str = "N/A",
        ) -> None:
            all_records.append(
                {
                    "participant_id": pid,
                    "session_id": sid,
                    "run_id": rid,
                    "event_id": ev_id,
                    "feature_id": res.feature_id,
                    "feature_name": res.feature_name,
                    "feature_value": "NaN" if math.isnan(res.feature_value) else f"{res.feature_value:.8g}",
                    "feature_unit": res.feature_unit,
                    "modality": res.source_modality,
                    "source_channel": res.source_channel,
                    "device_group": res.device_group,
                    "axis_configuration": axis_cfg,
                    "event_window": res.event_window,
                    "window_start_s": wr["window_start_s"],
                    "window_end_s": wr["window_observed_end_s"],
                    "nominal_duration_s": wr["nominal_duration_s"],
                    "observed_duration_s": wr["observed_duration_s"],
                    "eligibility_status": res.eligibility_status,
                    "missing_reason": res.missing_reason,
                    "valid_sample_count": res.valid_sample_count,
                    "valid_duration_s": res.valid_duration_s,
                    "coverage_fraction": res.coverage_fraction,
                    "qc_flags": ";".join(res.qc_flags),
                    "notch_decision": notch_ov if notch_ov is not None else res.notch_decision,
                    "filter_provenance": res.filter_provenance,
                    "censoring_status": res.censoring_status,
                    "source_bundle_identity": bundle_id,
                    "cross_device_sync_status": "UNVERIFIED",
                    "acc_boundary_flags": acc_bflag_str,
                    "rail_saturation_fraction_cov": f"{rail_cov:.6f}" if rail_cov is not None else "N/A",
                    "welch_8s_sensitivity": welch_8s_sens,
                    "aux_details_json": json.dumps(res.details, sort_keys=True),
                    "_is_eligible": res.eligibility_status == "ELIGIBLE",
                }
            )

        for ev_id, ev_map in sorted(run_events.items()):
            pre60_row = ev_map["pre_60s"]
            pre60_s, pre60_e = float(pre60_row["window_start_s"]), float(pre60_row["window_observed_end_s"])

            for wname, wr in ev_map.items():
                ws = float(wr["window_start_s"])
                we = float(wr["window_observed_end_s"])
                nom_dur = float(wr["nominal_duration_s"])
                obs_dur = float(wr["observed_duration_s"])
                cens = wr["window_censoring_status"]
                w_start_rec = len(all_records)

                # --- TASK 2: EEG FEATURES (12 features) ---
                for b_row, meta, segs in eeg_bundles:
                    notch_str = format_notch_provenance(meta["segments"])
                    qc_cat = meta["qc_eligibility"]["production_qc_classification"]
                    ch_name = meta["channel_name"]
                    mont = meta.get("montage_pair", wr.get("eeg_montage_pair", "UNKNOWN"))
                    b_id = f"{b_row['processed_meta_path']}|{b_row['source_sha256'][:12]}"

                    spec4 = extract_eeg_spectral_features(
                        segs, channel_name=ch_name, event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, notch_decision=notch_str,
                        qc_flags=(qc_cat,), censoring_status=cens, win_s=4.0,
                    )
                    spec8 = (
                        extract_eeg_spectral_features(
                            segs, channel_name=ch_name, event_window=wname, window_start_s=ws, window_end_s=we,
                            nominal_window_duration_s=nom_dur, notch_decision=notch_str,
                            qc_flags=(qc_cat,), censoring_status=cens, win_s=8.0,
                        )
                        if nom_dur >= 60.0 else None
                    )
                    for fid, r4 in spec4.items():
                        s8_str = "DISALLOWED_WINDOW_LT_60S"
                        if spec8 is not None:
                            r8 = spec8[fid]
                            s8_str = f"{r8.feature_value:.6f}" if r8.eligibility_status == "ELIGIBLE" else r8.eligibility_status
                        _emit(r4, ev_id=ev_id, wr=wr, axis_cfg=mont, bundle_id=b_id, welch_8s_sens=s8_str)

                    hj = extract_eeg_hjorth_and_iqr_features(
                        segs, channel_name=ch_name, event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, notch_decision=notch_str,
                        qc_flags=(qc_cat,), censoring_status=cens,
                    )
                    for r_hj in hj.values():
                        _emit(r_hj, ev_id=ev_id, wr=wr, axis_cfg=mont, bundle_id=b_id)

                # Dual-channel EEG features (EEG_LOW_VOLT_PGES_PROXY, EEG_MONTAGE_INTERCH_RATIO)
                if eeg_bundles:
                    b1, m1, s1 = eeg_bundles[0]
                    mont = m1.get("montage_pair", wr.get("eeg_montage_pair", "UNKNOWN"))
                    b_id = f"{b1['processed_meta_path']}|{b1['source_sha256'][:12]}"
                    notch_m = format_notch_provenance(m1["segments"])
                    if len(eeg_bundles) >= 2:
                        _, m2, s2 = eeg_bundles[1]
                    else:
                        s2 = None

                    if wname in ("post_000_030", "post_030_060", "post_060_120", "post_120_180", "post_180_300"):
                        lv = extract_eeg_low_volt_indicator(
                            s1, s2, montage_label=mont, event_window=wname, window_start_s=ws, window_end_s=we,
                            nominal_window_duration_s=nom_dur, notch_decision=notch_m, censoring_status=cens,
                        )
                    else:
                        lv = _empty_result(
                            feature_id="EEG_LOW_VOLT_PGES_PROXY", modality="eeg", source_channel=mont,
                            device_group="SensorDot_EEG_SD", event_window=wname, fs_hz=256.0, nominal_dur_s=nom_dur,
                            eligibility_status="INELIGIBLE", missing_reason="DISALLOWED_OUTSIDE_POSTICTAL_SUBBINS",
                            filter_provenance="Phase23_0.5_45Hz + InMemory_ZP_LPF_30.0Hz", censoring_status=cens,
                            qc_flags=("NON_PGES_WEARABLE_BTE_INDICATOR_ONLY",),
                        )
                    _emit(lv, ev_id=ev_id, wr=wr, axis_cfg=mont, bundle_id=b_id)

                    if wname in ("pre_60s", "post_000_030", "post_030_060", "post_060_120", "post_120_180", "post_180_300"):
                        mr = extract_eeg_montage_interch_ratio(
                            s1, s2, montage_pair=mont, event_window=wname, window_start_s=ws, window_end_s=we,
                            nominal_window_duration_s=nom_dur, notch_decision=notch_m, censoring_status=cens,
                        )
                    else:
                        mr = _empty_result(
                            feature_id="EEG_MONTAGE_INTERCH_RATIO", modality="eeg", source_channel=mont,
                            device_group="SensorDot_EEG_SD", event_window=wname, fs_hz=256.0, nominal_dur_s=nom_dur,
                            eligibility_status="INELIGIBLE", missing_reason="DISALLOWED_OUTSIDE_PRE60_OR_POSTICTAL_SUBBINS",
                            filter_provenance="Phase23_0.5_45Hz + InMemory_ZP_LPF_30.0Hz", censoring_status=cens,
                        )
                    _emit(mr, ev_id=ev_id, wr=wr, axis_cfg=mont, bundle_id=b_id)

                # --- TASK 3: ECG FEATURES (6 features) ---
                if ecg_bundle is not None:
                    b_ecg, m_ecg, s_ecg = ecg_bundle
                    notch_ecg = format_notch_provenance(m_ecg["segments"])
                    qc_ecg = m_ecg["qc_eligibility"]["production_qc_classification"]
                    b_id_ecg = f"{b_ecg['processed_meta_path']}|{b_ecg['source_sha256'][:12]}"
                    ecg_res = extract_ecg_features(
                        s_ecg, channel_name=m_ecg["channel_name"], event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, notch_decision=notch_ecg,
                        qc_flags=(qc_ecg,), censoring_status=cens,
                    )
                    for r_ecg in ecg_res.values():
                        _emit(r_ecg, ev_id=ev_id, wr=wr, axis_cfg="1ch_ECG_SD", bundle_id=b_id_ecg)
                else:
                    ecg_res = extract_ecg_features(
                        [], event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, censoring_status=cens, channel_absent=True,
                    )
                    for r_ecg in ecg_res.values():
                        _emit(r_ecg, ev_id=ev_id, wr=wr, axis_cfg="NONE", bundle_id="NO_ECG_RECORDING")

                # --- TASK 4: EMG FEATURES (8 features) ---
                if emg_bundle is not None:
                    b_emg, m_emg, s_emg = emg_bundle
                    notch_emg = format_notch_provenance(m_emg["segments"])
                    qc_emg = m_emg["qc_eligibility"]["production_qc_classification"]
                    b_id_emg = f"{b_emg['processed_meta_path']}|{b_emg['source_sha256'][:12]}"
                    emg_res = extract_emg_features(
                        s_emg, channel_name=m_emg["channel_name"], event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, notch_decision=notch_emg,
                        qc_flags=(qc_emg,), censoring_status=cens, rail_intervals=rail_by_run.get(rk, []),
                    )
                    rf_val = emg_res["EMG_RAIL_SATURATION_FRACTION"].feature_value
                    rf_cov = rf_val if math.isfinite(rf_val) else None
                    for r_emg in emg_res.values():
                        _emit(r_emg, ev_id=ev_id, wr=wr, axis_cfg="1ch_EMG_SD", bundle_id=b_id_emg, rail_cov=rf_cov)
                else:
                    emg_res = extract_emg_features(
                        [], event_window=wname, window_start_s=ws, window_end_s=we,
                        nominal_window_duration_s=nom_dur, censoring_status=cens, channel_absent=True,
                    )
                    for r_emg in emg_res.values():
                        _emit(r_emg, ev_id=ev_id, wr=wr, axis_cfg="NONE", bundle_id="NO_EMG_RECORDING")

                # --- TASK 5: ACC, R3 & GYR FEATURES (8 features, neck vs chest separate) ---
                for placement in ("neck", "chest"):
                    dev_lbl = "SensorDot_EEG_SD_neck" if placement == "neck" else "SensorDot_ECGEMG_SD_chest"
                    if placement not in acc_bundles:
                        for fid_miss in ("ACC_AXIS_MEAN_STD_G", "ACC_VM_MEAN_STD_G", "ACC_VM2_MEAN_STD_G", "ACC_DYNAMIC_ENMO_G", "ACC_HP_DYN_VAR_G2", "ACC_IMMOBILITY_FRACTION"):
                            _emit(
                                _empty_result(
                                    feature_id=fid_miss, modality="acc", source_channel=f"{dev_lbl}_ABSENT",
                                    device_group=dev_lbl, event_window=wname, fs_hz=25.0, nominal_dur_s=nom_dur,
                                    eligibility_status="MISSING_CHANNEL", missing_reason=f"ACC_{placement.upper()}_DEVICE_ABSENT",
                                    filter_provenance="NO_MOV_BUNDLE", censoring_status=cens,
                                ),
                                ev_id=ev_id, wr=wr, axis_cfg="NONE", bundle_id=f"NO_ACC_{placement.upper()}",
                            )
                        continue

                    b_acc, m_acc, d_acc = acc_bundles[placement]
                    b_id_acc = f"{b_acc['processed_meta_path']}|{b_acc['source_sha256'][:12]}"
                    cal_axes = m_acc["calibrated_axes"]
                    excl_axes = m_acc.get("excluded_axes", {})
                    dim_rep = m_acc["dimensional_representation"]

                    # Per-axis calibrated features + excluded axes logged explicitly
                    for ax in cal_axes:
                        qc_ax = m_acc["qc_eligibility"].get(ax, "PASS")
                        ax_r = extract_acc_axis_feature(
                            d_acc["per_axis_raw"][ax], axis=ax, anatomical_placement=placement, event_window=wname,
                            window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                            qc_flags=(qc_ax,), censoring_status=cens,
                        )
                        _emit(ax_r, ev_id=ev_id, wr=wr, axis_cfg=f"{dim_rep}|{ax}", bundle_id=b_id_acc)

                        r3_r = extract_acc_r3_diagnostic(
                            d_acc["per_axis_raw"][ax], d_acc["r3_idx"].get(ax, np.array([], dtype=np.int64)),
                            axis=ax, anatomical_placement=placement, event_window=wname,
                            window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                            censoring_status=cens,
                        )
                        _emit(r3_r, ev_id=ev_id, wr=wr, axis_cfg=f"per_axis_{ax}", bundle_id=b_id_acc)

                    for ax_ex, ex_reason in sorted(excl_axes.items()):
                        ax_bad = extract_acc_axis_feature(
                            [], axis=ax_ex, anatomical_placement=placement, event_window=wname,
                            window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                            axis_excluded=True, censoring_status=cens, qc_flags=("CHANNEL_EXCLUDED",),
                        )
                        _emit(ax_bad, ev_id=ev_id, wr=wr, axis_cfg=f"EXCLUDED_{ax_ex}", bundle_id=b_id_acc)

                    # Multi-axis VM3, VM2, ENMO, Immobility
                    ma = extract_acc_multiaxis_features(
                        d_acc["multiaxis_raw"], calibrated_axes=cal_axes, anatomical_placement=placement,
                        event_window=wname, window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                        censoring_status=cens,
                    )
                    for r_ma in ma.values():
                        _emit(r_ma, ev_id=ev_id, wr=wr, axis_cfg=dim_rep, bundle_id=b_id_acc)

                    # HP Dynamic Variance with boundary jump flags carried from touching Phase 23 HP segments
                    lead_any = any(
                        bool(bf.get("leading_flag", False))
                        for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax]
                    )
                    trail_any = any(
                        bool(bf.get("trailing_flag", False))
                        for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax]
                    )
                    max_edge_g = max(
                        [float(bf.get("max_edge_jump_g", 0.0)) for ax in cal_axes for bf in d_acc["per_axis_bflags"][ax]] + [0.0]
                    )
                    bflag_summary = f"LEAD={lead_any}|TRAIL={trail_any}|max_g={max_edge_g:.4f}"
                    hpv = extract_acc_hp_dynamic_variance(
                        {ax: d_acc["per_axis_hp"][ax] for ax in cal_axes},
                        anatomical_placement=placement, already_hpf_trimmed=True,
                        event_window=wname, window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                        boundary_flags={"leading_flag": lead_any, "trailing_flag": trail_any, "max_edge_jump_g": max_edge_g},
                        censoring_status=cens,
                    )
                    _emit(hpv, ev_id=ev_id, wr=wr, axis_cfg=dim_rep, bundle_id=b_id_acc, acc_bflag_str=bflag_summary)

                # Exploratory raw int16 GYR dimensionless variance ratio
                for b_gyr, m_gyr, s_gyr in gyr_bundles:
                    place_gyr = "neck" if m_gyr["channel_name"].startswith("EEG SD") else "chest"
                    b_id_gyr = f"{b_gyr['processed_meta_path']}|{b_gyr['source_sha256'][:12]}"
                    if wname in ("pre_60s", "ictal"):
                        r_gyr = _empty_result(
                            feature_id="GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", modality="mov_gyr",
                            source_channel=m_gyr["channel_name"], device_group=f"SensorDot_{place_gyr}",
                            event_window=wname, fs_hz=25.0, nominal_dur_s=nom_dur,
                            eligibility_status="INELIGIBLE",
                            missing_reason="EXPLORATORY_POSTICTAL_VS_PRE60_COMPARISON_ONLY",
                            filter_provenance="Raw_int16_Digital_Unfiltered_NoPhysicalConversion",
                            censoring_status=cens,
                            qc_flags=("PHYSICAL_UNITS_UNVERIFIED_PROHIBITED",),
                        )
                    else:
                        r_gyr = extract_gyr_dimensionless_ratio(
                            s_gyr, s_gyr, channel_name=m_gyr["channel_name"], anatomical_placement=place_gyr,
                            event_window=wname, window_start_s=ws, window_end_s=we, nominal_window_duration_s=nom_dur,
                            pre60_start_s=pre60_s, pre60_end_s=pre60_e,
                            channel_excluded=(m_gyr["qc_eligibility"]["production_qc_classification"] == "CHANNEL_EXCLUSION_RECOMMENDED"),
                            censoring_status=cens,
                        )
                    _emit(r_gyr, ev_id=ev_id, wr=wr, axis_cfg="RAW_INT16_DIGITAL", bundle_id=b_id_gyr)

                # Also record excluded GYR channels not bundled into Phase 23 separately (2 channels: sub-124/47 & sub-125/21)
                for ex_gyr_lbl in excluded_gyr_by_run.get(rk, []):
                    if not any(m["channel_name"] == ex_gyr_lbl for _, m, _ in gyr_bundles):
                        place_ex = "neck" if ex_gyr_lbl.startswith("EEG SD") else "chest"
                        r_gex = _empty_result(
                            feature_id="GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", modality="mov_gyr",
                            source_channel=ex_gyr_lbl, device_group=f"SensorDot_{place_ex}",
                            event_window=wname, fs_hz=25.0, nominal_dur_s=nom_dur,
                            eligibility_status="INVALID_SIGNAL", missing_reason="GYR_CHANNEL_EXCLUDED_DEFECTIVE_PHASE20",
                            filter_provenance="Excluded_Defective_GYR", censoring_status=cens,
                            qc_flags=("CHANNEL_EXCLUSION_RECOMMENDED", "PHYSICAL_UNITS_UNVERIFIED_PROHIBITED"),
                        )
                        _emit(r_gex, ev_id=ev_id, wr=wr, axis_cfg="EXCLUDED_GYR", bundle_id="PHASE20_EXCLUDED_GYR")

                win_rows = all_records[w_start_rec:]
                window_summaries.append(
                    {
                        "participant_id": pid,
                        "session_id": sid,
                        "run_id": rid,
                        "event_id": ev_id,
                        "event_window": wname,
                        "observed_duration_s": f"{obs_dur:.2f}",
                        "censoring_status": cens,
                        "total_feature_rows": len(win_rows),
                        "eligible_rows": sum(1 for x in win_rows if x["_is_eligible"]),
                        "ineligible_rows": sum(1 for x in win_rows if not x["_is_eligible"]),
                    }
                )

        if idx_run % 10 == 0 or idx_run == len(events_by_run):
            print(f"Processed {idx_run}/{len(events_by_run)} runs ({len(all_records)} feature rows)...")

    return all_records, window_summaries


def save_outputs_and_verify(
    all_records: list[dict[str, Any]],
    window_summaries: list[dict[str, Any]],
) -> None:
    """Tasks 7-9 — Write Phase 24D datasets under data/features/phase24/, summaries under data/metadata/, and verify."""
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. phase24d_feature_values.csv (Long format feature dataset)
    val_cols = [
        "participant_id", "session_id", "run_id", "event_id", "feature_id", "feature_name",
        "feature_value", "feature_unit", "modality", "source_channel", "device_group", "axis_configuration",
        "event_window", "window_start_s", "window_end_s", "nominal_duration_s", "observed_duration_s",
        "eligibility_status", "missing_reason", "valid_sample_count", "valid_duration_s", "coverage_fraction",
        "qc_flags", "notch_decision", "filter_provenance", "censoring_status", "source_bundle_identity",
        "cross_device_sync_status",
    ]
    with (FEAT_DIR / "phase24d_feature_values.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=val_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)

    # 2. phase24d_feature_eligibility.csv
    el_cols = [
        "participant_id", "run_id", "event_id", "feature_id", "modality", "source_channel", "device_group",
        "axis_configuration", "event_window", "eligibility_status", "missing_reason", "valid_sample_count",
        "valid_duration_s", "coverage_fraction", "censoring_status",
    ]
    with (FEAT_DIR / "phase24d_feature_eligibility.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=el_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)

    # 3. phase24d_feature_qc.csv
    qc_cols = [
        "participant_id", "run_id", "event_id", "feature_id", "modality", "source_channel", "device_group",
        "event_window", "eligibility_status", "qc_flags", "notch_decision", "acc_boundary_flags",
        "rail_saturation_fraction_cov", "welch_8s_sensitivity", "aux_details_json",
    ]
    with (FEAT_DIR / "phase24d_feature_qc.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=qc_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)

    # 4. phase24d_feature_provenance.csv
    prov_cols = [
        "participant_id", "run_id", "event_id", "feature_id", "modality", "source_channel", "event_window",
        "filter_provenance", "censoring_status", "source_bundle_identity", "cross_device_sync_status",
    ]
    with (FEAT_DIR / "phase24d_feature_provenance.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=prov_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)

    # 5. phase24d_missingness_summary.csv
    miss_grp: dict[tuple[str, str, str, str], int] = Counter()
    for r in all_records:
        miss_grp[(r["modality"], r["feature_id"], r["eligibility_status"], r["missing_reason"] or "NONE")] += 1
    with (META_DIR / "phase24d_missingness_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modality", "feature_id", "eligibility_status", "missing_reason", "observation_count"])
        for (mod, fid, st, rsn), cnt in sorted(miss_grp.items()):
            w.writerow([mod, fid, st, rsn, cnt])

    # 6. phase24d_event_window_summary.csv
    with (META_DIR / "phase24d_event_window_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(window_summaries[0].keys()))
        w.writeheader()
        w.writerows(window_summaries)

    # 7. phase24d_modality_summary.csv
    mod_tot = Counter(r["modality"] for r in all_records)
    mod_el = Counter(r["modality"] for r in all_records if r["_is_eligible"])
    mod_miss_ch = Counter(r["modality"] for r in all_records if r["eligibility_status"] == "MISSING_CHANNEL")
    mod_rc = Counter(r["modality"] for r in all_records if r["eligibility_status"] == "RIGHT_CENSORED")
    with (META_DIR / "phase24d_modality_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modality", "total_rows", "eligible_rows", "ineligible_rows", "missing_channel_rows", "right_censored_rows", "eligible_pct"])
        for mod in sorted(mod_tot.keys()):
            tot = mod_tot[mod]
            el = mod_el[mod]
            w.writerow([mod, tot, el, tot - el, mod_miss_ch[mod], mod_rc[mod], f"{100.0 * el / max(1, tot):.2f}"])

    # Task 9 Integrity Checks
    represented_fids = {r["feature_id"] for r in all_records}
    missing_fids = set(IMPLEMENTED_FEATURE_IDS) - represented_fids
    traj_rows = [r for r in all_records if r["feature_id"].startswith("TRAJ_")]
    bad_eligible = [r for r in all_records if r["_is_eligible"] and (r["feature_value"] == "NaN" or not math.isfinite(float(r["feature_value"])))]
    bad_inelig = [r for r in all_records if not r["_is_eligible"] and (r["feature_value"] != "NaN" or not r["missing_reason"])]
    vm2_imm_bad = [r for r in all_records if r["feature_id"] == "ACC_IMMOBILITY_FRACTION" and "VM2" in r["axis_configuration"] and r["_is_eligible"]]
    gyr_phys_bad = [r for r in all_records if r["feature_id"] == "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS" and ("deg/s" in r["feature_unit"] or "rad/s" in r["feature_unit"])]
    bad_sync = [r for r in all_records if r["cross_device_sync_status"] != "UNVERIFIED"]

    raw_edfs = len(list((ROOT / "data" / "raw").rglob("*.edf")))
    p22_files = len([p for p in (ROOT / "data" / "processed" / "phase22").rglob("*") if p.is_file()])
    p23_files = len([p for p in (ROOT / "data" / "processed" / "phase23").rglob("*") if p.is_file()])
    p20_files = len(list(META_DIR.glob("phase20_*")))

    integrity_ok = (
        not missing_fids
        and not traj_rows
        and not bad_eligible
        and not bad_inelig
        and not vm2_imm_bad
        and not gyr_phys_bad
        and not bad_sync
        and raw_edfs == 201
        and p22_files == 152
        and p23_files == 1134
        and p20_files == 11
    )

    lfhf_pooled = [r for r in all_records if r["feature_id"] == "ECG_HRV_FREQ_HF_LF" and r["event_window"] == "post_000_300_pooled"]
    lfhf_el_cnt = sum(1 for r in lfhf_pooled if r["_is_eligible"])
    lfhf_reasons = Counter(r["missing_reason"] for r in lfhf_pooled if not r["_is_eligible"])

    int_lines = [
        "NeuroPulse-AI Phase 24D — Cohort Feature Integrity & Governance Verification",
        "============================================================================",
        f"- Total extracted feature rows: {len(all_records)}",
        f"- Implemented features represented: {len(represented_fids)}/34 (missing={sorted(missing_fids)})",
        f"- Deferred TRAJ_* features extracted: {len(traj_rows)} (expected 0)",
        f"- Eligible non-finite anomalies: {len(bad_eligible)} (expected 0)",
        f"- Ineligible missing-reason / non-NaN anomalies: {len(bad_inelig)} (expected 0)",
        f"- Prohibited VM2 immobility leakage: {len(vm2_imm_bad)} (expected 0)",
        f"- Prohibited GYR physical-unit conversions: {len(gyr_phys_bad)} (expected 0)",
        f"- Unverified cross-device sync violations: {len(bad_sync)} (expected 0)",
        f"- Immutable Raw EDFs (`data/raw/`): {raw_edfs}/201",
        f"- Immutable Phase 22 pilot files: {p22_files}/152",
        f"- Immutable Phase 23 bundles/files: 567 / {p23_files}/1134",
        f"- Immutable Phase 20 eligibility files: {p20_files}/11",
        f"- Overall Integrity Status: {'PASSED' if integrity_ok else 'FAILED'}",
    ]
    (META_DIR / "phase24d_integrity_report.txt").write_text("\n".join(int_lines) + "\n", encoding="utf-8")

    st_counts = Counter(r["eligibility_status"] for r in all_records)
    val_lines = [
        "NeuroPulse-AI Phase 24D — Full-Cohort Feature Extraction Summary Report",
        "========================================================================",
        f"- Cohort Scope: 37 participants, 53 runs, 55 events, 440 event-windows, 34 FROZEN_READY features.",
        f"- Dataset Location: data/features/phase24/ ({len(all_records)} total observation rows).",
        f"- Overall Status Breakdown: {dict(sorted(st_counts.items()))}",
        f"- Exploratory ECG LF/HF (`post_000_300_pooled`, 55 events): {lfhf_el_cnt} ELIGIBLE after runtime "
        f"2.5s gap / <=5% rejection / HR stationarity gates; rejected breakdown={dict(lfhf_reasons)}",
        f"- Modality Eligibility Totals: { {m: f'{mod_el[m]}/{mod_tot[m]}' for m in sorted(mod_tot)} }",
        "- Strict Prohibitions Preserved: ZERO TRAJ_* features, ZERO ML training, ZERO statistical tests, cross-device sync=UNVERIFIED.",
    ]
    (META_DIR / "phase24d_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    if not integrity_ok:
        raise RuntimeError("Phase 24D integrity verification failed! Inspect phase24d_integrity_report.txt")


def main() -> int:
    t0 = time.time()
    ew_rows, p23_manifest, p20_intervals, _ = run_task1_readiness_audit()
    all_records, win_summaries = extract_full_cohort(ew_rows, p23_manifest, p20_intervals)
    save_outputs_and_verify(all_records, win_summaries)
    dt = time.time() - t0
    el = sum(1 for r in all_records if r["_is_eligible"])
    print(f"PHASE24D_COMPLETE rows={len(all_records)} eligible={el} ineligible={len(all_records)-el} elapsed={dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
