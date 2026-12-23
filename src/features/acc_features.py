"""Phase 24C — Validated Calibrated ACC, R3 Diagnostic & Exploratory GYR Feature Module (8 FROZEN_READY features).

Strictly enforces:
- Neck ('SensorDot_EEG_SD') vs Chest ('SensorDot_ECGEMG_SD') separation (never pooled).
- VM3 (3 calibrated axes) vs planar VM2 (2 calibrated axes) separation (never pooled).
- VM2 strictly excluded from ACC_IMMOBILITY_FRACTION (returns INELIGIBLE + NaN).
- Calibrated physical-g channels only; defective [-1, 0] ACC X and stuck ACC Z excluded.
- Preserves 2.0 s HPF edge trim, boundary-jump flags, and read-only R3 diagnostics.
- GYR physical deg/s conversion strictly prohibited; optional dimensionless digital variance ratio only.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.common import FeatureResult, build_feature_result, slice_segments_to_window
from src.preprocessing.filters import zero_phase_butterworth_bandpass

ACC_FS_HZ = 25.0
ACC_VM3_IMMOBILITY_ENMO_THRESH_G = 0.020
ACC_VM2_IMMOBILITY_POLICY = "EXCLUDED_FROM_ACC_IMMOBILITY_FRACTION"
ACC_HP_EDGE_TRIM_S = 2.0


def _device_label(placement: str) -> str:
    p = str(placement).strip().lower()
    if p in ("neck", "eeg sd", "eeg_sd", "sensordot_eeg_sd"):
        return "SensorDot_EEG_SD_neck"
    if p in ("chest", "ecgemg sd", "ecgemg_sd", "sensordot_ecgemg_sd"):
        return "SensorDot_ECGEMG_SD_chest"
    raise ValueError(f"Unrecognized SensorDot placement (must keep neck/chest distinct): {placement}")


def _slice_multiaxis_segments(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float,
    window_start_s: float,
    window_end_s: float,
) -> list[tuple[int, np.ndarray]]:
    w0 = int(round(float(window_start_s) * float(fs_hz)))
    w1 = int(round(float(window_end_s) * float(fs_hz)))
    if w1 <= w0:
        return []
    out: list[tuple[int, np.ndarray]] = []
    for s0, mat in sorted(segments, key=lambda item: item[0]):
        m = np.asarray(mat, dtype=np.float64)
        s1 = int(s0) + int(m.shape[1])
        ov0 = max(int(s0), w0)
        ov1 = min(s1, w1)
        if ov1 > ov0:
            out.append((ov0, m[:, ov0 - int(s0) : ov1 - int(s0)].copy()))
    return out


def extract_acc_axis_feature(
    raw_segments: list[tuple[int, np.ndarray]],
    *,
    axis: str,
    anatomical_placement: str,
    fs_hz: float = ACC_FS_HZ,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    axis_excluded: bool = False,
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """ACC_AXIS_MEAN_STD_G: Calibrated per-axis mean (value) & SD (details) preserving orientation."""
    dev = _device_label(anatomical_placement)
    fid, fname, funit = "ACC_AXIS_MEAN_STD_G", "Calibrated ACC Axis-Wise Mean & Standard Deviation", "g"
    fprov = "Phase23_calibrated_physical_g_unfiltered_EOF_masked"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(raw_segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    samp_cnt = sum(int(a.size) for _, a in sliced)
    cov = (samp_cnt / fs_hz) / max(1e-9, nominal_window_duration_s)

    def _res(val: float, st: str, rsn: str, det: dict[str, Any] | None = None) -> FeatureResult:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=val,
            feature_unit=funit,
            eligibility_status=st,
            missing_reason=rsn,
            valid_sample_count=samp_cnt,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc",
            source_channel=f"{dev}_ACC_{axis}",
            device_group=dev,
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision="N/A",
            qc_flags=tuple(qc_flags) + (f"AXIS_{axis}",),
            censoring_status=censoring_status,
            details=det,
        )

    if axis_excluded:
        return _res(float("nan"), "INVALID_SIGNAL", f"ACC_AXIS_{axis}_EXCLUDED_DEFECTIVE_OR_STUCK")
    if observed_dur <= 0.0:
        return _res(float("nan"), "RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW")
    if cov < 0.80 or samp_cnt < int(round(fs_hz)):
        return _res(float("nan"), "INSUFFICIENT_COVERAGE", f"ACC_AXIS_{axis}_COVERAGE_LT_0.80 ({cov:.3f})")

    arr = np.concatenate([a for _, a in sliced])
    if not np.all(np.isfinite(arr)):
        return _res(float("nan"), "INVALID_SIGNAL", "NON_FINITE_ACC_SAMPLES")
    mean_g = float(np.mean(arr))
    sd_g = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return _res(mean_g, "ELIGIBLE", "", det={"axis": axis, "mean_g": mean_g, "sd_g": sd_g})


def extract_acc_multiaxis_features(
    multiaxis_raw_segments: list[tuple[int, np.ndarray]],
    *,
    calibrated_axes: list[str] | tuple[str, ...],
    anatomical_placement: str,
    fs_hz: float = ACC_FS_HZ,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> dict[str, FeatureResult]:
    """Compute VM3, VM2, ENMO & Immobility while strictly isolating 3-axis vs 2-axis strata."""
    dev = _device_label(anatomical_placement)
    axes = tuple(calibrated_axes)
    k_axes = len(axes)
    ch_lbl = f"{dev}_ACC_[{','.join(axes) or 'NONE'}]"
    fprov = "Phase23_calibrated_physical_g_multiaxis_same_device"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = _slice_multiaxis_segments(multiaxis_raw_segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    samp_cnt = sum(int(m.shape[1]) for _, m in sliced)
    cov = (samp_cnt / fs_hz) / max(1e-9, nominal_window_duration_s)

    def _mk(fid: str, fname: str, funit: str, val: float, st: str, rsn: str, extra: tuple[str, ...] = (), det: dict[str, Any] | None = None) -> FeatureResult:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=val,
            feature_unit=funit,
            eligibility_status=st,
            missing_reason=rsn,
            valid_sample_count=samp_cnt,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc",
            source_channel=ch_lbl,
            device_group=dev,
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision="N/A",
            qc_flags=tuple(qc_flags) + extra,
            censoring_status=censoring_status,
            details=det,
        )

    out: dict[str, FeatureResult] = {}
    specs = {
        "ACC_VM_MEAN_STD_G": ("Three-Axis Vector Magnitude (VM3) Mean & SD [Intact 3-Axis Only]", "g"),
        "ACC_VM2_MEAN_STD_G": ("Two-Axis Planar Acceleration Vector Magnitude (VM2) [Degraded 2-Axis Subset Only]", "g (2D planar projection ONLY)"),
        "ACC_DYNAMIC_ENMO_G": ("Euclidean Norm Minus One (ENMO) Mean & Energy", "g / g^2"),
        "ACC_IMMOBILITY_FRACTION": ("Postictal Accelerometer Silence / Immobility Fraction", "fraction (0-1)"),
    }

    if observed_dur <= 0.0:
        for fid, (fn, fu) in specs.items():
            out[fid] = _mk(fid, fn, fu, float("nan"), "RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW")
        return out

    if k_axes < 2 or not sliced or cov < 0.80:
        st = "MISSING_CHANNEL" if k_axes < 2 else "INSUFFICIENT_COVERAGE"
        rsn = f"INSUFFICIENT_CALIBRATED_AXES ({k_axes})" if k_axes < 2 else f"ACC_MULTIAXIS_COVERAGE_LT_0.80 ({cov:.3f})"
        for fid, (fn, fu) in specs.items():
            out[fid] = _mk(fid, fn, fu, float("nan"), st, rsn)
        return out

    mat_all = np.hstack([m for _, m in sliced])
    if mat_all.shape[0] != k_axes or not np.all(np.isfinite(mat_all)):
        for fid, (fn, fu) in specs.items():
            out[fid] = _mk(fid, fn, fu, float("nan"), "INVALID_SIGNAL", "AXIS_SHAPE_OR_NONFINITE_MISMATCH")
        return out

    if k_axes == 3:
        vm3 = np.sqrt(np.sum(mat_all**2, axis=0))
        vm3_mean = float(np.mean(vm3))
        vm3_sd = float(np.std(vm3, ddof=1)) if vm3.size >= 2 else 0.0
        enmo = np.maximum(0.0, vm3 - 1.0)
        enmo_mean = float(np.mean(enmo))
        enmo_rms = float(np.sqrt(np.mean(enmo**2)))
        enmo_energy = float(np.sum(enmo**2) / fs_hz) / max(1e-9, samp_cnt / fs_hz)
        offset_flags = ("ACC_STATIC_BASELINE_OFFSET_GT_0.05G",) if abs(float(np.median(vm3)) - 1.0) > 0.05 else ()

        out["ACC_VM_MEAN_STD_G"] = _mk(
            "ACC_VM_MEAN_STD_G", *specs["ACC_VM_MEAN_STD_G"], vm3_mean, "ELIGIBLE", "",
            extra=("VM3_ELIGIBLE_3AXIS",) + offset_flags,
            det={"vm3_mean_g": vm3_mean, "vm3_sd_g": vm3_sd, "axes": list(axes)},
        )
        out["ACC_DYNAMIC_ENMO_G"] = _mk(
            "ACC_DYNAMIC_ENMO_G", *specs["ACC_DYNAMIC_ENMO_G"], enmo_mean, "ELIGIBLE", "",
            extra=("VM3_ELIGIBLE_3AXIS",) + offset_flags,
            det={"enmo_mean_g": enmo_mean, "enmo_rms_g": enmo_rms, "enmo_energy_g2": enmo_energy},
        )
        out["ACC_VM2_MEAN_STD_G"] = _mk(
            "ACC_VM2_MEAN_STD_G", *specs["ACC_VM2_MEAN_STD_G"], float("nan"), "INELIGIBLE",
            "INTACT_3AXIS_DEVICE_USE_VM3_INSTEAD",
        )

        # Immobility fraction (strictly VM3; complete 1 s epochs; disallowed during ictal!)
        if event_window == "ictal":
            out["ACC_IMMOBILITY_FRACTION"] = _mk(
                "ACC_IMMOBILITY_FRACTION", *specs["ACC_IMMOBILITY_FRACTION"], float("nan"), "INELIGIBLE",
                "DISALLOWED_DURING_ICTAL_WINDOW", extra=("SLEEP_CONFOUND_CAVEAT",),
            )
        else:
            ep_n = int(round(1.0 * fs_hz))
            imm_hits = 0
            tot_ep = 0
            for _, m_seg in sliced:
                n_ep = int(m_seg.shape[1]) // ep_n
                if n_ep == 0:
                    continue
                v3_seg = np.sqrt(np.sum(m_seg[:, : n_ep * ep_n] ** 2, axis=0))
                en_seg = np.maximum(0.0, v3_seg - 1.0)
                ep_means = np.mean(en_seg.reshape(n_ep, ep_n), axis=1)
                imm_hits += int(np.sum(ep_means < ACC_VM3_IMMOBILITY_ENMO_THRESH_G))
                tot_ep += n_ep
            ep_cov = float(tot_ep) / max(1e-9, nominal_window_duration_s)
            if ep_cov < 0.80 or tot_ep == 0:
                out["ACC_IMMOBILITY_FRACTION"] = _mk(
                    "ACC_IMMOBILITY_FRACTION", *specs["ACC_IMMOBILITY_FRACTION"], float("nan"),
                    "INSUFFICIENT_COVERAGE", f"VM3_1S_EPOCH_COVERAGE_LT_0.80 ({ep_cov:.3f})",
                )
            else:
                out["ACC_IMMOBILITY_FRACTION"] = _mk(
                    "ACC_IMMOBILITY_FRACTION", *specs["ACC_IMMOBILITY_FRACTION"], float(imm_hits) / float(tot_ep),
                    "ELIGIBLE", "", extra=("VM3_ELIGIBLE_3AXIS", "SLEEP_CONFOUND_CAVEAT"),
                    det={"immobile_1s_epochs": imm_hits, "total_1s_epochs": tot_ep, "thresh_g": ACC_VM3_IMMOBILITY_ENMO_THRESH_G},
                )

    elif k_axes == 2:
        vm2 = np.sqrt(np.sum(mat_all**2, axis=0))
        vm2_mean = float(np.mean(vm2))
        vm2_sd = float(np.std(vm2, ddof=1)) if vm2.size >= 2 else 0.0
        vm2_tag = f"VM2_PLANAR_{''.join(axes)}_NEVER_POOL_WITH_VM3"

        out["ACC_VM2_MEAN_STD_G"] = _mk(
            "ACC_VM2_MEAN_STD_G", *specs["ACC_VM2_MEAN_STD_G"], vm2_mean, "ELIGIBLE", "",
            extra=(vm2_tag,), det={"vm2_mean_g": vm2_mean, "vm2_sd_g": vm2_sd, "axes": list(axes)},
        )
        out["ACC_VM_MEAN_STD_G"] = _mk(
            "ACC_VM_MEAN_STD_G", *specs["ACC_VM_MEAN_STD_G"], float("nan"), "INELIGIBLE",
            "DISALLOWED_DEGRADED_2AXIS_DEVICE_FOR_VM3", extra=(vm2_tag,),
        )
        out["ACC_DYNAMIC_ENMO_G"] = _mk(
            "ACC_DYNAMIC_ENMO_G", *specs["ACC_DYNAMIC_ENMO_G"], float("nan"), "INELIGIBLE",
            "DISALLOWED_DEGRADED_2AXIS_CANNOT_SUBTRACT_1G", extra=(vm2_tag,),
        )
        out["ACC_IMMOBILITY_FRACTION"] = _mk(
            "ACC_IMMOBILITY_FRACTION", *specs["ACC_IMMOBILITY_FRACTION"], float("nan"), "INELIGIBLE",
            ACC_VM2_IMMOBILITY_POLICY, extra=(vm2_tag,),
        )
    else:
        for fid, (fn, fu) in specs.items():
            out[fid] = _mk(fid, fn, fu, float("nan"), "INELIGIBLE", f"UNSUPPORTED_AXIS_COUNT ({k_axes})")

    return out


def extract_acc_hp_dynamic_variance(
    per_axis_hp_or_raw_segments: dict[str, list[tuple[int, np.ndarray]]],
    *,
    anatomical_placement: str,
    already_hpf_trimmed: bool = True,
    fs_hz: float = ACC_FS_HZ,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    boundary_flags: dict[str, Any] | None = None,
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """ACC_HP_DYN_VAR_G2: Mean 0.25-10 Hz HPF dynamic variance across valid calibrated axes (K3 vs K2 separate)."""
    dev = _device_label(anatomical_placement)
    fid, fname, funit = "ACC_HP_DYN_VAR_G2", "Per-Axis High-Pass Filtered Dynamic Acceleration Variance (Axis-Count Stratified)", "g^2"
    axes = sorted(per_axis_hp_or_raw_segments.keys())
    k_axes = len(axes)
    stratum = f"K{k_axes}_{'INTACT_3AXIS' if k_axes == 3 else 'DEGRADED_2AXIS'}"
    ch_lbl = f"{dev}_ACC_[{','.join(axes) or 'NONE'}]"
    fprov = "Phase23_0.25_10Hz_HPF_2.0s_trim" if already_hpf_trimmed else "InMemory_0.25_10Hz_HPF_2.0s_trim"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))

    bflags = dict(boundary_flags or {})
    b_tags: list[str] = [f"STRATUM_{stratum}"]
    if bflags.get("leading_flag"):
        b_tags.append("ACC_BOUNDARY_JUMP_LEAD_FLAG")
    if bflags.get("trailing_flag"):
        b_tags.append("ACC_BOUNDARY_JUMP_TRAIL_FLAG")

    if observed_dur <= 0.0:
        return build_feature_result(
            feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
            eligibility_status="RIGHT_CENSORED", missing_reason="UNOBSERVED_RIGHT_CENSORED_WINDOW",
            valid_sample_count=0, fs_hz=fs_hz, nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc", source_channel=ch_lbl, device_group=dev, event_window=event_window,
            filter_provenance=fprov, notch_decision="N/A", qc_flags=tuple(qc_flags) + tuple(b_tags),
            censoring_status=censoring_status,
        )
    if k_axes < 2:
        return build_feature_result(
            feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
            eligibility_status="MISSING_CHANNEL", missing_reason=f"NEED_GE_2_CALIBRATED_AXES_GOT_{k_axes}",
            valid_sample_count=0, fs_hz=fs_hz, nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc", source_channel=ch_lbl, device_group=dev, event_window=event_window,
            filter_provenance=fprov, notch_decision="N/A", qc_flags=tuple(qc_flags) + tuple(b_tags),
            censoring_status=censoring_status,
        )

    trim_n = int(round(ACC_HP_EDGE_TRIM_S * fs_hz))
    min_raw_n = int(round(10.0 * fs_hz))
    axis_vars: dict[str, float] = {}
    axis_counts: list[int] = []

    for ax in axes:
        segs = per_axis_hp_or_raw_segments[ax]
        if already_hpf_trimmed:
            sliced = slice_segments_to_window(segs, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
        else:
            # Slice raw contiguous >=10 s blocks, filter 0.25-10 Hz, trim 2.0 s/end, then restrict to window
            hp_segs: list[tuple[int, np.ndarray]] = []
            for s0, raw_a in segs:
                a = np.asarray(raw_a, dtype=np.float64)
                if a.size < min_raw_n or not np.all(np.isfinite(a)):
                    continue
                hp = zero_phase_butterworth_bandpass(a, fs=fs_hz, low_hz=0.25, high_hz=10.0, order_hp=2, order_lp=2)
                trimmed = hp[trim_n : a.size - trim_n].copy()
                if trimmed.size >= int(round(2.0 * fs_hz)):
                    hp_segs.append((int(s0) + trim_n, trimmed))
            sliced = slice_segments_to_window(hp_segs, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)

        cnt = sum(int(a.size) for _, a in sliced)
        axis_counts.append(cnt)
        if (cnt / fs_hz) / max(1e-9, nominal_window_duration_s) < 0.80 or cnt < 2:
            return build_feature_result(
                feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
                eligibility_status="INSUFFICIENT_COVERAGE",
                missing_reason=f"ACC_HPF_COVERAGE_LT_0.80_ON_AXIS_{ax}",
                valid_sample_count=cnt, fs_hz=fs_hz, nominal_window_duration_s=nominal_window_duration_s,
                source_modality="acc", source_channel=ch_lbl, device_group=dev, event_window=event_window,
                filter_provenance=fprov, notch_decision="N/A", qc_flags=tuple(qc_flags) + tuple(b_tags),
                censoring_status=censoring_status,
            )
        cat = np.concatenate([a for _, a in sliced])
        axis_vars[ax] = float(np.var(cat, ddof=1))

    min_samp = min(axis_counts)
    dyn_var = float(np.mean(list(axis_vars.values())))
    return build_feature_result(
        feature_id=fid,
        feature_name=fname,
        feature_value=dyn_var,
        feature_unit=funit,
        eligibility_status="ELIGIBLE",
        valid_sample_count=min_samp,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_window_duration_s,
        source_modality="acc",
        source_channel=ch_lbl,
        device_group=dev,
        event_window=event_window,
        filter_provenance=fprov,
        notch_decision="N/A",
        qc_flags=tuple(qc_flags) + tuple(b_tags),
        censoring_status=censoring_status,
        details={
            "stratum": stratum,
            "axis_variances_g2": axis_vars,
            "boundary_flags": bflags,
        },
    )


def extract_acc_r3_diagnostic(
    raw_segments: list[tuple[int, np.ndarray]],
    r3_candidate_indices: np.ndarray,
    *,
    axis: str,
    anatomical_placement: str,
    fs_hz: float = ACC_FS_HZ,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """ACC_R3_DENSITY_AND_DELTA: Strictly read-only R3 candidate rate (%) & sensitivity delta without altering inputs."""
    dev = _device_label(anatomical_placement)
    fid, fname, funit = "ACC_R3_DENSITY_AND_DELTA", "Exploratory R3 Candidate Density & Feature Sensitivity Delta", "% / relative delta"
    fprov = "ReadOnly_R3_Experimental_Diagnostic_NonMutating"
    flags = ("R3_EXPERIMENTAL_READ_ONLY_DIAGNOSTIC",) + (("R3_ICTAL_CONF_WARNING",) if event_window == "ictal" else ())
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(raw_segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    samp_cnt = sum(int(a.size) for _, a in sliced)
    cov = (samp_cnt / fs_hz) / max(1e-9, nominal_window_duration_s)

    if observed_dur <= 0.0:
        return build_feature_result(
            feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
            eligibility_status="RIGHT_CENSORED", missing_reason="UNOBSERVED_RIGHT_CENSORED_WINDOW",
            valid_sample_count=0, fs_hz=fs_hz, nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc_r3_diagnostic", source_channel=f"{dev}_ACC_{axis}", device_group=dev,
            event_window=event_window, filter_provenance=fprov, qc_flags=flags, censoring_status=censoring_status,
        )
    if cov < 0.80 or samp_cnt < 5:
        return build_feature_result(
            feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
            eligibility_status="INSUFFICIENT_COVERAGE", missing_reason=f"ACC_R3_COVERAGE_LT_0.80 ({cov:.3f})",
            valid_sample_count=samp_cnt, fs_hz=fs_hz, nominal_window_duration_s=nominal_window_duration_s,
            source_modality="acc_r3_diagnostic", source_channel=f"{dev}_ACC_{axis}", device_group=dev,
            event_window=event_window, filter_provenance=fprov, qc_flags=flags, censoring_status=censoring_status,
        )

    r3_arr = np.asarray(r3_candidate_indices, dtype=np.int64)
    hits = 0
    raw_vars: list[float] = []
    masked_vars: list[float] = []
    for s0, a in sliced:
        s1 = s0 + a.size
        in_seg = r3_arr[(r3_arr >= s0) & (r3_arr < s1)] - s0
        hits += int(in_seg.size)
        raw_vars.append(float(np.var(a, ddof=1)) if a.size >= 2 else 0.0)
        keep_mask = np.ones(a.size, dtype=bool)
        if in_seg.size:
            keep_mask[in_seg] = False
        a_clean = a[keep_mask]
        masked_vars.append(float(np.var(a_clean, ddof=1)) if a_clean.size >= 2 else 0.0)

    r3_rate_pct = 100.0 * float(hits) / float(samp_cnt)
    mean_v_raw = float(np.mean(raw_vars))
    mean_v_clean = float(np.mean(masked_vars))
    delta_var = abs(mean_v_raw - mean_v_clean) / max(1e-12, abs(mean_v_raw))

    return build_feature_result(
        feature_id=fid,
        feature_name=fname,
        feature_value=r3_rate_pct,
        feature_unit=funit,
        eligibility_status="ELIGIBLE",
        valid_sample_count=samp_cnt,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_window_duration_s,
        source_modality="acc_r3_diagnostic",
        source_channel=f"{dev}_ACC_{axis}",
        device_group=dev,
        event_window=event_window,
        filter_provenance=fprov,
        qc_flags=flags,
        censoring_status=censoring_status,
        details={"r3_hits": hits, "r3_rate_pct": r3_rate_pct, "delta_raw_var_rel": delta_var},
    )


def extract_gyr_dimensionless_ratio(
    gyr_win_dig_segments: list[tuple[int, np.ndarray]],
    gyr_pre60_dig_segments: list[tuple[int, np.ndarray]],
    *,
    channel_name: str,
    anatomical_placement: str,
    fs_hz: float = ACC_FS_HZ,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    pre60_start_s: float,
    pre60_end_s: float,
    channel_excluded: bool = False,
    physical_units_requested: bool = False,
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS: Exploratory raw digital variance ratio ONLY (deg/s strictly prohibited)."""
    dev = _device_label(anatomical_placement)
    fid, fname, funit = "GYR_RELATIVE_VARIANCE_EXCLUDED_PHYS", "Gyroscope Dimensionless Activity Ratio (Physical Units Ineligible)", "dimensionless ratio only"
    fprov = "Raw_int16_Digital_Unfiltered_NoPhysicalConversion"
    flags = ("PHYSICAL_UNITS_UNVERIFIED_PROHIBITED", "EXPLORATORY_DIMENSIONLESS_ONLY")
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))

    def _fail(st: str, rsn: str, sc: int = 0) -> FeatureResult:
        return build_feature_result(
            feature_id=fid, feature_name=fname, feature_value=float("nan"), feature_unit=funit,
            eligibility_status=st, missing_reason=rsn, valid_sample_count=sc, fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s, source_modality="mov_gyr",
            source_channel=channel_name, device_group=dev, event_window=event_window,
            filter_provenance=fprov, qc_flags=flags, censoring_status=censoring_status,
        )

    if physical_units_requested:
        return _fail("INELIGIBLE", "GYR_PHYSICAL_ANGULAR_VELOCITY_UNITS_PROHIBITED")
    if channel_excluded:
        return _fail("INVALID_SIGNAL", "GYR_CHANNEL_EXCLUDED_DEFECTIVE")
    if observed_dur <= 0.0:
        return _fail("RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW")

    sw = slice_segments_to_window(gyr_win_dig_segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    sp = slice_segments_to_window(gyr_pre60_dig_segments, fs_hz=fs_hz, window_start_s=pre60_start_s, window_end_s=pre60_end_s)
    cw = sum(int(a.size) for _, a in sw)
    cp = sum(int(a.size) for _, a in sp)
    if (cw / fs_hz) / max(1e-9, nominal_window_duration_s) < 0.80 or (cp / fs_hz) / 60.0 < 0.80:
        return _fail("INSUFFICIENT_COVERAGE", "GYR_PRE60_OR_TARGET_COVERAGE_LT_0.80", cw)

    w_arr = np.concatenate([a for _, a in sw])
    p_arr = np.concatenate([a for _, a in sp])
    vw = float(np.var(w_arr, ddof=1))
    vp = float(np.var(p_arr, ddof=1))
    if vp <= 1e-12:
        return _fail("INVALID_SIGNAL", "GYR_PRE60_ZERO_DIGITAL_VARIANCE", cw)

    return build_feature_result(
        feature_id=fid,
        feature_name=fname,
        feature_value=vw / vp,
        feature_unit=funit,
        eligibility_status="ELIGIBLE",
        valid_sample_count=cw,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_window_duration_s,
        source_modality="mov_gyr",
        source_channel=channel_name,
        device_group=dev,
        event_window=event_window,
        filter_provenance=fprov,
        qc_flags=flags,
        censoring_status=censoring_status,
        details={"var_window_dig2": vw, "var_pre60_dig2": vp, "deg_s_conversion_applied": False},
    )
