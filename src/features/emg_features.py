"""Phase 24C — Validated EMG Feature Extraction Module (8 FROZEN_READY features).

All computations operate strictly inside Phase 23 mask-first 20-120 Hz bandpass contiguous
blocks (>= 3.0 s raw / 0.5 s trimmed per end) without cross-gap bridging or zero-filling.
Uses symmetric +/-12.0 uV Schmitt hysteresis for EMG_ZCR_HZ and >= 6.0 uV RMS gating for
EMG_MEDIAN_FREQ_HZ.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.common import (
    FeatureResult,
    build_feature_result,
    compute_welch_psd_contiguous,
    slice_segments_to_window,
)

EMG_FS_HZ = 256.0
EMG_ZCR_SCHMITT_HYST_UV = 12.0
EMG_MF_MIN_RMS_UV = 6.0


def compute_emg_zcr_schmitt(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = EMG_FS_HZ,
    hyst_uv: float = EMG_ZCR_SCHMITT_HYST_UV,
) -> float:
    """Compute symmetric +/-12.0 uV Schmitt-trigger ZCR (Hz) strictly within contiguous clean blocks."""
    h = float(hyst_uv)
    total_crossings = 0
    total_samples = 0
    for _, seg in segments:
        arr = np.asarray(seg, dtype=np.float64)
        if arr.size < 2 or not np.all(np.isfinite(arr)):
            continue
        total_samples += int(arr.size)
        st = 0
        for v in arr.tolist():
            if v >= h:
                if st == -1:
                    total_crossings += 1
                st = 1
            elif v <= -h:
                if st == 1:
                    total_crossings += 1
                st = -1
    if total_samples < 2:
        return float("nan")
    return float(total_crossings) / (2.0 * (float(total_samples) / float(fs_hz)))


def _compute_welch_median_freq(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = EMG_FS_HZ,
    min_rms_uv: float = EMG_MF_MIN_RMS_UV,
) -> tuple[float, str, float]:
    """Compute Welch 20-120 Hz median frequency gated by >= 6.0 uV thermal RMS floor."""
    valid_segs = [
        (s0, np.asarray(a, dtype=np.float64))
        for s0, a in segments
        if np.asarray(a).size >= int(round(4.0 * fs_hz)) and np.all(np.isfinite(a))
    ]
    if not valid_segs:
        return float("nan"), "INSUFFICIENT_CONTIGUOUS_4S_SEGMENTS", float("nan")

    all_x = np.concatenate([a for _, a in valid_segs])
    rms_uv = float(np.sqrt(np.mean(all_x**2)))
    if rms_uv < float(min_rms_uv):
        return float("nan"), f"BELOW_THERMAL_RMS_FLOOR_{min_rms_uv:.1f}UV", rms_uv

    freqs, psd, n_welch = compute_welch_psd_contiguous(
        valid_segs, fs_hz=fs_hz, win_s=4.0, overlap_frac=0.50, periodic=True
    )
    if n_welch == 0:
        return float("nan"), "INSUFFICIENT_WELCH_SEGMENTS", rms_uv

    m = (freqs >= 20.0) & (freqs <= 120.0)
    f_b = freqs[m]
    p_b = psd[m]
    df = float(f_b[1] - f_b[0])
    areas = 0.5 * (p_b[:-1] + p_b[1:]) * df
    tot = float(np.sum(areas))
    if tot <= 1e-12 or not math.isfinite(tot):
        return float("nan"), "ZERO_SPECTRAL_POWER", rms_uv
    cum = np.concatenate([[0.0], np.cumsum(areas)])
    f_med = float(np.interp(0.5 * tot, cum, f_b))
    return f_med, "OK_PASSBAND_20_120HZ", rms_uv


def compute_rail_overlap_samples(
    rail_intervals: list[tuple[int, int]] | None,
    *,
    fs_hz: float,
    window_start_s: float,
    window_end_s: float,
) -> int:
    """Count exact samples overlapping Phase 20 HW_RAIL_SATURATION intervals in [window_start_s, window_end_s)."""
    if not rail_intervals:
        return 0
    w0 = int(round(float(window_start_s) * float(fs_hz)))
    w1 = int(round(float(window_end_s) * float(fs_hz)))
    if w1 <= w0:
        return 0
    ov = 0
    for r0, r1 in rail_intervals:
        a = max(int(r0), w0)
        b = min(int(r1), w1)
        if b > a:
            ov += b - a
    return ov


def extract_emg_features(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = EMG_FS_HZ,
    channel_name: str = "EMG SD",
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
    rail_intervals: list[tuple[int, int]] | None = None,
    channel_absent: bool = False,
    channel_excluded: bool = False,
) -> dict[str, FeatureResult]:
    """Compute all 8 FROZEN_READY EMG features strictly on non-rail contiguous blocks."""
    specs = [
        ("EMG_RMS_AMP_UV", "Surface EMG Root Mean Square Amplitude", "uV"),
        ("EMG_MEDIAN_ABS_UV", "Robust Median Absolute sEMG Amplitude", "uV"),
        ("EMG_VAR_UV2", "Surface EMG Signal Variance", "uV^2"),
        ("EMG_IEMG_RATE_UV_S", "Time-Normalized Integrated EMG (MAV / IEMG Rate)", "uV (or uV*s per s)"),
        ("EMG_WAVEFORM_LENGTH_RATE", "sEMG Waveform Length Rate (WL/s)", "uV / s"),
        ("EMG_ZCR_HZ", "sEMG Zero-Crossing Rate (ZCR)", "Hz"),
        ("EMG_MEDIAN_FREQ_HZ", "sEMG Power Spectrum Median Frequency (f_med)", "Hz"),
        ("EMG_RAIL_SATURATION_FRACTION", "sEMG Rail Saturation & Mask Fraction", "fraction (0-1)"),
    ]
    fprov = "Phase23_20_120Hz_mask_first_cond_50_100Hz_notch_0.5s_trim | Schmitt_12uV | MF_RMS>=6uV"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    clean_samples = sum(int(a.size) for _, a in sliced)
    clean_dur = clean_samples / fs_hz
    cov = clean_dur / max(1e-9, nominal_window_duration_s)

    rail_samp = compute_rail_overlap_samples(
        rail_intervals, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s
    )
    expected_obs_samp = max(0, int(round(observed_dur * fs_hz)))

    def _mk(fid: str, fname: str, funit: str, val: float, status: str, reason: str, samp_cnt: int | None = None, flags_extra: tuple[str, ...] = (), det: dict[str, Any] | None = None) -> FeatureResult:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=val,
            feature_unit=funit,
            eligibility_status=status,
            missing_reason=reason,
            valid_sample_count=clean_samples if samp_cnt is None else samp_cnt,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="emg",
            source_channel=channel_name,
            device_group="SensorDot_ECGEMG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=tuple(qc_flags) + tuple(flags_extra),
            censoring_status=censoring_status,
            details=det,
        )

    out: dict[str, FeatureResult] = {}

    # 8. EMG_RAIL_SATURATION_FRACTION (reported even during heavy clipping whenever observed samples > 0)
    if channel_absent:
        out["EMG_RAIL_SATURATION_FRACTION"] = _mk(specs[7][0], specs[7][1], specs[7][2], float("nan"), "MISSING_CHANNEL", "EMG_CHANNEL_ABSENT", samp_cnt=0)
    elif observed_dur <= 0.0 or expected_obs_samp == 0:
        out["EMG_RAIL_SATURATION_FRACTION"] = _mk(specs[7][0], specs[7][1], specs[7][2], float("nan"), "RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW", samp_cnt=0)
    else:
        rail_frac = min(1.0, float(rail_samp) / float(expected_obs_samp))
        out["EMG_RAIL_SATURATION_FRACTION"] = _mk(
            specs[7][0], specs[7][1], specs[7][2], rail_frac, "ELIGIBLE", "",
            samp_cnt=expected_obs_samp,
            det={"rail_masked_samples": rail_samp, "expected_observed_samples": expected_obs_samp},
        )

    # Check common channel / duration eligibility for the remaining 7 EMG signal features
    if channel_absent or channel_excluded or observed_dur <= 0.0:
        st = "MISSING_CHANNEL" if channel_absent else ("INVALID_SIGNAL" if channel_excluded else "RIGHT_CENSORED")
        rsn = "EMG_CHANNEL_ABSENT" if channel_absent else ("EMG_CHANNEL_EXCLUDED_BY_QC" if channel_excluded else "UNOBSERVED_RIGHT_CENSORED_WINDOW")
        for fid, fn, fu in specs[:7]:
            out[fid] = _mk(fid, fn, fu, float("nan"), st, rsn)
        return out

    # Amplitude & WL/ZCR time-domain features require >= 60% clean coverage AND >= 10.0 s clean duration
    amp_ok = (cov >= 0.60) and (clean_dur >= 10.0)
    if not amp_ok:
        st = "INSUFFICIENT_COVERAGE" if cov < 0.60 else "INSUFFICIENT_DURATION"
        rsn = f"EMG_CLEAN_COVERAGE_LT_0.60 ({cov:.3f})" if cov < 0.60 else f"EMG_CLEAN_DURATION_LT_10S ({clean_dur:.2f}s)"
        for fid, fn, fu in specs[:6]:
            out[fid] = _mk(fid, fn, fu, float("nan"), st, rsn)
    else:
        nonempty = [(s0, a) for s0, a in sliced if a.size >= 2 and np.all(np.isfinite(a))]
        if not nonempty:
            for fid, fn, fu in specs[:6]:
                out[fid] = _mk(fid, fn, fu, float("nan"), "INVALID_SIGNAL", "NO_FINITE_EMG_SEGMENTS")
        else:
            all_x = np.concatenate([a for _, a in nonempty])
            rms_val = float(np.sqrt(np.mean(all_x**2)))
            mav_med_val = float(np.median(np.abs(all_x)))
            var_val = float(np.var(all_x, ddof=1))
            iemg_rate_val = float(np.mean(np.abs(all_x)))  # equals sum(|x|)/fs / T_clean_s

            # Strict >= 2.0 s contiguous blocks for WL and ZCR (no differencing across masked gaps!)
            cont_2s = [(s0, a) for s0, a in nonempty if a.size >= int(round(2.0 * fs_hz))]
            if cont_2s:
                t_2s = sum(int(a.size) for _, a in cont_2s) / fs_hz
                wl_sum = sum(float(np.sum(np.abs(np.diff(a)))) for _, a in cont_2s)
                wl_rate = wl_sum / t_2s
                zcr_hz = compute_emg_zcr_schmitt(cont_2s, fs_hz=fs_hz, hyst_uv=EMG_ZCR_SCHMITT_HYST_UV)
            else:
                wl_rate, zcr_hz = float("nan"), float("nan")

            out["EMG_RMS_AMP_UV"] = _mk(specs[0][0], specs[0][1], specs[0][2], rms_val, "ELIGIBLE", "")
            out["EMG_MEDIAN_ABS_UV"] = _mk(specs[1][0], specs[1][1], specs[1][2], mav_med_val, "ELIGIBLE", "")
            out["EMG_VAR_UV2"] = _mk(specs[2][0], specs[2][1], specs[2][2], var_val, "ELIGIBLE", "")
            out["EMG_IEMG_RATE_UV_S"] = _mk(
                specs[3][0], specs[3][1], specs[3][2], iemg_rate_val, "ELIGIBLE", "",
                det={"cumulative_iemg_uv_s": iemg_rate_val * clean_dur},
            )
            if cont_2s and math.isfinite(wl_rate):
                out["EMG_WAVEFORM_LENGTH_RATE"] = _mk(specs[4][0], specs[4][1], specs[4][2], wl_rate, "ELIGIBLE", "")
            else:
                out["EMG_WAVEFORM_LENGTH_RATE"] = _mk(specs[4][0], specs[4][1], specs[4][2], float("nan"), "INSUFFICIENT_DURATION", "NO_CONTIGUOUS_2S_EMG_BLOCKS")
            if cont_2s and math.isfinite(zcr_hz):
                out["EMG_ZCR_HZ"] = _mk(
                    specs[5][0], specs[5][1], specs[5][2], zcr_hz, "ELIGIBLE", "",
                    det={"schmitt_hyst_uv": EMG_ZCR_SCHMITT_HYST_UV},
                )
            else:
                out["EMG_ZCR_HZ"] = _mk(specs[5][0], specs[5][1], specs[5][2], float("nan"), "INSUFFICIENT_DURATION", "NO_CONTIGUOUS_2S_EMG_BLOCKS")

    # 7. EMG_MEDIAN_FREQ_HZ (>= 70% clean, >= 10.0 s clean, >= 4.0 s contiguous Welch block, RMS >= 6.0 uV floor)
    mf_flags = ("EMG_256HZ_NYQUIST_128HZ_TRUNCATION_CAVEAT",)
    if cov < 0.70:
        out["EMG_MEDIAN_FREQ_HZ"] = _mk(specs[6][0], specs[6][1], specs[6][2], float("nan"), "INSUFFICIENT_COVERAGE", f"EMG_MF_COVERAGE_LT_0.70 ({cov:.3f})", flags_extra=mf_flags)
    elif clean_dur < 10.0:
        out["EMG_MEDIAN_FREQ_HZ"] = _mk(specs[6][0], specs[6][1], specs[6][2], float("nan"), "INSUFFICIENT_DURATION", f"EMG_MF_DURATION_LT_10S ({clean_dur:.2f}s)", flags_extra=mf_flags)
    else:
        f_med, mf_status, rms_4s = _compute_welch_median_freq(sliced, fs_hz=fs_hz, min_rms_uv=EMG_MF_MIN_RMS_UV)
        if mf_status == "OK_PASSBAND_20_120HZ":
            out["EMG_MEDIAN_FREQ_HZ"] = _mk(
                specs[6][0], specs[6][1], specs[6][2], f_med, "ELIGIBLE", "",
                flags_extra=mf_flags, det={"rms_uv": rms_4s, "floor_uv": EMG_MF_MIN_RMS_UV},
            )
        elif mf_status.startswith("BELOW_THERMAL_RMS_FLOOR"):
            out["EMG_MEDIAN_FREQ_HZ"] = _mk(
                specs[6][0], specs[6][1], specs[6][2], float("nan"), "BELOW_NOISE_FLOOR", mf_status,
                flags_extra=mf_flags, det={"rms_uv": rms_4s, "floor_uv": EMG_MF_MIN_RMS_UV},
            )
        else:
            out["EMG_MEDIAN_FREQ_HZ"] = _mk(
                specs[6][0], specs[6][1], specs[6][2], float("nan"), "INSUFFICIENT_DURATION", mf_status,
                flags_extra=mf_flags,
            )

    return out
