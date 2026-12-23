"""Phase 24C — Validated EEG Feature Extraction Module (12 FROZEN_READY features).

All computations operate strictly on contiguous clean segments without bridging masked gaps or
modifying Phase 23 arrays. Secondary 40 Hz (Hjorth/IQR) and 30 Hz (low-voltage/montage) zero-phase
Butterworth LPFs run non-destructively in memory with explicit 0.25 s boundary trimming.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.common import (
    FeatureResult,
    align_paired_segments,
    build_feature_result,
    compute_welch_psd_contiguous,
    slice_segments_to_window,
)
from src.preprocessing.filters import zero_phase_butterworth_bandpass

EEG_SECONDARY_TRIM_S = 0.25
EEG_FS_HZ = 256.0
VALID_EEG_MONTAGE_PAIRS = frozenset(
    {
        "BTEleft SD + BTEright SD",
        "BTEleft SD + CROSStop SD",
        "BTEright SD + CROSStop SD",
    }
)


def apply_eeg_secondary_lowpass(
    seg_p23: np.ndarray,
    start_sample: int,
    *,
    fs_hz: float = EEG_FS_HZ,
    high_hz: float = 40.0,
    edge_trim_s: float = EEG_SECONDARY_TRIM_S,
) -> tuple[np.ndarray, int, int]:
    """Apply non-destructive in-memory zero-phase LPF inside one contiguous Phase 23 EEG segment."""
    arr = np.asarray(seg_p23, dtype=np.float64)
    trim_n = int(round(float(edge_trim_s) * float(fs_hz)))
    if arr.size <= 2 * trim_n + 4 or not np.all(np.isfinite(arr)):
        return np.array([], dtype=np.float64), int(start_sample), int(start_sample)
    lpf = zero_phase_butterworth_bandpass(arr, fs=fs_hz, low_hz=None, high_hz=float(high_hz), order_lp=2)
    trimmed = lpf[trim_n : arr.size - trim_n].copy()
    return trimmed, int(start_sample) + trim_n, int(start_sample) + int(arr.size) - trim_n


def _filter_segments_secondary(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float,
    high_hz: float,
    min_block_s: float,
    edge_trim_s: float = EEG_SECONDARY_TRIM_S,
) -> list[tuple[int, np.ndarray]]:
    min_n = int(round(float(min_block_s) * float(fs_hz)))
    out: list[tuple[int, np.ndarray]] = []
    for s0, arr in segments:
        a = np.asarray(arr, dtype=np.float64)
        if a.size < min_n:
            continue
        y, ts0, _ = apply_eeg_secondary_lowpass(a, s0, fs_hz=fs_hz, high_hz=high_hz, edge_trim_s=edge_trim_s)
        if y.size >= 4:
            out.append((ts0, y))
    return out


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-order correlation with average-rank tie handling in pure NumPy."""
    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(v.size, dtype=np.float64)
        sv = v[order]
        i = 0
        while i < sv.size:
            j = i + 1
            while j < sv.size and sv[j] == sv[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")
    rx = _rank(x)
    ry = _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def extract_eeg_spectral_features(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = EEG_FS_HZ,
    channel_name: str,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
    win_s: float = 4.0,
    channel_excluded: bool = False,
) -> dict[str, FeatureResult]:
    """Compute the 6 FROZEN_READY EEG Welch spectral features (5 band ratios + spectral entropy)."""
    specs = [
        ("EEG_REL_DELTA", "Relative Delta Band Power (1.0-4.0 Hz) [Primary]", "dimensionless (0-1)", (1.0, 4.0), False),
        ("EEG_REL_SUBDELTA_05_1", "Exploratory Sub-Delta Band Power (0.5-1.0 Hz) [Attenuated HPF Skirt]", "dimensionless (0-1)", (0.5, 1.0), True),
        ("EEG_REL_THETA", "Relative Theta Band Power (4-8 Hz)", "dimensionless (0-1)", (4.0, 8.0), False),
        ("EEG_REL_ALPHA", "Relative Alpha Band Power (8-13 Hz)", "dimensionless (0-1)", (8.0, 13.0), False),
        ("EEG_REL_BETA", "Relative Beta Band Power (13-30 Hz)", "dimensionless (0-1)", (13.0, 30.0), False),
        ("EEG_SPECTRAL_ENTROPY", "Normalized EEG Spectral Entropy (0.5-30 Hz)", "dimensionless (0-1)", (0.5, 30.0), False),
    ]
    filter_prov = f"Phase23_0.5_45Hz | Welch_{win_s:.0f}s_Hann_periodic_50pct"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    total_samp = sum(int(a.size) for _, a in sliced)
    cov = (total_samp / fs_hz) / max(1e-9, nominal_window_duration_s)

    def _fail_all(status: str, reason: str) -> dict[str, FeatureResult]:
        return {
            fid: build_feature_result(
                feature_id=fid,
                feature_name=fname,
                feature_value=float("nan"),
                feature_unit=funit,
                eligibility_status=status,
                missing_reason=reason,
                valid_sample_count=total_samp,
                fs_hz=fs_hz,
                nominal_window_duration_s=nominal_window_duration_s,
                source_modality="eeg",
                source_channel=channel_name,
                device_group="SensorDot_EEG_SD",
                event_window=event_window,
                filter_provenance=filter_prov,
                notch_decision=notch_decision,
                qc_flags=tuple(qc_flags) + (("EEG_0.5HZ_HPF_ATTENUATION_CAVEAT_EXPLORATORY",) if is_subdelta else ()),
                censoring_status=censoring_status,
            )
            for fid, fname, funit, _, is_subdelta in specs
        }

    if channel_excluded:
        return _fail_all("INVALID_SIGNAL", "EEG_CHANNEL_EXCLUDED_BY_QC")
    if observed_dur <= 0.0:
        return _fail_all("RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW")
    if abs(float(win_s) - 8.0) < 1e-6 and float(nominal_window_duration_s) < 60.0:
        return _fail_all("INELIGIBLE", "DISALLOWED_8S_WELCH_IN_LT_60S_WINDOW")

    min_segs = 5 if (float(nominal_window_duration_s) <= 35.0 or event_window == "ictal") else 10
    if abs(float(win_s) - 8.0) < 1e-6:
        min_segs = max(4, min_segs // 2)

    freqs, psd, n_welch = compute_welch_psd_contiguous(
        sliced, fs_hz=fs_hz, win_s=win_s, overlap_frac=0.50, periodic=True
    )

    if cov < 0.70:
        return _fail_all("INSUFFICIENT_COVERAGE", f"EEG_CLEAN_COVERAGE_LT_0.70 ({cov:.3f})")
    if n_welch < min_segs:
        return _fail_all("INSUFFICIENT_DURATION", f"INSUFFICIENT_COMPLETE_{win_s:.0f}S_WELCH_SEGMENTS ({n_welch}<{min_segs})")

    m_tot = (freqs >= 0.5) & (freqs <= 30.0)
    p_tot = float(np.trapezoid(psd[m_tot], freqs[m_tot]))
    if p_tot <= 1e-18 or not math.isfinite(p_tot):
        return _fail_all("INVALID_SIGNAL", "ZERO_OR_NONFINITE_TOTAL_PSD_0.5_30HZ")

    # Normalized spectral entropy over [0.5, 30.0] Hz discrete Welch bins
    p_bins = psd[m_tot]
    pk = p_bins / max(1e-18, float(np.sum(p_bins)))
    nz = pk > 0.0
    spec_ent = float(-np.sum(pk[nz] * np.log2(pk[nz])) / math.log2(float(pk.size))) if pk.size >= 2 else float("nan")

    out: dict[str, FeatureResult] = {}
    for fid, fname, funit, (flo, fhi), is_subdelta in specs:
        flags = tuple(qc_flags) + (("EEG_0.5HZ_HPF_ATTENUATION_CAVEAT_EXPLORATORY",) if is_subdelta else ())
        if fid == "EEG_SPECTRAL_ENTROPY":
            val = spec_ent
            det = {"n_welch_segments": n_welch, "n_fft_bins": int(pk.size), "p_total_uv2": p_tot}
        else:
            m_b = (freqs >= flo) & (freqs <= fhi)
            p_b = float(np.trapezoid(psd[m_b], freqs[m_b]))
            val = p_b / p_tot
            det = {"n_welch_segments": n_welch, "band_power_uv2": p_b, "p_total_uv2": p_tot, "win_s": win_s}
        out[fid] = build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=val,
            feature_unit=funit,
            eligibility_status="ELIGIBLE",
            valid_sample_count=total_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=channel_name,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=filter_prov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
            details=det,
        )
    return out


def extract_eeg_hjorth_and_iqr_features(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = EEG_FS_HZ,
    channel_name: str,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
    channel_excluded: bool = False,
) -> dict[str, FeatureResult]:
    """Compute Hjorth Activity, Mobility, Complexity & Amplitude IQR after non-destructive 40 Hz LPF."""
    specs = [
        ("EEG_HJORTH_ACTIVITY", "Hjorth Activity (Signal Variance)", "uV^2"),
        ("EEG_HJORTH_MOBILITY", "Hjorth Mobility", "Hz-equivalent (s^-1)"),
        ("EEG_HJORTH_COMPLEXITY", "Hjorth Complexity", "dimensionless (>=1)"),
        ("EEG_AMP_IQR_UV", "Robust EEG Amplitude Spread (IQR & Median Abs)", "uV"),
    ]
    filter_prov = "Phase23_0.5_45Hz + InMemory_ZP_LPF_40.0Hz(order_lp=2) + 0.25s_trim"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    filtered = _filter_segments_secondary(sliced, fs_hz=fs_hz, high_hz=40.0, min_block_s=3.0, edge_trim_s=EEG_SECONDARY_TRIM_S)
    total_samp = sum(int(a.size) for _, a in filtered)
    valid_dur = total_samp / fs_hz
    cov = valid_dur / max(1e-9, nominal_window_duration_s)

    def _fail_all(status: str, reason: str) -> dict[str, FeatureResult]:
        return {
            fid: build_feature_result(
                feature_id=fid,
                feature_name=fname,
                feature_value=float("nan"),
                feature_unit=funit,
                eligibility_status=status,
                missing_reason=reason,
                valid_sample_count=total_samp,
                fs_hz=fs_hz,
                nominal_window_duration_s=nominal_window_duration_s,
                source_modality="eeg",
                source_channel=channel_name,
                device_group="SensorDot_EEG_SD",
                event_window=event_window,
                filter_provenance=filter_prov,
                notch_decision=notch_decision,
                qc_flags=qc_flags,
                censoring_status=censoring_status,
            )
            for fid, fname, funit in specs
        }

    if channel_excluded:
        return _fail_all("INVALID_SIGNAL", "EEG_CHANNEL_EXCLUDED_BY_QC")
    if observed_dur <= 0.0:
        return _fail_all("RIGHT_CENSORED", "UNOBSERVED_RIGHT_CENSORED_WINDOW")
    if cov < 0.70:
        return _fail_all("INSUFFICIENT_COVERAGE", f"EEG_40HZ_CLEAN_COVERAGE_LT_0.70 ({cov:.3f})")
    if valid_dur < 15.0:
        return _fail_all("INSUFFICIENT_DURATION", f"EEG_40HZ_CLEAN_DURATION_LT_15S ({valid_dur:.2f}s)")

    all_x = np.concatenate([a for _, a in filtered])
    # First & second derivatives strictly within contiguous blocks (NO bridging across gaps!)
    dx_blocks = [np.diff(a) * fs_hz for _, a in filtered if a.size >= 2]
    ddx_blocks = [np.diff(a, n=2) * (fs_hz**2) for _, a in filtered if a.size >= 3]
    if not dx_blocks or not ddx_blocks:
        return _fail_all("INSUFFICIENT_DURATION", "INSUFFICIENT_CONTIGUOUS_SAMPLES_FOR_DERIVATIVES")

    all_dx = np.concatenate(dx_blocks)
    all_ddx = np.concatenate(ddx_blocks)

    activity = float(np.var(all_x, ddof=1)) if all_x.size >= 2 else 0.0
    var_dx = float(np.var(all_dx, ddof=1)) if all_dx.size >= 2 else 0.0
    var_ddx = float(np.var(all_ddx, ddof=1)) if all_ddx.size >= 2 else 0.0

    iqr_uv = float(np.percentile(all_x, 75) - np.percentile(all_x, 25))
    med_abs_uv = float(np.median(np.abs(all_x)))

    if activity <= 1e-18 or var_dx <= 1e-18:
        return _fail_all("INVALID_SIGNAL", "FLAT_OR_ZERO_VARIANCE_EEG_SIGNAL")

    mobility = math.sqrt(var_dx / activity)
    mob_dx = math.sqrt(var_ddx / var_dx)
    complexity = mob_dx / mobility if mobility > 1e-18 else float("nan")

    values = {
        "EEG_HJORTH_ACTIVITY": (activity, {"n_blocks": len(filtered)}),
        "EEG_HJORTH_MOBILITY": (mobility, {"n_blocks": len(filtered)}),
        "EEG_HJORTH_COMPLEXITY": (complexity, {"n_blocks": len(filtered)}),
        "EEG_AMP_IQR_UV": (iqr_uv, {"median_abs_uv": med_abs_uv, "n_blocks": len(filtered)}),
    }
    return {
        fid: build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=values[fid][0],
            feature_unit=funit,
            eligibility_status="ELIGIBLE",
            valid_sample_count=total_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=channel_name,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=filter_prov,
            notch_decision=notch_decision,
            qc_flags=qc_flags,
            censoring_status=censoring_status,
            details=values[fid][1],
        )
        for fid, fname, funit in specs
    }


def extract_eeg_low_volt_indicator(
    segments_ch1: list[tuple[int, np.ndarray]],
    segments_ch2: list[tuple[int, np.ndarray]] | None,
    *,
    fs_hz: float = EEG_FS_HZ,
    montage_label: str,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """Compute exploratory <10 uV wearable low-voltage EEG fraction over complete 1 s epochs (30 Hz LPF).

    NEVER establishes confirmed PGES (requires full 10-20 montage).
    """
    fid = "EEG_LOW_VOLT_PGES_PROXY"
    fname = "Exploratory Wearable Low-Voltage EEG Fraction (<10 uV Peak-to-Peak) [Non-PGES Indicator]"
    funit = "fraction (0-1)"
    fprov = "Phase23_0.5_45Hz + InMemory_ZP_LPF_30.0Hz(order_lp=2) + 0.25s_trim"
    flags = tuple(qc_flags) + ("NON_PGES_WEARABLE_BTE_INDICATOR_ONLY", f"MONTAGE_{montage_label}")
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))

    w1 = _filter_segments_secondary(
        slice_segments_to_window(segments_ch1, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s),
        fs_hz=fs_hz,
        high_hz=30.0,
        min_block_s=5.0,
    )
    if segments_ch2 is not None:
        w2 = _filter_segments_secondary(
            slice_segments_to_window(segments_ch2, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s),
            fs_hz=fs_hz,
            high_hz=30.0,
            min_block_s=5.0,
        )
        joint = align_paired_segments(w1, w2)
    else:
        joint = [(s0, a, None) for s0, a in w1]

    ep_n = int(round(1.0 * fs_hz))
    low_count = 0
    tot_epochs = 0
    tot_samp = 0
    for _, a, b in joint:
        n_ep = int(a.size) // ep_n
        if n_ep == 0:
            continue
        tot_samp += n_ep * ep_n
        a_ep = a[: n_ep * ep_n].reshape(n_ep, ep_n)
        p2p_a = np.max(a_ep, axis=1) - np.min(a_ep, axis=1)
        if b is not None:
            b_ep = b[: n_ep * ep_n].reshape(n_ep, ep_n)
            p2p_b = np.max(b_ep, axis=1) - np.min(b_ep, axis=1)
            hit = (p2p_a < 10.0) & (p2p_b < 10.0)
        else:
            hit = p2p_a < 10.0
        low_count += int(np.sum(hit))
        tot_epochs += n_ep

    cov = (tot_samp / fs_hz) / max(1e-9, nominal_window_duration_s)
    if observed_dur <= 0.0:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="RIGHT_CENSORED",
            missing_reason="UNOBSERVED_RIGHT_CENSORED_WINDOW",
            valid_sample_count=0,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_label,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )
    if event_window == "ictal":
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="INELIGIBLE",
            missing_reason="DISALLOWED_DURING_ICTAL_WINDOW",
            valid_sample_count=tot_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_label,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )
    if cov < 0.75 or tot_epochs == 0:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="INSUFFICIENT_COVERAGE",
            missing_reason=f"SIMULTANEOUS_1S_EPOCH_COVERAGE_LT_0.75 ({cov:.3f})",
            valid_sample_count=tot_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_label,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )

    frac = float(low_count) / float(tot_epochs)
    return build_feature_result(
        feature_id=fid,
        feature_name=fname,
        feature_value=frac,
        feature_unit=funit,
        eligibility_status="ELIGIBLE",
        valid_sample_count=tot_samp,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_window_duration_s,
        source_modality="eeg",
        source_channel=montage_label,
        device_group="SensorDot_EEG_SD",
        event_window=event_window,
        filter_provenance=fprov,
        notch_decision=notch_decision,
        qc_flags=flags,
        censoring_status=censoring_status,
        details={"low_volt_epochs_lt_10uv": low_count, "total_1s_epochs": tot_epochs, "confirmed_pges": False},
    )


def extract_eeg_montage_interch_ratio(
    segments_ch1: list[tuple[int, np.ndarray]],
    segments_ch2: list[tuple[int, np.ndarray]] | None,
    *,
    fs_hz: float = EEG_FS_HZ,
    montage_pair: str,
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
) -> FeatureResult:
    """Compute montage-stratified log(Var(ch1)/Var(ch2)) and 1 s RMS envelope correlations (30 Hz LPF)."""
    fid = "EEG_MONTAGE_INTERCH_RATIO"
    fname = "Inter-Channel Log-Power Asymmetry & Envelope Correlation"
    funit = "dimensionless / correlation"
    fprov = "Phase23_0.5_45Hz + InMemory_ZP_LPF_30.0Hz(order_lp=2) + 0.25s_trim"
    flags = tuple(qc_flags) + (f"MONTAGE_STRATUM_{montage_pair}",)
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))

    if segments_ch2 is None or montage_pair not in VALID_EEG_MONTAGE_PAIRS:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="MISSING_CHANNEL" if segments_ch2 is None else "INELIGIBLE",
            missing_reason="SECOND_EEG_CHANNEL_MISSING" if segments_ch2 is None else f"UNRECOGNIZED_MONTAGE_PAIR ({montage_pair})",
            valid_sample_count=0,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_pair,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )

    if observed_dur <= 0.0:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="RIGHT_CENSORED",
            missing_reason="UNOBSERVED_RIGHT_CENSORED_WINDOW",
            valid_sample_count=0,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_pair,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )

    w1 = _filter_segments_secondary(
        slice_segments_to_window(segments_ch1, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s),
        fs_hz=fs_hz,
        high_hz=30.0,
        min_block_s=5.0,
    )
    w2 = _filter_segments_secondary(
        slice_segments_to_window(segments_ch2, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s),
        fs_hz=fs_hz,
        high_hz=30.0,
        min_block_s=5.0,
    )
    joint = align_paired_segments(w1, w2)
    tot_samp = sum(int(a.size) for _, a, _ in joint)
    cov = (tot_samp / fs_hz) / max(1e-9, nominal_window_duration_s)

    if cov < 0.75 or tot_samp < int(round(fs_hz * 3.0)):
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="INSUFFICIENT_COVERAGE",
            missing_reason=f"PAIRED_EEG_COVERAGE_LT_0.75 ({cov:.3f})",
            valid_sample_count=tot_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_pair,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )

    a_all = np.concatenate([a for _, a, _ in joint])
    b_all = np.concatenate([b for _, _, b in joint])
    var1 = float(np.var(a_all, ddof=1))
    var2 = float(np.var(b_all, ddof=1))
    if var1 <= 1e-18 or var2 <= 1e-18:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=float("nan"),
            feature_unit=funit,
            eligibility_status="INVALID_SIGNAL",
            missing_reason="ZERO_VARIANCE_IN_PAIRED_EEG_CHANNEL",
            valid_sample_count=tot_samp,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="eeg",
            source_channel=montage_pair,
            device_group="SensorDot_EEG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=flags,
            censoring_status=censoring_status,
        )

    ep_n = int(round(1.0 * fs_hz))
    env1_list, env2_list = [], []
    for _, a, b in joint:
        n_ep = int(a.size) // ep_n
        if n_ep > 0:
            env1_list.append(np.sqrt(np.mean(a[: n_ep * ep_n].reshape(n_ep, ep_n) ** 2, axis=1)))
            env2_list.append(np.sqrt(np.mean(b[: n_ep * ep_n].reshape(n_ep, ep_n) ** 2, axis=1)))
    e1 = np.concatenate(env1_list)
    e2 = np.concatenate(env2_list)
    pearson_r = float(np.corrcoef(e1, e2)[0, 1]) if e1.size >= 3 and np.std(e1) > 1e-12 and np.std(e2) > 1e-12 else float("nan")
    spearman_r = _spearman_corr(e1, e2)

    return build_feature_result(
        feature_id=fid,
        feature_name=fname,
        feature_value=math.log(var1 / var2),
        feature_unit=funit,
        eligibility_status="ELIGIBLE",
        valid_sample_count=tot_samp,
        fs_hz=fs_hz,
        nominal_window_duration_s=nominal_window_duration_s,
        source_modality="eeg",
        source_channel=montage_pair,
        device_group="SensorDot_EEG_SD",
        event_window=event_window,
        filter_provenance=fprov,
        notch_decision=notch_decision,
        qc_flags=flags,
        censoring_status=censoring_status,
        details={
            "montage_pair": montage_pair,
            "var_ch1_uv2": var1,
            "var_ch2_uv2": var2,
            "envelope_pearson_r": pearson_r,
            "envelope_spearman_r": spearman_r,
            "n_1s_epochs": int(e1.size),
        },
    )
