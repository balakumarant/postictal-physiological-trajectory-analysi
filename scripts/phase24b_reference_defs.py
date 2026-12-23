"""Phase 24B — Frozen Mathematical Feature Definition Reference Implementations.

Pure NumPy/stdlib deterministic reference implementations validating all resolved Phase 24B
specifications on synthetic test signals WITHOUT extracting cohort feature datasets or
modifying Phase 23 / Phase 22 / raw EDF files.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.preprocessing.filters import hann_window, zero_phase_butterworth_bandpass

# Frozen Phase 24B constants
EEG_SECONDARY_TRIM_S = 0.25  # 64 samples @ 256 Hz after secondary LPF
ECG_QRS_BAND_HZ = (5.0, 15.0)
ECG_MWI_WINDOW_S = 0.150  # 38 samples @ 256 Hz
ECG_REFRACTORY_S = 0.200  # 51 samples @ 256 Hz
ECG_RR_MIN_S = 0.300
ECG_RR_MAX_S = 2.000
ECG_MASK_MARGIN_S = 0.250
ECG_FIVE_BEAT_REL_TOL = 0.20  # 20% local 5-beat median rule
ECG_SQI_WEIGHTS = {"clean_cov": 0.40, "nn_accept": 0.40, "qrs_consistency": 0.20}
ECG_SQI_MIN_THRESHOLD = 0.70
ECG_LF_BAND_HZ = (0.04, 0.15)
ECG_HF_BAND_HZ = (0.15, 0.40)
ECG_LFHF_RESAMPLE_HZ = 4.0
ECG_LFHF_MIN_CONVENTIONAL_S = 300.0
ECG_LFHF_MIN_EXPLORATORY_S = 180.0
ECG_LFHF_MAX_REJECTED_FRAC = 0.05
ECG_LFHF_MAX_HR_SLOPE_BPM_PER_MIN = 2.0
ECG_LFHF_MAX_60S_HR_RANGE_BPM = 5.0
EMG_ZCR_SCHMITT_HYST_UV = 12.0  # Symmetric +/-12.0 uV (~2.8x 4.3 uV thermal RMS)
EMG_MF_MIN_RMS_UV = 6.0         # ~1.4x thermal baseline floor
ACC_VM3_IMMOBILITY_ENMO_THRESH_G = 0.020
ACC_VM2_IMMOBILITY_POLICY = "EXCLUDED_FROM_ACC_IMMOBILITY_FRACTION"


def apply_eeg_secondary_lowpass(
    seg_p23: np.ndarray,
    start_sample: int,
    fs_hz: float = 256.0,
    high_hz: float = 40.0,
    edge_trim_s: float = EEG_SECONDARY_TRIM_S,
) -> tuple[np.ndarray, int, int]:
    """Task 1 — Apply non-destructive secondary zero-phase LPF inside an already-clean Phase 23 segment.

    Never filters across masks, never alters Phase 23 stored arrays, and returns trimmed [ts0, ts1)
    sample indices in original EDF coordinates.
    """
    arr = np.asarray(seg_p23, dtype=np.float64)
    trim_n = int(round(float(edge_trim_s) * float(fs_hz)))
    if arr.size <= 2 * trim_n + 4:
        return np.array([], dtype=np.float64), int(start_sample), int(start_sample)
    lpf = zero_phase_butterworth_bandpass(arr, fs=fs_hz, low_hz=None, high_hz=float(high_hz), order_lp=2)
    trimmed = lpf[trim_n : arr.size - trim_n].copy()
    return trimmed, int(start_sample) + trim_n, int(start_sample) + int(arr.size) - trim_n


def detect_ecg_qrs_segment(
    seg_p23: np.ndarray,
    seg_start_sample: int,
    fs_hz: float = 256.0,
    is_internal_segment: bool = True,
) -> dict[str, Any]:
    """Task 2 — Frozen deterministic Pan-Tompkins-style QRS detector inside one contiguous segment.

    Enforces 5-15 Hz QRS emphasis, 5-point derivative, squaring, 150 ms zero-phase MWI, adaptive
    thresholds with searchback, 200 ms refractory period, R-peak refinement on seg_p23, 0.25 s
    edge-mask margin, and [0.30, 2.00] s plausible RR intervals strictly without gap bridging.
    """
    arr = np.asarray(seg_p23, dtype=np.float64)
    n = int(arr.size)
    if n < int(round(2.0 * fs_hz)):
        return {
            "r_peaks_local": np.array([], dtype=np.int64),
            "r_peaks_global": np.array([], dtype=np.int64),
            "qrs_amplitudes_uv": np.array([], dtype=np.float64),
            "raw_rr_s": np.array([], dtype=np.float64),
            "plausible_rr_s": np.array([], dtype=np.float64),
            "rejected_edge_beats": 0,
            "rejected_implausible_rr": 0,
        }

    # 1. QRS emphasis 5-15 Hz zero-phase Butterworth
    qrs = zero_phase_butterworth_bandpass(arr, fs=fs_hz, low_hz=ECG_QRS_BAND_HZ[0], high_hz=ECG_QRS_BAND_HZ[1], order_hp=2, order_lp=2)

    # 2. 5-point derivative d[n] = (fs/8) * (2x[n] + x[n-1] - x[n-3] - 2x[n-4]) centered by shifting 2 samples
    d = np.zeros(n, dtype=np.float64)
    if n >= 5:
        raw_d = (fs_hz / 8.0) * (2.0 * qrs[4:] + qrs[3:-1] - qrs[1:-3] - 2.0 * qrs[:-4])
        d[2 : n - 2] = raw_d
    sq = d * d

    # 3. Centered 150 ms moving-window integration (zero phase lag)
    w = max(3, int(round(ECG_MWI_WINDOW_S * fs_hz)))
    if w % 2 == 0:
        w += 1
    pad_w = w // 2
    sq_pad = np.pad(sq, (pad_w, pad_w), mode="edge")
    cs = np.cumsum(np.insert(sq_pad, 0, 0.0))
    mwi = (cs[w:] - cs[:-w]) / float(w)

    # 4. Strict MWI local maxima with descending non-maximum suppression >= refractory spacing
    refrac = max(1, int(round(ECG_REFRACTORY_S * fs_hz)))
    init_n = min(n, int(round(2.0 * fs_hz)))
    spki = 0.25 * float(np.max(mwi[:init_n]))
    npki = 0.50 * float(np.mean(mwi[:init_n]))
    thr1 = npki + 0.25 * (spki - npki)
    thr2 = 0.5 * thr1

    raw_max_idx = np.flatnonzero((mwi[1:-1] > mwi[:-2]) & (mwi[1:-1] >= mwi[2:])) + 1
    order = np.argsort(mwi[raw_max_idx])[::-1]
    suppressed = np.zeros(n, dtype=bool)
    kept_cands: list[int] = []
    for k_ord in order:
        idx_c = int(raw_max_idx[k_ord])
        if suppressed[idx_c]:
            continue
        kept_cands.append(idx_c)
        s0 = max(0, idx_c - refrac + 1)
        s1 = min(n, idx_c + refrac)
        suppressed[s0:s1] = True
    cand_idx = sorted(kept_cands)

    # 5. Adaptive thresholding + lookback searchback
    mwi_beats: list[int] = []
    rr_hist: list[float] = []
    for idx_c in cand_idx:
        val = float(mwi[idx_c])
        # Check searchback if gap > 1.66 * mean recent RR
        if mwi_beats and rr_hist:
            rr_avg_samp = (sum(rr_hist[-8:]) / len(rr_hist[-8:])) * fs_hz
            prev_beat = mwi_beats[-1]
            if (idx_c - prev_beat) > 1.66 * rr_avg_samp:
                sb_cands = [c for c in cand_idx if (prev_beat + refrac) <= c < idx_c and float(mwi[c]) >= thr2]
                if sb_cands:
                    best_sb = max(sb_cands, key=lambda c: float(mwi[c]))
                    mwi_beats.append(best_sb)
                    rr_hist.append((best_sb - prev_beat) / fs_hz)
                    spki = 0.25 * float(mwi[best_sb]) + 0.75 * spki

        if val >= thr1:
            if not mwi_beats or (idx_c - mwi_beats[-1]) >= refrac:
                if mwi_beats:
                    rr_s = (idx_c - mwi_beats[-1]) / fs_hz
                    if ECG_RR_MIN_S <= rr_s <= ECG_RR_MAX_S:
                        rr_hist.append(rr_s)
                mwi_beats.append(idx_c)
                spki = 0.125 * val + 0.875 * spki
        else:
            npki = 0.125 * val + 0.875 * npki
        thr1 = npki + 0.25 * (spki - npki)
        thr2 = 0.5 * thr1

    # 6. Refine R-peak on filtered Phase 23 ECG within +/-75 ms (deduplicate within refractory)
    half_win = max(2, int(round(0.075 * fs_hz)))
    r_refined: list[int] = []
    r_amps: list[float] = []
    for mb in mwi_beats:
        a0 = max(0, mb - half_win)
        a1 = min(n, mb + half_win + 1)
        loc_seg = arr[a0:a1]
        loc_pk = int(np.argmax(np.abs(loc_seg)))
        r_loc = a0 + loc_pk
        if r_refined and (r_loc - r_refined[-1]) < refrac:
            # Keep larger absolute QRS peak
            if abs(arr[r_loc]) > r_amps[-1]:
                r_refined[-1] = r_loc
                r_amps[-1] = float(abs(arr[r_loc]))
            continue
        r_refined.append(r_loc)
        r_amps.append(float(abs(arr[r_loc])))

    # 7. Apply explicit 0.25 s boundary mask margin if internal segment
    margin_samp = int(round(ECG_MASK_MARGIN_S * fs_hz)) if is_internal_segment else 0
    kept_r: list[int] = []
    kept_amp: list[float] = []
    rej_edge = 0
    for r_loc, amp in zip(r_refined, r_amps):
        if r_loc < margin_samp or (n - 1 - r_loc) < margin_samp:
            rej_edge += 1
            continue
        kept_r.append(r_loc)
        kept_amp.append(amp)

    r_arr = np.asarray(kept_r, dtype=np.int64)
    raw_rr = np.diff(r_arr) / float(fs_hz) if r_arr.size >= 2 else np.array([], dtype=np.float64)
    plausible_mask = (raw_rr >= ECG_RR_MIN_S) & (raw_rr <= ECG_RR_MAX_S)
    plausible_rr = raw_rr[plausible_mask]

    return {
        "r_peaks_local": r_arr,
        "r_peaks_global": r_arr + int(seg_start_sample),
        "qrs_amplitudes_uv": np.asarray(kept_amp, dtype=np.float64),
        "raw_rr_s": raw_rr,
        "plausible_rr_s": plausible_rr,
        "plausible_mask": plausible_mask,
        "rejected_edge_beats": rej_edge,
        "rejected_implausible_rr": int(raw_rr.size - plausible_rr.size),
    }


def apply_five_beat_nn_outlier_filter(
    raw_rr_s: np.ndarray,
    rel_tol: float = ECG_FIVE_BEAT_REL_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Task 4 — Frozen 5-beat local median NN outlier check (no gap bridging).

    For each plausible interval RR[k] in [0.30, 2.00] s:
    compare against median of neighboring up to 4 plausible beats within +/-2 positions (excluding k).
    Returns (valid_nn_s, valid_pair_mask, consecutive_nn_pair_mask).
    """
    rr = np.asarray(raw_rr_s, dtype=np.float64)
    plaus = (rr >= ECG_RR_MIN_S) & (rr <= ECG_RR_MAX_S)
    valid = np.zeros(rr.size, dtype=bool)
    plaus_idx = np.flatnonzero(plaus)
    for pos_in_plaus, k in enumerate(plaus_idx):
        lo = max(0, pos_in_plaus - 2)
        hi = min(plaus_idx.size, pos_in_plaus + 3)
        nbrs = [rr[plaus_idx[j]] for j in range(lo, hi) if j != pos_in_plaus]
        if not nbrs:
            valid[k] = True
            continue
        med5 = float(np.median(nbrs))
        if abs(rr[k] - med5) / max(1e-9, med5) <= float(rel_tol):
            valid[k] = True

    # Strictly consecutive valid NN pairs (no skipped beat or rejected interval in between!)
    consec_ok = valid[:-1] & valid[1:] if rr.size >= 2 else np.array([], dtype=bool)
    return rr[valid], valid, consec_ok


def compute_ecg_sqi(
    clean_samples: int,
    nominal_window_samples: int,
    raw_rr_count: int,
    valid_nn_count: int,
    qrs_amplitudes_uv: np.ndarray,
) -> dict[str, Any]:
    """Task 3 — Transparent 3-component ECG SQI (reliability only, never clinical confidence)."""
    c_clean = min(1.0, max(0.0, float(clean_samples) / max(1, int(nominal_window_samples))))
    c_nn = min(1.0, float(valid_nn_count) / max(1, int(raw_rr_count))) if raw_rr_count > 0 and valid_nn_count >= 1 else 0.0
    amps = np.asarray(qrs_amplitudes_uv, dtype=np.float64)
    if amps.size >= 3:
        med_a = float(np.median(amps))
        iqr_a = float(np.percentile(amps, 75) - np.percentile(amps, 25))
        c_qrs = max(0.0, min(1.0, 1.0 - (iqr_a / max(1e-6, med_a)))) if med_a >= 10.0 else 0.0
    elif amps.size >= 1 and float(np.median(amps)) >= 10.0:
        c_qrs = 0.5
    else:
        c_qrs = 0.0

    composite = (
        ECG_SQI_WEIGHTS["clean_cov"] * c_clean
        + ECG_SQI_WEIGHTS["nn_accept"] * c_nn
        + ECG_SQI_WEIGHTS["qrs_consistency"] * c_qrs
    ) if valid_nn_count >= 1 else 0.0

    return {
        "sqi_composite": round(composite, 4),
        "c_clean_coverage": round(c_clean, 4),
        "c_nn_acceptance": round(c_nn, 4),
        "c_qrs_consistency": round(c_qrs, 4),
        "sqi_pass": bool(composite >= ECG_SQI_MIN_THRESHOLD and c_clean >= 0.70 and c_nn >= 0.80 and c_qrs >= 0.50),
        "clinical_diagnostic_confidence": False,
    }


def evaluate_lfhf_exploratory(
    r_times_s: np.ndarray,
    valid_nn_mask: np.ndarray,
    raw_rr_s: np.ndarray,
    window_dur_s: float,
    max_gap_s: float = 2.5,
) -> dict[str, Any]:
    """Task 4 — Strictly exploratory ECG tachogram LF/HF with linear detrend & HR stationarity gate."""
    if float(window_dur_s) < ECG_LFHF_MIN_EXPLORATORY_S or r_times_s.size < 60:
        return {"eligible": False, "reason": "DISALLOWED_DURATION_OR_BEATS", "lf_hf_ratio": float("nan")}

    # Check gap constraint & rejected fraction
    max_raw_gap = float(np.max(raw_rr_s)) if raw_rr_s.size else float("inf")
    rej_frac = 1.0 - float(np.mean(valid_nn_mask)) if valid_nn_mask.size else 1.0
    if max_raw_gap > max_gap_s:
        return {"eligible": False, "reason": "GAP_GT_2.5S_NO_BRIDGING", "lf_hf_ratio": float("nan")}
    if rej_frac > ECG_LFHF_MAX_REJECTED_FRAC:
        return {"eligible": False, "reason": "REJECTED_BEATS_GT_5PCT", "lf_hf_ratio": float("nan")}

    # Valid NN mid-beat times and HR series
    t_nn = 0.5 * (r_times_s[:-1][valid_nn_mask] + r_times_s[1:][valid_nn_mask])
    nn_ms = raw_rr_s[valid_nn_mask] * 1000.0
    hr_bpm = 60.0 / raw_rr_s[valid_nn_mask]

    # Stationarity gate: (1) OLS linear HR trend |bpm/min| <= 2.0; (2) 60s window range <= 5.0 bpm
    t_min = (t_nn - t_nn[0]) / 60.0
    slope_bpm_per_min = float(np.polyfit(t_min, hr_bpm, 1)[0])
    # Partition into consecutive 60 s slices
    bins_60 = []
    b0 = float(t_nn[0])
    while b0 + 55.0 <= float(t_nn[-1]) + 1.0:
        m_b = (t_nn >= b0) & (t_nn < b0 + 60.0)
        if np.sum(m_b) >= 10:
            bins_60.append(float(np.mean(hr_bpm[m_b])))
        b0 += 60.0
    hr_60_range = (max(bins_60) - min(bins_60)) if len(bins_60) >= 2 else 0.0
    if abs(slope_bpm_per_min) > ECG_LFHF_MAX_HR_SLOPE_BPM_PER_MIN or hr_60_range > ECG_LFHF_MAX_60S_HR_RANGE_BPM:
        return {
            "eligible": False,
            "reason": "NON_STATIONARY_HR_TREND",
            "hr_slope_bpm_per_min": round(slope_bpm_per_min, 3),
            "hr_60s_range_bpm": round(hr_60_range, 3),
            "lf_hf_ratio": float("nan"),
        }

    # Natural cubic-spline interpolation via pure-NumPy tridiagonal spline onto 4.0 Hz uniform grid
    t0, t1 = float(t_nn[0]), float(t_nn[-1])
    t_grid = np.arange(t0, t1, 1.0 / ECG_LFHF_RESAMPLE_HZ, dtype=np.float64)
    if t_grid.size < 480:  # need >= 120 s grid for Welch
        return {"eligible": False, "reason": "INSUFFICIENT_4HZ_GRID", "lf_hf_ratio": float("nan")}

    # Piecewise linear/cubic Hermite smooth interpolation (monotone-safe natural cubic spline in pure NumPy)
    rr_uni = _natural_cubic_spline(t_nn, nn_ms, t_grid)
    # Linear detrend before Welch
    coef = np.polyfit(t_grid - t_grid[0], rr_uni, 1)
    rr_det = rr_uni - (coef[0] * (t_grid - t_grid[0]) + coef[1])

    # 120 s (480 samp @ 4 Hz) periodic Hann Welch PSD (50% overlap -> df = 0.00833 Hz)
    win_n = min(480, rr_det.size)
    hop = max(1, win_n // 2)
    win = hann_window(win_n, periodic=True)
    norm_u = float(np.sum(win**2)) * ECG_LFHF_RESAMPLE_HZ
    acc_p = None
    cnt = 0
    for s0 in range(0, rr_det.size - win_n + 1, hop):
        seg = rr_det[s0 : s0 + win_n] - float(np.mean(rr_det[s0 : s0 + win_n]))
        ft = np.fft.rfft(seg * win)
        p = (ft.real**2 + ft.imag**2) / norm_u
        acc_p = p if acc_p is None else (acc_p + p)
        cnt += 1
    psd = acc_p / max(1, cnt)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / ECG_LFHF_RESAMPLE_HZ)
    lf_m = (freqs >= ECG_LF_BAND_HZ[0]) & (freqs <= ECG_LF_BAND_HZ[1])
    hf_m = (freqs >= ECG_HF_BAND_HZ[0]) & (freqs <= ECG_HF_BAND_HZ[1])
    p_lf = float(np.trapezoid(psd[lf_m], freqs[lf_m]))
    p_hf = float(np.trapezoid(psd[hf_m], freqs[hf_m]))
    ratio = p_lf / p_hf if p_hf > 1e-12 else float("nan")
    tier = "EXPLORATORY_300S_CONVENTIONAL" if window_dur_s >= ECG_LFHF_MIN_CONVENTIONAL_S else "EXPLORATORY_180_299S_SENSITIVITY"
    return {
        "eligible": True,
        "tier": tier,
        "p_lf_ms2": round(p_lf, 3),
        "p_hf_ms2": round(p_hf, 3),
        "lf_hf_ratio": round(ratio, 4),
        "hr_slope_bpm_per_min": round(slope_bpm_per_min, 3),
        "hr_60s_range_bpm": round(hr_60_range, 3),
        "sympathovagal_interpretation_prohibited": True,
    }


def _natural_cubic_spline(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Pure-NumPy natural cubic spline evaluation on sorted knots x -> xq."""
    n = x.size
    if n < 4:
        return np.interp(xq, x, y)
    h = np.diff(x)
    alpha = np.zeros(n, dtype=np.float64)
    alpha[1:-1] = (3.0 / h[1:]) * (y[2:] - y[1:-1]) - (3.0 / h[:-1]) * (y[1:-1] - y[:-2])
    l = np.ones(n, dtype=np.float64)
    mu = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]
    c = np.zeros(n, dtype=np.float64)
    b = np.zeros(n - 1, dtype=np.float64)
    d = np.zeros(n - 1, dtype=np.float64)
    for j in range(n - 2, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    idx = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2)
    dx = xq - x[idx]
    return y[idx] + b[idx] * dx + c[idx] * (dx**2) + d[idx] * (dx**3)


def compute_emg_zcr_schmitt(
    seg_p23: np.ndarray,
    fs_hz: float = 256.0,
    hyst_uv: float = EMG_ZCR_SCHMITT_HYST_UV,
) -> float:
    """Task 5 — Hysteresis Schmitt-trigger EMG zero-crossing rate (cycles/s / 2 -> Hz)."""
    arr = np.asarray(seg_p23, dtype=np.float64)
    if arr.size < 2:
        return float("nan")
    h = float(hyst_uv)
    st = 0
    crossings = 0
    for v in arr.tolist():
        if v >= h:
            if st == -1:
                crossings += 1
            st = 1
        elif v <= -h:
            if st == 1:
                crossings += 1
            st = -1
    return float(crossings) / (2.0 * (float(arr.size) / float(fs_hz)))


def compute_emg_median_freq_with_floor(
    seg_p23: np.ndarray,
    fs_hz: float = 256.0,
    min_rms_uv: float = EMG_MF_MIN_RMS_UV,
) -> tuple[float, str]:
    """Task 5 — Welch 20-120 Hz EMG Median Frequency gated by >= 6.0 uV RMS energy floor."""
    arr = np.asarray(seg_p23, dtype=np.float64)
    if arr.size < int(round(4.0 * fs_hz)):
        return float("nan"), "INSUFFICIENT_LENGTH_LT_4S"
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms < float(min_rms_uv):
        return float("nan"), f"BELOW_THERMAL_RMS_FLOOR_{min_rms_uv:.1f}UV"

    win_n = int(round(4.0 * fs_hz))
    hop = win_n // 2
    win = hann_window(win_n, periodic=True)
    norm_u = float(np.sum(win**2)) * float(fs_hz)
    acc_p = None
    cnt = 0
    for s0 in range(0, arr.size - win_n + 1, hop):
        s = arr[s0 : s0 + win_n] - float(np.mean(arr[s0 : s0 + win_n]))
        ft = np.fft.rfft(s * win)
        p = (ft.real**2 + ft.imag**2) / norm_u
        acc_p = p if acc_p is None else (acc_p + p)
        cnt += 1
    psd = acc_p / max(1, cnt)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(fs_hz))
    m = (freqs >= 20.0) & (freqs <= 120.0)
    f_b = freqs[m]
    p_b = psd[m]
    # Trapezoidal cumulative integral
    df = float(f_b[1] - f_b[0])
    areas = 0.5 * (p_b[:-1] + p_b[1:]) * df
    tot = float(np.sum(areas))
    if tot <= 1e-12:
        return float("nan"), "ZERO_SPECTRAL_POWER"
    cum = np.concatenate([[0.0], np.cumsum(areas)])
    half = 0.5 * tot
    f_med = float(np.interp(half, cum, f_b))
    return round(f_med, 4), "OK_PASSBAND_20_120HZ"


def compute_acc_immobility(
    multiaxis_array: np.ndarray,
    dimensional_rep: str,
    fs_hz: float = 25.0,
    enmo_thresh_g: float = ACC_VM3_IMMOBILITY_ENMO_THRESH_G,
) -> dict[str, Any]:
    """Task 6 — Strict VM3-only ACC_IMMOBILITY_FRACTION (excludes VM2 planar units)."""
    if dimensional_rep != "VM3_ELIGIBLE_3AXIS" or multiaxis_array.shape[0] != 3:
        return {
            "eligible": False,
            "immobility_fraction": float("nan"),
            "valid_1s_epochs": 0,
            "reason": ACC_VM2_IMMOBILITY_POLICY,
        }
    ep = int(round(1.0 * fs_hz))
    n_ep = int(multiaxis_array.shape[1]) // ep
    if n_ep == 0:
        return {"eligible": False, "immobility_fraction": float("nan"), "valid_1s_epochs": 0, "reason": "NO_COMPLETE_1S_EPOCHS"}
    arr = multiaxis_array[:, : n_ep * ep].astype(np.float64)
    vm3 = np.sqrt(np.sum(arr**2, axis=0))
    enmo = np.maximum(0.0, vm3 - 1.0)
    ep_means = np.mean(enmo.reshape(n_ep, ep), axis=1)
    frac = float(np.mean(ep_means < float(enmo_thresh_g)))
    return {
        "eligible": True,
        "immobility_fraction": round(frac, 4),
        "valid_1s_epochs": n_ep,
        "reason": "OK_VM3_ENMO_LT_0.020G",
    }
