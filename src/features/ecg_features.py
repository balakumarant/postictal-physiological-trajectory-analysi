"""Phase 24C — Validated ECG Feature Extraction Module (6 FROZEN_READY features).

Implements verbatim the frozen Phase 24B deterministic Pan-Tompkins-style QRS detector,
5-beat 20% local median NN outlier filter without gap bridging, 0.25 s boundary mask exclusion,
3-component beat-reliability SQI, RMSSD, SDNN (>=120 s only), and stationarity-gated
exploratory LF/HF ratio (>=180 s only, 300 s conventional vs 180-299 s sensitivity).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.common import FeatureResult, build_feature_result, slice_segments_to_window
from src.preprocessing.filters import hann_window, zero_phase_butterworth_bandpass

ECG_FS_HZ = 256.0
ECG_QRS_BAND_HZ = (5.0, 15.0)
ECG_MWI_WINDOW_S = 0.150
ECG_REFRACTORY_S = 0.200
ECG_RR_MIN_S = 0.300
ECG_RR_MAX_S = 2.000
ECG_MASK_MARGIN_S = 0.250
ECG_FIVE_BEAT_REL_TOL = 0.20
ECG_SQI_WEIGHTS = {"clean_cov": 0.40, "nn_accept": 0.40, "qrs_consistency": 0.20}
ECG_SQI_MIN_THRESHOLD = 0.70
ECG_LF_BAND_HZ = (0.04, 0.15)
ECG_HF_BAND_HZ = (0.15, 0.40)
ECG_LFHF_RESAMPLE_HZ = 4.0
ECG_LFHF_MIN_CONVENTIONAL_S = 300.0
ECG_LFHF_MIN_EXPLORATORY_S = 180.0
ECG_LFHF_MAX_GAP_S = 2.5
ECG_LFHF_MAX_REJECTED_FRAC = 0.05
ECG_LFHF_MAX_HR_SLOPE_BPM_PER_MIN = 2.0
ECG_LFHF_MAX_60S_HR_RANGE_BPM = 5.0


def detect_ecg_qrs_segment(
    seg_p23: np.ndarray,
    seg_start_sample: int,
    *,
    fs_hz: float = ECG_FS_HZ,
    is_internal_segment: bool = True,
) -> dict[str, Any]:
    """Frozen Phase 24B Pan-Tompkins-style QRS detector inside one contiguous Phase 23 segment."""
    arr = np.asarray(seg_p23, dtype=np.float64)
    n = int(arr.size)
    if n < int(round(2.0 * fs_hz)) or not np.all(np.isfinite(arr)):
        return {
            "r_peaks_local": np.array([], dtype=np.int64),
            "r_peaks_global": np.array([], dtype=np.int64),
            "qrs_amplitudes_uv": np.array([], dtype=np.float64),
            "raw_rr_s": np.array([], dtype=np.float64),
            "plausible_rr_s": np.array([], dtype=np.float64),
            "plausible_mask": np.array([], dtype=bool),
            "rejected_edge_beats": 0,
            "rejected_implausible_rr": 0,
        }

    qrs = zero_phase_butterworth_bandpass(arr, fs=fs_hz, low_hz=ECG_QRS_BAND_HZ[0], high_hz=ECG_QRS_BAND_HZ[1], order_hp=2, order_lp=2)
    d = np.zeros(n, dtype=np.float64)
    if n >= 5:
        d[2 : n - 2] = (fs_hz / 8.0) * (2.0 * qrs[4:] + qrs[3:-1] - qrs[1:-3] - 2.0 * qrs[:-4])
    sq = d * d

    w = max(3, int(round(ECG_MWI_WINDOW_S * fs_hz)))
    if w % 2 == 0:
        w += 1
    pad_w = w // 2
    sq_pad = np.pad(sq, (pad_w, pad_w), mode="edge")
    cs = np.cumsum(np.insert(sq_pad, 0, 0.0))
    mwi = (cs[w:] - cs[:-w]) / float(w)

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
        suppressed[max(0, idx_c - refrac + 1) : min(n, idx_c + refrac)] = True
    cand_idx = sorted(kept_cands)

    mwi_beats: list[int] = []
    rr_hist: list[float] = []
    for idx_c in cand_idx:
        val = float(mwi[idx_c])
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

    half_win = max(2, int(round(0.075 * fs_hz)))
    r_refined: list[int] = []
    r_amps: list[float] = []
    for mb in mwi_beats:
        a0 = max(0, mb - half_win)
        a1 = min(n, mb + half_win + 1)
        loc_pk = int(np.argmax(np.abs(arr[a0:a1])))
        r_loc = a0 + loc_pk
        if r_refined and (r_loc - r_refined[-1]) < refrac:
            if abs(arr[r_loc]) > r_amps[-1]:
                r_refined[-1] = r_loc
                r_amps[-1] = float(abs(arr[r_loc]))
            continue
        r_refined.append(r_loc)
        r_amps.append(float(abs(arr[r_loc])))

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
    *,
    rel_tol: float = ECG_FIVE_BEAT_REL_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen Phase 24B 5-beat local median NN outlier rejection within one contiguous segment."""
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
    consec_ok = valid[:-1] & valid[1:] if rr.size >= 2 else np.array([], dtype=bool)
    return rr[valid], valid, consec_ok


def compute_ecg_sqi(
    clean_samples: int,
    nominal_window_samples: int,
    raw_rr_count: int,
    valid_nn_count: int,
    qrs_amplitudes_uv: np.ndarray,
) -> dict[str, Any]:
    """Frozen 3-component ECG SQI (reliability audit ONLY; never clinical diagnostic confidence)."""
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


def _natural_cubic_spline(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Pure-NumPy natural cubic spline evaluation onto uniform 4.0 Hz tachogram grid."""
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


def evaluate_lfhf_exploratory(
    r_times_s: np.ndarray,
    valid_nn_mask: np.ndarray,
    raw_rr_s: np.ndarray,
    window_dur_s: float,
    *,
    max_gap_s: float = ECG_LFHF_MAX_GAP_S,
) -> dict[str, Any]:
    """Evaluate strictly exploratory ECG LF/HF with 2.5 s max gap, <=5% rejection, and HR stationarity gate."""
    if float(window_dur_s) < ECG_LFHF_MIN_EXPLORATORY_S or r_times_s.size < 60:
        return {"eligible": False, "reason": "DISALLOWED_DURATION_OR_BEATS", "lf_hf_ratio": float("nan")}

    max_raw_gap = float(np.max(raw_rr_s)) if raw_rr_s.size else float("inf")
    rej_frac = 1.0 - float(np.mean(valid_nn_mask)) if valid_nn_mask.size else 1.0
    if max_raw_gap > max_gap_s:
        return {"eligible": False, "reason": "GAP_GT_2.5S_NO_BRIDGING", "lf_hf_ratio": float("nan")}
    if rej_frac > ECG_LFHF_MAX_REJECTED_FRAC:
        return {"eligible": False, "reason": "REJECTED_BEATS_GT_5PCT", "lf_hf_ratio": float("nan")}

    t_nn = 0.5 * (r_times_s[:-1][valid_nn_mask] + r_times_s[1:][valid_nn_mask])
    nn_ms = raw_rr_s[valid_nn_mask] * 1000.0
    hr_bpm = 60.0 / raw_rr_s[valid_nn_mask]

    t_min = (t_nn - t_nn[0]) / 60.0
    slope_bpm_per_min = float(np.polyfit(t_min, hr_bpm, 1)[0])
    bins_60: list[float] = []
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

    t_grid = np.arange(float(t_nn[0]), float(t_nn[-1]), 1.0 / ECG_LFHF_RESAMPLE_HZ, dtype=np.float64)
    if t_grid.size < 480:
        return {"eligible": False, "reason": "INSUFFICIENT_4HZ_GRID", "lf_hf_ratio": float("nan")}

    rr_uni = _natural_cubic_spline(t_nn, nn_ms, t_grid)
    coef = np.polyfit(t_grid - t_grid[0], rr_uni, 1)
    rr_det = rr_uni - (coef[0] * (t_grid - t_grid[0]) + coef[1])

    win_n = min(480, rr_det.size)
    hop = max(1, win_n // 2)
    win = hann_window(win_n, periodic=True)
    norm_u = float(np.sum(win**2)) * ECG_LFHF_RESAMPLE_HZ
    acc_p: np.ndarray | None = None
    cnt = 0
    for s0 in range(0, rr_det.size - win_n + 1, hop):
        seg = rr_det[s0 : s0 + win_n] - float(np.mean(rr_det[s0 : s0 + win_n]))
        ft = np.fft.rfft(seg * win)
        p = (ft.real**2 + ft.imag**2) / norm_u
        if win_n % 2 == 0:
            p[1:-1] *= 2.0
        else:
            p[1:] *= 2.0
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


def extract_ecg_features(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float = ECG_FS_HZ,
    channel_name: str = "ECG SD",
    event_window: str,
    window_start_s: float,
    window_end_s: float,
    nominal_window_duration_s: float,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
    channel_absent: bool = False,
    channel_excluded: bool = False,
) -> dict[str, FeatureResult]:
    """Compute all 6 FROZEN_READY ECG features strictly without bridging across masked gaps."""
    specs = [
        ("ECG_MEAN_MEDIAN_HR", "Mean & Median Instantaneous Heart Rate", "bpm"),
        ("ECG_RR_MEAN_STD", "NN Interval Mean & Mean Successive Ratio", "ms"),
        ("ECG_HRV_RMSSD", "Root Mean Square of Successive NN Differences (RMSSD)", "ms"),
        ("ECG_HRV_SDNN", "Standard Deviation of NN Intervals (SDNN)", "ms"),
        ("ECG_HRV_FREQ_HF_LF", "Frequency-Domain HRV (HF 0.15-0.40 Hz & LF/HF)", "ms^2 / ratio"),
        ("ECG_SQI_CONFIDENCE", "ECG Signal Quality & Beat Detection Confidence", "score (0-1) & fractions"),
    ]
    fprov = "Phase23_0.5_40Hz + PT_5_15Hz_MWI_150ms_Refrac_200ms_5BeatNN_20pct"
    observed_dur = max(0.0, float(window_end_s) - float(window_start_s))
    sliced = slice_segments_to_window(segments, fs_hz=fs_hz, window_start_s=window_start_s, window_end_s=window_end_s)
    clean_samples = sum(int(a.size) for _, a in sliced)
    nom_samples = int(round(float(nominal_window_duration_s) * float(fs_hz)))

    def _mk(fid: str, fname: str, funit: str, val: float, status: str, reason: str, flags_extra: tuple[str, ...] = (), det: dict[str, Any] | None = None) -> FeatureResult:
        return build_feature_result(
            feature_id=fid,
            feature_name=fname,
            feature_value=val,
            feature_unit=funit,
            eligibility_status=status,
            missing_reason=reason,
            valid_sample_count=clean_samples,
            fs_hz=fs_hz,
            nominal_window_duration_s=nominal_window_duration_s,
            source_modality="ecg",
            source_channel=channel_name,
            device_group="SensorDot_ECGEMG_SD",
            event_window=event_window,
            filter_provenance=fprov,
            notch_decision=notch_decision,
            qc_flags=tuple(qc_flags) + tuple(flags_extra),
            censoring_status=censoring_status,
            details=det,
        )

    if channel_absent or channel_excluded or observed_dur <= 0.0:
        st = "MISSING_CHANNEL" if channel_absent else ("INVALID_SIGNAL" if channel_excluded else "RIGHT_CENSORED")
        rsn = "ECG_CHANNEL_ABSENT" if channel_absent else ("ECG_CHANNEL_EXCLUDED_BY_QC" if channel_excluded else "UNOBSERVED_RIGHT_CENSORED_WINDOW")
        return {fid: _mk(fid, fn, fu, float("nan"), st, rsn) for fid, fn, fu in specs}

    # Per-contiguous-segment beat detection & 5-beat NN validation (NEVER bridge intervals across gaps!)
    valid_nn_list: list[np.ndarray] = []
    consec_diffs_ms_list: list[np.ndarray] = []
    qrs_amps_list: list[np.ndarray] = []
    raw_rr_cnt = 0
    valid_nn_cnt = 0
    seg_qrs_outputs: list[dict[str, Any]] = []

    # Treat segments strictly bounded away from start/end of EDF? Apply 0.25s internal edge guard to segments separated by gaps
    multi_seg = len(sliced) > 1
    for s0, arr in sliced:
        q = detect_ecg_qrs_segment(arr, s0, fs_hz=fs_hz, is_internal_segment=multi_seg or (s0 > 0))
        nn_seg, valid_mask_seg, consec_mask_seg = apply_five_beat_nn_outlier_filter(q["raw_rr_s"])
        raw_rr_cnt += int(q["raw_rr_s"].size)
        valid_nn_cnt += int(nn_seg.size)
        if q["qrs_amplitudes_uv"].size:
            qrs_amps_list.append(q["qrs_amplitudes_uv"])
        if nn_seg.size:
            valid_nn_list.append(nn_seg)
        if consec_mask_seg.size and np.any(consec_mask_seg):
            rr_ms = q["raw_rr_s"] * 1000.0
            diffs = np.diff(rr_ms)[consec_mask_seg]
            if diffs.size:
                consec_diffs_ms_list.append(diffs)
        seg_qrs_outputs.append({"qrs": q, "valid_mask": valid_mask_seg})

    all_amps = np.concatenate(qrs_amps_list) if qrs_amps_list else np.array([], dtype=np.float64)
    sqi = compute_ecg_sqi(clean_samples, nom_samples, raw_rr_cnt, valid_nn_cnt, all_amps)
    all_valid_nn_s = np.concatenate(valid_nn_list) if valid_nn_list else np.array([], dtype=np.float64)
    all_consec_diffs_ms = np.concatenate(consec_diffs_ms_list) if consec_diffs_ms_list else np.array([], dtype=np.float64)

    out: dict[str, FeatureResult] = {}
    # 1. ECG_SQI_CONFIDENCE (always reported cleanly)
    out["ECG_SQI_CONFIDENCE"] = _mk(
        specs[5][0],
        specs[5][1],
        specs[5][2],
        float(sqi["sqi_composite"]),
        "ELIGIBLE",
        "",
        det=sqi,
    )

    sqi_ok = bool(sqi["sqi_pass"])
    cov_ok = sqi["c_clean_coverage"] >= 0.70

    # 2 & 3. HR & RR Mean/Median/SD
    if not cov_ok:
        hr_st, hr_rsn = "INSUFFICIENT_COVERAGE", f"ECG_CLEAN_COVERAGE_LT_0.70 ({sqi['c_clean_coverage']})"
    elif not sqi_ok or all_valid_nn_s.size < 10:
        hr_st = "INVALID_SIGNAL" if not sqi_ok else "INSUFFICIENT_DURATION"
        hr_rsn = f"ECG_SQI_FAILED ({sqi['sqi_composite']})" if not sqi_ok else f"INSUFFICIENT_VALID_NN_LT_10 ({all_valid_nn_s.size})"
    else:
        hr_st, hr_rsn = "ELIGIBLE", ""

    if hr_st == "ELIGIBLE":
        hr_arr = 60.0 / all_valid_nn_s
        nn_ms = all_valid_nn_s * 1000.0
        out["ECG_MEAN_MEDIAN_HR"] = _mk(
            specs[0][0], specs[0][1], specs[0][2], float(np.mean(hr_arr)), "ELIGIBLE", "",
            det={"mean_hr_bpm": float(np.mean(hr_arr)), "median_hr_bpm": float(np.median(hr_arr)), "valid_nn_count": int(all_valid_nn_s.size), "sqi": sqi["sqi_composite"]},
        )
        out["ECG_RR_MEAN_STD"] = _mk(
            specs[1][0], specs[1][1], specs[1][2], float(np.mean(nn_ms)), "ELIGIBLE", "",
            det={"mean_rr_ms": float(np.mean(nn_ms)), "median_rr_ms": float(np.median(nn_ms)), "sd_rr_ms": float(np.std(nn_ms, ddof=1)), "valid_nn_count": int(nn_ms.size)},
        )
    else:
        out["ECG_MEAN_MEDIAN_HR"] = _mk(specs[0][0], specs[0][1], specs[0][2], float("nan"), hr_st, hr_rsn, det=sqi)
        out["ECG_RR_MEAN_STD"] = _mk(specs[1][0], specs[1][1], specs[1][2], float("nan"), hr_st, hr_rsn, det=sqi)

    # 4. RMSSD (strictly >=30 s secondary ultra-short or >=60 s primary; disallowed <30 s & ictal)
    min_pairs = 15 if float(nominal_window_duration_s) <= 35.0 else 20
    rmssd_flags: tuple[str, ...] = ("ULTRA_SHORT_30S_HR_DECEL_CAVEAT",) if float(nominal_window_duration_s) <= 35.0 else ()
    if event_window == "ictal":
        out["ECG_HRV_RMSSD"] = _mk(specs[2][0], specs[2][1], specs[2][2], float("nan"), "INELIGIBLE", "DISALLOWED_ICTAL_NONSTATIONARY")
    elif float(nominal_window_duration_s) < 30.0:
        out["ECG_HRV_RMSSD"] = _mk(
            specs[2][0], specs[2][1], specs[2][2], float("nan"), "INSUFFICIENT_DURATION",
            "RMSSD_DISALLOWED_WINDOW_LT_30S",
        )
    elif not cov_ok or not sqi_ok:
        out["ECG_HRV_RMSSD"] = _mk(specs[2][0], specs[2][1], specs[2][2], float("nan"), hr_st, hr_rsn)
    elif all_consec_diffs_ms.size < min_pairs:
        out["ECG_HRV_RMSSD"] = _mk(
            specs[2][0], specs[2][1], specs[2][2], float("nan"), "INSUFFICIENT_DURATION",
            f"INSUFFICIENT_CONSECUTIVE_NN_PAIRS ({all_consec_diffs_ms.size}<{min_pairs})",
        )
    else:
        rmssd_val = float(np.sqrt(np.mean(all_consec_diffs_ms**2)))
        out["ECG_HRV_RMSSD"] = _mk(
            specs[2][0], specs[2][1], specs[2][2], rmssd_val, "ELIGIBLE", "",
            flags_extra=rmssd_flags,
            det={"consecutive_nn_pairs": int(all_consec_diffs_ms.size), "rmssd_ms": rmssd_val},
        )

    # 5. SDNN (strictly >=120 s nominal AND >=120 s observed, >=75% coverage, non-ictal/non-pre60)
    if float(nominal_window_duration_s) < 120.0 or event_window in ("pre_60s", "ictal", "post_000_030", "post_030_060", "post_060_120"):
        out["ECG_HRV_SDNN"] = _mk(specs[3][0], specs[3][1], specs[3][2], float("nan"), "INSUFFICIENT_DURATION", "DISALLOWED_WINDOW_LT_120S")
    elif observed_dur < 120.0:
        out["ECG_HRV_SDNN"] = _mk(specs[3][0], specs[3][1], specs[3][2], float("nan"), "RIGHT_CENSORED", f"OBSERVED_DURATION_LT_120S ({observed_dur:.1f}s)")
    elif sqi["c_clean_coverage"] < 0.75:
        out["ECG_HRV_SDNN"] = _mk(specs[3][0], specs[3][1], specs[3][2], float("nan"), "INSUFFICIENT_COVERAGE", f"SDNN_CLEAN_COVERAGE_LT_0.75 ({sqi['c_clean_coverage']})")
    elif not sqi_ok or all_valid_nn_s.size < 20:
        out["ECG_HRV_SDNN"] = _mk(specs[3][0], specs[3][1], specs[3][2], float("nan"), "INVALID_SIGNAL", f"SDNN_SQI_OR_BEATS_FAILED ({sqi['sqi_composite']})")
    else:
        sdnn_val = float(np.std(all_valid_nn_s * 1000.0, ddof=1))
        out["ECG_HRV_SDNN"] = _mk(
            specs[3][0], specs[3][1], specs[3][2], sdnn_val, "ELIGIBLE", "",
            det={"valid_nn_count": int(all_valid_nn_s.size), "sdnn_ms": sdnn_val},
        )

    # 6. Exploratory LF/HF (>=180 s, strictly single continuous/near-continuous span with zero gaps >2.5 s)
    lfhf_flags = ("EXPLORATORY_SYMPATHOVAGAL_CLAIM_PROHIBITED",)
    if float(nominal_window_duration_s) < ECG_LFHF_MIN_EXPLORATORY_S or event_window in ("pre_60s", "ictal"):
        out["ECG_HRV_FREQ_HF_LF"] = _mk(
            specs[4][0], specs[4][1], specs[4][2], float("nan"), "INSUFFICIENT_DURATION",
            "DISALLOWED_LT_180S_OR_NONSTATIONARY_PHASE", flags_extra=lfhf_flags,
        )
    elif len(seg_qrs_outputs) != 1:
        # >1 disjoint Phase 23 segments inside window means an unbridged >=5s/mask gap broke continuity!
        out["ECG_HRV_FREQ_HF_LF"] = _mk(
            specs[4][0], specs[4][1], specs[4][2], float("nan"), "INVALID_SIGNAL",
            "GAP_GT_2.5S_NO_BRIDGING", flags_extra=lfhf_flags,
        )
    else:
        q0 = seg_qrs_outputs[0]["qrs"]
        vm0 = seg_qrs_outputs[0]["valid_mask"]
        r_t_s = q0["r_peaks_global"].astype(np.float64) / float(fs_hz)
        lfhf_res = evaluate_lfhf_exploratory(r_t_s, vm0, q0["raw_rr_s"], clean_samples / fs_hz)
        if lfhf_res["eligible"]:
            out["ECG_HRV_FREQ_HF_LF"] = _mk(
                specs[4][0], specs[4][1], specs[4][2], float(lfhf_res["lf_hf_ratio"]), "ELIGIBLE", "",
                flags_extra=lfhf_flags + (str(lfhf_res["tier"]),), det=lfhf_res,
            )
        else:
            out["ECG_HRV_FREQ_HF_LF"] = _mk(
                specs[4][0], specs[4][1], specs[4][2], float("nan"), "INVALID_SIGNAL",
                str(lfhf_res["reason"]), flags_extra=lfhf_flags, det=lfhf_res,
            )

    return out
