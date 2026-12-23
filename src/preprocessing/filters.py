"""Deterministic pure-NumPy zero-phase digital filters and conditional 50 Hz interference detection.

Implements bilinear pre-warped zero-phase Butterworth bandpass filtering and RBJ biquad
notch filtering using odd-symmetric reflection padding (mimicking filtfilt boundary handling)
strictly on contiguous unmasked signal blocks. No scipy or pandas dependencies required.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def hann_window(length: int, periodic: bool = True) -> np.ndarray:
    """Return a deterministic Hann window vector matching Welch PSD conventions.

    periodic=True uses k/N (DFT-even, standard scipy/Welch convention).
    periodic=False uses k/(N-1) (symmetric endpoint window).
    """
    if length <= 0:
        raise ValueError(f"Window length must be positive, got {length}")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denom = float(length if periodic else (length - 1))
    n = np.arange(length, dtype=np.float64)
    return 0.5 * (1.0 - np.cos((2.0 * math.pi * n) / denom))


def _odd_reflect_pad(x: np.ndarray, pad_len: int) -> tuple[np.ndarray, int]:
    """Apply odd-symmetric point reflection at both signal edges (filtfilt convention)."""
    n = int(x.size)
    if n < 2 or pad_len <= 0:
        return np.asarray(x, dtype=np.float64).copy(), 0
    p = min(pad_len, n - 1)
    left = 2.0 * x[0] - x[p:0:-1]
    right = 2.0 * x[-1] - x[-2 : n - p - 2 : -1] if (n - p - 2) >= 0 else 2.0 * x[-1] - x[-2::-1]
    return np.concatenate([left, x, right]), p


def _zero_phase_transfer_apply(x: np.ndarray, fs: float, gain_fn: Any, pad_s: float = 4.0) -> np.ndarray:
    """Apply a real, purely zero-phase spectral transfer function on an odd-reflected block."""
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < 4:
        return arr.copy()
    pad_len = min(n - 1, max(16, int(round(pad_s * fs))))
    padded, p = _odd_reflect_pad(arr, pad_len)
    m = int(padded.size)
    # Next even length >= m + 2*pad_len to prevent any circular tail wrap-around.
    n_fft = 1 << max(1, (m + pad_len).bit_length())
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    gain = np.asarray(gain_fn(freqs), dtype=np.float64)
    spec = np.fft.rfft(padded, n=n_fft)
    filtered = np.fft.irfft(spec * gain, n=n_fft)[:m]
    return filtered[p : p + n].copy()


def zero_phase_butterworth_bandpass(
    x: np.ndarray,
    fs: float,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order_hp: int = 2,
    order_lp: int = 2,
    pad_s: float = 4.0,
) -> np.ndarray:
    """Zero-phase bilinear-prewarped Butterworth bandpass filter (pure NumPy, deterministic).

    With order_hp=2, order_lp=2 forward-backward zero-phase squared transfer matches a 2nd-order
    Butterworth passed via filtfilt (effective 4th-order roll-off, -6 dB at cutoffs).
    """
    nyq = 0.5 * float(fs)
    if low_hz is not None and (low_hz <= 0.0 or low_hz >= nyq):
        raise ValueError(f"low_hz={low_hz} out of range (0, {nyq})")
    if high_hz is not None and (high_hz <= 0.0 or high_hz >= nyq):
        raise ValueError(f"high_hz={high_hz} out of range (0, {nyq})")
    if low_hz is not None and high_hz is not None and low_hz >= high_hz:
        raise ValueError(f"low_hz={low_hz} must be < high_hz={high_hz}")

    def gain_fn(freqs: np.ndarray) -> np.ndarray:
        g = np.ones_like(freqs, dtype=np.float64)
        # Map discrete freqs via bilinear pre-warping Omega = tan(pi * f / fs)
        # Clamp strictly below Nyquist to avoid tan(pi/2) overflow; discrete Nyquist response goes to 0 for LPF.
        omega = np.tan(math.pi * np.minimum(freqs, nyq * 0.999999) / float(fs))
        if low_hz is not None:
            omega_l = math.tan(math.pi * float(low_hz) / float(fs))
            h_hp = np.zeros_like(freqs, dtype=np.float64)
            nz = freqs > 0.0
            ratio_hp = omega_l / np.maximum(omega[nz], 1e-15)
            h_hp[nz] = 1.0 / (1.0 + np.power(ratio_hp, 2 * int(order_hp)))
            g *= h_hp
        if high_hz is not None:
            omega_h = math.tan(math.pi * float(high_hz) / float(fs))
            ratio_lp = omega / omega_h
            h_lp = 1.0 / (1.0 + np.power(ratio_lp, 2 * int(order_lp)))
            h_lp[freqs >= nyq * 0.999999] = 0.0
            g *= h_lp
        return g

    return _zero_phase_transfer_apply(x, fs, gain_fn, pad_s=pad_s)


def zero_phase_iir_notch(
    x: np.ndarray,
    fs: float,
    f0_hz: float = 50.0,
    q: float = 35.0,
    pad_s: float = 3.0,
) -> np.ndarray:
    """Zero-phase bilinear RBJ biquad notch filter (|H_notch(e^{j*w})|^2)."""
    nyq = 0.5 * float(fs)
    if f0_hz <= 0.0 or f0_hz >= nyq:
        raise ValueError(f"Notch frequency f0_hz={f0_hz} invalid for nyquist={nyq}")

    w0 = 2.0 * math.pi * float(f0_hz) / float(fs)
    alpha = math.sin(w0) / (2.0 * float(q))
    c0 = math.cos(w0)
    b0, b1, b2 = 1.0, -2.0 * c0, 1.0
    a0, a1, a2 = 1.0 + alpha, -2.0 * c0, 1.0 - alpha

    def gain_fn(freqs: np.ndarray) -> np.ndarray:
        w = 2.0 * math.pi * freqs / float(fs)
        z_m1 = np.exp(-1j * w)
        z_m2 = z_m1 * z_m1
        num = b0 + b1 * z_m1 + b2 * z_m2
        den = a0 + a1 * z_m1 + a2 * z_m2
        mag2 = (num.real**2 + num.imag**2) / np.maximum(den.real**2 + den.imag**2, 1e-24)
        return mag2

    return _zero_phase_transfer_apply(x, fs, gain_fn, pad_s=pad_s)


def detect_50hz_line_interference(
    x: np.ndarray,
    fs: float,
    ratio_thresh: float = 4.0,
    seg_sec: float = 2.0,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate clean-segment PSD to determine conditionally whether 50 Hz mains notch is warranted.

    Checks narrowband peak [49.0, 51.0] Hz against median PSD of flanking bands
    [45.0, 48.0] Hz and [52.0, 55.0] Hz (plus 100 Hz harmonic & 60 Hz diagnostic ratio).
    """
    arr = np.asarray(x, dtype=np.float64)
    if float(fs) < 120.0 or arr.size < int(round(seg_sec * fs)):
        return False, {"reason": "TOO_SHORT_OR_LOW_FS", "ratio_50hz": 0.0, "ratio_60hz": 0.0, "ratio_100hz": 0.0}

    win_n = int(round(seg_sec * fs))
    hop = max(1, win_n // 2)
    win = hann_window(win_n, periodic=True)
    norm_u = float(np.sum(win**2)) * float(fs)

    starts = range(0, int(arr.size) - win_n + 1, hop)
    psd_acc = None
    count = 0
    for s0 in starts:
        seg = arr[s0 : s0 + win_n]
        seg = seg - float(np.mean(seg))
        ft = np.fft.rfft(seg * win)
        p = (ft.real**2 + ft.imag**2) / norm_u
        psd_acc = p if psd_acc is None else (psd_acc + p)
        count += 1
    if count == 0 or psd_acc is None:
        return False, {"reason": "NO_SEGMENTS", "ratio_50hz": 0.0, "ratio_60hz": 0.0, "ratio_100hz": 0.0}

    psd = psd_acc / float(count)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(fs))

    def _band_ratio(f_center: float, f1_l: float, f2_l: float, f1_r: float, f2_r: float) -> float:
        pk_mask = (freqs >= f_center - 1.0) & (freqs <= f_center + 1.0)
        fl_mask = ((freqs >= f1_l) & (freqs <= f2_l)) | ((freqs >= f1_r) & (freqs <= f2_r))
        if not np.any(pk_mask) or not np.any(fl_mask):
            return 0.0
        flank_med = float(np.median(psd[fl_mask]))
        if flank_med <= 1e-18:
            return 0.0
        return float(np.max(psd[pk_mask]) / flank_med)

    r50 = _band_ratio(50.0, 45.0, 48.0, 52.0, 55.0)
    r60 = _band_ratio(60.0, 55.0, 58.0, 62.0, 65.0)
    r100 = _band_ratio(100.0, 95.0, 98.0, 102.0, 105.0) if (0.5 * fs) > 106.0 else 0.0

    triggered_50 = r50 >= float(ratio_thresh)
    triggered_100 = triggered_50 and (r100 >= float(ratio_thresh))
    return triggered_50, {
        "ratio_thresh": float(ratio_thresh),
        "psd_segments_averaged": int(count),
        "ratio_50hz": round(r50, 4),
        "ratio_60hz_diagnostic": round(r60, 4),
        "ratio_100hz_harmonic": round(r100, 4),
        "notch_50hz_triggered": bool(triggered_50),
        "notch_100hz_triggered": bool(triggered_100),
    }


def bandpass_with_conditional_pre_lpf_notch(
    seg_raw: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order_hp: int = 2,
    order_lp: int = 2,
    ratio_thresh: float = 4.0,
    notch_q: float = 35.0,
    apply_100hz_harmonic: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate 50 Hz interference after HPF (before LPF), then apply bandpass + conditional notch."""
    hp_only = zero_phase_butterworth_bandpass(seg_raw, fs=fs, low_hz=low_hz, high_hz=None, order_hp=order_hp)
    notch_on, notch_diag = detect_50hz_line_interference(hp_only, fs=fs, ratio_thresh=ratio_thresh)

    bp = zero_phase_butterworth_bandpass(
        seg_raw, fs=fs, low_hz=low_hz, high_hz=high_hz, order_hp=order_hp, order_lp=order_lp
    )
    notch_100_applied = False
    if notch_on:
        bp = zero_phase_iir_notch(bp, fs=fs, f0_hz=50.0, q=notch_q)
        if apply_100hz_harmonic and notch_diag.get("notch_100hz_triggered"):
            bp = zero_phase_iir_notch(bp, fs=fs, f0_hz=100.0, q=notch_q)
            notch_100_applied = True

    return bp, {
        "notch_applied": bool(notch_on),
        "notch_decision": bool(notch_on),
        "notch_detector_placement": "pre_low_pass_post_high_pass",
        "notch_ratio_thresh": float(ratio_thresh),
        "notch_50hz_ratio": float(notch_diag.get("ratio_50hz", 0.0)),
        "notch_100hz_applied": bool(notch_100_applied),
        "notch_60hz_diagnostic": float(notch_diag.get("ratio_60hz_diagnostic", 0.0)),
        "notch_100hz_harmonic": float(notch_diag.get("ratio_100hz_harmonic", 0.0)),
    }
