"""Shared Phase 24C feature result dataclass, eligibility statuses, and non-bridging slicing helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.preprocessing.filters import hann_window

ELIGIBILITY_STATUSES = frozenset(
    {
        "ELIGIBLE",
        "INELIGIBLE",
        "INSUFFICIENT_DURATION",
        "INSUFFICIENT_COVERAGE",
        "INVALID_SIGNAL",
        "MISSING_CHANNEL",
        "BELOW_NOISE_FLOOR",
        "BOUNDARY_REVIEW_REQUIRED",
        "RIGHT_CENSORED",
    }
)


@dataclass(frozen=True)
class FeatureResult:
    """Standardized immutable output structure required for every Phase 24C feature extraction call."""

    feature_id: str
    feature_name: str
    feature_value: float
    feature_unit: str
    eligibility_status: str
    missing_reason: str
    valid_sample_count: int
    valid_duration_s: float
    coverage_fraction: float
    source_modality: str
    source_channel: str
    device_group: str
    event_window: str
    filter_provenance: str
    notch_decision: str
    qc_flags: tuple[str, ...]
    censoring_status: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.eligibility_status not in ELIGIBILITY_STATUSES:
            raise ValueError(f"Unsupported eligibility_status: {self.eligibility_status}")
        if self.eligibility_status == "ELIGIBLE":
            if not math.isfinite(float(self.feature_value)):
                raise ValueError(f"ELIGIBLE result for {self.feature_id} must carry a finite float value.")
        else:
            if not math.isnan(float(self.feature_value)):
                raise ValueError(
                    f"Ineligible result ({self.eligibility_status}) for {self.feature_id} "
                    f"must store NaN, got {self.feature_value!r}."
                )
            if not self.missing_reason.strip():
                raise ValueError(
                    f"Ineligible result ({self.eligibility_status}) for {self.feature_id} requires missing_reason."
                )


def build_feature_result(
    *,
    feature_id: str,
    feature_name: str,
    feature_value: float,
    feature_unit: str,
    eligibility_status: str,
    missing_reason: str = "",
    valid_sample_count: int,
    fs_hz: float,
    nominal_window_duration_s: float,
    source_modality: str,
    source_channel: str,
    device_group: str,
    event_window: str,
    filter_provenance: str,
    notch_decision: str = "N/A",
    qc_flags: tuple[str, ...] | list[str] = (),
    censoring_status: str = "FULL_WINDOW_OBSERVED",
    details: dict[str, Any] | None = None,
) -> FeatureResult:
    """Construct a validated FeatureResult enforcing NaN + missing_reason when not ELIGIBLE."""
    valid_dur = float(valid_sample_count) / max(1e-9, float(fs_hz))
    nom_dur = max(1e-9, float(nominal_window_duration_s))
    cov = min(1.0, max(0.0, valid_dur / nom_dur))
    val = float(feature_value) if eligibility_status == "ELIGIBLE" else float("nan")
    if eligibility_status == "ELIGIBLE" and not math.isfinite(val):
        eligibility_status = "INVALID_SIGNAL"
        missing_reason = missing_reason or "NON_FINITE_COMPUTED_VALUE"
        val = float("nan")
    return FeatureResult(
        feature_id=str(feature_id),
        feature_name=str(feature_name),
        feature_value=val,
        feature_unit=str(feature_unit),
        eligibility_status=str(eligibility_status),
        missing_reason=str(missing_reason if eligibility_status != "ELIGIBLE" else ""),
        valid_sample_count=int(valid_sample_count),
        valid_duration_s=round(valid_dur, 6),
        coverage_fraction=round(cov, 6),
        source_modality=str(source_modality),
        source_channel=str(source_channel),
        device_group=str(device_group),
        event_window=str(event_window),
        filter_provenance=str(filter_provenance),
        notch_decision=str(notch_decision),
        qc_flags=tuple(str(x) for x in qc_flags),
        censoring_status=str(censoring_status),
        details=dict(details or {}),
    )


def slice_segments_to_window(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float,
    window_start_s: float,
    window_end_s: float,
) -> list[tuple[int, np.ndarray]]:
    """Slice gap-separated clean blocks strictly onto [window_start_s, window_end_s) without bridging."""
    w0 = int(round(float(window_start_s) * float(fs_hz)))
    w1 = int(round(float(window_end_s) * float(fs_hz)))
    if w1 <= w0:
        return []
    out: list[tuple[int, np.ndarray]] = []
    for seg_s0, arr in sorted(segments, key=lambda item: item[0]):
        a = np.asarray(arr, dtype=np.float64)
        seg_s1 = int(seg_s0) + int(a.size)
        ov0 = max(int(seg_s0), w0)
        ov1 = min(seg_s1, w1)
        if ov1 > ov0:
            sub = a[ov0 - int(seg_s0) : ov1 - int(seg_s0)].copy()
            out.append((ov0, sub))
    return out


def align_paired_segments(
    segs_a: list[tuple[int, np.ndarray]],
    segs_b: list[tuple[int, np.ndarray]],
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Intersect simultaneously unmasked contiguous spans across two same-device channels."""
    aligned: list[tuple[int, np.ndarray, np.ndarray]] = []
    for s0_a, arr_a in sorted(segs_a, key=lambda x: x[0]):
        a = np.asarray(arr_a, dtype=np.float64)
        s1_a = int(s0_a) + int(a.size)
        for s0_b, arr_b in sorted(segs_b, key=lambda x: x[0]):
            b = np.asarray(arr_b, dtype=np.float64)
            s1_b = int(s0_b) + int(b.size)
            ov0 = max(int(s0_a), int(s0_b))
            ov1 = min(s1_a, s1_b)
            if ov1 > ov0:
                sub_a = a[ov0 - int(s0_a) : ov1 - int(s0_a)].copy()
                sub_b = b[ov0 - int(s0_b) : ov1 - int(s0_b)].copy()
                aligned.append((ov0, sub_a, sub_b))
    return aligned


def compute_welch_psd_contiguous(
    segments: list[tuple[int, np.ndarray]],
    *,
    fs_hz: float,
    win_s: float = 4.0,
    overlap_frac: float = 0.50,
    periodic: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute one-sided Welch PSD (uV^2/Hz) across gap-separated contiguous segments without zero-padding."""
    win_n = int(round(float(win_s) * float(fs_hz)))
    hop = max(1, int(round(float(win_n) * (1.0 - float(overlap_frac)))))
    win = hann_window(win_n, periodic=periodic)
    norm_u = float(np.sum(win**2)) * float(fs_hz)

    acc_psd: np.ndarray | None = None
    total_segs = 0
    for _, arr in segments:
        a = np.asarray(arr, dtype=np.float64)
        if a.size < win_n or not np.all(np.isfinite(a)):
            continue
        for s0 in range(0, a.size - win_n + 1, hop):
            sub = a[s0 : s0 + win_n]
            sub = sub - float(np.mean(sub))
            ft = np.fft.rfft(sub * win)
            p = (ft.real**2 + ft.imag**2) / norm_u
            if win_n % 2 == 0:
                p[1:-1] *= 2.0
            else:
                p[1:] *= 2.0
            acc_psd = p if acc_psd is None else (acc_psd + p)
            total_segs += 1

    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(fs_hz))
    if acc_psd is None or total_segs == 0:
        return freqs, np.zeros_like(freqs, dtype=np.float64), 0
    return freqs, acc_psd / float(total_segs), total_segs


def format_notch_provenance(segments_meta: list[dict[str, Any]] | None) -> str:
    """Summarize Phase 23 pre-LPF conditional 50 Hz notch provenance for a channel bundle."""
    if not segments_meta:
        return "NOT_EVALUATED"
    applied = [bool(s.get("notch_applied", False)) for s in segments_meta]
    ratios = [float(s.get("notch_50hz_ratio", 0.0)) for s in segments_meta]
    max_r = max(ratios) if ratios else 0.0
    if all(applied):
        tag = "TRIGGERED"
    elif any(applied):
        tag = "MIXED_SEGMENTS"
    else:
        tag = "NOT_TRIGGERED"
    return f"{tag} (max_ratio={max_r:.2f})"
