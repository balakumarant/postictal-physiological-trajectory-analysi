"""NeuroPulse-AI Phase 24C — Validated Non-Destructive Feature Extraction Modules.

Implements the 34 FROZEN_READY physiological features defined in Phase 24B across EEG, ECG, EMG,
calibrated ACC, read-only ACC R3 diagnostics, and exploratory raw digital GYR.
The 3 deferred recovery trajectory features (TRAJ_*) remain unimplemented.
"""

from __future__ import annotations

from src.features.common import (
    ELIGIBILITY_STATUSES,
    FeatureResult,
    build_feature_result,
    slice_segments_to_window,
)

__all__ = [
    "ELIGIBILITY_STATUSES",
    "FeatureResult",
    "build_feature_result",
    "slice_segments_to_window",
]
