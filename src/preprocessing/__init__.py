"""Phase 22 — Non-destructive signal preprocessing infrastructure for NeuroPulse-AI."""

from src.preprocessing.acc import evaluate_acc_boundary_jump, preprocess_acc_device_group, preserve_gyr_raw_digital
from src.preprocessing.config import get_pipeline_config_provenance, summarize_mask_provenance
from src.preprocessing.ecg import preprocess_ecg_channel
from src.preprocessing.eeg import preprocess_eeg_channel
from src.preprocessing.emg import preprocess_emg_channel
from src.preprocessing.filters import (
    bandpass_with_conditional_pre_lpf_notch,
    detect_50hz_line_interference,
    hann_window,
    zero_phase_butterworth_bandpass,
    zero_phase_iir_notch,
)
from src.preprocessing.loader import (
    Phase20Context,
    compute_file_sha256,
    load_phase20_context,
    load_run_edf_and_masks,
    split_contiguous_valid_segments,
)
from src.preprocessing.storage import save_processed_bundle

__all__ = [
    "Phase20Context",
    "bandpass_with_conditional_pre_lpf_notch",
    "compute_file_sha256",
    "detect_50hz_line_interference",
    "evaluate_acc_boundary_jump",
    "get_pipeline_config_provenance",
    "hann_window",
    "load_phase20_context",
    "load_run_edf_and_masks",
    "preprocess_acc_device_group",
    "preprocess_ecg_channel",
    "preprocess_eeg_channel",
    "preprocess_emg_channel",
    "preserve_gyr_raw_digital",
    "save_processed_bundle",
    "split_contiguous_valid_segments",
    "summarize_mask_provenance",
    "zero_phase_butterworth_bandpass",
    "zero_phase_iir_notch",
]
