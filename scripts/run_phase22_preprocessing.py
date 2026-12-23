"""Phase 22 — Representative Non-Destructive Preprocessing Orchestrator & Manifest Generator.

Runs the modular src.preprocessing pipeline strictly read-only on selected screened runs,
writes isolated outputs under data/processed/phase22/, verifies raw EDF SHA-256 immutability,
and generates data/metadata/phase22_processing_manifest.csv.

NO physiological features are calculated and NO raw EDF files are modified.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.acc import preprocess_acc_device_group, preserve_gyr_raw_digital  # noqa: E402
from src.preprocessing.ecg import preprocess_ecg_channel  # noqa: E402
from src.preprocessing.eeg import preprocess_eeg_channel  # noqa: E402
from src.preprocessing.emg import preprocess_emg_channel  # noqa: E402
from src.preprocessing.loader import (  # noqa: E402
    compute_file_sha256,
    load_phase20_context,
    load_run_edf_and_masks,
)
from src.preprocessing.storage import save_processed_bundle  # noqa: E402

DEFAULT_REPRESENTATIVE_RUNS: list[tuple[str, str, str, str]] = [
    ("sub-085", "ses-01", "run-42", "CLEAN_4MOD_PASS_BASELINE"),
    ("sub-093", "ses-01", "run-63", "RAIL_SAT_EOF_DEFECTIVE_ACCX_VM2_AND_POSTICTAL_TRUNC_49S"),
    ("sub-125", "ses-01", "run-37", "RAIL_SAT_EOF_DUAL_STUCK_ACCZ_VM2_AND_POSTICTAL_TRUNC_10S"),
    ("sub-124", "ses-01", "run-47", "RAIL_SAT_DEFECTIVE_GYR_B_EXCLUDED"),
    ("sub-070", "ses-01", "run-12", "COORDINATED_36S_EOF_PAD_AND_PERIODIC_R3_490"),
    ("sub-116", "ses-01", "run-27", "RAIL_SAT_STAGGERED_EOF_AND_CHEST_R3"),
    ("sub-121", "ses-01", "run-64", "NO_MOV_3MOD_HEAVY_ECG_EMG_RAIL_AND_BENIGN_EOF"),
]

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "phase22"
OUT_MANIFEST = PROJECT_ROOT / "data" / "metadata" / "phase22_processing_manifest.csv"


def process_single_run(
    pid: str,
    ses: str,
    run: str,
    selection_role: str,
    ctx: Any,
    processed_root: pathlib.Path = PROCESSED_ROOT,
) -> list[dict[str, Any]]:
    """Run non-destructive preprocessing across all available modalities of one FBTCS run."""
    run_info = load_run_edf_and_masks(pid, ses, run, ctx)
    post_trunc = run_info["recording_qc"]["postictal_300s_truncated"]
    min_post_s = run_info["recording_qc"]["min_postictal_remaining_s"]
    bundles: list[dict[str, Any]] = []

    mods = run_info["modalities"]

    # 1. EEG (preserve exact channel montage label across the 2 EEG channels)
    if "eeg" in mods:
        eeg_mod = mods["eeg"]
        montage_pair = " + ".join(sorted(eeg_mod["channels"].keys()))
        for _, ch_data in sorted(eeg_mod["channels"].items()):
            bundles.append(preprocess_eeg_channel(ch_data, eeg_mod, run_info, montage_label=montage_pair))

    # 2. ECG
    if "ecg" in mods:
        ecg_mod = mods["ecg"]
        for _, ch_data in sorted(ecg_mod["channels"].items()):
            bundles.append(preprocess_ecg_channel(ch_data, ecg_mod, run_info))

    # 3. EMG (Phase 21A strict mask -> >=3 s -> 20-120 Hz -> conditional 50 Hz -> 0.5 s trim)
    if "emg" in mods:
        emg_mod = mods["emg"]
        for _, ch_data in sorted(emg_mod["channels"].items()):
            bundles.append(preprocess_emg_channel(ch_data, emg_mod, run_info))

    # 4. MOV -> ACC (neck vs chest strictly separate) & GYR (raw uncalibrated preservation ONLY)
    if "mov" in mods:
        mov_mod = mods["mov"]
        for dev_grp in ("EEG SD", "ECGEMG SD"):
            acc_bundle = preprocess_acc_device_group(dev_grp, mov_mod["channels"], mov_mod, run_info)
            if acc_bundle is not None:
                bundles.append(acc_bundle)
        for ch_lbl, ch_data in sorted(mov_mod["channels"].items()):
            if "GYR" in ch_lbl:
                bundles.append(preserve_gyr_raw_digital(ch_data, mov_mod, run_info))

    manifest_rows: list[dict[str, Any]] = []
    for b in bundles:
        npz_path, json_path = save_processed_bundle(b, processed_root=processed_root)
        m = b["meta"]
        # Determine first/last original sample index across segments cleanly
        segs_raw = m["segments"]
        if isinstance(segs_raw, dict):
            # ACC nested per_axis & multiaxis structure
            flat_segs = []
            for ax_info in segs_raw["per_axis"].values():
                flat_segs.extend(ax_info["raw_segments"])
            s0 = min((s["original_start_sample"] for s in flat_segs), default=-1)
            s1 = max((s["original_end_sample"] for s in flat_segs), default=-1)
            t0 = min((s["original_start_time_s"] for s in flat_segs), default=-1.0)
            t1 = max((s["original_end_time_s"] for s in flat_segs), default=-1.0)
            masked_tot = sum(m["masked_sample_count"].values())
            extra_dim = m["dimensional_representation"]
            r3_tot = sum(m["r3_candidate_totals"].values())
            notch_cnt = 0
        else:
            s0 = min((s["original_start_sample"] for s in segs_raw), default=-1)
            s1 = max((s["original_end_sample"] for s in segs_raw), default=-1)
            t0 = min((s["original_start_time_s"] for s in segs_raw), default=-1.0)
            t1 = max((s["original_end_time_s"] for s in segs_raw), default=-1.0)
            masked_tot = int(m["masked_sample_count"])
            extra_dim = m.get("montage_pair", "scalar_or_raw")
            r3_tot = 0
            notch_cnt = int(m["filter_parameters"].get("notch_applied_segments_count", 0))

        manifest_rows.append(
            {
                "participant_id": pid,
                "session_id": ses,
                "run_id": run,
                "selection_role": selection_role,
                "event_ids": ";".join(m["event_ids"]),
                "postictal_300s_truncated": post_trunc,
                "min_postictal_remaining_s": min_post_s,
                "modality": m["modality"],
                "channel_name": m["channel_name"],
                "device_identity": m["device_identity"],
                "original_sample_rate_hz": m["original_sample_rate_hz"],
                "dimensional_or_montage_info": extra_dim,
                "segment_count": m["segment_count"],
                "first_original_start_sample": s0,
                "last_original_end_sample": s1,
                "first_original_start_time_s": t0,
                "last_original_end_time_s": t1,
                "qc_eligibility_json": json.dumps(m["qc_eligibility"], sort_keys=True),
                "masked_sample_count": masked_tot,
                "notch_applied_segments": notch_cnt,
                "r3_candidate_annotations_preserved": r3_tot,
                "filter_parameters_json": json.dumps(m["filter_parameters"], sort_keys=True),
                "processing_status": m["processing_status"],
                "calibration_status": m["calibration_status"],
                "cross_device_sync_status": m["cross_device_sync_status"],
                "source_edf_path": m["source_edf_path"],
                "source_sha256": m["source_sha256"],
                "processed_npz_path": (
                    npz_path.relative_to(PROJECT_ROOT).as_posix()
                    if npz_path.is_relative_to(PROJECT_ROOT)
                    else npz_path.as_posix()
                ),
                "processed_meta_path": (
                    json_path.relative_to(PROJECT_ROOT).as_posix()
                    if json_path.is_relative_to(PROJECT_ROOT)
                    else json_path.as_posix()
                ),
            }
        )
    return manifest_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 22 Non-Destructive Signal Preprocessing Validation")
    parser.add_argument("--verify-all-raw-hashes", action="store_true", help="Hash all 201 raw EDFs before & after")
    parser.add_argument("--output-root", type=pathlib.Path, default=PROCESSED_ROOT, help="Isolated output directory")
    parser.add_argument("--manifest-out", type=pathlib.Path, default=OUT_MANIFEST, help="Manifest CSV output path")
    args = parser.parse_args()

    ctx = load_phase20_context()
    # Record pre-run SHA-256 of target EDFs (and optionally all 201 raw EDFs)
    edf_targets: list[pathlib.Path] = []
    if args.verify_all_raw_hashes:
        edf_targets = sorted(pathlib.Path(p) for p in glob.glob("data/raw/**/*.edf", recursive=True))
    else:
        for pid, ses, run, _ in DEFAULT_REPRESENTATIVE_RUNS:
            edf_targets.extend(sorted((PROJECT_ROOT / "data" / "raw" / pid / ses / run).glob("*.edf")))

    pre_hashes = {p.as_posix(): compute_file_sha256(p) for p in edf_targets}

    all_rows: list[dict[str, Any]] = []
    for pid, ses, run, role in DEFAULT_REPRESENTATIVE_RUNS:
        rows = process_single_run(pid, ses, run, role, ctx=ctx, processed_root=args.output_root)
        all_rows.extend(rows)

    post_hashes = {p.as_posix(): compute_file_sha256(p) for p in edf_targets}
    if pre_hashes != post_hashes:
        raise RuntimeError("CRITICAL: Raw EDF SHA-256 hash mismatch detected after preprocessing!")

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    print(
        f"PHASE22_PREPROC_OK runs={len(DEFAULT_REPRESENTATIVE_RUNS)} bundles={len(all_rows)} "
        f"edfs_hash_verified={len(pre_hashes)} hash_unchanged={pre_hashes == post_hashes}"
    )


if __name__ == "__main__":
    main()
