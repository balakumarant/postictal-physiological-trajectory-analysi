"""Stages 1-5: Read-only EDF decoding, Phase 20 eligibility/mask loading, and gap-preserving segmentation."""

from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qc_edf_header  # noqa: E402

RAW_ROOT = PROJECT_ROOT / "data" / "raw"
SIDECAR_ROOT = PROJECT_ROOT / "data" / "metadata" / "cache" / "sidecars"
META_DIR = PROJECT_ROOT / "data" / "metadata"


@dataclass
class Phase20Context:
    """Authoritative read-only Phase 20 eligibility and mask lookup tables."""

    recording_qc: dict[tuple[str, str, str], dict[str, str]]
    channel_elig: dict[tuple[str, str, str, str, str], dict[str, str]]
    intervals_by_channel: dict[tuple[str, str, str, str, str], list[dict[str, str]]]
    events_by_run: dict[tuple[str, str, str], list[dict[str, str]]]


def compute_file_sha256(path: pathlib.Path) -> str:
    """Compute SHA-256 hex digest reading strictly in binary read-only mode."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def load_phase20_context(meta_dir: pathlib.Path = META_DIR) -> Phase20Context:
    """Load Phase 20 recording, channel, interval, and event eligibility tables (pure stdlib csv)."""
    recording_qc: dict[tuple[str, str, str], dict[str, str]] = {}
    with (meta_dir / "phase20_cohort_recording_qc.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            recording_qc[(r["participant_id"], r["session"], r["run"])] = r

    channel_elig: dict[tuple[str, str, str, str, str], dict[str, str]] = {}
    with (meta_dir / "phase20_channel_eligibility_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            channel_elig[(r["participant_id"], r["session"], r["run"], r["modality"], r["channel_label"])] = r

    intervals_by_channel: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    with (meta_dir / "phase20_cohort_interval_qc.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            k = (r["participant_id"], r["session"], r["run"], r["modality"], r["channel"])
            intervals_by_channel.setdefault(k, []).append(r)

    events_by_run: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with (meta_dir / "phase20_event_eligibility_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            events_by_run.setdefault((r["participant_id"], r["session"], r["run"]), []).append(r)
    for k in events_by_run:
        events_by_run[k].sort(key=lambda x: int(x["event_index"]))

    return Phase20Context(
        recording_qc=recording_qc,
        channel_elig=channel_elig,
        intervals_by_channel=intervals_by_channel,
        events_by_run=events_by_run,
    )


def build_valid_sample_mask(
    n_samples: int,
    intervals: list[dict[str, str]],
    exclude_info: bool = True,
) -> tuple[np.ndarray, int]:
    """Build boolean mask (True=valid clean sample, False=QC masked) strictly without bridging.

    By default masks ALL active defects (CRITICAL/HIGH/MODERATE/LOW) plus EOF_SHORT_PAD_BENIGN (INFO)
    so trailing zero-pad samples do not enter signal filters, while preserving clean signal elsewhere.
    """
    valid = np.ones(n_samples, dtype=bool)
    for iv in intervals:
        if (not exclude_info) and iv.get("severity") == "INFO":
            continue
        s0 = max(0, int(iv["start_sample"]))
        s1 = min(n_samples, int(iv["end_sample"]))
        if s1 > s0:
            valid[s0:s1] = False
    masked_count = int(n_samples - int(valid.sum()))
    return valid, masked_count


def split_contiguous_valid_segments(
    valid_mask: np.ndarray,
    min_samples: int = 1,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition valid_mask into contiguous [start_sample, end_sample) spans without bridging gaps.

    Returns (accepted_spans, rejected_short_spans).
    """
    m = np.asarray(valid_mask, dtype=bool)
    if m.size == 0 or not np.any(m):
        return [], []
    padded = np.concatenate(([False], m, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    accepted: list[tuple[int, int]] = []
    rejected: list[tuple[int, int]] = []
    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        if (s1 - s0) >= int(min_samples):
            accepted.append((s0, s1))
        else:
            rejected.append((s0, s1))
    return accepted, rejected


def load_run_edf_and_masks(
    participant_id: str,
    session: str,
    run: str,
    ctx: Phase20Context,
    raw_root: pathlib.Path = RAW_ROOT,
    sidecar_root: pathlib.Path = SIDECAR_ROOT,
) -> dict[str, Any]:
    """Decode all available EDFs for one FBTCS run read-only and attach Phase 20 masks & metadata."""
    rk = (participant_id, session, run)
    if rk not in ctx.recording_qc:
        raise KeyError(f"Run {rk} not found in Phase 20 cohort registry")
    run_dir = raw_root / participant_id / session / run
    rec_meta = ctx.recording_qc[rk]
    events = ctx.events_by_run[rk]

    modalities: dict[str, dict[str, Any]] = {}
    for mod in ("eeg", "ecg", "emg", "mov"):
        edf_path = run_dir / f"{participant_id}_{session}_task-szMonitoring_{run}_{mod}.edf"
        if not edf_path.exists():
            continue
        sidecar_path = sidecar_root / participant_id / session / mod / f"{edf_path.stem}.json"
        dec = qc_edf_header.validate_and_decode_edf(edf_path, sidecar_path=sidecar_path if sidecar_path.exists() else None)
        if not dec["structural_ok"]:
            raise ValueError(f"Structural validation failed for {edf_path}: {dec['structural_errors']}")
        sha256 = compute_file_sha256(edf_path)
        hdr = dec["header"]
        clock_tag = f"{hdr['startdate']} {hdr['starttime']}"

        ch_entries: dict[str, dict[str, Any]] = {}
        for ch in dec["channels"]:
            if ch["is_annotation"]:
                continue
            lbl = ch["label"]
            ck = (participant_id, session, run, mod, lbl)
            elig = ctx.channel_elig[ck]
            ivs = ctx.intervals_by_channel.get(ck, [])
            n_samp = int(ch["dig_1d"].size)
            valid_mask, masked_cnt = build_valid_sample_mask(n_samp, ivs, exclude_info=True)
            ch_entries[lbl] = {
                "channel_label": lbl,
                "fs_hz": float(ch["fs"]),
                "physical_dimension": ch["physical_dimension"],
                "phys_min_header": float(ch["phys_min"]),
                "phys_max_header": float(ch["phys_max"]),
                "dig_min_header": int(ch["dig_min"]),
                "dig_max_header": int(ch["dig_max"]),
                "dig_1d": ch["dig_1d"],
                "phys_1d": ch["phys_1d"],
                "valid_mask": valid_mask,
                "masked_sample_count": masked_cnt,
                "intervals": ivs,
                "eligibility": elig,
            }

        modalities[mod] = {
            "modality": mod,
            "edf_path": edf_path.as_posix(),
            "source_sha256": sha256,
            "edf_clock_start": clock_tag,
            "edf_format": hdr["format_classification"],
            "nominal_duration_s": float(hdr["nominal_duration_s"]),
            "channels": ch_entries,
        }

    return {
        "participant_id": participant_id,
        "session": session,
        "run": run,
        "recording_qc": rec_meta,
        "events": events,
        "event_ids": [e["event_id"] for e in events],
        "modalities": modalities,
    }
