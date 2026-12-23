"""Component 8 & Task 5: Per-event preictal/ictal/early-postictal usability & window overlap."""

from __future__ import annotations

import csv
import pathlib
from typing import Any

import numpy as np


def load_fbtcs_events_from_inventory(inventory_csv: pathlib.Path) -> dict[tuple[str, str, str], list[dict[str, float]]]:
    """Load FBTCS (sz_foc_f2b) onset/duration records keyed by (participant_id, session, run)."""
    by_run: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    with inventory_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("eventType", "sz_foc_f2b").strip() != "sz_foc_f2b":
                continue
            key = (r["participant_id"].strip(), r["session"].strip(), r["run"].strip())
            onset = float(r["onset"])
            dur = float(r["duration"])
            by_run.setdefault(key, []).append(
                {
                    "onset_s": onset,
                    "duration_s": dur,
                    "end_s": onset + dur,
                    "recording_duration_s": float(r["recordingDuration"]) if r.get("recordingDuration") else 0.0,
                }
            )
    for k in by_run:
        by_run[k].sort(key=lambda x: x["onset_s"])
    return by_run


def detect_overlapping_event_spans(
    events: list[dict[str, float]],
    preictal_s: float = 60.0,
    postictal_s: float = 300.0,
) -> list[bool]:
    """Return boolean list indicating whether each event's analysis span overlaps another event's span."""
    spans = [(ev["onset_s"] - preictal_s, ev["end_s"] + postictal_s) for ev in events]
    overlaps = [False] * len(spans)
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if spans[i][0] < spans[j][1] and spans[j][0] < spans[i][1]:
                overlaps[i] = True
                overlaps[j] = True
    return overlaps


def evaluate_run_event_windows(
    pid: str,
    ses: str,
    run: str,
    events: list[dict[str, float]],
    channel_qc_results: list[dict[str, Any]],
    sync_status: str,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute availability, quality-masked usability, and affected interval counts per event window."""
    pre_s = float(cfg["event_windows"]["preictal_s"])
    post_s = float(cfg["event_windows"]["postictal_s"])
    overlaps = detect_overlapping_event_spans(events, pre_s, post_s)
    rows: list[dict[str, Any]] = []

    for ev_idx, ev in enumerate(events, start=1):
        on, edur, eend = ev["onset_s"], ev["duration_s"], ev["end_s"]
        windows = [
            ("preictal_60s", on - pre_s, on),
            ("ictal", on, eend),
            ("early_postictal_300s", eend, eend + post_s),
        ]
        for wname, wt0, wt1 in windows:
            for item in channel_qc_results:
                mod = item["modality"]
                ch = item["channel"]
                qc = item["qc"]
                fs = float(ch["fs"])
                n_total = int(ch["dig_1d"].size)
                unusable_mask: np.ndarray = qc["unusable_mask"]

                exp_samples = max(0, int(round((wt1 - wt0) * fs)))
                i0 = max(0, int(round(wt0 * fs)))
                i1 = min(n_total, int(round(wt1 * fs)))
                act_samples = max(0, i1 - i0)
                struct_pct = 100.0 * act_samples / exp_samples if exp_samples > 0 else 0.0

                seg_bad = unusable_mask[i0:i1]
                masked_samples = int(seg_bad.sum())
                usable_samples = act_samples - masked_samples
                usable_pct = 100.0 * usable_samples / exp_samples if exp_samples > 0 else 0.0

                # Count active-defect intervals overlapping this [wt0, wt1) window (excluding INFO stationary/benign).
                aff_cnt = 0
                for iv in qc["intervals"]:
                    if iv["severity"] == "INFO":
                        continue
                    it0, it1 = float(iv["start_time_s"]), float(iv["end_time_s"])
                    if it0 < wt1 and it1 > wt0:
                        aff_cnt += 1

                rows.append(
                    {
                        "participant_id": pid,
                        "session": ses,
                        "run": run,
                        "event_index": ev_idx,
                        "event_count_in_run": len(events),
                        "overlaps_other_event_window": overlaps[ev_idx - 1],
                        "fbtcs_onset_s": f"{on:.2f}",
                        "fbtcs_duration_s": f"{edur:.2f}",
                        "window_name": wname,
                        "window_start_s": f"{wt0:.2f}",
                        "window_end_s": f"{wt1:.2f}",
                        "modality": mod,
                        "channel": ch["label"],
                        "channel_category": qc["channel_category"],
                        "fs_hz": f"{fs:.1f}",
                        "expected_samples": exp_samples,
                        "actual_samples": act_samples,
                        "structural_available_pct": f"{struct_pct:.2f}",
                        "usable_samples": usable_samples,
                        "signal_quality_usable_pct": f"{usable_pct:.2f}",
                        "masked_samples": masked_samples,
                        "affected_interval_count": aff_cnt,
                        "cross_modal_sync_status": sync_status,
                    }
                )
    return rows
