"""Automated integrity and accounting tests for Phase 20 consolidated cohort & eligibility artifacts."""

from __future__ import annotations

import csv
import json
import pathlib
from collections import Counter

META = pathlib.Path("data/metadata")


def _read(name: str) -> list[dict[str, str]]:
    with (META / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_phase20_full_cohort_accounting_and_no_duplicates() -> None:
    p14 = _read("phase14_cohort_screening_inventory.csv")
    rec = _read("phase20_cohort_recording_qc.csv")
    ch = _read("phase20_cohort_channel_qc.csv")
    iv = _read("phase20_cohort_interval_qc.csv")
    win = _read("phase20_event_window_usability.csv")
    ch_elig = _read("phase20_channel_eligibility_matrix.csv")
    ev_elig = _read("phase20_event_eligibility_matrix.csv")
    acc = _read("phase20_acc_anomaly_cohort_summary.csv")

    # Exact counts
    assert len(p14) == 53
    assert len(rec) == 53
    assert len(ev_elig) == 55
    assert len(ch) == 759
    assert len(ch_elig) == 759
    assert len(iv) == 5372
    assert len(win) == 2373
    assert len(acc) == 288

    # Unique runs match 1-to-1
    p14_keys = {(r["participant_id"], r["session"], r["run"]) for r in p14}
    rec_keys = [(r["participant_id"], r["session"], r["run"]) for r in rec]
    assert len(set(rec_keys)) == 53
    assert set(rec_keys) == p14_keys
    assert len({r["participant_id"] for r in rec}) == 37

    # All 55 events unique & accounted for
    ev_keys = [(r["participant_id"], r["session"], r["run"], r["event_index"]) for r in ev_elig]
    assert len(set(ev_keys)) == 55
    assert set((r["participant_id"], r["session"], r["run"], r["event_index"]) for r in win) == set(ev_keys)

    # Channel QC & eligibility 1-to-1 match and Phase 17/18 window alignment
    ch_map = {(r["participant_id"], r["session"], r["run"], r["modality"], r["channel_label"]): r for r in ch}
    assert len(ch_map) == 759
    for wr in win:
        c = ch_map[(wr["participant_id"], wr["session"], wr["run"], wr["modality"], wr["channel"])]
        assert wr["channel_category"] == c["channel_category"]


def test_phase20_known_exclusions_and_truncations_preserved() -> None:
    ch_elig = _read("phase20_channel_eligibility_matrix.csv")
    ev_elig = _read("phase20_event_eligibility_matrix.csv")
    rec = _read("phase20_cohort_recording_qc.csv")

    excluded = {
        (r["participant_id"], r["run"], r["channel_label"]): r
        for r in ch_elig
        if r["production_qc_classification"] == "CHANNEL_EXCLUSION_RECOMMENDED"
    }
    expected_excluded = {
        ("sub-124", "run-47", "EEG SD GYR B"),
        ("sub-125", "run-21", "EEG SD GYR B"),
        ("sub-125", "run-21", "EEG SD ACC Z"),
        ("sub-125", "run-21", "ECGEMG SD ACC Z"),
        ("sub-125", "run-37", "EEG SD ACC Z"),
        ("sub-125", "run-37", "ECGEMG SD ACC Z"),
        ("sub-068", "run-05", "EEG SD ACC Z"),
        ("sub-068", "run-05", "ECGEMG SD ACC Z"),
    }
    assert set(excluded.keys()) == expected_excluded
    for row in excluded.values():
        assert row["eligible_for_feature_extraction"] == "FALSE_EXCLUDED"
        assert row["physical_calibration_defensible"] == "False"
        assert row["exclusion_or_masking_reason"] != "NONE"

    # All 6 known postictal truncations (<300 s) preserved and never zero-filled or marked full
    trunc = {(r["participant_id"], r["run"]): r for r in ev_elig if r["postictal_truncated"] == "True"}
    assert set(trunc.keys()) == {
        ("sub-115", "run-52"),
        ("sub-125", "run-37"),
        ("sub-093", "run-63"),
        ("sub-025", "run-04"),
        ("sub-116", "run-24"),
        ("sub-121", "run-80"),
    }
    for row in trunc.values():
        assert row["eligible_full_300s_postictal_recovery"] == "False"
        assert row["eligible_partial_postictal_censored"] == "True"
        assert float(row["early_postictal_300s_available_pct"]) < 100.0

    # Sync stays UNVERIFIED & Phase 18 config unchanged
    for rr in rec:
        assert rr["cross_modal_sync_status"].startswith("UNVERIFIED")
    for er in ev_elig:
        assert er["eligible_cross_modal_sample_sync_graph"] == "False_SYNC_UNVERIFIED"
    cfg = json.loads((META / "phase18_qc_configuration.json").read_text(encoding="utf-8"))
    assert cfg["version"] == "1.1.0"
    assert Counter(r["recording_category"] for r in rec) == {
        "PASS": 5,
        "PASS_WITH_MASKS": 39,
        "REVIEW_REQUIRED": 9,
    }
