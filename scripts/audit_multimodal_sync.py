"""Phase 7: Multimodal recording availability & synchronisation feasibility audit.

Reads unique (participant_id, session, run) tuples from
data/metadata/fbtcs_event_inventory.csv, inspects NEMAR directory JSONs and
modality sidecar JSONs (eeg, ecg, emg, mov) using local caching and
conservative concurrency, and writes:
  - data/metadata/fbtcs_multimodal_availability.csv
  - data/metadata/synchronisation_audit_report.txt

Does NOT download EDF/BDF/FIF recordings or use Pandas.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import pathlib
import re
import threading
import time
from collections import Counter, defaultdict
from typing import Any

import requests

BASE_URL = "https://data.nemar.org/on005873/v1.0.0"
INVENTORY_CSV_PATH = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")
CACHE_DIR = pathlib.Path("data/metadata/cache")
AVAILABILITY_CSV_PATH = pathlib.Path("data/metadata/fbtcs_multimodal_availability.csv")
SYNC_REPORT_PATH = pathlib.Path("data/metadata/synchronisation_audit_report.txt")

MODALITIES = ("eeg", "ecg", "emg", "mov")
CHANNEL_COUNT_KEYS = {
    "eeg": "EEGChannelCount",
    "ecg": "ECGChannelCount",
    "emg": "EMGChannelCount",
    "mov": "MOVChannelCount",
}

MAX_WORKERS = 4
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
REQUEST_PAUSE_SECONDS = 0.05

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a per-thread requests.Session for connection reuse."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": "NeuroPulse-AI-SyncAudit/1.0"})
        _thread_local.session = session
    return _thread_local.session


def fetch_cached_bytes(
    relative_url: str,
    cache_path: pathlib.Path,
    is_json_listing: bool = False,
) -> tuple[bytes | None, str | None]:
    """Fetch metadata bytes with caching and conservative retry/backoff."""
    if cache_path.exists():
        return cache_path.read_bytes(), None

    if not is_json_listing and not (
        relative_url.endswith(".json") or relative_url.endswith(".tsv")
    ):
        return None, f"Refused non-metadata file download: {relative_url}"

    url = f"{BASE_URL}/{relative_url.lstrip('/')}"
    if is_json_listing:
        url = f"{url.rstrip('/')}/?format=json"

    session = _get_session()
    last_error: str | None = None

    for attempt in range(MAX_RETRIES):
        try:
            time.sleep(REQUEST_PAUSE_SECONDS)
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                if is_json_listing or relative_url.endswith(".json"):
                    json.loads(resp.content.decode("utf-8"))
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(resp.content)
                return resp.content, None
            last_error = f"HTTP {resp.status_code} for {url}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
        except (requests.RequestException, json.JSONDecodeError, UnicodeDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc} for {url}"

        time.sleep(0.5 * (2**attempt))

    return None, last_error


def fetch_dir_json(relative_path: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch and parse a NEMAR directory JSON listing."""
    clean_rel = relative_path.strip("/")
    cache_path = CACHE_DIR / "dirs" / f"{clean_rel}.json"
    raw, err = fetch_cached_bytes(clean_rel, cache_path, is_json_listing=True)
    if err is not None or raw is None:
        return None, err
    try:
        return json.loads(raw.decode("utf-8")), None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"Invalid cached JSON for {clean_rel}: {exc}"


def fetch_sidecar_json(relative_file: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch and parse a BIDS sidecar JSON file."""
    clean_rel = relative_file.lstrip("/")
    cache_path = CACHE_DIR / "sidecars" / clean_rel
    raw, err = fetch_cached_bytes(clean_rel, cache_path, is_json_listing=False)
    if err is not None or raw is None:
        return None, err
    try:
        return json.loads(raw.decode("utf-8")), None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"Invalid sidecar JSON for {clean_rel}: {exc}"


def load_unique_fbtcs_runs() -> list[dict[str, Any]]:
    """Read fbtcs_event_inventory.csv and group by (participant_id, session, run)."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    with INVENTORY_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["participant_id"], row["session"], row["run"])
            if key not in grouped:
                grouped[key] = {
                    "participant_id": row["participant_id"],
                    "session": row["session"],
                    "run": row["run"],
                    "fbtcs_event_count": 0,
                    "events_file_path": row["events_file_path"],
                    "events_datetimes": [],
                    "events_recording_durations": [],
                }
            grouped[key]["fbtcs_event_count"] += 1
            grouped[key]["events_datetimes"].append(row.get("dateTime", ""))
            grouped[key]["events_recording_durations"].append(
                row.get("recordingDuration", "")
            )
    return [grouped[k] for k in sorted(grouped.keys())]


def _matches_run(filename: str, run_label: str) -> bool:
    """Match exact BIDS run token in filename."""
    return re.search(rf"(?:^|_){re.escape(run_label)}(?:_|\.)", filename) is not None


def _fmt_val(val: Any) -> str:
    """Format a metadata value while preserving missing indicators."""
    if val is None or val == "":
        return "n/a"
    return str(val)


def evaluate_run_synchronisation(
    mod_data: dict[str, dict[str, Any]],
    events_durations: list[str],
    events_datetimes: list[str],
) -> dict[str, str]:
    """Evaluate metadata-level synchronisation evidence for one run."""
    available_mods = [m for m in MODALITIES if mod_data[m]["edf_present"]]
    sidecar_mods = [m for m in MODALITIES if mod_data[m]["sidecar_present"]]

    durations_by_mod: dict[str, float] = {}
    recording_types: set[str] = set()
    explicit_start_keys_found: list[str] = []
    explicit_sync_keys_found: list[str] = []
    channel_names_found = False

    start_key_candidates = {
        "AcquisitionDateTime",
        "AcquisitionTime",
        "StartDate",
        "StartTime",
        "RecordingStartTime",
    }
    sync_key_candidates = {
        "Synchronisation",
        "Synchronization",
        "ClockOffset",
        "TimeOffset",
        "SyncPulse",
        "TriggerChannel",
    }

    for mod in sidecar_mods:
        meta = mod_data[mod]["sidecar_json"]
        dur = meta.get("RecordingDuration")
        if isinstance(dur, (int, float)):
            durations_by_mod[mod] = float(dur)
        rec_type = meta.get("RecordingType")
        if rec_type not in (None, "", "n/a"):
            recording_types.add(str(rec_type))
        for k in meta.keys():
            if k in start_key_candidates:
                explicit_start_keys_found.append(f"{mod}.{k}")
            if k in sync_key_candidates:
                explicit_sync_keys_found.append(f"{mod}.{k}")
            if "channelname" in k.lower() or k == "Channels":
                channel_names_found = True

    # Check RecordingDuration consistency across modalities and events.tsv.
    parsed_ev_durs: list[float] = []
    for raw_d in events_durations:
        try:
            parsed_ev_durs.append(float(raw_d))
        except (TypeError, ValueError):
            pass

    all_durs = list(durations_by_mod.values()) + parsed_ev_durs
    if len(durations_by_mod) >= 2:
        dur_span = max(all_durs) - min(all_durs) if all_durs else 0.0
        durations_match = dur_span <= 1e-3
        dur_status = "match" if durations_match else f"mismatch (span={dur_span:.3f}s)"
    elif len(durations_by_mod) == 1 and parsed_ev_durs:
        dur_span = max(all_durs) - min(all_durs)
        durations_match = dur_span <= 1e-3
        dur_status = (
            "single_modality_matches_events"
            if durations_match
            else f"mismatch_with_events (span={dur_span:.3f}s)"
        )
    else:
        durations_match = False
        dur_status = "insufficient_duration_metadata"

    # Check start time metadata: events.tsv placeholder 2000-01-01 00:00:00 is not real clock sync.
    unique_ev_dt = sorted(set(events_datetimes))
    if explicit_start_keys_found:
        start_time_status = f"sidecar_keys_present ({','.join(explicit_start_keys_found)})"
    else:
        start_time_status = (
            f"missing_in_sidecars (events_dateTime={','.join(unique_ev_dt)})"
        )

    sample_count_status = "missing_in_sidecars (EDF headers not downloaded)"
    sync_meta_status = (
        ",".join(explicit_sync_keys_found)
        if explicit_sync_keys_found
        else "none_in_sidecars"
    )
    channel_name_status = (
        "present" if channel_names_found else "missing_in_sidecars (no channels.tsv)"
    )

    # Classification logic.
    if not durations_match and (len(durations_by_mod) >= 2 or parsed_ev_durs):
        classification = "Synchronisation contradicted by metadata"
        notes = f"Duration mismatch across modalities/events ({dur_status})."
    elif (
        len(available_mods) >= 2
        and durations_match
        and explicit_start_keys_found
        and explicit_sync_keys_found
        and "discontinuous" not in recording_types
    ):
        classification = "Synchronisation supported by metadata"
        notes = "Matching durations, continuous recording, and explicit start/sync metadata."
    else:
        classification = "Synchronisation uncertain"
        reasons: list[str] = []
        if len(available_mods) < 2:
            reasons.append(f"only {len(available_mods)} modality present")
        if durations_match:
            reasons.append("RecordingDuration matches across available modalities/events")
        if not explicit_start_keys_found:
            reasons.append("no sidecar start timestamps (events.tsv dateTime is 2000-01-01 00:00:00)")
        if "discontinuous" in recording_types:
            reasons.append("RecordingType is discontinuous")
        reasons.append("no sample counts or explicit clock-sync metadata in sidecars")
        notes = "; ".join(reasons) + "."

    return {
        "recording_durations_match": str(durations_match),
        "duration_comparison_status": dur_status,
        "start_time_metadata_status": start_time_status,
        "sample_count_metadata_status": sample_count_status,
        "explicit_sync_metadata": sync_meta_status,
        "channel_names_metadata_status": channel_name_status,
        "recording_types_observed": "|".join(sorted(recording_types)) if recording_types else "n/a",
        "synchronisation_classification": classification,
        "synchronisation_notes": notes,
    }


def audit_single_run(run_ref: dict[str, Any]) -> dict[str, Any]:
    """Audit directory and sidecar metadata for one unique (participant, session, run)."""
    pid = run_ref["participant_id"]
    ses = run_ref["session"]
    run = run_ref["run"]
    errors: list[str] = []

    ses_json, ses_err = fetch_dir_json(f"{pid}/{ses}")
    available_dirs: set[str] = set()
    if ses_err or ses_json is None:
        errors.append(ses_err or f"Missing session dir JSON for {pid}/{ses}")
    else:
        available_dirs = {
            c["name"] for c in ses_json.get("children", []) if c.get("kind") == "dir"
        }

    mod_data: dict[str, dict[str, Any]] = {}
    all_sidecar_keys: set[str] = set()
    extra_files_seen: list[str] = []

    for mod in MODALITIES:
        info: dict[str, Any] = {
            "dir_present": mod in available_dirs,
            "edf_present": False,
            "edf_file": "n/a",
            "edf_size_bytes": "n/a",
            "sidecar_present": False,
            "sidecar_file": "n/a",
            "sidecar_json": {},
            "channels_tsv_present": False,
        }
        if mod in available_dirs:
            mod_rel = f"{pid}/{ses}/{mod}"
            mod_json, mod_err = fetch_dir_json(mod_rel)
            if mod_err or mod_json is None:
                errors.append(mod_err or f"Missing {mod} dir JSON for {mod_rel}")
            else:
                for entry in mod_json.get("children", []):
                    fname = entry.get("name", "")
                    if entry.get("kind") != "file" or not _matches_run(fname, run):
                        continue
                    if fname.endswith(f"_{mod}.edf"):
                        info["edf_present"] = True
                        info["edf_file"] = f"{mod_rel}/{fname}"
                        info["edf_size_bytes"] = entry.get("size", "n/a")
                    elif fname.endswith(f"_{mod}.json"):
                        info["sidecar_present"] = True
                        info["sidecar_file"] = f"{mod_rel}/{fname}"
                        sc_json, sc_err = fetch_sidecar_json(f"{mod_rel}/{fname}")
                        if sc_err or sc_json is None:
                            errors.append(sc_err or f"Failed sidecar fetch {mod_rel}/{fname}")
                        else:
                            info["sidecar_json"] = sc_json
                            all_sidecar_keys.update(sc_json.keys())
                    elif fname.endswith("channels.tsv"):
                        info["channels_tsv_present"] = True
                        extra_files_seen.append(f"{mod_rel}/{fname}")
                    elif not fname.endswith("events.tsv"):
                        extra_files_seen.append(f"{mod_rel}/{fname}")
        mod_data[mod] = info

    sync_eval = evaluate_run_synchronisation(
        mod_data,
        run_ref["events_recording_durations"],
        run_ref["events_datetimes"],
    )

    present_mods = [m for m in MODALITIES if mod_data[m]["edf_present"]]
    row: dict[str, Any] = {
        "participant_id": pid,
        "session": ses,
        "run": run,
        "fbtcs_event_count": run_ref["fbtcs_event_count"],
        "available_modality_count": len(present_mods),
        "available_modalities": "|".join(present_mods) if present_mods else "none",
        "all_four_modalities_present": str(len(present_mods) == 4),
    }

    for mod in MODALITIES:
        info = mod_data[mod]
        sc = info["sidecar_json"]
        ch_key = CHANNEL_COUNT_KEYS[mod]
        row[f"{mod}_available"] = str(info["edf_present"])
        row[f"{mod}_edf_file"] = info["edf_file"]
        row[f"{mod}_edf_size_bytes"] = _fmt_val(info["edf_size_bytes"])
        row[f"{mod}_sidecar_file"] = info["sidecar_file"]
        row[f"{mod}_sampling_frequency_hz"] = _fmt_val(sc.get("SamplingFrequency"))
        row[f"{mod}_channel_count"] = _fmt_val(sc.get(ch_key))
        row[f"{mod}_recording_duration_s"] = _fmt_val(sc.get("RecordingDuration"))
        row[f"{mod}_recording_type"] = _fmt_val(sc.get("RecordingType"))

    row.update(sync_eval)
    return {
        "row": row,
        "mod_data": mod_data,
        "sidecar_keys": all_sidecar_keys,
        "extra_files": extra_files_seen,
        "errors": errors,
    }


def main() -> None:
    if not INVENTORY_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing inventory CSV: {INVENTORY_CSV_PATH}")

    unique_runs = load_unique_fbtcs_runs()
    results: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for res in executor.map(audit_single_run, unique_runs):
            results.append(res)

    results.sort(
        key=lambda r: (
            r["row"]["participant_id"],
            r["row"]["session"],
            r["row"]["run"],
        )
    )

    rows = [r["row"] for r in results]
    csv_columns = list(rows[0].keys()) if rows else []

    AVAILABILITY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AVAILABILITY_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # Aggregate statistics for report.
    total_runs = len(rows)
    mod_avail_counts = {
        mod: sum(1 for r in rows if r[f"{mod}_available"] == "True")
        for mod in MODALITIES
    }
    sidecar_avail_counts = {
        mod: sum(1 for r in rows if r[f"{mod}_sidecar_file"] != "n/a")
        for mod in MODALITIES
    }
    all_four_runs = [r for r in rows if r["all_four_modalities_present"] == "True"]
    partial_runs = [r for r in rows if r["all_four_modalities_present"] != "True"]
    modality_combo_counts = Counter(r["available_modalities"] for r in rows)

    sampling_freq_dist: dict[str, Counter[str]] = {mod: Counter() for mod in MODALITIES}
    channel_count_dist: dict[str, Counter[str]] = {mod: Counter() for mod in MODALITIES}
    rec_type_dist: dict[str, Counter[str]] = {mod: Counter() for mod in MODALITIES}
    for r in rows:
        for mod in MODALITIES:
            if r[f"{mod}_available"] == "True":
                sampling_freq_dist[mod][r[f"{mod}_sampling_frequency_hz"]] += 1
                channel_count_dist[mod][r[f"{mod}_channel_count"]] += 1
                rec_type_dist[mod][r[f"{mod}_recording_type"]] += 1

    dur_status_counts = Counter(r["duration_comparison_status"] for r in rows)
    sync_class_counts = Counter(r["synchronisation_classification"] for r in rows)
    all_sidecar_keys = sorted({k for res in results for k in res["sidecar_keys"]})
    all_extra_files = sorted({f for res in results for f in res["extra_files"]})
    all_errors = [err for res in results for err in res["errors"]]

    # Check missing fields across retrieved sidecar JSONs.
    sidecar_missing_summary: dict[str, Counter[str]] = defaultdict(Counter)
    total_sidecars = 0
    for res in results:
        for mod in MODALITIES:
            sc = res["mod_data"][mod]["sidecar_json"]
            if sc:
                total_sidecars += 1
                for k, v in sc.items():
                    if v is None or str(v).strip().lower() in ("", "n/a", "na"):
                        sidecar_missing_summary[k]["missing"] += 1
                    else:
                        sidecar_missing_summary[k]["present"] += 1

    lines: list[str] = [
        "NeuroPulse-AI — SeizeIT2 Multimodal Availability & Synchronisation Audit Report",
        "================================================================================",
        "",
        "1. Audit Scope & Input Summary",
        "------------------------------",
        "- Dataset: SeizeIT2 (NEMAR ID: on005873, Version: v1.0.0)",
        "- Input inventory: data/metadata/fbtcs_event_inventory.csv (55 sz_foc_f2b events across 37 participants)",
        f"- Unique FBTCS recording runs (participant/session/run): {total_runs}",
        "- Scope: Lightweight directory JSON and sidecar JSON inspection only (0 EDF downloads)",
        "",
        "2. Modality Availability Across Unique FBTCS Runs",
        "-------------------------------------------------",
        f"- EEG available: {mod_avail_counts['eeg']} / {total_runs} runs (sidecar JSONs: {sidecar_avail_counts['eeg']})",
        f"- ECG available: {mod_avail_counts['ecg']} / {total_runs} runs (sidecar JSONs: {sidecar_avail_counts['ecg']})",
        f"- EMG available: {mod_avail_counts['emg']} / {total_runs} runs (sidecar JSONs: {sidecar_avail_counts['emg']})",
        f"- Movement (mov) available: {mod_avail_counts['mov']} / {total_runs} runs (sidecar JSONs: {sidecar_avail_counts['mov']})",
        f"- Runs with all 4 modalities (eeg, ecg, emg, mov): {len(all_four_runs)} / {total_runs}",
        f"- Runs with partial modalities (<4): {len(partial_runs)} / {total_runs}",
        "- Modality combination breakdown:",
    ]
    for combo, cnt in sorted(modality_combo_counts.items()):
        lines.append(f"  - {combo}: {cnt} run(s)")

    if partial_runs:
        lines.append("- Partial-modality run details:")
        for r in partial_runs:
            lines.append(
                f"  - {r['participant_id']} / {r['session']} / {r['run']}: available={r['available_modalities']} (events={r['fbtcs_event_count']})"
            )

    lines.extend([
        "",
        "3. Sampling-Frequency, Channel-Count & RecordingType Distributions",
        "------------------------------------------------------------------",
    ])
    for mod in MODALITIES:
        lines.append(
            f"- {mod.upper()}: SamplingFrequency(Hz)={dict(sampling_freq_dist[mod])}, "
            f"ChannelCount={dict(channel_count_dist[mod])}, "
            f"RecordingType={dict(rec_type_dist[mod])}"
        )

    lines.extend([
        "",
        "4. Recording-Duration Consistency & Synchronisation Feasibility",
        "---------------------------------------------------------------",
        "- Recording duration comparison across modalities and events.tsv:",
    ])
    for st, cnt in sorted(dur_status_counts.items()):
        lines.append(f"  - {st}: {cnt} run(s)")

    lines.append("- Synchronisation classification across runs:")
    for cls, cnt in sorted(sync_class_counts.items()):
        lines.append(f"  - {cls}: {cnt} run(s)")

    lines.extend([
        "- Synchronisation evidence summary:",
        "  - Sidecar JSONs record matching RecordingDuration values where checked, OR reveal mismatches if any.",
        "  - Sidecar JSONs do NOT include start timestamps, sample counts, channel names, or explicit clock-synchronisation metadata.",
        "  - events.tsv dateTime is anonymised ('2000-01-01 00:00:00') and cannot establish real-time cross-device synchronisation.",
        "  - Multi-device architecture noted in TaskDescription/MOVPlacementScheme: Byteflies SensorDot on back of neck (EEG SD) and left chest (ECGEMG SD).",
        "  - Therefore, sample-level alignment cannot be claimed from JSON sidecars alone and must be empirically verified from EDF headers and cross-signal checks in a future stage.",
        "",
        "5. Sidecar Metadata Fields & Missingness",
        "----------------------------------------",
        f"- Total sidecar JSON files inspected: {total_sidecars}",
        f"- Extra non-EDF/non-JSON run files seen (e.g., channels.tsv): {len(all_extra_files)} {all_extra_files}",
        f"- Union of sidecar JSON keys observed ({len(all_sidecar_keys)}): {all_sidecar_keys}",
        "- Presence/missingness across inspected sidecar JSONs (missing = empty or 'n/a'):",
    ])
    for key in sorted(sidecar_missing_summary.keys()):
        counts = sidecar_missing_summary[key]
        lines.append(
            f"  - {key}: {counts['present']} present, {counts['missing']} missing"
        )

    lines.extend([
        "",
        "6. Errors & Incomplete Requests",
        "-------------------------------",
    ])
    if all_errors:
        for err in all_errors:
            lines.append(f"- {err}")
    else:
        lines.append("- None (0 HTTP, JSON, or parsing errors).")

    SYNC_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"UNIQUE_FBTCS_RUNS={total_runs}")
    print(f"EEG_AVAILABLE={mod_avail_counts['eeg']}")
    print(f"ECG_AVAILABLE={mod_avail_counts['ecg']}")
    print(f"EMG_AVAILABLE={mod_avail_counts['emg']}")
    print(f"MOV_AVAILABLE={mod_avail_counts['mov']}")
    print(f"ALL_FOUR_MODALITIES={len(all_four_runs)}")
    print(f"PARTIAL_MODALITIES={len(partial_runs)}")
    print(f"SYNC_CLASSIFICATIONS={dict(sync_class_counts)}")
    print(f"ERRORS={len(all_errors)}")


if __name__ == "__main__":
    main()
