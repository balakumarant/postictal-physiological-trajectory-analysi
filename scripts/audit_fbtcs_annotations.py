"""Phase 6: Participant-level FBTCS (sz_foc_f2b) metadata audit for SeizeIT2.

Retrieves ONLY lightweight NEMAR directory listings (?format=json) and EEG
event annotation files (*_events.tsv), caches them under data/metadata/cache/,
and outputs:
  - data/metadata/fbtcs_event_inventory.csv
  - data/metadata/fbtcs_audit_report.txt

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
ROOT_JSON_PATH = pathlib.Path("data/metadata/nemar_root_v1.0.0.json")
CACHE_DIR = pathlib.Path("data/metadata/cache")
INVENTORY_CSV_PATH = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")
AUDIT_REPORT_PATH = pathlib.Path("data/metadata/fbtcs_audit_report.txt")

TARGET_EVENT = "sz_foc_f2b"
MAX_WORKERS = 4
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
REQUEST_PAUSE_SECONDS = 0.05

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a per-thread requests.Session for connection reuse."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": "NeuroPulse-AI-MetadataAudit/1.0"})
        _thread_local.session = session
    return _thread_local.session


def fetch_cached_bytes(
    relative_url: str,
    cache_path: pathlib.Path,
    is_json_listing: bool = False,
) -> tuple[bytes | None, str | None]:
    """Fetch content with local file caching and conservative retry/backoff.

    Returns (content_bytes, error_message).
    """
    if cache_path.exists():
        return cache_path.read_bytes(), None

    if not is_json_listing and not relative_url.endswith("events.tsv"):
        return None, f"Refused non-events.tsv file download: {relative_url}"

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
                if is_json_listing:
                    # Validate JSON before caching.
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


def extract_run_label(filename: str) -> str:
    """Extract BIDS run identifier (e.g., 'run-01') from an events.tsv filename."""
    match = re.search(r"(run-[^_]+)", filename)
    return match.group(1) if match else "n/a"


def inspect_participant(participant_id: str) -> dict[str, Any]:
    """Inspect directory structure and locate EEG events.tsv files for one subject."""
    result: dict[str, Any] = {
        "participant_id": participant_id,
        "sessions": [],
        "modalities_by_session": {},
        "events_files": [],
        "errors": [],
    }

    sub_json, err = fetch_dir_json(participant_id)
    if err or sub_json is None:
        result["errors"].append(err or f"Missing directory JSON for {participant_id}")
        return result

    sub_children = sub_json.get("children", [])
    sub_dirs = [c["name"] for c in sub_children if c.get("kind") == "dir"]
    session_dirs = sorted(d for d in sub_dirs if d.startswith("ses-"))
    direct_dirs = sorted(d for d in sub_dirs if not d.startswith("ses-"))

    # Handle session-structured directories and any sessionless direct modality dirs.
    targets: list[tuple[str, str]] = []
    for ses in session_dirs:
        result["sessions"].append(ses)
        ses_json, ses_err = fetch_dir_json(f"{participant_id}/{ses}")
        if ses_err or ses_json is None:
            result["errors"].append(ses_err or f"Missing session JSON for {participant_id}/{ses}")
            continue
        mods = sorted(
            c["name"] for c in ses_json.get("children", []) if c.get("kind") == "dir"
        )
        result["modalities_by_session"][ses] = mods
        if "eeg" in mods:
            targets.append((ses, f"{participant_id}/{ses}/eeg"))

    if direct_dirs:
        result["modalities_by_session"]["no_session"] = direct_dirs
        if "eeg" in direct_dirs:
            targets.append(("no_session", f"{participant_id}/eeg"))

    for ses_label, eeg_rel_path in targets:
        eeg_json, eeg_err = fetch_dir_json(eeg_rel_path)
        if eeg_err or eeg_json is None:
            result["errors"].append(eeg_err or f"Missing eeg JSON for {eeg_rel_path}")
            continue

        for entry in eeg_json.get("children", []):
            name = entry.get("name", "")
            if entry.get("kind") == "file" and name.endswith("events.tsv"):
                rel_file = f"{eeg_rel_path}/{name}"
                cache_file = CACHE_DIR / "events" / rel_file
                raw, file_err = fetch_cached_bytes(rel_file, cache_file, is_json_listing=False)
                if file_err or raw is None:
                    result["errors"].append(file_err or f"Failed to fetch {rel_file}")
                    continue

                result["events_files"].append(
                    {
                        "participant_id": participant_id,
                        "session": ses_label,
                        "run": extract_run_label(name),
                        "path": rel_file,
                        "size": entry.get("size", len(raw)),
                        "cache_path": cache_file,
                    }
                )

    return result


def is_missing(value: str | None) -> bool:
    """Check whether a BIDS TSV field value is missing."""
    if value is None:
        return True
    return value.strip().lower() in ("", "n/a", "na", "nan", "null", "none")


def main() -> None:
    if not ROOT_JSON_PATH.exists():
        raise FileNotFoundError(f"Missing root metadata JSON: {ROOT_JSON_PATH}")

    root_data = json.loads(ROOT_JSON_PATH.read_text(encoding="utf-8"))
    participants = sorted(
        c["name"]
        for c in root_data.get("children", [])
        if c.get("kind") == "dir" and c.get("name", "").startswith("sub-")
    )

    subject_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for res in executor.map(inspect_participant, participants):
            subject_results.append(res)

    subject_results.sort(key=lambda r: r["participant_id"])

    all_errors: list[str] = []
    subjects_with_events_files: list[str] = []
    subjects_without_events_files: list[str] = []
    all_event_files: list[dict[str, Any]] = []
    modality_combos: Counter[tuple[str, ...]] = Counter()
    session_counts_per_subject: Counter[int] = Counter()

    for res in subject_results:
        all_errors.extend(res["errors"])
        session_counts_per_subject[len(res["sessions"])] += 1
        for mods in res["modalities_by_session"].values():
            modality_combos[tuple(mods)] += 1
        if res["events_files"]:
            subjects_with_events_files.append(res["participant_id"])
            all_event_files.extend(res["events_files"])
        else:
            subjects_without_events_files.append(res["participant_id"])

    # Parse all retrieved events.tsv files using csv module.
    observed_schemas: Counter[tuple[str, ...]] = Counter()
    total_annotations = 0
    event_type_counts: Counter[str] = Counter()
    fbtcs_rows: list[dict[str, str]] = []
    fbtcs_by_participant: Counter[str] = Counter()
    fbtcs_by_session_run: Counter[tuple[str, str]] = Counter()
    parse_errors: list[str] = []

    for ef in all_event_files:
        cache_path: pathlib.Path = ef["cache_path"]
        try:
            with cache_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fieldnames = tuple(reader.fieldnames or [])
                observed_schemas[fieldnames] += 1

                for row in reader:
                    total_annotations += 1
                    ev_type = (row.get("eventType") or "").strip()
                    event_type_counts[ev_type] += 1
                    if ev_type == TARGET_EVENT:
                        record: dict[str, str] = {
                            "participant_id": ef["participant_id"],
                            "session": ef["session"],
                            "run": ef["run"],
                            "events_file_path": ef["path"],
                        }
                        for col in fieldnames:
                            val = row.get(col)
                            record[col] = "" if val is None else val
                        fbtcs_rows.append(record)
                        fbtcs_by_participant[ef["participant_id"]] += 1
                        fbtcs_by_session_run[(ef["session"], ef["run"])] += 1
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            parse_errors.append(f"Parse error in {ef['path']}: {exc}")

    all_errors.extend(parse_errors)

    # Determine CSV output columns cleanly while preserving original values.
    base_cols = ["participant_id", "session", "run", "events_file_path"]
    preferred_event_cols = [
        "onset",
        "duration",
        "eventType",
        "lateralization",
        "localization",
        "vigilance",
        "confidence",
        "channels",
        "dateTime",
        "recordingDuration",
    ]
    extra_cols = sorted(
        {
            k
            for row in fbtcs_rows
            for k in row.keys()
            if k not in base_cols and k not in preferred_event_cols
        }
    )
    csv_columns = base_cols + preferred_event_cols + extra_cols

    INVENTORY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INVENTORY_CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns)
        writer.writeheader()
        for row in fbtcs_rows:
            writer.writerow({col: row.get(col, "") for col in csv_columns})

    # Compute missing value statistics for important FBTCS fields.
    important_fields = [
        "onset",
        "duration",
        "lateralization",
        "localization",
        "vigilance",
        "confidence",
        "channels",
        "dateTime",
        "recordingDuration",
    ]
    missing_counts: dict[str, int] = {}
    for field in important_fields:
        missing_counts[field] = sum(1 for r in fbtcs_rows if is_missing(r.get(field)))

    unique_fbtcs_participants = sorted(fbtcs_by_participant.keys())
    zero_fbtcs_with_files = sorted(
        pid for pid in subjects_with_events_files if pid not in fbtcs_by_participant
    )

    lines: list[str] = [
        "NeuroPulse-AI — SeizeIT2 Participant-Level FBTCS (sz_foc_f2b) Audit Report",
        "===========================================================================",
        "",
        "1. Dataset & Audit Scope",
        "------------------------",
        "- Repository: NEMAR",
        "- Dataset ID: on005873",
        "- Version: v1.0.0",
        f"- Target Event: {TARGET_EVENT} (Focal onset seizure that propagates to a bilateral tonic-clonic seizure)",
        "- Scope: Lightweight metadata-only audit (directory JSONs and *_events.tsv only; no EDF downloads)",
        "",
        "2. Dataset-Level Summary Statistics",
        "-----------------------------------",
        f"1. Participants inspected: {len(participants)}",
        f"2. Participants with event annotation files (*_events.tsv): {len(subjects_with_events_files)}",
        f"   Participants without event annotation files: {len(subjects_without_events_files)}",
        f"3. Event annotation files retrieved: {len(all_event_files)}",
        f"4. Total annotations across all retrieved files: {total_annotations}",
        f"5. Total FBTCS ({TARGET_EVENT}) events: {len(fbtcs_rows)}",
        f"6. Unique participants with >=1 FBTCS event: {len(unique_fbtcs_participants)}",
        f"   Participants with event files but 0 FBTCS events: {len(zero_fbtcs_with_files)}",
        f"   Errors / incomplete requests: {len(all_errors)}",
        "",
        "3. Directory Structure & Schema Observations",
        "--------------------------------------------",
        f"- Session count per participant distribution: {dict(sorted(session_counts_per_subject.items()))}",
        "- Modality directory combinations across inspected sessions:",
    ]
    for combo, count in sorted(modality_combos.items()):
        lines.append(f"  - {list(combo)}: {count} session(s)")

    lines.append("- Observed *_events.tsv header schemas across retrieved files:")
    for schema, count in observed_schemas.items():
        lines.append(f"  - ({count} file(s)): {list(schema)}")

    if subjects_without_events_files:
        lines.append(f"- Participants without event annotation files: {subjects_without_events_files}")

    lines.extend([
        "",
        f"4. Participant-Wise FBTCS ({TARGET_EVENT}) Event Counts ({len(unique_fbtcs_participants)} participants)",
        "--------------------------------------------------------------------------------",
    ])
    for pid in unique_fbtcs_participants:
        lines.append(f"- {pid}: {fbtcs_by_participant[pid]}")

    lines.extend([
        "",
        f"5. FBTCS ({TARGET_EVENT}) Events per Session and Run",
        "-----------------------------------------------------",
    ])
    for (ses, run), count in sorted(fbtcs_by_session_run.items()):
        lines.append(f"- {ses} / {run}: {count}")

    lines.extend([
        "",
        f"6. Missing Values in FBTCS ({TARGET_EVENT}) Annotation Fields (out of {len(fbtcs_rows)} events)",
        "-----------------------------------------------------------------------------------",
        "(Missing defined as empty string or 'n/a'/'NA'/'NaN'/'null'/'none'.)",
    ])
    for field in important_fields:
        lines.append(f"- {field}: {missing_counts[field]} missing / {len(fbtcs_rows) - missing_counts[field]} present")

    lines.extend([
        "",
        "7. Observed eventType Counts Across Entire Dataset (All Annotations)",
        "--------------------------------------------------------------------",
    ])
    for ev_type, count in event_type_counts.most_common():
        lines.append(f"- {ev_type or '<empty>'}: {count}")

    lines.extend([
        "",
        "8. Errors & Incomplete Requests",
        "-------------------------------",
    ])
    if all_errors:
        for err in all_errors:
            lines.append(f"- {err}")
    else:
        lines.append("- None (all requests and TSV parses completed with 0 errors).")

    AUDIT_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"PARTICIPANTS_INSPECTED={len(participants)}")
    print(f"PARTICIPANTS_WITH_EVENTS_FILES={len(subjects_with_events_files)}")
    print(f"EVENTS_FILES_RETRIEVED={len(all_event_files)}")
    print(f"TOTAL_ANNOTATIONS={total_annotations}")
    print(f"TOTAL_FBTCS={len(fbtcs_rows)}")
    print(f"UNIQUE_FBTCS_PARTICIPANTS={len(unique_fbtcs_participants)}")
    print(f"ERRORS={len(all_errors)}")


if __name__ == "__main__":
    main()
