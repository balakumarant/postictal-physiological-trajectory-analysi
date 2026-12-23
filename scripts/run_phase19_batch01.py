"""Phase 19 — Batch 1: Controlled cohort screening manifest, download, and Phase 18 QC execution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import pathlib
import sys
import time
from collections import Counter
from typing import Any

import requests

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.qc_config import load_qc_config  # noqa: E402
import run_cohort_qc  # noqa: E402

BASE_URL = "https://data.nemar.org/on005873/v1.0.0"
INVENTORY_CSV = pathlib.Path("data/metadata/phase14_cohort_screening_inventory.csv")
AVAILABILITY_CSV = pathlib.Path("data/metadata/fbtcs_multimodal_availability.csv")
EVENTS_CSV = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")
PHASE12_MANIFEST = pathlib.Path("data/metadata/phase12_download_manifest.csv")
PHASE15_MANIFEST = pathlib.Path("data/metadata/phase15_download_manifest.csv")
PHASE18_CONFIG_JSON = pathlib.Path("data/metadata/phase18_qc_configuration.json")

RAW_ROOT = pathlib.Path("data/raw")
SIDECAR_ROOT = pathlib.Path("data/metadata/cache/sidecars")
OUT_MANIFEST = pathlib.Path("data/metadata/phase19_batch01_download_manifest.csv")
OUT_DL_REPORT = pathlib.Path("data/metadata/phase19_batch01_download_report.txt")
OUT_SUMMARY_CSV = pathlib.Path("data/metadata/phase19_batch01_cohort_qc_summary.csv")
OUT_CHANNELS_CSV = pathlib.Path("data/metadata/phase19_batch01_channel_quality_flags.csv")
OUT_INTERVALS_CSV = pathlib.Path("data/metadata/phase19_batch01_interval_quality_flags.csv")
OUT_WINDOWS_CSV = pathlib.Path("data/metadata/phase19_batch01_event_window_usability.csv")

CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 3

BATCH01_SPECS: list[dict[str, str]] = [
    {
        "participant_id": "sub-032",
        "session": "ses-01",
        "run": "run-05",
        "selection_group": "Batch01_4Mod_Tier2_Compact",
        "selection_reason": (
            "Unrepresented Tier-2 participant with all 4 modalities (EEG/ECG/EMG/MOV), "
            "compact 2,942 s duration (8.29 MiB), 146 s seizure, and 1,211 s postictal span."
        ),
    },
    {
        "participant_id": "sub-064",
        "session": "ses-01",
        "run": "run-01",
        "selection_group": "Batch01_4Mod_Tier2_Long",
        "selection_reason": (
            "Unrepresented Tier-2 participant with all 4 modalities (EEG/ECG/EMG/MOV), "
            "long multi-hour recording (34,231 s / 9.51 h, 101.34 MiB), 288 s seizure, and 19,844 s postictal window."
        ),
    },
    {
        "participant_id": "sub-078",
        "session": "ses-01",
        "run": "run-26",
        "selection_group": "Batch01_4Mod_Tier2_LongSeizure",
        "selection_reason": (
            "Unrepresented Tier-2 participant with all 4 modalities (EEG/ECG/EMG/MOV), "
            "unusually prolonged 661 s FBTCS event inside a 17,640 s run (52.22 MiB) with 7,835 s postictal tail."
        ),
    },
    {
        "participant_id": "sub-093",
        "session": "ses-01",
        "run": "run-63",
        "selection_group": "Batch01_4Mod_Tier2_ShortPostictal",
        "selection_reason": (
            "Unrepresented Tier-2 participant with all 4 modalities (EEG/ECG/EMG/MOV), "
            "boundary-test case with only 49 s remaining postictal (< 300 s window) in a 3,561 s run (10.55 MiB)."
        ),
    },
    {
        "participant_id": "sub-121",
        "session": "ses-01",
        "run": "run-66",
        "selection_group": "Batch01_Partial_3Mod_NoMOV",
        "selection_reason": (
            "Partial-modality contrast (EEG/ECG/EMG only; missing MOV) in the only remaining partial-modality "
            "participant among the 38 uninspected runs (1,144 s, 2.61 MiB); also checks within-subject consistency vs run-64."
        ),
    },
]


def _load_csv_map(path: pathlib.Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    out: dict[tuple[str, ...], dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            k = tuple(row[kf].strip() for kf in key_fields)
            out[k] = row
    return out


def _existing_downloaded_runs() -> set[tuple[str, str, str]]:
    existing: set[tuple[str, str, str]] = set()
    for p in RAW_ROOT.rglob("*.edf"):
        parts = p.relative_to(RAW_ROOT).parts
        if len(parts) >= 3:
            existing.add((parts[0], parts[1], parts[2]))
    for mpath in (PHASE12_MANIFEST, PHASE15_MANIFEST):
        if mpath.exists():
            with mpath.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    existing.add((row["participant_id"].strip(), row["session"].strip(), row["run"].strip()))
    return existing


def build_manifest(verify_remote: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Build and strictly cross-check the 5-run Batch 1 manifest against project metadata and remote HEAD."""
    inv_map = _load_csv_map(INVENTORY_CSV, ("participant_id", "session", "run"))
    avail_map = _load_csv_map(AVAILABILITY_CSV, ("participant_id", "session", "run"))
    prior_runs = _existing_downloaded_runs()

    errors: list[str] = []
    manifest_rows: list[dict[str, Any]] = []
    session = requests.Session() if verify_remote else None
    batch_total_bytes = 0

    # First pass: validate metadata consistency across CSVs and local paths
    run_payloads: list[tuple[dict[str, str], dict[str, str], dict[str, str], list[dict[str, Any]]]] = []
    for spec in BATCH01_SPECS:
        key = (spec["participant_id"], spec["session"], spec["run"])
        if key in prior_runs:
            errors.append(f"{key}: Run already exists in Phase 1-18 local/manifest dataset.")
            continue
        inv_r = inv_map.get(key)
        av_r = avail_map.get(key)
        if inv_r is None or av_r is None:
            errors.append(f"{key}: Missing from inventory or availability CSV.")
            continue

        mods = [m.strip() for m in av_r["available_modalities"].split("|") if m.strip()]
        inv_mods = [m.strip() for m in inv_r["available_modalities"].split("|") if m.strip()]
        if mods != inv_mods:
            errors.append(f"{key}: Modality mismatch between inventory {inv_mods} and availability {mods}.")
            continue

        run_files: list[dict[str, Any]] = []
        run_sum_bytes = 0
        for mod in mods:
            edf_col = f"{mod}_edf_file"
            size_col = f"{mod}_edf_size_bytes"
            sc_col = f"{mod}_sidecar_file"
            raw_edf_val = av_r.get(edf_col, "").strip()
            sz_str = av_r.get(size_col, "").strip()
            sc_val = av_r.get(sc_col, "").strip()
            if not raw_edf_val or not sz_str:
                errors.append(f"{key} {mod}: Missing {edf_col} or {size_col} in availability CSV.")
                continue
            exp_bytes = int(float(sz_str))
            fname = pathlib.Path(raw_edf_val).name
            remote_path = raw_edf_val if "/" in raw_edf_val else f"{spec['participant_id']}/{spec['session']}/{mod}/{fname}"
            local_path = RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"] / fname
            sc_local = SIDECAR_ROOT / sc_val if "/" in sc_val else SIDECAR_ROOT / spec["participant_id"] / spec["session"] / mod / sc_val
            if not sc_local.exists():
                errors.append(f"{key} {mod}: Missing cached sidecar {sc_local}.")
            if local_path.exists():
                errors.append(f"{key} {mod}: Target local file already exists ({local_path}); refusing overwrite.")
            run_sum_bytes += exp_bytes
            run_files.append(
                {
                    "mod": mod,
                    "fname": fname,
                    "remote_path": remote_path,
                    "remote_url": f"{BASE_URL}/{remote_path}",
                    "local_path": local_path.as_posix(),
                    "expected_bytes": exp_bytes,
                }
            )

        inv_total = int(float(inv_r["remote_total_size_bytes"]))
        if run_sum_bytes != inv_total:
            errors.append(
                f"{key}: Sum of availability EDF bytes ({run_sum_bytes}) != inventory total ({inv_total})."
            )
        expected_paths_set = {p.strip() for p in inv_r["expected_edf_paths"].split(";") if p.strip()}
        built_paths_set = {rf["remote_path"] for rf in run_files}
        if expected_paths_set != built_paths_set:
            errors.append(f"{key}: Expected paths {expected_paths_set} != built paths {built_paths_set}.")

        batch_total_bytes += run_sum_bytes
        run_payloads.append((spec, inv_r, av_r, run_files))

    for spec, inv_r, _av_r, run_files in run_payloads:
        run_total = sum(rf["expected_bytes"] for rf in run_files)
        for rf in run_files:
            head_status: str | int = "not_checked"
            head_bytes: str | int = ""
            meta_ok = len(errors) == 0
            err_msg = ""
            if session is not None:
                try:
                    resp = session.head(rf["remote_url"], timeout=30, allow_redirects=True)
                    head_status = resp.status_code
                    cl = resp.headers.get("Content-Length", "")
                    head_bytes = int(cl) if cl.isdigit() else ""
                    if resp.status_code != 200:
                        meta_ok = False
                        err_msg = f"HEAD HTTP {resp.status_code}"
                        errors.append(f"{rf['remote_path']}: HEAD HTTP {resp.status_code}")
                    elif head_bytes != rf["expected_bytes"]:
                        meta_ok = False
                        err_msg = f"HEAD size {head_bytes} != expected {rf['expected_bytes']}"
                        errors.append(f"{rf['remote_path']}: {err_msg}")
                except Exception as exc:  # noqa: BLE001
                    meta_ok = False
                    head_status = "error"
                    err_msg = repr(exc)
                    errors.append(f"{rf['remote_path']}: HEAD error {exc!r}")

            manifest_rows.append(
                {
                    "participant_id": spec["participant_id"],
                    "session": spec["session"],
                    "run": spec["run"],
                    "selection_group": spec["selection_group"],
                    "selection_reason": spec["selection_reason"],
                    "fbtcs_event_count": inv_r["fbtcs_event_count"],
                    "fbtcs_onsets_s": inv_r["fbtcs_onsets_s"],
                    "fbtcs_durations_s": inv_r["fbtcs_durations_s"],
                    "recording_duration_s": inv_r["recording_duration_s"],
                    "available_modalities": inv_r["available_modalities"],
                    "modality": rf["mod"],
                    "edf_filename": rf["fname"],
                    "remote_path": rf["remote_path"],
                    "remote_url": rf["remote_url"],
                    "local_path": rf["local_path"],
                    "expected_bytes": rf["expected_bytes"],
                    "run_expected_total_bytes": run_total,
                    "batch_expected_total_bytes": batch_total_bytes,
                    "remote_head_status": head_status,
                    "remote_head_bytes": head_bytes,
                    "metadata_consistent": meta_ok,
                    "actual_bytes": "",
                    "size_match": "",
                    "http_status": "",
                    "download_result": "planned",
                    "sha256": "",
                    "error_message": err_msg,
                }
            )
    return manifest_rows, errors


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def download_from_manifest(manifest_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stream-download verified EDF files without overwriting existing local recordings."""
    for r in manifest_rows:
        if not bool(r["metadata_consistent"]) or r["metadata_consistent"] == "False":
            raise RuntimeError(f"Refusing download due to inconsistent metadata: {r['remote_path']} ({r['error_message']})")

    session = requests.Session()
    for r in manifest_rows:
        local_p = pathlib.Path(r["local_path"])
        exp_bytes = int(r["expected_bytes"])
        if local_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing EDF file: {local_p}")

        local_p.parent.mkdir(parents=True, exist_ok=True)
        part_p = local_p.with_suffix(".edf.part")
        if part_p.exists():
            part_p.unlink()

        last_err = ""
        http_status: str | int = ""
        sha_hex = ""
        actual_bytes = 0
        ok = False

        for attempt in range(1, MAX_RETRIES + 1):
            hasher = hashlib.sha256()
            actual_bytes = 0
            try:
                with session.get(r["remote_url"], stream=True, timeout=(30, 120)) as resp:
                    http_status = resp.status_code
                    if resp.status_code != 200:
                        last_err = f"Attempt {attempt}: HTTP {resp.status_code}"
                        continue
                    with part_p.open("wb") as out_f:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if not chunk:
                                continue
                            out_f.write(chunk)
                            hasher.update(chunk)
                            actual_bytes += len(chunk)
                if actual_bytes != exp_bytes:
                    last_err = f"Attempt {attempt}: byte count {actual_bytes} != expected {exp_bytes}"
                    if part_p.exists():
                        part_p.unlink()
                    continue
                os.replace(part_p, local_p)
                sha_hex = hasher.hexdigest()
                ok = True
                last_err = ""
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"Attempt {attempt}: {exc!r}"
                if part_p.exists():
                    part_p.unlink()
                if attempt < MAX_RETRIES:
                    time.sleep(2.0 * attempt)

        r["actual_bytes"] = actual_bytes if ok else (local_p.stat().st_size if local_p.exists() else 0)
        r["size_match"] = ok and (actual_bytes == exp_bytes)
        r["http_status"] = http_status
        r["download_result"] = "downloaded" if ok else "failed"
        r["sha256"] = sha_hex
        r["error_message"] = last_err
        print(
            f"[{'OK' if ok else 'FAIL'}] {r['participant_id']}/{r['run']} {r['modality']} "
            f"bytes={actual_bytes}/{exp_bytes} http={http_status} sha256={sha_hex[:12]}",
            flush=True,
        )
    return manifest_rows


def write_download_report(manifest_rows: list[dict[str, Any]]) -> None:
    total_exp = sum(int(r["expected_bytes"]) for r in manifest_rows)
    total_act = sum(int(r["actual_bytes"] or 0) for r in manifest_rows)
    n_ok = sum(1 for r in manifest_rows if r["download_result"] == "downloaded")
    lines = [
        "NeuroPulse-AI — Phase 19 Batch 1 Controlled Download Report",
        "=============================================================",
        f"Source Dataset : SeizeIT2 (NEMAR on005873 v1.0.0)",
        f"Target Runs    : 5 runs ({len(manifest_rows)} EDF files expected)",
        f"Downloaded OK  : {n_ok}/{len(manifest_rows)} files",
        f"Expected Bytes : {total_exp:,} bytes ({total_exp / (1024**2):.4f} MiB)",
        f"Actual Bytes   : {total_act:,} bytes ({total_act / (1024**2):.4f} MiB)",
        "",
        "Per-Run Summary:",
    ]
    for spec in BATCH01_SPECS:
        rows = [r for r in manifest_rows if r["participant_id"] == spec["participant_id"] and r["run"] == spec["run"]]
        r_exp = sum(int(r["expected_bytes"]) for r in rows)
        r_act = sum(int(r["actual_bytes"] or 0) for r in rows)
        r_ok = sum(1 for r in rows if r["download_result"] == "downloaded")
        lines.append(
            f"- {spec['participant_id']}/{spec['session']}/{spec['run']} ({spec['selection_group']}): "
            f"{r_ok}/{len(rows)} files | {r_act:,}/{r_exp:,} bytes ({r_act/(1024**2):.2f} MiB) | {spec['selection_reason']}"
        )
    lines.append("")
    lines.append("File Verification Details:")
    for r in manifest_rows:
        lines.append(
            f"  * {r['local_path']} | HTTP={r['http_status']} | {r['actual_bytes']}/{r['expected_bytes']} B | "
            f"size_match={r['size_match']} | sha256={r['sha256']}"
        )
    OUT_DL_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch01_qc() -> dict[str, Any]:
    """Execute the unaltered Phase 18 QC pipeline strictly on the 5 Batch 1 run directories."""
    cfg = load_qc_config(PHASE18_CONFIG_JSON)
    target_dirs = sorted(
        RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"]
        for spec in BATCH01_SPECS
    )
    missing = [str(d) for d in target_dirs if not d.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Batch 1 local directories: {missing}")

    orig_discover = run_cohort_qc.discover_run_dirs
    try:
        run_cohort_qc.discover_run_dirs = lambda _root: target_dirs
        res = run_cohort_qc.run_cohort_qc(RAW_ROOT, cfg)
    finally:
        run_cohort_qc.discover_run_dirs = orig_discover

    write_csv(OUT_SUMMARY_CSV, res["summary_rows"])
    write_csv(OUT_CHANNELS_CSV, res["channel_rows"])
    write_csv(OUT_INTERVALS_CSV, res["interval_rows"])
    write_csv(OUT_WINDOWS_CSV, res["window_rows"])
    print(
        f"PHASE19_BATCH01_QC_COMPLETE runs={len(res['summary_rows'])} "
        f"channels={len(res['channel_rows'])} intervals={len(res['interval_rows'])} "
        f"windows={len(res['window_rows'])} cats={dict(Counter(r['recording_category'] for r in res['summary_rows']))}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--verify-remote", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--qc-only", action="store_true")
    args = parser.parse_args()

    if args.manifest_only or args.download:
        rows, errors = build_manifest(verify_remote=args.verify_remote or args.download)
        write_csv(OUT_MANIFEST, rows)
        if errors:
            print("MANIFEST_ERRORS:", errors)
            sys.exit(2)
        tot_b = rows[0]["batch_expected_total_bytes"] if rows else 0
        print(f"MANIFEST_OK files={len(rows)} total_bytes={tot_b} ({tot_b / (1024**2):.4f} MiB)")

    if args.download:
        with OUT_MANIFEST.open("r", encoding="utf-8", newline="") as f:
            loaded_rows = list(csv.DictReader(f))
        updated = download_from_manifest(loaded_rows)
        write_csv(OUT_MANIFEST, updated)
        write_download_report(updated)
        if any(r["download_result"] != "downloaded" for r in updated):
            sys.exit(3)

    if args.qc_only:
        run_batch01_qc()


if __name__ == "__main__":
    main()
