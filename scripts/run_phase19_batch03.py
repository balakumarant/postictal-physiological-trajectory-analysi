"""Phase 19 — Batch 3: Controlled cohort screening manifest, download, and Phase 18 QC execution."""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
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
from run_phase19_batch02 import (  # noqa: E402
    AVAILABILITY_CSV,
    BASE_URL,
    INVENTORY_CSV,
    PHASE18_CONFIG_JSON,
    RAW_ROOT,
    SIDECAR_ROOT,
    _load_csv_map,
    download_from_manifest,
    write_csv,
)

PRIOR_MANIFESTS = (
    pathlib.Path("data/metadata/phase12_download_manifest.csv"),
    pathlib.Path("data/metadata/phase15_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch01_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch02_download_manifest.csv"),
)

OUT_MANIFEST = pathlib.Path("data/metadata/phase19_batch03_download_manifest.csv")
OUT_DL_REPORT = pathlib.Path("data/metadata/phase19_batch03_download_report.txt")
OUT_SUMMARY_CSV = pathlib.Path("data/metadata/phase19_batch03_cohort_qc_summary.csv")
OUT_CHANNELS_CSV = pathlib.Path("data/metadata/phase19_batch03_channel_quality_flags.csv")
OUT_INTERVALS_CSV = pathlib.Path("data/metadata/phase19_batch03_interval_quality_flags.csv")
OUT_WINDOWS_CSV = pathlib.Path("data/metadata/phase19_batch03_event_window_usability.csv")

BATCH03_SPECS: list[dict[str, str]] = [
    {
        "participant_id": "sub-015",
        "session": "ses-01",
        "run": "run-04",
        "selection_group": "Batch03_4Mod_12Mov_Short30sSeiz",
        "selection_reason": (
            "Unrepresented participant (asleep, left temporal FBTCS) with shortest 30.00 s seizure in the "
            "remaining pool, 72,621 s (20.17 h) overnight recording, 20,118 s postictal window, and 12 MOV ch."
        ),
    },
    {
        "participant_id": "sub-016",
        "session": "ses-01",
        "run": "run-03",
        "selection_group": "Batch03_4Mod_12Mov_Prolonged301s",
        "selection_reason": (
            "Unrepresented participant (awake, left-onset) with prolonged 301.00 s seizure early in an "
            "83,552 s (23.21 h) recording, longest 80,175 s (22.27 h) postictal observation, and 12 MOV ch."
        ),
    },
    {
        "participant_id": "sub-031",
        "session": "ses-01",
        "run": "run-03",
        "selection_group": "Batch03_4Mod_9MovCh_Asleep",
        "selection_reason": (
            "Unrepresented participant (asleep, left) with 9-channel MOV layout contrast inside a long "
            "66,620 s (18.51 h) overnight recording, 78.00 s seizure, and 10,088 s postictal tail."
        ),
    },
    {
        "participant_id": "sub-059",
        "session": "ses-01",
        "run": "run-02",
        "selection_group": "Batch03_4Mod_12Mov_Bilateral",
        "selection_reason": (
            "Unrepresented participant with bilateral clinical lateralization during asleep FBTCS (59.00 s), "
            "51,730 s (14.37 h) recording duration, 23,846 s postictal span, and 12 MOV ch."
        ),
    },
    {
        "participant_id": "sub-083",
        "session": "ses-01",
        "run": "run-32",
        "selection_group": "Batch03_4Mod_12Mov_CompactNight",
        "selection_reason": (
            "Unrepresented participant (asleep) providing compact 3,544 s (0.98 h) duration contrast, "
            "87.00 s seizure, 487.00 s (8.12 min) postictal observation, and 12 MOV ch."
        ),
    },
]


def _existing_25_runs() -> set[tuple[str, str, str]]:
    existing: set[tuple[str, str, str]] = set()
    for p in RAW_ROOT.rglob("*.edf"):
        parts = p.relative_to(RAW_ROOT).parts
        if len(parts) >= 3:
            existing.add((parts[0], parts[1], parts[2]))
    for mpath in PRIOR_MANIFESTS:
        if mpath.exists():
            with mpath.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    existing.add((row["participant_id"].strip(), row["session"].strip(), row["run"].strip()))
    return existing


def build_manifest(verify_remote: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Build and verify Batch 3 manifest against 25-run exclusion, CSVs, sidecars, and remote HEAD."""
    inv_map = _load_csv_map(INVENTORY_CSV, ("participant_id", "session", "run"))
    avail_map = _load_csv_map(AVAILABILITY_CSV, ("participant_id", "session", "run"))
    prior_runs = _existing_25_runs()

    errors: list[str] = []
    if len(prior_runs) != 25:
        errors.append(f"Expected 25 prior screened runs before Batch 3, found {len(prior_runs)}.")

    manifest_rows: list[dict[str, Any]] = []
    session = requests.Session() if verify_remote else None
    batch_total_bytes = 0
    run_payloads: list[tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]] = []

    for spec in BATCH03_SPECS:
        key = (spec["participant_id"], spec["session"], spec["run"])
        if key in prior_runs:
            errors.append(f"{key}: Run already present in prior 25-run corpus.")
            continue
        inv_r = inv_map.get(key)
        av_r = avail_map.get(key)
        if inv_r is None or av_r is None:
            errors.append(f"{key}: Missing from inventory or availability CSV.")
            continue

        mods = [m.strip() for m in av_r["available_modalities"].split("|") if m.strip()]
        inv_mods = [m.strip() for m in inv_r["available_modalities"].split("|") if m.strip()]
        if mods != inv_mods:
            errors.append(f"{key}: Modality mismatch inventory={inv_mods} vs availability={mods}.")
            continue

        run_files: list[dict[str, Any]] = []
        run_sum_bytes = 0
        for mod in mods:
            raw_edf_val = av_r.get(f"{mod}_edf_file", "").strip()
            sz_str = av_r.get(f"{mod}_edf_size_bytes", "").strip()
            sc_val = av_r.get(f"{mod}_sidecar_file", "").strip()
            if not raw_edf_val or not sz_str:
                errors.append(f"{key} {mod}: Missing edf path or size in availability CSV.")
                continue
            exp_bytes = int(float(sz_str))
            fname = pathlib.Path(raw_edf_val).name
            remote_path = raw_edf_val if "/" in raw_edf_val else f"{spec['participant_id']}/{spec['session']}/{mod}/{fname}"
            local_path = RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"] / fname
            sc_local = SIDECAR_ROOT / sc_val if "/" in sc_val else SIDECAR_ROOT / spec["participant_id"] / spec["session"] / mod / sc_val
            if not sc_local.exists():
                errors.append(f"{key} {mod}: Missing cached sidecar {sc_local}.")
            if local_path.exists():
                errors.append(f"{key} {mod}: Local file already exists ({local_path}); refusing overwrite.")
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
            errors.append(f"{key}: Availability byte sum {run_sum_bytes} != inventory {inv_total}.")
        expected_paths_set = {p.strip() for p in inv_r["expected_edf_paths"].split(";") if p.strip()}
        if expected_paths_set != {rf["remote_path"] for rf in run_files}:
            errors.append(f"{key}: Expected paths mismatch.")

        batch_total_bytes += run_sum_bytes
        run_payloads.append((spec, inv_r, run_files))

    for spec, inv_r, run_files in run_payloads:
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
                        errors.append(f"{rf['remote_path']}: {err_msg}")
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
                    "postictal_remaining_s": inv_r["min_postictal_remaining_s"],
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


def write_download_report(manifest_rows: list[dict[str, Any]]) -> None:
    total_exp = sum(int(r["expected_bytes"]) for r in manifest_rows)
    total_act = sum(int(r["actual_bytes"] or 0) for r in manifest_rows)
    n_ok = sum(1 for r in manifest_rows if r["download_result"] == "downloaded")
    lines = [
        "NeuroPulse-AI — Phase 19 Batch 3 Controlled Download Report",
        "=============================================================",
        "Source Dataset : SeizeIT2 (NEMAR on005873 v1.0.0)",
        f"Target Runs    : 5 runs ({len(manifest_rows)} EDF files expected)",
        f"Downloaded OK  : {n_ok}/{len(manifest_rows)} files",
        f"Expected Bytes : {total_exp:,} bytes ({total_exp / (1024**2):.4f} MiB)",
        f"Actual Bytes   : {total_act:,} bytes ({total_act / (1024**2):.4f} MiB)",
        "",
        "Per-Run Summary:",
    ]
    for spec in BATCH03_SPECS:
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


def run_batch03_qc() -> dict[str, Any]:
    """Execute the unaltered Phase 18 QC pipeline strictly on the 5 Batch 3 run directories."""
    cfg = load_qc_config(PHASE18_CONFIG_JSON)
    target_dirs = sorted(RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"] for spec in BATCH03_SPECS)
    missing = [str(d) for d in target_dirs if not d.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Batch 3 local directories: {missing}")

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
        f"PHASE19_BATCH03_QC_COMPLETE runs={len(res['summary_rows'])} "
        f"channels={len(res['channel_rows'])} intervals={len(res['interval_rows'])} "
        f"windows={len(res['window_rows'])} cats={dict(Counter(r['recording_category'] for r in res['summary_rows']))}",
        flush=True,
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
        run_batch03_qc()


if __name__ == "__main__":
    main()
