"""Phase 19 — Batch 4: Controlled cohort screening manifest, download, and Phase 18 QC execution."""

from __future__ import annotations

import argparse
import csv
import json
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

import numpy as np

from src.qc_config import load_qc_config  # noqa: E402
import qc_edf_header  # noqa: E402
import qc_signal_quality  # noqa: E402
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

EVENT_INVENTORY_CSV = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")

PRIOR_MANIFESTS = (
    pathlib.Path("data/metadata/representative_recording_plan.csv"),
    pathlib.Path("data/metadata/phase12_download_manifest.csv"),
    pathlib.Path("data/metadata/phase15_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch01_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch02_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch03_download_manifest.csv"),
)

OUT_MANIFEST = pathlib.Path("data/metadata/phase19_batch04_download_manifest.csv")
OUT_DL_REPORT = pathlib.Path("data/metadata/phase19_batch04_download_report.txt")
OUT_SUMMARY_CSV = pathlib.Path("data/metadata/phase19_batch04_cohort_qc_summary.csv")
OUT_CHANNELS_CSV = pathlib.Path("data/metadata/phase19_batch04_channel_quality_flags.csv")
OUT_INTERVALS_CSV = pathlib.Path("data/metadata/phase19_batch04_interval_quality_flags.csv")
OUT_WINDOWS_CSV = pathlib.Path("data/metadata/phase19_batch04_event_window_usability.csv")
OUT_EXPLORATORY_JSON = pathlib.Path(
    r"C:\Users\LENOVO\.gemini\antigravity\brain\5776c1aa-fe5d-4894-a89a-53ce263a3573\scratch\phase19_batch04_exploratory_mov_impulses.json"
)

BATCH04_SPECS: list[dict[str, str]] = [
    {
        "participant_id": "sub-017",
        "session": "ses-01",
        "run": "run-01",
        "selection_group": "Batch04_4Mod_12Mov_Awake_LeftPar_Post625s",
        "selection_reason": (
            "Unrepresented participant with awake left-parietal FBTCS (only parietal localization in remaining pool), "
            "4 modalities (12 MOV ch), 22,027 s (6.12 h) recording, 134.00 s seizure, and 625.00 s (10.42 min) postictal span."
        ),
    },
    {
        "participant_id": "sub-019",
        "session": "ses-01",
        "run": "run-07",
        "selection_group": "Batch04_4Mod_9Mov_Awake_BiCenPar_LongPost",
        "selection_reason": (
            "Unrepresented participant with awake bilateral central-parietal FBTCS, 9-channel MOV layout contrast, "
            "79,202 s (22.00 h) overnight recording, 154.00 s seizure, and longest 45,283.00 s (12.58 h) postictal observation."
        ),
    },
    {
        "participant_id": "sub-027",
        "session": "ses-01",
        "run": "run-07",
        "selection_group": "Batch04_4Mod_12Mov_Asleep_LeftTemp_Short55s",
        "selection_reason": (
            "Unrepresented participant with asleep left-temporal FBTCS, shortest 55.00 s seizure among unrepresented runs, "
            "4 modalities (12 MOV ch), 70,542 s (19.59 h) overnight recording, and 11,081.00 s postictal window."
        ),
    },
    {
        "participant_id": "sub-069",
        "session": "ses-01",
        "run": "run-33",
        "selection_group": "Batch04_4Mod_12Mov_Asleep_RightFront",
        "selection_reason": (
            "Unrepresented participant with asleep right-frontal FBTCS, compact 19,640 s (5.46 h) recording duration, "
            "113.00 s seizure, 1,759.00 s (29.32 min) postictal window, and 4 modalities (12 MOV ch)."
        ),
    },
    {
        "participant_id": "sub-080",
        "session": "ses-01",
        "run": "run-15",
        "selection_group": "Batch04_4Mod_12Mov_Awake_RightTemp_Long199s",
        "selection_reason": (
            "Unrepresented participant with awake right-temporal FBTCS, longest 199.00 s seizure among unrepresented runs, "
            "4 modalities (12 MOV ch), 20,960 s (5.82 h) recording, and 7,517.00 s (2.09 h) postictal observation."
        ),
    },
]


def _reconcile_30_runs() -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]], list[str]]:
    """Reconcile data/raw/ against prior manifests (including representative_recording_plan for sub-085/run-42)."""
    local_runs: set[tuple[str, str, str]] = set()
    for p in RAW_ROOT.rglob("*.edf"):
        parts = p.relative_to(RAW_ROOT).parts
        if len(parts) >= 3:
            local_runs.add((parts[0], parts[1], parts[2]))

    manifest_runs: set[tuple[str, str, str]] = set()
    for mpath in PRIOR_MANIFESTS:
        if mpath.exists():
            with mpath.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    key = (row["participant_id"].strip(), row["session"].strip(), row["run"].strip())
                    if mpath.name == "representative_recording_plan.csv" and key != ("sub-085", "ses-01", "run-42"):
                        continue
                    manifest_runs.add(key)

    errs: list[str] = []
    if len(local_runs) != 30:
        errs.append(f"Expected 30 local screened runs under data/raw, found {len(local_runs)}.")
    if local_runs != manifest_runs:
        errs.append(
            f"Local vs manifest mismatch: only_local={sorted(local_runs - manifest_runs)}, "
            f"only_manifest={sorted(manifest_runs - local_runs)}"
        )
    return local_runs, manifest_runs, errs


def build_manifest(verify_remote: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Build and verify Batch 4 manifest against 30-run exclusion, CSVs, sidecars, and remote HEAD."""
    inv_map = _load_csv_map(INVENTORY_CSV, ("participant_id", "session", "run"))
    avail_map = _load_csv_map(AVAILABILITY_CSV, ("participant_id", "session", "run"))
    ev_rows: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with EVENT_INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ev_rows.setdefault((row["participant_id"].strip(), row["session"].strip(), row["run"].strip()), []).append(row)

    prior_runs, _, errs = _reconcile_30_runs()
    errors: list[str] = list(errs)

    remaining_pool = [k for k in inv_map if k not in prior_runs]
    if len(remaining_pool) != 23:
        errors.append(f"Expected 23 remaining uninspected runs in inventory, found {len(remaining_pool)}.")

    manifest_rows: list[dict[str, Any]] = []
    session = requests.Session() if verify_remote else None
    batch_total_bytes = 0
    run_payloads: list[tuple[dict[str, str], dict[str, str], dict[str, str], list[dict[str, str]], list[dict[str, Any]]]] = []

    selected_participants: set[str] = set()
    prior_participants = {p for p, _, _ in prior_runs}

    for spec in BATCH04_SPECS:
        key = (spec["participant_id"], spec["session"], spec["run"])
        if key in prior_runs:
            errors.append(f"{key}: Run already present in prior 30-run corpus.")
            continue
        if spec["participant_id"] in prior_participants:
            errors.append(f"{key}: Participant {spec['participant_id']} already screened in prior 30 runs.")
            continue
        if spec["participant_id"] in selected_participants:
            errors.append(f"{key}: Duplicate participant within Batch 4.")
            continue
        selected_participants.add(spec["participant_id"])

        inv_r = inv_map.get(key)
        av_r = avail_map.get(key)
        e_list = ev_rows.get(key, [])
        if inv_r is None or av_r is None or not e_list:
            errors.append(f"{key}: Missing from inventory, availability, or event inventory CSV.")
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
        run_payloads.append((spec, inv_r, av_r, e_list, run_files))

    for spec, inv_r, av_r, e_list, run_files in run_payloads:
        run_total = sum(rf["expected_bytes"] for rf in run_files)
        vigs = ";".join(e["vigilance"] for e in e_list)
        lats = ";".join(e["lateralization"] for e in e_list)
        locs = ";".join(e["localization"] for e in e_list)
        mov_ch = av_r.get("mov_channel_count", "")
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
                    "vigilance": vigs,
                    "lateralization": lats,
                    "localization": locs,
                    "mov_channel_count": mov_ch,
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
        "NeuroPulse-AI — Phase 19 Batch 4 Controlled Download Report",
        "=============================================================",
        "Source Dataset : SeizeIT2 (NEMAR on005873 v1.0.0)",
        f"Target Runs    : 5 runs ({len(manifest_rows)} EDF files expected)",
        f"Downloaded OK  : {n_ok}/{len(manifest_rows)} files",
        f"Expected Bytes : {total_exp:,} bytes ({total_exp / (1024**2):.4f} MiB)",
        f"Actual Bytes   : {total_act:,} bytes ({total_act / (1024**2):.4f} MiB)",
        "",
        "Per-Run Summary:",
    ]
    for spec in BATCH04_SPECS:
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


def run_exploratory_mov_impulse_diagnostic(target_dirs: list[pathlib.Path]) -> dict[str, Any]:
    """Read-only Phase 19C-style diagnostic for periodic single-sample MOV impulses (NOT part of Phase 18 QC)."""
    results: dict[str, Any] = {}
    for run_dir in target_dirs:
        parts = run_dir.relative_to(RAW_ROOT).parts
        run_key = f"{parts[0]}/{parts[1]}/{parts[2]}"
        mov_files = sorted(run_dir.glob("*_mov.edf"))
        run_info: list[dict[str, Any]] = []
        for edf_path in mov_files:
            dec = qc_edf_header.validate_and_decode_edf(edf_path)
            for ch in dec["channels"]:
                if ch["is_annotation"]:
                    continue
                dig = np.asarray(ch["dig_1d"], dtype=np.int32)
                n = int(dig.size)
                if n < 3:
                    continue
                step_thr_lsb = 0.25 * 65535.0
                adj_gt25 = int(np.sum(np.abs(np.diff(dig)) > step_thr_lsb))

                # 3-point median of (dig[:-2], dig[1:-1], dig[2:]) vectorized cleanly
                tri = np.vstack((dig[:-2], dig[1:-1], dig[2:]))
                med3 = np.median(tri, axis=0)
                res3 = np.abs(dig[1:-1] - med3)

                mask_3k = res3 >= 3000
                res_3k = int(np.sum(mask_3k))
                res_5k = int(np.sum(res3 >= 5000))
                res_25pct = int(np.sum(res3 > step_thr_lsb))
                res_3k_indices = (np.flatnonzero(mask_3k) + 1).tolist()

                events_1s = 0
                events_gt1s = 0
                event_starts: list[int] = []
                i = 0
                m = len(res_3k_indices)
                while i < m:
                    s = res_3k_indices[i]
                    e = s
                    while i + 1 < m and res_3k_indices[i + 1] == e + 1:
                        i += 1
                        e = res_3k_indices[i]
                    event_starts.append(s)
                    if e == s:
                        events_1s += 1
                    else:
                        events_gt1s += 1
                    i += 1

                gaps = [event_starts[j + 1] - event_starts[j] for j in range(len(event_starts) - 1)]
                top_gaps = Counter(gaps).most_common(5)
                isolated_frac = (events_1s / len(event_starts)) if event_starts else 0.0

                run_info.append(
                    {
                        "channel": ch["label"],
                        "fs_hz": ch["fs"],
                        "phys_min": ch["phys_min"],
                        "phys_max": ch["phys_max"],
                        "n_samples": n,
                        "adj_jumps_gt25pct": adj_gt25,
                        "res3_ge_3000lsb_samples": res_3k,
                        "res3_ge_5000lsb_samples": res_5k,
                        "res3_gt_25pct_samples": res_25pct,
                        "event_count_ge_3000lsb": len(event_starts),
                        "one_sample_events": events_1s,
                        "multi_sample_events": events_gt1s,
                        "one_sample_fraction": round(isolated_frac, 4),
                        "top_5_inter_event_gaps_samples": top_gaps,
                    }
                )
        results[run_key] = run_info
    OUT_EXPLORATORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_EXPLORATORY_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_batch04_qc() -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute the unaltered Phase 18 QC pipeline strictly on the 5 Batch 4 run directories."""
    cfg = load_qc_config(PHASE18_CONFIG_JSON)
    target_dirs = sorted(RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"] for spec in BATCH04_SPECS)
    missing = [str(d) for d in target_dirs if not d.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Batch 4 local directories: {missing}")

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
        f"PHASE19_BATCH04_QC_COMPLETE runs={len(res['summary_rows'])} "
        f"channels={len(res['channel_rows'])} intervals={len(res['interval_rows'])} "
        f"windows={len(res['window_rows'])} cats={dict(Counter(r['recording_category'] for r in res['summary_rows']))}",
        flush=True,
    )
    expl = run_exploratory_mov_impulse_diagnostic(target_dirs)
    print(f"PHASE19_BATCH04_EXPLORATORY_MOV_DONE runs={len(expl)}", flush=True)
    return res, expl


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
        run_batch04_qc()


if __name__ == "__main__":
    main()
