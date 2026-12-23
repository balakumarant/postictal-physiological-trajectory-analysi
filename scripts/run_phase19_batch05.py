"""Phase 19 — Batch 5: Controlled cohort screening manifest, download, Phase 18 QC, and exploratory ACC diagnostic."""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import Counter
from typing import Any

import numpy as np
import requests

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.qc_config import load_qc_config  # noqa: E402
import qc_edf_header  # noqa: E402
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
from run_phase19d_investigation import (  # noqa: E402
    _closest_offsets,
    _compute_med3_arrays,
    _detect_eof_tail_len,
    _group_runs,
    load_run_events,
)

EVENT_INVENTORY_CSV = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")

PRIOR_MANIFESTS = (
    pathlib.Path("data/metadata/representative_recording_plan.csv"),
    pathlib.Path("data/metadata/phase12_download_manifest.csv"),
    pathlib.Path("data/metadata/phase15_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch01_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch02_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch03_download_manifest.csv"),
    pathlib.Path("data/metadata/phase19_batch04_download_manifest.csv"),
)

OUT_MANIFEST = pathlib.Path("data/metadata/phase19_batch05_download_manifest.csv")
OUT_DL_REPORT = pathlib.Path("data/metadata/phase19_batch05_download_report.txt")
OUT_SUMMARY_CSV = pathlib.Path("data/metadata/phase19_batch05_cohort_qc_summary.csv")
OUT_CHANNELS_CSV = pathlib.Path("data/metadata/phase19_batch05_channel_quality_flags.csv")
OUT_INTERVALS_CSV = pathlib.Path("data/metadata/phase19_batch05_interval_quality_flags.csv")
OUT_WINDOWS_CSV = pathlib.Path("data/metadata/phase19_batch05_event_window_usability.csv")
OUT_EXPL_CSV = pathlib.Path("data/metadata/phase19_batch05_acc_impulse_exploration.csv")

BATCH05_SPECS: list[dict[str, str]] = [
    {
        "participant_id": "sub-023",
        "session": "ses-01",
        "run": "run-03",
        "selection_group": "Batch05_4Mod_9Mov_Awake_LongPost",
        "selection_reason": (
            "Final 4 unrepresented participants (1/4): awake unlateralized/unlocalized FBTCS with 9-channel MOV layout contrast, "
            "long 73,752 s (20.49 h) overnight recording, 84.00 s seizure, and longest 26,483.00 s (7.36 h) postictal observation in Batch 5."
        ),
    },
    {
        "participant_id": "sub-029",
        "session": "ses-01",
        "run": "run-08",
        "selection_group": "Batch05_4Mod_12Mov_Asleep_LeftTemp",
        "selection_reason": (
            "Final 4 unrepresented participants (2/4): asleep left-temporal FBTCS with 12-channel MOV layout, "
            "66,398 s (18.44 h) overnight recording, 189.00 s seizure, and 19,839.00 s (5.51 h) postictal observation."
        ),
    },
    {
        "participant_id": "sub-079",
        "session": "ses-01",
        "run": "run-01",
        "selection_group": "Batch05_4Mod_12Mov_Awake_LeftTemp_Med",
        "selection_reason": (
            "Final 4 unrepresented participants (3/4): awake left-temporal FBTCS in a medium 20,995 s (5.83 h) recording, "
            "107.00 s seizure, 3,551.00 s (59.18 min) postictal observation, and 12 MOV ch."
        ),
    },
    {
        "participant_id": "sub-109",
        "session": "ses-01",
        "run": "run-07",
        "selection_group": "Batch05_4Mod_9Mov_Asleep_MaxDur",
        "selection_reason": (
            "Final 4 unrepresented participants (4/4; completes 37/37 cohort participant coverage): asleep unlateralized/unlocalized FBTCS, "
            "longest 79,725 s (22.15 h) recording in remaining 18-run pool, 9-channel MOV layout contrast, 112.00 s seizure, 16,816.00 s postictal."
        ),
    },
    {
        "participant_id": "sub-125",
        "session": "ses-01",
        "run": "run-37",
        "selection_group": "Batch05_4Mod_12Mov_Trunc10s_Seiz283s",
        "selection_reason": (
            "Distinct 5th participant providing extreme short-duration/prolonged-seizure/truncation contrast: compact 1,547 s (0.43 h) recording, "
            "longest 283.00 s seizure in remaining pool, severe 10.00 s postictal truncation, awake left-temporal, plus intra-subject comparison with sub-125/run-21."
        ),
    },
]


def _reconcile_35_runs() -> tuple[set[tuple[str, str, str]], list[str]]:
    """Reconcile data/raw/ against all prior manifests/plans to verify exact 35-run baseline."""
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
    if len(local_runs) != 35:
        errs.append(f"Expected 35 local screened runs under data/raw, found {len(local_runs)}.")
    if local_runs != manifest_runs:
        errs.append(
            f"Local vs manifest mismatch: only_local={sorted(local_runs - manifest_runs)}, "
            f"only_manifest={sorted(manifest_runs - local_runs)}"
        )
    return local_runs, errs


def build_manifest(verify_remote: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Build and verify Batch 5 manifest against 35-run exclusion, CSVs, sidecars, and remote HEAD."""
    inv_map = _load_csv_map(INVENTORY_CSV, ("participant_id", "session", "run"))
    avail_map = _load_csv_map(AVAILABILITY_CSV, ("participant_id", "session", "run"))
    ev_rows: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with EVENT_INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ev_rows.setdefault((row["participant_id"].strip(), row["session"].strip(), row["run"].strip()), []).append(row)

    prior_runs, errs = _reconcile_35_runs()
    errors: list[str] = list(errs)

    remaining_pool = [k for k in inv_map if k not in prior_runs]
    if len(remaining_pool) != 18:
        errors.append(f"Expected 18 remaining uninspected runs in inventory, found {len(remaining_pool)}.")

    manifest_rows: list[dict[str, Any]] = []
    session = requests.Session() if verify_remote else None
    batch_total_bytes = 0
    run_payloads: list[tuple[dict[str, str], dict[str, str], dict[str, str], list[dict[str, str]], list[dict[str, Any]]]] = []
    selected_participants: set[str] = set()

    for spec in BATCH05_SPECS:
        key = (spec["participant_id"], spec["session"], spec["run"])
        if key in prior_runs:
            errors.append(f"{key}: Run already present in prior 35-run corpus.")
            continue
        if spec["participant_id"] in selected_participants:
            errors.append(f"{key}: Duplicate participant within Batch 5.")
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
        "NeuroPulse-AI — Phase 19 Batch 5 Controlled Download Report",
        "=============================================================",
        "Source Dataset : SeizeIT2 (NEMAR on005873 v1.0.0)",
        f"Target Runs    : 5 runs ({len(manifest_rows)} EDF files expected)",
        f"Downloaded OK  : {n_ok}/{len(manifest_rows)} files",
        f"Expected Bytes : {total_exp:,} bytes ({total_exp / (1024**2):.4f} MiB)",
        f"Actual Bytes   : {total_act:,} bytes ({total_act / (1024**2):.4f} MiB)",
        "",
        "Per-Run Summary:",
    ]
    for spec in BATCH05_SPECS:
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


def run_exploratory_acc_analysis(target_dirs: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Separate read-only exploratory diagnostic for periodic ACC attenuation anomalies (NOT in Phase 18 QC)."""
    expl_rows: list[dict[str, Any]] = []
    for run_dir in target_dirs:
        parts = run_dir.relative_to(RAW_ROOT).parts
        pid, ses, run = parts[0], parts[1], parts[2]
        mov_files = sorted(run_dir.glob("*_mov.edf"))
        sz_events, other_events = load_run_events(pid, ses, run)
        # Primary FBTCS event for window breakdown (if >1 seizure event, record all separately in notes / summary)
        fbtcs_evs = [e for e in sz_events if e["eventType"] == "sz_foc_f2b"] or sz_events
        ev = fbtcs_evs[0]

        for edf_path in mov_files:
            dec = qc_edf_header.validate_and_decode_edf(edf_path)
            rec_dur_s = float(dec["header"]["nominal_duration_s"])
            ch_cache: dict[str, dict[str, Any]] = {}
            for ch in dec["channels"]:
                if ch["is_annotation"] or "ACC" not in ch["label"]:
                    continue
                lbl = ch["label"]
                fs = float(ch["fs"])
                ph = np.asarray(ch["phys_1d"], dtype=np.float64)
                dig = np.asarray(ch["dig_1d"], dtype=np.int64)
                n = int(ph.size)
                eof_len = _detect_eof_tail_len(ph)
                body_end = n - eof_len
                ph_b = ph[:body_end]
                dig_b = dig[:body_end]

                med3_b, res3_b, _ = _compute_med3_arrays(ph_b)
                tri_d = np.vstack((dig_b[:-2], dig_b[1:-1], dig_b[2:]))
                res_dig_b = np.abs(dig_b[1:-1] - np.median(tri_d, axis=0))

                hits05 = np.flatnonzero(res3_b >= 0.05) + 1
                runs05, starts05 = _group_runs(hits05)
                iso1_idx = starts05[np.array([e - s == 1 for s, e in runs05], dtype=bool)] if starts05.size else np.array([], dtype=np.int64)

                # Experimental Rule R3 (strict 1-sample isolation + ratio <= 0.45 + |med3| >= 0.04 g)
                pad_r = np.pad(res3_b >= 0.03, (1, 1), constant_values=False)
                r3_mask = (res3_b >= 0.05) & (~pad_r[:-2]) & (~pad_r[2:]) & (np.abs(med3_b) >= 0.04) & (np.abs(ph_b[1:-1]) <= 0.45 * np.abs(med3_b))
                r3_idx = np.flatnonzero(r3_mask) + 1

                ch_cache[lbl] = {
                    "ch": ch,
                    "fs": fs,
                    "ph_b": ph_b,
                    "med3_b": med3_b,
                    "res3_b": res3_b,
                    "res_dig_b": res_dig_b,
                    "eof_len": eof_len,
                    "body_end": body_end,
                    "n": n,
                    "hits05": hits05,
                    "starts05": starts05,
                    "runs05": runs05,
                    "iso1_idx": iso1_idx,
                    "r3_idx": r3_idx,
                }

            for lbl, d in ch_cache.items():
                ch = d["ch"]
                fs = d["fs"]
                ph_b = d["ph_b"]
                med3_b = d["med3_b"]
                res3_b = d["res3_b"]
                res_dig_b = d["res_dig_b"]
                starts05 = d["starts05"]
                iso1_idx = d["iso1_idx"]
                r3_idx = d["r3_idx"]
                dev_grp = "EEG SD" if lbl.startswith("EEG SD") else "ECGEMG SD"
                span_hdr = float(ch["phys_max"]) - float(ch["phys_min"])

                c05 = int(d["hits05"].size)
                c10 = int(np.sum(res3_b >= 0.10))
                c3k = int(np.sum(res_dig_b >= 3000))
                c25 = int(np.sum(res3_b > 0.25 * span_hdr))
                pct1s = round(100.0 * iso1_idx.size / len(d["runs05"]), 2) if d["runs05"] else 0.0

                if iso1_idx.size > 0:
                    valid = iso1_idx[(iso1_idx >= 2) & (iso1_idx <= d["body_end"] - 3)]
                    twd0 = round(100.0 * float(np.mean(np.abs(ph_b[valid]) < 0.5 * np.maximum(np.abs(med3_b[valid - 1]), 1e-6))), 2)
                    med_ratio = round(float(np.median(np.abs(ph_b[valid]) / np.maximum(np.abs(med3_b[valid - 1]), 0.01))), 4)
                    anchor = np.maximum(np.abs(0.5 * (ph_b[valid - 2] + ph_b[valid + 2])), 0.02)
                    sum2_ratio = np.minimum(np.abs(ph_b[valid] + ph_b[valid - 1]) / anchor, np.abs(ph_b[valid] + ph_b[valid + 1]) / anchor)
                    med_2s_sum = round(float(np.median(sum2_ratio)), 4)
                    med_res3 = round(float(np.median(res3_b[valid - 1])), 5)
                else:
                    twd0 = med_ratio = med_2s_sum = med_res3 = 0.0

                gaps = np.diff(starts05).tolist() if starts05.size > 1 else []
                tg = Counter(gaps).most_common(2)
                while len(tg) < 2:
                    tg.append((0, 0))
                g1, c1 = tg[0]
                g2, c2 = tg[1]
                mod25_pct = round(100.0 * sum(1 for g in gaps if g % 25 == 0) / len(gaps), 2) if gaps else 0.0

                # Alternation among top2
                alt_cnt = alt_den = 0
                if len(gaps) >= 2 and g1 > 0 and g2 > 0:
                    for gi in range(len(gaps) - 1):
                        if gaps[gi] in (g1, g2) and gaps[gi + 1] in (g1, g2):
                            alt_den += 1
                            if gaps[gi] != gaps[gi + 1]:
                                alt_cnt += 1
                alt_pct = round(100.0 * alt_cnt / alt_den, 2) if alt_den > 0 else 0.0

                # R3 periodicity lock
                r3_gaps = np.diff(r3_idx).tolist() if r3_idx.size > 1 else []
                r3_top2 = Counter(r3_gaps).most_common(2)
                r3_g1 = r3_top2[0][0] if r3_top2 else 0
                r3_g2 = r3_top2[1][0] if len(r3_top2) > 1 else 0

                # Cross-axis within +-10 samples on same device
                sibs = [f"{dev_grp} ACC {ax}" for ax in ("X", "Y", "Z") if f"{dev_grp} ACC {ax}" != lbl and f"{dev_grp} ACC {ax}" in ch_cache]
                sib_hits = []
                for sl in sibs:
                    offs, ex0 = _closest_offsets(starts05, ch_cache[sl]["starts05"], max_lag=10)
                    sib_hits.append(f"{sl.split()[-1]}:{len(offs)}(off0={ex0})")

                # Event window potentially contaminated (raw >=0.05g and R3 experimental) vs available samples
                on, dur = ev["onset"], ev["duration"]
                ev_end = on + dur
                w_stats: dict[str, str] = {}
                for w_name, w0, w1 in [
                    ("pre60", max(0.0, on - 60.0), on),
                    ("ictal", on, ev_end),
                    ("post300", ev_end, min(rec_dur_s, ev_end + 300.0)),
                ]:
                    s0 = int(round(w0 * fs))
                    s1 = min(d["n"], int(round(w1 * fs)))
                    avail = max(0, s1 - s0)
                    act_s1 = min(s1, d["body_end"])
                    raw_cnt = int(np.sum((d["hits05"] >= s0) & (d["hits05"] < act_s1))) if act_s1 > s0 else 0
                    r3_cnt = int(np.sum((r3_idx >= s0) & (r3_idx < act_s1))) if act_s1 > s0 else 0
                    w_stats[w_name] = f"{raw_cnt}(R3={r3_cnt})/{avail}"

                expl_rows.append(
                    {
                        "participant_id": pid,
                        "session": ses,
                        "run": run,
                        "channel_label": lbl,
                        "device_group": dev_grp,
                        "phys_bounds_hdr": f"[{ch['phys_min']}, {ch['phys_max']}]",
                        "total_samples": d["n"],
                        "eof_pad_samples": d["eof_len"],
                        "samples_res3_ge_0_05g": c05,
                        "samples_res3_ge_0_10g": c10,
                        "samples_res3_ge_3000lsb": c3k,
                        "samples_res3_gt_25pct_span": c25,
                        "events_005g_total": len(d["runs05"]),
                        "pct_1sample_005g": pct1s,
                        "med_abs_res3_g": med_res3,
                        "pct_toward_zero_g": twd0,
                        "med_abs_exc_to_base_ratio": med_ratio,
                        "med_two_sample_sum_ratio": med_2s_sum,
                        "top1_gap_samples": g1,
                        "top1_gap_pct": round(100.0 * c1 / len(gaps), 2) if gaps else 0.0,
                        "top2_gap_samples": g2,
                        "top2_gap_pct": round(100.0 * c2 / len(gaps), 2) if gaps else 0.0,
                        "alternation_pct": alt_pct,
                        "mod25_pct": mod25_pct,
                        "r3_experimental_hits": int(r3_idx.size),
                        "r3_top1_gap_samples": r3_g1,
                        "r3_top2_gap_samples": r3_g2,
                        "same_device_sib_within_10samp": "; ".join(sib_hits),
                        "fbtcs_pre60_pot_contam_vs_avail": w_stats["pre60"],
                        "fbtcs_ictal_pot_contam_vs_avail": w_stats["ictal"],
                        "fbtcs_post300_pot_contam_vs_avail": w_stats["post300"],
                        "other_annotations_count": len(sz_events) - 1 + len(other_events),
                        "exploratory_status": "EXPERIMENTAL_DIAGNOSTIC_ONLY_UNMASKED",
                    }
                )

    write_csv(OUT_EXPL_CSV, expl_rows)
    return expl_rows


def run_batch05_qc() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute unaltered Phase 18 QC pipeline strictly on the 5 Batch 5 runs + separate exploratory ACC diagnostic."""
    cfg = load_qc_config(PHASE18_CONFIG_JSON)
    target_dirs = sorted(RAW_ROOT / spec["participant_id"] / spec["session"] / spec["run"] for spec in BATCH05_SPECS)
    missing = [str(d) for d in target_dirs if not d.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Batch 5 local directories: {missing}")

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
        f"PHASE19_BATCH05_QC_COMPLETE runs={len(res['summary_rows'])} "
        f"channels={len(res['channel_rows'])} intervals={len(res['interval_rows'])} "
        f"windows={len(res['window_rows'])} cats={dict(Counter(r['recording_category'] for r in res['summary_rows']))}",
        flush=True,
    )
    expl = run_exploratory_acc_analysis(target_dirs)
    print(f"PHASE19_BATCH05_EXPLORATORY_ACC_DONE acc_channels={len(expl)}", flush=True)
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
        run_batch05_qc()


if __name__ == "__main__":
    main()
