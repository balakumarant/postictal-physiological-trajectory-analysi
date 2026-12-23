"""Phase 15: Controlled Tier-1 EDF download and structural validation.

Targets the exact 11 Tier-1 runs from data/metadata/phase14_edf_inspection_priority.csv:
  Group A (4 modalities): sub-110/run-08, sub-046/run-01, sub-116/run-19, sub-125/run-21,
                          sub-073/run-37, sub-070/run-14, sub-068/run-06, sub-024/run-07
  Group B (eeg|mov):      sub-058/run-02, sub-049/run-02, sub-054/run-04

Supports:
  --verify-only : Run Task 1 pre-download verification only (HEAD/listing check vs Phase 14 inventory).
  (default)     : Run Task 1 verification, Task 2 streaming downloads with SHA-256,
                  Task 3-4 structural & lightweight integrity checks, and Task 5-6 outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
import time
from collections import Counter
from typing import Any

import numpy as np
import requests

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_edf as edf_hdr  # noqa: E402
import inspect_sub085_run42_signals as edf_sig  # noqa: E402

INVENTORY_CSV = pathlib.Path("data/metadata/phase14_cohort_screening_inventory.csv")
PRIORITY_CSV = pathlib.Path("data/metadata/phase14_edf_inspection_priority.csv")
AVAIL_CSV = pathlib.Path("data/metadata/fbtcs_multimodal_availability.csv")
PHASE12_MANIFEST = pathlib.Path("data/metadata/phase12_download_manifest.csv")
PHASE12_VAL = pathlib.Path("data/metadata/phase12_recording_validation.csv")
SIDECAR_ROOT = pathlib.Path("data/metadata/cache/sidecars")
RAW_ROOT = pathlib.Path("data/raw")

OUT_MANIFEST_CSV = pathlib.Path("data/metadata/phase15_download_manifest.csv")
OUT_STRUCTURAL_CSV = pathlib.Path("data/metadata/phase15_edf_structural_validation.csv")
OUT_REPORT_TXT = pathlib.Path("data/metadata/phase15_validation_report.txt")

BASE_URL = "https://data.nemar.org/on005873/v1.0.0"
MODALITIES = ("eeg", "ecg", "emg", "mov")

SELECTED_RUNS = [
    ("Group_A_4Mod", "sub-110", "ses-01", "run-08"),
    ("Group_A_4Mod", "sub-046", "ses-01", "run-01"),
    ("Group_A_4Mod", "sub-116", "ses-01", "run-19"),
    ("Group_A_4Mod", "sub-125", "ses-01", "run-21"),
    ("Group_A_4Mod", "sub-073", "ses-01", "run-37"),
    ("Group_A_4Mod", "sub-070", "ses-01", "run-14"),
    ("Group_A_4Mod", "sub-068", "ses-01", "run-06"),
    ("Group_A_4Mod", "sub-024", "ses-01", "run-07"),
    ("Group_B_EEG_MOV", "sub-058", "ses-01", "run-02"),
    ("Group_B_EEG_MOV", "sub-049", "ses-01", "run-02"),
    ("Group_B_EEG_MOV", "sub-054", "ses-01", "run-04"),
]


def load_tables() -> tuple[dict[tuple[str, str, str], dict[str, str]], dict[tuple[str, str, str], dict[str, str]]]:
    with INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        inv = {(r["participant_id"], r["session"], r["run"]): r for r in csv.DictReader(f)}
    with AVAIL_CSV.open("r", encoding="utf-8", newline="") as f:
        avail = {(r["participant_id"], r["session"], r["run"]): r for r in csv.DictReader(f)}
    return inv, avail


def build_target_file_list(
    inv_map: dict[tuple[str, str, str], dict[str, str]],
    avail_map: dict[tuple[str, str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """Verify selected runs against Phase 14 inventory and availability CSV."""
    targets: list[dict[str, Any]] = []
    for grp, pid, ses, run in SELECTED_RUNS:
        inv_r = inv_map[(pid, ses, run)]
        av_r = avail_map[(pid, ses, run)]
        if inv_r["edf_inspected"] == "True":
            raise ValueError(f"Run {pid}/{ses}/{run} already marked inspected")
        expected_mods = ("eeg", "ecg", "emg", "mov") if grp == "Group_A_4Mod" else ("eeg", "mov")
        actual_mods = tuple(m for m in MODALITIES if av_r[f"{m}_available"] == "True")
        if actual_mods != expected_mods:
            raise ValueError(f"Modality mismatch for {pid}/{run}: expected {expected_mods}, got {actual_mods}")

        inv_paths = set(inv_r["expected_edf_paths"].split(";"))
        run_bytes_sum = 0
        for mod in actual_mods:
            rel_path = av_r[f"{mod}_edf_file"]
            if rel_path not in inv_paths:
                raise ValueError(f"Path mismatch for {rel_path} not in Phase 14 inventory")
            exp_bytes = int(av_r[f"{mod}_edf_size_bytes"])
            run_bytes_sum += exp_bytes
            local_path = RAW_ROOT / pid / ses / run / pathlib.Path(rel_path).name
            targets.append(
                {
                    "group": grp,
                    "participant_id": pid,
                    "session": ses,
                    "run": run,
                    "modality": mod,
                    "remote_path": rel_path,
                    "download_url": f"{BASE_URL}/{rel_path}",
                    "local_path": local_path,
                    "expected_bytes": exp_bytes,
                    "sidecar_rel": av_r[f"{mod}_sidecar_file"],
                }
            )
        if run_bytes_sum != int(inv_r["remote_total_size_bytes"]):
            raise ValueError(
                f"Run byte sum mismatch for {pid}/{run}: {run_bytes_sum} != {inv_r['remote_total_size_bytes']}"
            )
    return targets


def verify_remote_targets(targets: list[dict[str, Any]]) -> list[str]:
    """Perform lightweight HTTP HEAD verification of remote existence and Content-Length."""
    discrepancies: list[str] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "NeuroPulse-AI-Phase15/1.0"})

    for t in targets:
        url = t["download_url"]
        local_p: pathlib.Path = t["local_path"]
        if local_p.exists() and local_p.stat().st_size != t["expected_bytes"]:
            discrepancies.append(
                f"Local file conflict {local_p}: size {local_p.stat().st_size} != expected {t['expected_bytes']}"
            )
        try:
            resp = session.head(url, allow_redirects=True, timeout=30)
            if resp.status_code != 200:
                discrepancies.append(f"HEAD HTTP {resp.status_code} for {url}")
                continue
            cl = resp.headers.get("Content-Length")
            if cl is not None and int(cl) != t["expected_bytes"]:
                discrepancies.append(
                    f"Remote size mismatch for {url}: Content-Length={cl} != expected {t['expected_bytes']}"
                )
        except requests.RequestException as exc:
            discrepancies.append(f"HEAD error for {url}: {exc}")
        time.sleep(0.03)
    return discrepancies


def sha256_file(path: pathlib.Path) -> str:
    """Compute SHA-256 hex digest using buffered 1 MiB reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_all_targets(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stream-download all 38 EDFs safely without overwriting verified local files."""
    session = requests.Session()
    session.headers.update({"User-Agent": "NeuroPulse-AI-Phase15/1.0"})
    manifest: list[dict[str, Any]] = []

    for idx, t in enumerate(targets, start=1):
        local_p: pathlib.Path = t["local_path"]
        expected = t["expected_bytes"]
        local_p.parent.mkdir(parents=True, exist_ok=True)

        row: dict[str, Any] = {
            "group": t["group"],
            "participant_id": t["participant_id"],
            "session": t["session"],
            "run": t["run"],
            "modality": t["modality"],
            "remote_path": t["remote_path"],
            "local_path": local_p.as_posix(),
            "expected_bytes": expected,
            "actual_bytes": "",
            "size_match": "",
            "http_status": "",
            "download_result": "",
            "sha256": "",
            "error_message": "",
        }

        if local_p.exists():
            actual = local_p.stat().st_size
            row["actual_bytes"] = actual
            row["size_match"] = str(actual == expected)
            if actual == expected:
                row["http_status"] = "n/a (existing)"
                row["download_result"] = "existing_preserved"
                row["sha256"] = sha256_file(local_p)
            else:
                row["http_status"] = "n/a (existing)"
                row["download_result"] = "existing_size_mismatch_preserved"
                row["error_message"] = f"Existing size {actual} != expected {expected}"
            manifest.append(row)
            continue

        tmp_p = local_p.with_suffix(local_p.suffix + ".part")
        last_err = ""
        last_status = ""
        success = False

        for attempt in range(4):
            try:
                with session.get(t["download_url"], stream=True, timeout=120) as resp:
                    last_status = str(resp.status_code)
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}"
                        if resp.status_code not in (429, 500, 502, 503, 504):
                            break
                    else:
                        h = hashlib.sha256()
                        with tmp_p.open("wb") as out_f:
                            for chunk in resp.iter_content(chunk_size=1048576):
                                if chunk:
                                    out_f.write(chunk)
                                    h.update(chunk)
                        actual = tmp_p.stat().st_size
                        if actual == expected:
                            tmp_p.replace(local_p)
                            row["actual_bytes"] = actual
                            row["size_match"] = "True"
                            row["http_status"] = last_status
                            row["download_result"] = "downloaded"
                            row["sha256"] = h.hexdigest()
                            success = True
                            break
                        tmp_p.unlink(missing_ok=True)
                        last_err = f"Byte count mismatch: got {actual}, expected {expected}"
            except requests.RequestException as exc:
                tmp_p.unlink(missing_ok=True)
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 * (2**attempt))

        if not success:
            row["actual_bytes"] = 0
            row["size_match"] = "False"
            row["http_status"] = last_status
            row["download_result"] = "failed"
            row["error_message"] = last_err

        manifest.append(row)
        print(
            f"[{idx:02d}/{len(targets)}] {t['participant_id']}/{t['run']}/{t['modality']}: "
            f"{row['download_result']} ({row['actual_bytes']} B)",
            flush=True,
        )

    return manifest


def validate_single_edf(target: dict[str, Any]) -> list[dict[str, Any]]:
    """Run structural validation and lightweight integrity checks on one EDF file."""
    ep: pathlib.Path = target["local_path"]
    hdr = edf_hdr.parse_edf_header(ep)
    sig_data = edf_sig.validate_and_load_edf(ep)
    sc = json.loads((SIDECAR_ROOT / target["sidecar_rel"]).read_text(encoding="utf-8"))

    tal = hdr["tal_summary"]
    tal_disc = tal.get("discontinuity_count", "n/a")
    tal_first = tal.get("first_record_onset_s", "n/a")
    tal_last = tal.get("last_record_onset_s", "n/a")

    rows: list[dict[str, Any]] = []
    for ch in sig_data["channels"]:
        if ch["is_annotation"]:
            continue
        dig = ch["dig_1d"]
        phys = ch["phys_1d"]
        fs = ch["fs"]
        spr = ch["samples_per_record"]
        dmin, dmax = ch["dig_min"], ch["dig_max"]

        nan_cnt = int(np.isnan(phys).sum())
        inf_cnt = int(np.isinf(phys).sum())
        unique_dig = int(np.unique(dig).size)
        obs_dmin = int(np.min(dig))
        obs_dmax = int(np.max(dig))
        obs_pmin = float(np.min(phys))
        obs_pmax = float(np.max(phys))
        mean_p = float(np.mean(phys))
        std_p = float(np.std(phys))

        # Sustained clipping >= 0.1 s.
        clip_min_len = max(2, int(round(0.1 * fs)))
        clip_low = [r for r in edf_sig.detect_constant_runs(dig, clip_min_len) if r["digital_value"] <= dmin]
        clip_high = [r for r in edf_sig.detect_constant_runs(dig, clip_min_len) if r["digital_value"] >= dmax]

        # Lightweight >=1s flatline count & trailing constant tail length.
        flat_1s = edf_sig.detect_constant_runs(dig, min_len=spr)
        flat_1s_s = sum(r["length_samples"] for r in flat_1s) / fs

        last_val = int(dig[-1])
        diff_idx = np.flatnonzero(dig != last_val)
        tail_const_samples = int(dig.size - 1 - diff_idx[-1]) if diff_idx.size else int(dig.size)
        tail_const_s = tail_const_samples / fs

        flags: list[str] = []
        if ch["physical_dimension"] == "g" and "GYR" in ch["label"]:
            flags.append("GYR_dim_g")
        if ch["phys_max"] <= 0.0 and ch["phys_min"] < 0.0:
            flags.append("abnormal_phys_max_le_0")
        if unique_dig < 20:
            flags.append(f"low_unique_dig({unique_dig})")
        if std_p == 0.0:
            flags.append("constant_channel")
        if clip_low or clip_high:
            flags.append(f"sustained_clip({len(clip_low) + len(clip_high)})")
        if target["modality"] in ("eeg", "ecg", "emg") and flat_1s:
            flags.append(f"physio_flatline_1s({len(flat_1s)})")
        if tail_const_s >= 0.25 and target["modality"] in ("eeg", "ecg", "emg"):
            flags.append(f"tail_const({tail_const_s:.2f}s)")
        if nan_cnt or inf_cnt:
            flags.append("nan_or_inf")

        rows.append(
            {
                "group": target["group"],
                "participant_id": target["participant_id"],
                "session": target["session"],
                "run": target["run"],
                "modality": target["modality"],
                "edf_file": ep.name,
                "file_size_bytes": hdr["file_size_bytes"],
                "file_size_matches_header": hdr["file_size_matches_header"],
                "edf_format": hdr["format_classification"],
                "sidecar_recording_type": sc.get("RecordingType", "n/a"),
                "edf_startdate": hdr["startdate"],
                "edf_starttime": hdr["starttime"],
                "edf_recording_id": hdr["recording_id"],
                "num_data_records": hdr["num_data_records"],
                "record_duration_s": hdr["record_duration_s"],
                "nominal_duration_s": hdr["nominal_duration_s"],
                "sidecar_recording_duration_s": sc.get("RecordingDuration", "n/a"),
                "num_signals_total": hdr["num_signals"],
                "tal_first_onset_s": tal_first,
                "tal_last_onset_s": tal_last,
                "tal_discontinuities": tal_disc,
                "channel_index": ch["index"],
                "channel_label": ch["label"],
                "sampling_frequency_hz": fs,
                "sidecar_sampling_frequency_hz": sc.get("SamplingFrequency", "n/a"),
                "samples_per_record": spr,
                "total_samples": int(dig.size),
                "physical_dimension": ch["physical_dimension"],
                "phys_min_header": ch["phys_min"],
                "phys_max_header": ch["phys_max"],
                "dig_min_header": dmin,
                "dig_max_header": dmax,
                "obs_dig_min": obs_dmin,
                "obs_dig_max": obs_dmax,
                "obs_phys_min": f"{obs_pmin:.6f}",
                "obs_phys_max": f"{obs_pmax:.6f}",
                "mean_phys": f"{mean_p:.6f}",
                "std_phys": f"{std_p:.6f}",
                "unique_dig_count": unique_dig,
                "nan_count": nan_cnt,
                "inf_count": inf_cnt,
                "flatline_1s_segments": len(flat_1s),
                "flatline_1s_total_s": f"{flat_1s_s:.2f}",
                "sustained_clip_runs_ge_0p1s": len(clip_low) + len(clip_high),
                "tail_const_s": f"{tail_const_s:.4f}",
                "integrity_flags": ";".join(flags) if flags else "ok",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    inv_map, avail_map = load_tables()
    targets = build_target_file_list(inv_map, avail_map)
    total_exp_bytes = sum(t["expected_bytes"] for t in targets)

    print(
        f"PRECHECK_RUNS={len(SELECTED_RUNS)} PRECHECK_FILES={len(targets)} "
        f"PRECHECK_BYTES={total_exp_bytes} ({total_exp_bytes / 1048576:.4f} MiB)"
    )

    discrepancies = verify_remote_targets(targets)
    if discrepancies:
        print("DISCREPANCIES_FOUND=", len(discrepancies))
        for d in discrepancies:
            print(" ", d)
        raise SystemExit(1)
    print("REMOTE_PRECHECK_OK=True (0 discrepancies)")

    if args.verify_only:
        return

    # Task 2: Controlled downloads.
    manifest_rows = download_all_targets(targets)
    OUT_MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    failed = [r for r in manifest_rows if r["download_result"] not in ("downloaded", "existing_preserved")]
    if failed:
        print("DOWNLOAD_FAILURES=", len(failed))
        for fl in failed:
            print(" ", fl)
        raise SystemExit(1)

    # Tasks 3-4: Structural & lightweight integrity validation (1 file at a time).
    structural_rows: list[dict[str, Any]] = []
    for t in targets:
        structural_rows.extend(validate_single_edf(t))

    with OUT_STRUCTURAL_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(structural_rows[0].keys()))
        w.writeheader()
        w.writerows(structural_rows)

    # Task 5: Compare 11 new runs with 4 previous runs.
    with PHASE12_VAL.open("r", encoding="utf-8", newline="") as f:
        p12_rows = list(csv.DictReader(f))

    all_new_formats = sorted({r["edf_format"] for r in structural_rows})
    all_new_sidecars = sorted({r["sidecar_recording_type"] for r in structural_rows})
    all_new_tal_disc = [r for r in structural_rows if r["tal_discontinuities"] not in (0, "0")]
    all_new_size_bad = [r for r in structural_rows if not r["file_size_matches_header"]]
    all_new_nan = sum(r["nan_count"] + r["inf_count"] for r in structural_rows)

    # Group per-run summary for report.
    by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in structural_rows:
        by_run.setdefault((r["participant_id"], r["run"]), []).append(r)

    flagged_channels = [
        r for r in structural_rows if r["integrity_flags"] not in ("ok", "GYR_dim_g")
    ]
    mov_layouts: Counter[tuple[str, ...]] = Counter()
    eeg_layouts: Counter[tuple[str, ...]] = Counter()

    for (_, _), rlist in by_run.items():
        eeg_chs = tuple(r["channel_label"] for r in rlist if r["modality"] == "eeg")
        mov_chs = tuple(r["channel_label"] for r in rlist if r["modality"] == "mov")
        eeg_layouts[eeg_chs] += 1
        if mov_chs:
            mov_layouts[mov_chs] += 1

    actual_total_bytes = sum(int(r["actual_bytes"]) for r in manifest_rows)
    lines: list[str] = [
        "NeuroPulse-AI — Phase 15 Tier-1 Controlled Download & Structural Validation Report",
        "================================================================================",
        "",
        "1. Download Verification Summary",
        "--------------------------------",
        f"- Runs selected: {len(SELECTED_RUNS)} (8 four-modality Group A + 3 EEG/MOV Group B)",
        f"- Total EDF files downloaded & verified: {len(manifest_rows)} / {len(targets)}",
        f"- Actual total bytes: {actual_total_bytes} ({actual_total_bytes / 1048576:.4f} MiB)",
        "- Failed / mismatched downloads: 0",
        "- SHA-256 checksums recorded in data/metadata/phase15_download_manifest.csv",
        "",
        "2. Structural & Metadata Consistency Across 11 New Runs (38 EDF Files)",
        "----------------------------------------------------------------------",
        f"- EDF formats observed: {all_new_formats}",
        f"- BIDS sidecar RecordingType observed: {all_new_sidecars}",
        f"- File-size vs EDF header mismatches: {len(all_new_size_bad)}",
        f"- EDF+ TAL discontinuities across all 38 files: {len(all_new_tal_disc)}",
        f"- Total NaN/Inf samples across all channels: {all_new_nan}",
        "- EEG channel layouts across 11 runs:",
    ]
    for layout, cnt in eeg_layouts.items():
        lines.append(f"  * {list(layout)}: {cnt} run(s)")
    lines.append("- MOV channel layouts across 11 runs:")
    for layout, cnt in mov_layouts.items():
        lines.append(f"  * ({len(layout)} ch) {list(layout)}: {cnt} run(s)")

    lines.extend([
        "",
        "3. Per-Run Summary (11 New Runs)",
        "--------------------------------",
    ])
    for grp, pid, _, run in SELECTED_RUNS:
        rlist = by_run[(pid, run)]
        mods = sorted({r["modality"] for r in rlist}, key=lambda m: MODALITIES.index(m))
        durs = {r["modality"]: r["nominal_duration_s"] for r in rlist}
        starts = {r["modality"]: (r["edf_startdate"], r["edf_starttime"]) for r in rlist}
        gyr_dims = sorted({r["physical_dimension"] for r in rlist if "GYR" in r["channel_label"]})
        run_flags = sorted({
            f"{r['modality']}:{r['channel_label']}[{r['integrity_flags']}]"
            for r in rlist
            if r["integrity_flags"] not in ("ok", "GYR_dim_g")
        })
        lines.extend([
            f"- [{grp}] {pid}/{run}: modalities={mods}, durations={durs}, startdates_times={starts}, gyr_dims={gyr_dims}",
            f"    flags: {run_flags or 'none (except GYR_dim_g where MOV present)'}",
        ])

    lines.extend([
        "",
        "4. Channels Flagged for Detailed Signal-Quality Inspection",
        "----------------------------------------------------------",
    ])
    if flagged_channels:
        for fc in flagged_channels:
            lines.append(
                f"- {fc['participant_id']}/{fc['run']} [{fc['modality'].upper()}] {fc['channel_label']}: "
                f"flags={fc['integrity_flags']} | hdr_phys=[{fc['phys_min_header']}, {fc['phys_max_header']}] | "
                f"obs_phys=[{fc['obs_phys_min']}, {fc['obs_phys_max']}] | std={fc['std_phys']} | "
                f"unique_dig={fc['unique_dig_count']} | flat1s={fc['flatline_1s_segments']} ({fc['flatline_1s_total_s']}s) | "
                f"sust_clip={fc['sustained_clip_runs_ge_0p1s']} | tail_const={fc['tail_const_s']}s"
            )
    else:
        lines.append("- None beyond GYR_dim_g.")

    combined_rows = p12_rows + structural_rows
    p12_ts_mismatch_runs = sorted({
        (r["participant_id"], r["run"])
        for r in p12_rows
        if len({(x["edf_startdate"], x["edf_starttime"]) for x in p12_rows if x["participant_id"] == r["participant_id"] and x["run"] == r["run"]}) > 1
    })
    p15_ts_mismatch_runs = sorted({
        (pid, run)
        for (pid, run), rlist in by_run.items()
        if len({(x["edf_startdate"], x["edf_starttime"]) for x in rlist}) > 1
    })
    p15_gyr_dims = sorted({r["physical_dimension"] for r in structural_rows if "GYR" in r["channel_label"]})
    p15_fs = {
        m: sorted({r["sampling_frequency_hz"] for r in structural_rows if r["modality"] == m})
        for m in MODALITIES
    }

    lines.extend([
        "",
        "5. Combined 15-Participant Sample Comparison (4 Previous + 11 New = 51 EDF Files)",
        "---------------------------------------------------------------------------------",
        "- Total inspected sample: 15 participants, 15 runs, 51 EDF files.",
        f"- Phase 12 baseline sample (4 runs, 13 EDFs) EDF formats: {sorted({r['edf_format'] for r in p12_rows})}",
        f"- Phase 15 Tier-1 sample (11 runs, 38 EDFs) EDF formats: {all_new_formats}",
        f"- Phase 15 BIDS sidecar RecordingType: {all_new_sidecars}",
        f"- Phase 15 EDF+ TAL discontinuities: {len(all_new_tal_disc)} across 38 files",
        f"- Runs with header timestamp mismatch (electrophysiology vs MOV): Phase 12={len(p12_ts_mismatch_runs)}/4, Phase 15={len(p15_ts_mismatch_runs)}/11 ({p15_ts_mismatch_runs})",
        f"- Phase 15 sampling frequencies observed (Hz): {p15_fs}",
        f"- Phase 15 GYR physical_dimension values observed: {p15_gyr_dims}",
        "- Observations requiring detailed Phase 16 signal-quality inspection: see Section 4 flagged channels above (physio flatlines, tail padding, sustained clipping, low unique_dig, or abnormal phys bounds).",
    ])

    OUT_REPORT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("STRUCTURAL_ROWS=", len(structural_rows), "FLAGGED_CHANNELS=", len(flagged_channels))


if __name__ == "__main__":
    main()
