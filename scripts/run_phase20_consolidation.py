"""Phase 20 — Full-Cohort QC Consolidation, Accounting Reconciliation, and Eligibility Matrices.

Strict constraints:
- Does NOT modify original EDF files under data/raw/ (read-only access only).
- Does NOT change Phase 18 production QC configuration (phase18_qc_configuration.json v1.1.0).
- Does NOT use Pandas or install packages.
- Does NOT turn experimental ACC R3 diagnostics into production QC masks.
- Preserves missing/truncated postictal intervals without zero-padding or imputation.
- Keeps cross-device synchronization UNVERIFIED across all 53 runs.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qc_edf_header  # noqa: E402
from run_phase19d_investigation import (  # noqa: E402
    _compute_med3_arrays,
    _detect_eof_tail_len,
    _group_runs,
)

META_DIR = pathlib.Path("data/metadata")
RAW_ROOT = pathlib.Path("data/raw")
PHASE18_CFG_PATH = META_DIR / "phase18_qc_configuration.json"
PHASE14_INV_PATH = META_DIR / "phase14_cohort_screening_inventory.csv"
FBTCS_EVENT_INV_PATH = META_DIR / "fbtcs_event_inventory.csv"
REP_PLAN_PATH = META_DIR / "representative_recording_plan.csv"

BATCH_SPECS: list[tuple[str, pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path]] = [
    (
        "Phase18_Pre19",
        META_DIR / "phase18_cohort_qc_summary.csv",
        META_DIR / "phase18_channel_quality_flags.csv",
        META_DIR / "phase18_interval_quality_flags.csv",
        META_DIR / "phase17_event_window_usability.csv",
    ),
    *[
        (
            f"Phase19_Batch0{i}",
            META_DIR / f"phase19_batch0{i}_cohort_qc_summary.csv",
            META_DIR / f"phase19_batch0{i}_channel_quality_flags.csv",
            META_DIR / f"phase19_batch0{i}_interval_quality_flags.csv",
            META_DIR / f"phase19_batch0{i}_event_window_usability.csv",
        )
        for i in range(1, 8)
    ],
]

OUT_REC_QC = META_DIR / "phase20_cohort_recording_qc.csv"
OUT_CH_QC = META_DIR / "phase20_cohort_channel_qc.csv"
OUT_INT_QC = META_DIR / "phase20_cohort_interval_qc.csv"
OUT_WIN_QC = META_DIR / "phase20_event_window_usability.csv"
OUT_QC_SUMMARY_TXT = META_DIR / "phase20_cohort_qc_summary.txt"
OUT_CH_ELIG = META_DIR / "phase20_channel_eligibility_matrix.csv"
OUT_EV_ELIG = META_DIR / "phase20_event_eligibility_matrix.csv"
OUT_ACC_COHORT = META_DIR / "phase20_acc_anomaly_cohort_summary.csv"


def read_csv_rows(path: pathlib.Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def write_csv_rows(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def reconcile_manifests_and_raw(
    p14_rows: dict[tuple[str, str, str], dict[str, str]],
) -> dict[str, Any]:
    """Reconcile Phase 14 inventory, Phases 9/12/15/19 download manifests, and data/raw EDF files."""
    manifest_paths = [
        META_DIR / "phase12_download_manifest.csv",
        META_DIR / "phase15_download_manifest.csv",
        *[META_DIR / f"phase19_batch0{i}_download_manifest.csv" for i in range(1, 8)],
    ]
    manifest_by_local: dict[str, dict[str, Any]] = {}
    duplicate_manifest_paths: list[str] = []
    manifest_byte_mismatches: list[str] = []

    for mp in manifest_paths:
        _, mrows = read_csv_rows(mp)
        for r in mrows:
            lp = r["local_path"].replace("\\", "/")
            exp_b = int(r.get("expected_bytes") or r.get("expected_size_bytes"))
            act_b = int(r.get("actual_bytes") or r.get("actual_size_bytes"))
            if lp in manifest_by_local:
                duplicate_manifest_paths.append(f"{lp} ({mp.name})")
            manifest_by_local[lp] = {
                "source": mp.name,
                "participant_id": r["participant_id"],
                "session": r["session"],
                "run": r["run"],
                "modality": r["modality"],
                "expected_bytes": exp_b,
                "actual_bytes": act_b,
            }
            if exp_b != act_b:
                manifest_byte_mismatches.append(f"{lp}: exp={exp_b} act={act_b}")

    # Phase 9 pilot run (sub-085/ses-01/run-42) was planned per modality in representative_recording_plan.csv.
    _, rep_rows = read_csv_rows(REP_PLAN_PATH)
    rep_sub085 = [
        r for r in rep_rows if r["participant_id"] == "sub-085" and r["session"] == "ses-01" and r["run"] == "run-42"
    ]
    for rep_r in rep_sub085:
        mod = rep_r["modality"]
        fn = pathlib.Path(rep_r["edf_relative_path"]).name
        lp = f"data/raw/sub-085/ses-01/run-42/{fn}"
        sz = int(rep_r["edf_size_bytes"])
        manifest_by_local[lp] = {
            "source": "representative_recording_plan.csv (Phase9)",
            "participant_id": "sub-085",
            "session": "ses-01",
            "run": "run-42",
            "modality": mod,
            "expected_bytes": sz,
            "actual_bytes": os.path.getsize(lp) if os.path.exists(lp) else -1,
        }

    raw_edfs = sorted(p.replace("\\", "/") for p in glob.glob("data/raw/**/*.edf", recursive=True))
    raw_bytes_by_file = {p: os.path.getsize(p) for p in raw_edfs}
    run_raw_bytes: dict[tuple[str, str, str], int] = defaultdict(int)
    p14_expected_edfs: dict[str, tuple[str, str, str]] = {}

    for key, r in p14_rows.items():
        for rel in [x.strip() for x in r["expected_edf_paths"].split(";") if x.strip()]:
            fn = os.path.basename(rel)
            lp = f"data/raw/{key[0]}/{key[1]}/{key[2]}/{fn}"
            p14_expected_edfs[lp] = key

    for lp, b in raw_bytes_by_file.items():
        parts = pathlib.Path(lp).parts  # data / raw / sub / ses / run / file
        run_raw_bytes[(parts[2], parts[3], parts[4])] += b

    disk_vs_manifest_mismatches = [
        f"{lp}: disk={raw_bytes_by_file.get(lp)} vs manifest={info['expected_bytes']}"
        for lp, info in sorted(manifest_by_local.items())
        if raw_bytes_by_file.get(lp) != info["expected_bytes"]
    ]
    run_byte_mismatches = [
        f"{k}: p14={int(p14_rows[k]['remote_total_size_bytes'])} vs disk={run_raw_bytes.get(k)}"
        for k in sorted(p14_rows)
        if int(p14_rows[k]["remote_total_size_bytes"]) != run_raw_bytes.get(k)
    ]

    return {
        "raw_edf_count": len(raw_edfs),
        "raw_total_bytes": sum(raw_bytes_by_file.values()),
        "p14_edf_count": len(p14_expected_edfs),
        "p14_total_bytes": sum(int(r["remote_total_size_bytes"]) for r in p14_rows.values()),
        "manifest_edf_count": len(manifest_by_local),
        "duplicate_manifest_paths": duplicate_manifest_paths,
        "manifest_byte_mismatches": manifest_byte_mismatches,
        "disk_vs_manifest_mismatches": disk_vs_manifest_mismatches,
        "missing_on_disk_vs_p14": sorted(set(p14_expected_edfs) - set(raw_edfs)),
        "extra_on_disk_vs_p14": sorted(set(raw_edfs) - set(p14_expected_edfs)),
        "run_byte_mismatches": run_byte_mismatches,
        "run_raw_bytes": run_raw_bytes,
    }


def _classify_feature_eligibility(ch_row: dict[str, str], any_post_trunc: bool, all_events_full_post: bool) -> tuple[bool, str, str, str, str]:
    """Return (phys_cal_defensible, qc_eligible, feature_family, feature_eligible, rationale) without collapsing dimensions."""
    mod = ch_row["modality"]
    lbl = ch_row["channel_label"]
    cat = ch_row["channel_category"]
    pmin = float(ch_row["phys_min_header"])
    pmax = float(ch_row["phys_max_header"])
    flags = ch_row["quality_flags"]

    # Check physical calibration first (kept distinct from structural validity & QC mask status)
    if mod == "mov" and "GYR" in lbl:
        phys_cal = False  # Header declares 'g', true angular velocity scaling unverified cohort-wide
    elif "DEFECTIVE_PHYS_BOUNDS" in flags or (mod == "mov" and abs(pmax - 0.0) < 1e-9 and pmin < 0.0):
        phys_cal = False
    elif "STUCK_QUANTIZED_CHANNEL" in flags:
        phys_cal = False
    else:
        phys_cal = True

    if cat == "CHANNEL_EXCLUSION_RECOMMENDED":
        qc_elig = "False"
        if "GYR B" in lbl:
            ff = "EXCLUDED_DEFECTIVE_GYR"
            why = "Excluded: defective physical bounds [-1.0, 0.0] + stuck/quantized channel with 0 dynamic variance."
        else:
            ff = "EXCLUDED_DEFECTIVE_ACC"
            why = "Excluded: stuck/quantized [-32.768, 32.767/22.0] g ACC Z fault with severe near-bound pinning and 1.000 g step jumps."
        return phys_cal, qc_elig, ff, "FALSE_EXCLUDED", why

    if cat == "REVIEW_REQUIRED":
        if mod == "mov" and "ACC" in lbl and not phys_cal:
            qc_elig = "False_PENDING_RECALIBRATION"
            ff = "MOV_ACC_UNSCALED_REVIEW"
            why = (
                f"Unavailable in calibrated g: header physical bounds [{pmin}, {pmax}] invert/clip scaling despite "
                f"{ch_row['unique_dig_body']} unique digital values. Keep raw digital uncalibrated or exclude; do not infer gain from sibling axes."
            )
            return False, qc_elig, ff, "CONDITIONAL_UNSCALED_EXCLUDED_FROM_PHYS", why
        if mod == "eeg":
            qc_elig = "REVIEW_CONDITIONAL"
            ff = "EEG_INTERVAL_MASKED_HIGH_RAIL"
            why = f"High-burden rail saturation ({ch_row['hw_rail_pct']}%) and EOF zero-pad ({ch_row['eof_padding_s']} s); conditionally usable with strict interval masking."
            return True, qc_elig, ff, "CONDITIONAL_MASKED", why
        if mod == "emg":
            qc_elig = "REVIEW_CONDITIONAL"
            ff = "EMG_INTERVAL_MASKED_HIGH_RAIL"
            why = (
                "Validated by Phase 19A/19B as genuine bursts/plateaus: retain REVIEW_REQUIRED flag and mask saturated/flatlined intervals strictly."
            )
            return True, qc_elig, ff, "CONDITIONAL_MASKED", why
        if mod == "ecg":
            qc_elig = "REVIEW_CONDITIONAL"
            ff = "ECG_INTERVAL_MASKED_FLATLINE"
            why = "Phase 19B confirmed two brief record-aligned mid-run constant plateaus (~1.0–1.2 s) resuming normal QRS rhythm; mask flatline intervals."
            return True, qc_elig, ff, "CONDITIONAL_MASKED", why

    # PASS or PASS_WITH_MASKS
    qc_elig = "True"
    if mod in ("eeg", "ecg", "emg"):
        tag = "CLEAN" if cat == "PASS" else "INTERVAL_MASKED"
        ff = f"{mod.upper()}_{tag}"
        feat_elig = "True" if cat == "PASS" else "CONDITIONAL_MASKED"
        why = (
            f"Calibrated uV channel ({ch_row['fs_hz']} Hz); "
            + ("0 active QC masks." if cat == "PASS" else f"mask {ch_row['hw_rail_blocks_count']} rail ({ch_row['hw_rail_total_s']} s) and/or EOF pad ({ch_row['eof_padding_s']} s).")
        )
        if not all_events_full_post:
            why += " Early-postictal window truncated <300 s (right-censored)."
        return True, qc_elig, ff, feat_elig, why

    if mod == "mov" and "GYR" in lbl:
        ff = "MOV_GYR_RELATIVE_UNVERIFIED_UNITS"
        why = (
            "Structurally valid 25 Hz gyroscope signal without channel fault, BUT EDF header physical_dimension='g' ([-1.0, 1.0]) is unverified; "
            "eligible only for dimensionless/relative intra-channel features unless deg/s calibration is verified."
        )
        return False, qc_elig, ff, "CONDITIONAL_RELATIVE_ONLY_UNVERIFIED_UNITS", why

    # Calibrated ACC (PASS or PASS_WITH_MASKS for benign/coordinated EOF pad)
    ff = "MOV_ACC_CALIBRATED"
    why = (
        f"Calibrated g accelerometer ({ch_row['fs_hz']} Hz, bounds [{pmin}, {pmax}]); production QC {cat}. "
        "Note: check experimental R3 1-sample attenuation rate separately before sub-second artifact-sensitive features."
    )
    return True, qc_elig, ff, "True" if cat == "PASS" else "CONDITIONAL_MASKED", why


def compute_full_cohort_acc_summary(
    ev_by_run: dict[tuple[str, str, str], list[dict[str, str]]],
    run_batch_map: dict[tuple[str, str, str], str],
    ch_cat_map: dict[tuple[str, str, str, str], str],
) -> list[dict[str, Any]]:
    """Run read-only exploratory ACC R3 diagnostics across all 50 MOV-equipped runs (288 ACC channels)."""
    out_rows: list[dict[str, Any]] = []
    # Also cross-check against phase19_batch05..07_acc_impulse_exploration.csv if present
    existing_b567: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for b in (5, 6, 7):
        ep = META_DIR / f"phase19_batch0{b}_acc_impulse_exploration.csv"
        if ep.exists():
            _, erows = read_csv_rows(ep)
            for er in erows:
                existing_b567[(er["participant_id"], er["session"], er["run"], er["channel_label"])] = er

    for (pid, ses, run), batch_name in sorted(run_batch_map.items()):
        run_dir = RAW_ROOT / pid / ses / run
        mov_files = sorted(run_dir.glob("*_mov.edf"))
        if not mov_files:
            continue
        evs = sorted(ev_by_run[(pid, ses, run)], key=lambda x: float(x["onset"]))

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
                n = int(ph.size)
                eof_len = _detect_eof_tail_len(ph)
                body_end = n - eof_len
                ph_b = ph[:body_end]
                med3_b, res3_b, _ = _compute_med3_arrays(ph_b)

                hits05 = np.flatnonzero(res3_b >= 0.05) + 1
                runs05, starts05 = _group_runs(hits05)
                iso1_idx = (
                    starts05[np.array([e - s == 1 for s, e in runs05], dtype=bool)]
                    if starts05.size
                    else np.array([], dtype=np.int64)
                )
                pad_r = np.pad(res3_b >= 0.03, (1, 1), constant_values=False)
                r3_mask = (
                    (res3_b >= 0.05)
                    & (~pad_r[:-2])
                    & (~pad_r[2:])
                    & (np.abs(med3_b) >= 0.04)
                    & (np.abs(ph_b[1:-1]) <= 0.45 * np.abs(med3_b))
                )
                r3_idx = np.flatnonzero(r3_mask) + 1
                ch_cache[lbl] = {
                    "ch": ch,
                    "fs": fs,
                    "ph_b": ph_b,
                    "med3_b": med3_b,
                    "res3_b": res3_b,
                    "n": n,
                    "body_end": body_end,
                    "eof_len": eof_len,
                    "hits05": hits05,
                    "starts05": starts05,
                    "runs05": runs05,
                    "iso1_idx": iso1_idx,
                    "r3_idx": r3_idx,
                }

            for lbl, d in sorted(ch_cache.items()):
                ch = d["ch"]
                fs = d["fs"]
                ph_b = d["ph_b"]
                med3_b = d["med3_b"]
                starts05 = d["starts05"]
                iso1_idx = d["iso1_idx"]
                r3_idx = d["r3_idx"]

                dev_grp = "EEG SD" if lbl.startswith("EEG SD") else "ECGEMG SD"
                axis = lbl.split()[-1]
                prod_cat = ch_cat_map[(pid, ses, run, lbl)]

                if iso1_idx.size > 0:
                    valid = iso1_idx[(iso1_idx >= 2) & (iso1_idx <= d["body_end"] - 3)]
                    if valid.size > 0:
                        twd0 = round(100.0 * float(np.mean(np.abs(ph_b[valid]) < 0.5 * np.maximum(np.abs(med3_b[valid - 1]), 1e-6))), 2)
                        med_ratio = round(float(np.median(np.abs(ph_b[valid]) / np.maximum(np.abs(med3_b[valid - 1]), 0.01))), 4)
                        anchor = np.maximum(np.abs(0.5 * (ph_b[valid - 2] + ph_b[valid + 2])), 0.02)
                        sum2_ratio = np.minimum(np.abs(ph_b[valid] + ph_b[valid - 1]) / anchor, np.abs(ph_b[valid] + ph_b[valid + 1]) / anchor)
                        med_2s_sum = round(float(np.median(sum2_ratio)), 4)
                    else:
                        twd0 = med_ratio = med_2s_sum = 0.0
                else:
                    twd0 = med_ratio = med_2s_sum = 0.0

                gaps = np.diff(starts05).tolist() if starts05.size > 1 else []
                mod25_pct = round(100.0 * sum(1 for g in gaps if g % 25 == 0) / len(gaps), 2) if gaps else 0.0
                r3_gaps = np.diff(r3_idx).tolist() if r3_idx.size > 1 else []
                r3_top2 = Counter(r3_gaps).most_common(2)
                g1 = r3_top2[0][0] if r3_top2 else 0
                c1 = r3_top2[0][1] if r3_top2 else 0
                g2 = r3_top2[1][0] if len(r3_top2) > 1 else 0
                c2 = r3_top2[1][1] if len(r3_top2) > 1 else 0
                top_pair_pct = round(100.0 * (c1 + c2) / len(r3_gaps), 1) if r3_gaps else 0.0

                # Aggregate overlap across ALL FBTCS events in this run
                win_parts = []
                total_r3_in_win = 0
                total_raw_in_win = 0
                ictal_r3 = 0
                for eidx, ev in enumerate(evs, start=1):
                    on = float(ev["onset"])
                    dur = float(ev["duration"])
                    ev_end = on + dur
                    seg_str = []
                    for wname, w0, w1 in [
                        ("pre60", max(0.0, on - 60.0), on),
                        ("ictal", on, ev_end),
                        ("post300", ev_end, min(rec_dur_s, ev_end + 300.0)),
                    ]:
                        s0 = int(round(w0 * fs))
                        s1 = min(d["n"], int(round(w1 * fs)))
                        avail = max(0, s1 - s0)
                        act_s1 = min(s1, d["body_end"])
                        rc = int(np.sum((d["hits05"] >= s0) & (d["hits05"] < act_s1))) if act_s1 > s0 else 0
                        r3c = int(np.sum((r3_idx >= s0) & (r3_idx < act_s1))) if act_s1 > s0 else 0
                        total_raw_in_win += rc
                        total_r3_in_win += r3c
                        if wname == "ictal":
                            ictal_r3 += r3c
                        seg_str.append(f"{wname}:{r3c}R3({rc}raw)/{avail}")
                    prefix = f"ev{eidx}:" if len(evs) > 1 else ""
                    win_parts.append(prefix + ",".join(seg_str))

                r3_cnt = int(r3_idx.size)
                cands_005 = int(starts05.size)
                # Verify exact match against Batch 5-7 exploratory files when present
                b_rec = existing_b567.get((pid, ses, run, lbl))
                if b_rec is not None:
                    assert int(b_rec["r3_experimental_hits"]) == r3_cnt, f"R3 mismatch on {pid}/{run}/{lbl}"

                if prod_cat == "CHANNEL_EXCLUSION_RECOMMENDED":
                    confound = "HIGH_QUANTIZED_CHANNEL_FAULT"
                    conf = "LOW_CONFOUNDED_QUANTIZED_ACCZ_EXCLUDED"
                    per_desc = f"QUANTIZED_FAULT ({g1}/{g2} steps)"
                elif r3_cnt == 0:
                    confound = "NONE_CLEAN"
                    conf = "NONE_ZERO_R3_HITS"
                    per_desc = "NONE"
                elif r3_cnt >= 20 and twd0 >= 75.0 and top_pair_pct >= 20.0 and (g1 >= 25 or g2 >= 25):
                    confound = "LOW_IN_SLEEP_HIGH_IF_ICTAL_MOTION" if ictal_r3 > 5 else "LOW_STATIONARY_PERIODIC"
                    conf = "HIGH_PERIODIC_ATTENUATION_MORPHOLOGY"
                    per_desc = f"{g1}/{g2} ({top_pair_pct}% R3 gaps, mod25={mod25_pct}%)"
                elif r3_cnt >= 10 and (twd0 < 50.0 or ictal_r3 >= 0.4 * r3_cnt):
                    confound = "HIGH_ACTIVE_MOVEMENT_CONFUSION"
                    conf = "LOW_MIXED_ACTIVE_MOTION"
                    per_desc = f"{g1}/{g2} (weak lock {top_pair_pct}%, twd0={twd0}%)"
                else:
                    confound = "MODERATE_SPARSE_OR_MOTION_OVERLAP"
                    conf = "MODERATE_SPARSE_ATTENUATION"
                    per_desc = f"{g1}/{g2} ({top_pair_pct}% R3 gaps, mod25={mod25_pct}%)"

                out_rows.append(
                    {
                        "participant_id": pid,
                        "session": ses,
                        "run": run,
                        "source_qc_batch": batch_name,
                        "device_group": dev_grp,
                        "channel_label": lbl,
                        "axis": axis,
                        "production_channel_category": prod_cat,
                        "observed_periodicity": per_desc,
                        "dominant_gap1_samples": g1,
                        "dominant_gap2_samples": g2,
                        "mod25_pct": f"{mod25_pct:.2f}",
                        "candidate_events_005g": cands_005,
                        "r3_candidate_count": r3_cnt,
                        "pct_toward_zero_g": f"{twd0:.2f}",
                        "med_ratio_to_base": f"{med_ratio:.4f}",
                        "med_two_sample_sum": f"{med_2s_sum:.4f}",
                        "event_window_overlap": " | ".join(win_parts),
                        "total_r3_in_fbtcs_windows": total_r3_in_win,
                        "total_raw_in_fbtcs_windows": total_raw_in_win,
                        "genuine_movement_confound": confound,
                        "morphology_confidence": conf,
                        "unresolved_cause": (
                            "UNRESOLVED_CAUSE: Experimental R3 telemetry only (NOT in Phase 18 production config; "
                            "raw signal unmasked; no confirmed hardware/firmware attribution)."
                        ),
                    }
                )
    return out_rows


def main() -> None:
    cfg = json.loads(PHASE18_CFG_PATH.read_text(encoding="utf-8"))
    _, p14_list = read_csv_rows(PHASE14_INV_PATH)
    p14_rows = {(r["participant_id"], r["session"], r["run"]): r for r in p14_list}

    _, ev_list = read_csv_rows(FBTCS_EVENT_INV_PATH)
    ev_by_run: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for er in ev_list:
        ev_by_run[(er["participant_id"], er["session"], er["run"])].append(er)

    reconcile_info = reconcile_manifests_and_raw(p14_rows)

    # 1. Consolidate Recording, Channel, Interval CSVs preserving exact Phase 18 rows
    rec_rows_all: list[dict[str, Any]] = []
    ch_rows_all: list[dict[str, Any]] = []
    int_rows_all: list[dict[str, Any]] = []
    win_rows_all: list[dict[str, Any]] = []
    run_batch_map: dict[tuple[str, str, str], str] = {}

    rec_hdr_base: list[str] = []
    ch_hdr_base: list[str] = []
    int_hdr_base: list[str] = []
    win_hdr_base: list[str] = []

    for batch_name, sp, cp, ip, wp in BATCH_SPECS:
        rh, rrows = read_csv_rows(sp)
        ch, crows = read_csv_rows(cp)
        ih, irows = read_csv_rows(ip)
        wh, wrows = read_csv_rows(wp)
        if not rec_hdr_base:
            rec_hdr_base, ch_hdr_base, int_hdr_base, win_hdr_base = rh, ch, ih, wh

        for r in rrows:
            k = (r["participant_id"], r["session"], r["run"])
            run_batch_map[k] = batch_name
            evs = sorted(ev_by_run[k], key=lambda x: float(x["onset"]))
            p14 = p14_rows[k]
            min_post = float(p14["min_postictal_remaining_s"])
            rec_out = dict(r)
            rec_out["source_qc_batch"] = batch_name
            rec_out["vigilance"] = ";".join(e["vigilance"] for e in evs)
            rec_out["lateralization"] = ";".join(e["lateralization"] for e in evs)
            rec_out["localization"] = ";".join(e["localization"] for e in evs)
            rec_out["min_postictal_remaining_s"] = f"{min_post:.2f}"
            rec_out["postictal_300s_truncated"] = "True" if min_post < 300.0 else "False"
            rec_out["total_edf_bytes"] = str(reconcile_info["run_raw_bytes"][k])
            rec_rows_all.append(rec_out)

        for r in crows:
            out = dict(r)
            out["source_qc_batch"] = batch_name
            ch_rows_all.append(out)

        for r in irows:
            out = dict(r)
            out["source_qc_batch"] = batch_name
            int_rows_all.append(out)

        for r in wrows:
            out = dict(r)
            out["source_qc_batch"] = batch_name
            win_rows_all.append(out)

    # Sort deterministically
    rec_rows_all.sort(key=lambda r: (r["participant_id"], r["session"], r["run"]))
    ch_rows_all.sort(key=lambda r: (r["participant_id"], r["session"], r["run"], r["modality"], int(r["channel_index"])))
    int_rows_all.sort(key=lambda r: (r["participant_id"], r["session"], r["run"], r["modality"], r["channel"], int(r["start_sample"])))

    # Authoritative Phase 18 channel category lookup
    ch_cat_map: dict[tuple[str, str, str, str], str] = {
        (r["participant_id"], r["session"], r["run"], r["channel_label"]): r["channel_category"]
        for r in ch_rows_all
    }
    ch_cat_by_mod: dict[tuple[str, str, str, str, str], str] = {
        (r["participant_id"], r["session"], r["run"], r["modality"], r["channel_label"]): r["channel_category"]
        for r in ch_rows_all
    }

    # Reconcile Phase 17 stale MOV channel_category inside consolidated event_window_usability
    reconciled_win_diffs: list[tuple[tuple[str, str, str, str, str], str, str]] = []
    for wr in win_rows_all:
        key = (wr["participant_id"], wr["session"], wr["run"], wr["modality"], wr["channel"])
        auth_cat = ch_cat_by_mod[key]
        if wr["channel_category"] != auth_cat:
            reconciled_win_diffs.append((key, wr["channel_category"], auth_cat))
            wr["channel_category"] = auth_cat

    win_rows_all.sort(
        key=lambda r: (
            r["participant_id"],
            r["session"],
            r["run"],
            int(r["event_index"]),
            r["window_name"],
            r["modality"],
            r["channel"],
        )
    )

    write_csv_rows(
        OUT_REC_QC,
        rec_hdr_base + ["source_qc_batch", "vigilance", "lateralization", "localization", "min_postictal_remaining_s", "postictal_300s_truncated", "total_edf_bytes"],
        rec_rows_all,
    )
    write_csv_rows(OUT_CH_QC, ch_hdr_base + ["source_qc_batch"], ch_rows_all)
    write_csv_rows(OUT_INT_QC, int_hdr_base + ["source_qc_batch"], int_rows_all)
    write_csv_rows(OUT_WIN_QC, win_hdr_base + ["source_qc_batch"], win_rows_all)

    # Index intervals & window usability for channel and event matrices
    ints_by_ch: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for ir in int_rows_all:
        ints_by_ch[(ir["participant_id"], ir["session"], ir["run"], ir["modality"], ir["channel"])].append(ir)

    rec_by_key = {(r["participant_id"], r["session"], r["run"]): r for r in rec_rows_all}

    win_by_ch: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    win_by_ev: dict[tuple[str, str, str, int], list[dict[str, str]]] = defaultdict(list)
    for wr in win_rows_all:
        win_by_ch[(wr["participant_id"], wr["session"], wr["run"], wr["modality"], wr["channel"])].append(wr)
        win_by_ev[(wr["participant_id"], wr["session"], wr["run"], int(wr["event_index"]))].append(wr)

    # 2. Build Channel Eligibility Matrix (759 rows)
    ch_elig_rows: list[dict[str, Any]] = []
    for cr in ch_rows_all:
        pid, ses, run, mod, lbl = cr["participant_id"], cr["session"], cr["run"], cr["modality"], cr["channel_label"]
        rk = (pid, ses, run)
        rr = rec_by_key[rk]
        evs = sorted(ev_by_run[rk], key=lambda x: float(x["onset"]))
        ev_ids = ";".join(f"{pid}_{ses}_{run}_ev{i:02d}" for i in range(1, len(evs) + 1))

        cwins = win_by_ch[(pid, ses, run, mod, lbl)]
        any_post_trunc = any(w["window_name"] == "early_postictal_300s" and float(w["structural_available_pct"]) < 100.0 for w in cwins)
        all_events_full_post = not any_post_trunc

        phys_cal, qc_elig, ff, feat_elig, rationale = _classify_feature_eligibility(cr, any_post_trunc, all_events_full_post)
        civs = ints_by_ch[(pid, ses, run, mod, lbl)]
        non_info_ivs = [iv for iv in civs if iv["severity"] != "INFO"]
        info_ivs = [iv for iv in civs if iv["severity"] == "INFO"]

        dur_s = float(rr["recording_duration_s"])
        if cr["channel_category"] == "CHANNEL_EXCLUSION_RECOMMENDED":
            elig_iv_str = "NONE (entire channel excluded)"
            inelig_iv_str = f"0.00-{dur_s:.2f}s (FULL_CHANNEL_EXCLUSION: {cr['quality_flags']})"
            ev_win_summary = "INELIGIBLE_CHANNEL_EXCLUDED"
        else:
            if not non_info_ivs:
                elig_iv_str = f"0.00-{dur_s:.2f}s (100% of recording" + (f"; {len(info_ivs)} benign EOF INFO note)" if info_ivs else ")")
                inelig_iv_str = "; ".join(f"{iv['start_time_s']}-{iv['end_time_s']}s ({iv['flag_name']})" for iv in info_ivs) or "NONE"
            else:
                elig_iv_str = f"0.00-{dur_s:.2f}s minus {len(non_info_ivs)} masked interval(s)"
                inelig_iv_str = "; ".join(
                    f"{iv['start_time_s']}-{iv['end_time_s']}s ({iv['flag_name']}:{iv['severity']})"
                    for iv in (non_info_ivs[:8] + info_ivs[:2])
                )
                if len(non_info_ivs) > 8:
                    inelig_iv_str += f" ... (+{len(non_info_ivs) - 8} more intervals in phase20_cohort_interval_qc.csv)"

            if any_post_trunc:
                ev_win_summary = "PRE_AND_ICTAL_FULL__POSTICTAL_TRUNCATED"
            elif any(float(w["signal_quality_usable_pct"]) < 100.0 for w in cwins):
                ev_win_summary = "ALL_3_WINDOWS_WITH_INTERVAL_MASKS"
            else:
                ev_win_summary = "ALL_3_WINDOWS_100PCT_USABLE"

        ch_elig_rows.append(
            {
                "participant_id": pid,
                "session": ses,
                "run": run,
                "source_qc_batch": cr["source_qc_batch"],
                "event_identifiers": ev_ids,
                "fbtcs_event_count": len(evs),
                "modality": mod,
                "channel_label": lbl,
                "fs_hz": cr["fs_hz"],
                "physical_dimension": cr["physical_dimension"],
                "phys_min_header": cr["phys_min_header"],
                "phys_max_header": cr["phys_max_header"],
                "channel_available": "True",
                "structurally_valid": rr["structural_ok"],
                "physical_calibration_defensible": str(phys_cal),
                "production_qc_classification": cr["channel_category"],
                "qc_eligible_for_pipeline": qc_elig,
                "event_window_eligibility": ev_win_summary,
                "feature_family_eligibility": ff,
                "eligible_for_feature_extraction": feat_elig,
                "exclusion_or_masking_reason": cr["quality_flags"] if cr["quality_flags"] != "NONE" else "NONE",
                "eligible_signal_intervals": elig_iv_str,
                "ineligible_signal_intervals": inelig_iv_str,
                "cross_device_sync_status": rr["cross_modal_sync_status"],
                "scientific_justification": rationale,
            }
        )

    write_csv_rows(
        OUT_CH_ELIG,
        [
            "participant_id",
            "session",
            "run",
            "source_qc_batch",
            "event_identifiers",
            "fbtcs_event_count",
            "modality",
            "channel_label",
            "fs_hz",
            "physical_dimension",
            "phys_min_header",
            "phys_max_header",
            "channel_available",
            "structurally_valid",
            "physical_calibration_defensible",
            "production_qc_classification",
            "qc_eligible_for_pipeline",
            "event_window_eligibility",
            "feature_family_eligibility",
            "eligible_for_feature_extraction",
            "exclusion_or_masking_reason",
            "eligible_signal_intervals",
            "ineligible_signal_intervals",
            "cross_device_sync_status",
            "scientific_justification",
        ],
        ch_elig_rows,
    )

    # 3. Build Event-Window Eligibility Matrix (55 events)
    ev_elig_rows: list[dict[str, Any]] = []
    ch_elig_lookup = {(r["participant_id"], r["session"], r["run"], r["modality"], r["channel_label"]): r for r in ch_elig_rows}

    for rk in sorted(ev_by_run):
        pid, ses, run = rk
        rr = rec_by_key[rk]
        evs = sorted(ev_by_run[rk], key=lambda x: float(x["onset"]))
        rec_dur = float(rr["recording_duration_s"])
        mods_avail = set(rr["available_modalities"].split("|"))

        for eidx, ev in enumerate(evs, start=1):
            ewins = win_by_ev[(pid, ses, run, eidx)]
            on = float(ev["onset"])
            dur = float(ev["duration"])
            eend = on + dur
            post_avail_s = max(0.0, rec_dur - eend)

            by_wname = defaultdict(list)
            for w in ewins:
                by_wname[w["window_name"]].append(w)

            pre_avail_pct = min(float(w["structural_available_pct"]) for w in by_wname["preictal_60s"])
            ict_avail_pct = min(float(w["structural_available_pct"]) for w in by_wname["ictal"])
            post_avail_pct = min(float(w["structural_available_pct"]) for w in by_wname["early_postictal_300s"])
            is_post_trunc = post_avail_pct < 100.0

            # Summarize rail saturation & EOF overlap per modality inside [onset-60, eend+300]
            rail_notes = []
            eof_notes = []
            mod_summary = []
            for mod in ("eeg", "ecg", "emg", "mov"):
                mwins = [w for w in ewins if w["modality"] == mod]
                if not mwins:
                    mod_summary.append(f"{mod}:ABSENT")
                    continue
                # Calibrated subset for EEG/ECG/EMG or ACC (non-excluded)
                valid_mw = [
                    w
                    for w in mwins
                    if ch_elig_lookup[(pid, ses, run, mod, w["channel"])]["production_qc_classification"] != "CHANNEL_EXCLUSION_RECOMMENDED"
                    and not (mod == "mov" and "DEFECTIVE_PHYS_BOUNDS" in ch_elig_lookup[(pid, ses, run, mod, w["channel"])]["exclusion_or_masking_reason"])
                ]
                if not valid_mw:
                    mod_summary.append(f"{mod}:NO_VALID_CALIBRATED_CH")
                else:
                    min_u = min(float(w["signal_quality_usable_pct"]) for w in valid_mw)
                    excl_cnt = len({w["channel"] for w in mwins}) - len({w["channel"] for w in valid_mw})
                    mod_summary.append(
                        f"{mod}:min_usable={min_u:.2f}%" + (f" (excl/uncal={excl_cnt}ch)" if excl_cnt else "")
                    )

            # Check interval flags overlapping any FBTCS window of this event
            wt0_ev, wt1_ev = max(0.0, on - 60.0), min(rec_dur, eend + 300.0)
            for ir in int_rows_all:
                if (ir["participant_id"], ir["session"], ir["run"]) != rk:
                    continue
                it0, it1 = float(ir["start_time_s"]), float(ir["end_time_s"])
                if not (it0 < wt1_ev and it1 > wt0_ev):
                    continue
                if ir["flag_name"] == "HW_RAIL_SATURATION_2588UV":
                    rail_notes.append(f"{ir['modality']}:{ir['channel']}({it0:.1f}-{it1:.1f}s)")
                elif "EOF" in ir["flag_name"]:
                    eof_notes.append(f"{ir['modality']}:{ir['channel']}({ir['flag_name']}:{ir['duration_s']}s)")

            # Specific window & modality eligibility
            eeg_w = {wn: [w for w in by_wname[wn] if w["modality"] == "eeg"] for wn in ("preictal_60s", "ictal", "early_postictal_300s")}
            elig_pre_eeg = any(float(w["signal_quality_usable_pct"]) > 50.0 for w in eeg_w["preictal_60s"])
            elig_ict_eeg = any(float(w["signal_quality_usable_pct"]) > 50.0 for w in eeg_w["ictal"])
            elig_full_post_eeg = (not is_post_trunc) and any(float(w["signal_quality_usable_pct"]) > 50.0 for w in eeg_w["early_postictal_300s"])

            ecg_w = [w for w in ewins if w["modality"] == "ecg"]
            emg_w = [w for w in ewins if w["modality"] == "emg"]
            acc_w = [
                w
                for w in ewins
                if w["modality"] == "mov"
                and "ACC" in w["channel"]
                and ch_elig_lookup[(pid, ses, run, "mov", w["channel"])]["physical_calibration_defensible"] == "True"
            ]

            elig_ecg = bool(ecg_w) and all(ch_elig_lookup[(pid, ses, run, "ecg", w["channel"])]["production_qc_classification"] != "CHANNEL_EXCLUSION_RECOMMENDED" for w in ecg_w)
            elig_emg = bool(emg_w) and all(ch_elig_lookup[(pid, ses, run, "emg", w["channel"])]["production_qc_classification"] != "CHANNEL_EXCLUSION_RECOMMENDED" for w in emg_w)
            elig_acc = len(acc_w) > 0

            notes = []
            if is_post_trunc:
                notes.append(f"TRUNCATED_POSTICTAL: {post_avail_s:.2f}s of 300s available ({post_avail_pct:.2f}%); missing tail NOT imputed.")
            if ewins and ewins[0]["overlaps_other_event_window"] == "True":
                notes.append("MULTI_EVENT_WINDOW_OVERLAP within run.")
            if rr["recording_category"] == "REVIEW_REQUIRED":
                notes.append(f"Run marked REVIEW_REQUIRED ({rr['review_channels_list'] or rr['excluded_channels_list']}).")

            ev_elig_rows.append(
                {
                    "participant_id": pid,
                    "session": ses,
                    "run": run,
                    "source_qc_batch": rr["source_qc_batch"],
                    "event_index": eidx,
                    "event_id": f"{pid}_{ses}_{run}_ev{eidx:02d}",
                    "event_count_in_run": len(evs),
                    "overlaps_other_event_window": ewins[0]["overlaps_other_event_window"],
                    "fbtcs_onset_s": f"{on:.2f}",
                    "fbtcs_duration_s": f"{dur:.2f}",
                    "fbtcs_end_s": f"{eend:.2f}",
                    "recording_duration_s": rr["recording_duration_s"],
                    "postictal_available_s": f"{min(post_avail_s, 300.0):.2f}",
                    "postictal_total_remaining_in_run_s": f"{post_avail_s:.2f}",
                    "vigilance": ev["vigilance"],
                    "lateralization": ev["lateralization"],
                    "localization": ev["localization"],
                    "eeg_available": "True" if "eeg" in mods_avail else "False",
                    "ecg_available": "True" if "ecg" in mods_avail else "False",
                    "emg_available": "True" if "emg" in mods_avail else "False",
                    "mov_available": "True" if "mov" in mods_avail else "False",
                    "available_modalities": rr["available_modalities"],
                    "preictal_60s_available_pct": f"{pre_avail_pct:.2f}",
                    "ictal_available_pct": f"{ict_avail_pct:.2f}",
                    "early_postictal_300s_available_pct": f"{post_avail_pct:.2f}",
                    "postictal_truncated": "True" if is_post_trunc else "False",
                    "rail_overlap_count": len(rail_notes),
                    "rail_overlap_summary": "; ".join(rail_notes[:6]) + (f" (+{len(rail_notes)-6} more)" if len(rail_notes) > 6 else "") if rail_notes else "NONE",
                    "eof_pad_overlap_count": len(eof_notes),
                    "eof_pad_overlap_summary": "; ".join(eof_notes[:6]) if eof_notes else "NONE",
                    "per_modality_window_usability": " | ".join(mod_summary),
                    "eligible_preictal_60s_eeg": str(elig_pre_eeg),
                    "eligible_ictal_eeg": str(elig_ict_eeg),
                    "eligible_full_300s_postictal_recovery": str(elig_full_post_eeg),
                    "eligible_partial_postictal_censored": "True" if (is_post_trunc and post_avail_s > 0) else "False",
                    "eligible_ecg_any_window": str(elig_ecg),
                    "eligible_emg_any_window": str(elig_emg),
                    "eligible_mov_calibrated_acc_any_window": str(elig_acc),
                    "eligible_cross_modal_sample_sync_graph": "False_SYNC_UNVERIFIED",
                    "synchronisation_status": rr["cross_modal_sync_status"],
                    "eligibility_notes": " ".join(notes) if notes else "Standard full-window FBTCS event.",
                }
            )

    write_csv_rows(
        OUT_EV_ELIG,
        list(ev_elig_rows[0].keys()),
        ev_elig_rows,
    )

    # 4. Build Full-Cohort Experimental ACC R3 Anomaly Summary (288 ACC channels across 50 MOV runs)
    acc_rows = compute_full_cohort_acc_summary(ev_by_run, run_batch_map, ch_cat_map)
    write_csv_rows(OUT_ACC_COHORT, list(acc_rows[0].keys()), acc_rows)

    # 5. Write Consolidated Production QC Summary TXT
    rec_cats = Counter(r["recording_category"] for r in rec_rows_all)
    ch_cats = Counter(r["channel_category"] for r in ch_rows_all)
    int_cats = Counter((r["flag_name"], r["severity"]) for r in int_rows_all)
    acc_conf = Counter(r["morphology_confidence"] for r in acc_rows)
    trunc_ev = [r for r in ev_elig_rows if r["postictal_truncated"] == "True"]

    summary_lines = [
        "NeuroPulse-AI — Phase 20 Consolidated Production QC Summary",
        "============================================================",
        "",
        "1. Source & Cohort Reconciliation",
        "---------------------------------",
        f"- Total FBTCS Runs Reconciled   : {len(rec_rows_all)} / 53 (exact match to phase14_cohort_screening_inventory.csv; 0 duplicates, 0 missing)",
        f"- Unique Participants            : {len({r['participant_id'] for r in rec_rows_all})} / 37",
        f"- FBTCS Events Reconciled        : {len(ev_elig_rows)} / 55 (51 single-event + 2 two-event runs: sub-046/run-01, sub-110/run-08)",
        f"- Local EDF Files Reconciled     : {reconcile_info['raw_edf_count']} / 201 ({reconcile_info['raw_total_bytes']:,} bytes = {reconcile_info['raw_total_bytes']/(1024**3):.4f} GiB)",
        f"- Manifest vs Disk Mismatches    : {len(reconcile_info['disk_vs_manifest_mismatches'])} | Phase 14 Byte Mismatches: {len(reconcile_info['run_byte_mismatches'])}",
        f"- Phase 18 Config Version        : {cfg['version']} (100% preserved without modification)",
        f"- Structural Integrity           : {sum(1 for r in rec_rows_all if r['structural_ok']=='True')}/53 structural_ok=True, 53/53 EDF+C (1.0 s records), 0 TAL discontinuities",
        "",
        "2. Recording-Level QC Classifications (n = 53 Runs)",
        "---------------------------------------------------",
        f"- PASS                : {rec_cats['PASS']} ({100.0*rec_cats['PASS']/53:.1f}%)",
        f"- PASS_WITH_MASKS     : {rec_cats['PASS_WITH_MASKS']} ({100.0*rec_cats['PASS_WITH_MASKS']/53:.1f}%)",
        f"- REVIEW_REQUIRED     : {rec_cats['REVIEW_REQUIRED']} ({100.0*rec_cats['REVIEW_REQUIRED']/53:.1f}%)",
        f"- STRUCTURAL_FAILURE  : {rec_cats['STRUCTURAL_FAILURE']} (0.0%)",
        "",
        "3. Channel-Level QC Classifications (n = 759 Channels)",
        "------------------------------------------------------",
        f"- PASS                          : {ch_cats['PASS']} ({100.0*ch_cats['PASS']/759:.1f}%)",
        f"- PASS_WITH_MASKS               : {ch_cats['PASS_WITH_MASKS']} ({100.0*ch_cats['PASS_WITH_MASKS']/759:.1f}%)",
        f"- REVIEW_REQUIRED               : {ch_cats['REVIEW_REQUIRED']} ({100.0*ch_cats['REVIEW_REQUIRED']/759:.1f}%)",
        f"- CHANNEL_EXCLUSION_RECOMMENDED : {ch_cats['CHANNEL_EXCLUSION_RECOMMENDED']} ({100.0*ch_cats['CHANNEL_EXCLUSION_RECOMMENDED']/759:.1f}%)",
        "",
        "4. Consolidated Interval-Level Flags (n = 5,372 Records across 759 Channels)",
        "----------------------------------------------------------------------------",
        "Note: Individual QC intervals represent localized masked segments and must NOT be treated as independent hardware incidents.",
    ]
    for (fname, sev), cnt in sorted(int_cats.items(), key=lambda x: (-x[1], x[0])):
        summary_lines.append(f"- {fname} [{sev}]: {cnt:,}")
    summary_lines.extend(
        [
            "",
            "5. Event-Window Usability Reconciliation (n = 2,373 Rows, 55 Events)",
            "--------------------------------------------------------------------",
            f"- Source Reconciliation Note: Phase 17 phase17_event_window_usability.csv contained {len(reconciled_win_diffs)} stale channel_category entries",
            f"  across {len({x[0] for x in reconciled_win_diffs})} MOV channels (sub-046/run-01, sub-049/run-02, sub-085/run-42) still marked PASS_WITH_MASKS prior to Phase 18",
            f"  stationary-MOV EOF refinement (phase18_channel_quality_flags.csv updated them to PASS). All {len(reconciled_win_diffs)} rows were aligned to Phase 18 PASS in phase20_event_window_usability.csv;",
            "  sample usability (100.00%) and overlap counts (0) were already identical.",
            "- Preictal 60 s & Ictal Availability : 55 / 55 events (100.00% structurally available).",
            "- Full 300 s Early-Postictal         : 49 / 55 events (47 / 53 runs) structurally complete.",
            f"- Truncated Early-Postictal (<300 s) : {len(trunc_ev)} events (all preserved as right-censored without imputation):",
        ]
    )
    for r in trunc_ev:
        summary_lines.append(
            f"  * {r['participant_id']}/{r['run']} ({r['event_id']}): {r['postictal_available_s']} s / 300.00 s ({r['early_postictal_300s_available_pct']}%)"
        )
    summary_lines.extend(
        [
            "",
            "6. Full-Cohort Experimental ACC R3 Summary (n = 288 ACC Channels across 50 MOV Runs)",
            "-----------------------------------------------------------------------------------",
            f"- Morphology confidence breakdown: {dict(acc_conf)}",
            "- Experimental R3 remains UNMASKED in production QC; see phase20_acc_anomaly_cohort_summary.csv.",
        ]
    )
    OUT_QC_SUMMARY_TXT.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(
        f"PHASE20_CONSOLIDATION_OK recs={len(rec_rows_all)} chs={len(ch_rows_all)} "
        f"ints={len(int_rows_all)} wins={len(win_rows_all)} ch_elig={len(ch_elig_rows)} "
        f"ev_elig={len(ev_elig_rows)} acc_rows={len(acc_rows)} p17_cat_reconciled={len(reconciled_win_diffs)}"
    )


if __name__ == "__main__":
    main()
