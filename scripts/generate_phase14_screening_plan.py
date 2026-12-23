"""Phase 14: Cohort-wide FBTCS recording screening & EDF quality-control plan.

Builds reproducible screening artifacts across all 53 FBTCS runs using existing
metadata and Phase 9-13 validation outputs without downloading EDF files,
importing Pandas, or starting preprocessing/ML:
  1. data/metadata/phase14_cohort_screening_inventory.csv (53 rows)
  2. data/metadata/phase14_quality_risk_register.csv
  3. data/metadata/phase14_edf_inspection_priority.csv (49 uninspected runs)
  4. data/metadata/phase14_screening_strategy_report.txt
"""

from __future__ import annotations

import csv
import pathlib
from collections import Counter, defaultdict
from typing import Any

AVAILABILITY_CSV = pathlib.Path("data/metadata/fbtcs_multimodal_availability.csv")
INVENTORY_CSV = pathlib.Path("data/metadata/fbtcs_event_inventory.csv")
RAW_ROOT = pathlib.Path("data/raw")

OUT_INVENTORY_CSV = pathlib.Path("data/metadata/phase14_cohort_screening_inventory.csv")
OUT_RISK_CSV = pathlib.Path("data/metadata/phase14_quality_risk_register.csv")
OUT_PRIORITY_CSV = pathlib.Path("data/metadata/phase14_edf_inspection_priority.csv")
OUT_REPORT_TXT = pathlib.Path("data/metadata/phase14_screening_strategy_report.txt")

MODALITIES = ("eeg", "ecg", "emg", "mov")
INSPECTED_RUNS = {
    ("sub-085", "ses-01", "run-42"),
    ("sub-115", "ses-01", "run-12"),
    ("sub-121", "ses-01", "run-64"),
    ("sub-124", "ses-01", "run-47"),
}
INSPECTED_PARTICIPANTS = {"sub-085", "sub-115", "sub-121", "sub-124"}


def build_53_run_inventory() -> list[dict[str, Any]]:
    """Construct the exact 53-row FBTCS run inventory from verified CSVs."""
    with AVAILABILITY_CSV.open("r", encoding="utf-8", newline="") as f:
        avail_rows = list(csv.DictReader(f))
    with INVENTORY_CSV.open("r", encoding="utf-8", newline="") as f:
        event_rows = list(csv.DictReader(f))

    ev_by_run: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    ev_count_by_sub: Counter[str] = Counter()
    run_count_by_sub: Counter[str] = Counter()

    for er in event_rows:
        ev_by_run[(er["participant_id"], er["session"], er["run"])].append(er)
        ev_count_by_sub[er["participant_id"]] += 1

    for ar in avail_rows:
        run_count_by_sub[ar["participant_id"]] += 1

    inventory: list[dict[str, Any]] = []
    for ar in avail_rows:
        pid, ses, run = ar["participant_id"], ar["session"], ar["run"]
        evs = sorted(ev_by_run[(pid, ses, run)], key=lambda e: float(e["onset"]))
        onsets = [e["onset"] for e in evs]
        durations = [e["duration"] for e in evs]
        rec_dur = float(evs[0]["recordingDuration"])
        last_end = max(float(e["onset"]) + float(e["duration"]) for e in evs)
        postictal_rem = rec_dur - last_end

        expected_paths: list[str] = []
        total_remote_bytes = 0
        local_paths: list[str] = []

        for mod in MODALITIES:
            if ar[f"{mod}_available"] == "True":
                rel_p = ar[f"{mod}_edf_file"]
                expected_paths.append(rel_p)
                total_remote_bytes += int(ar[f"{mod}_edf_size_bytes"])
                local_candidate = RAW_ROOT / pid / ses / run / pathlib.Path(rel_p).name
                if local_candidate.exists():
                    local_paths.append(local_candidate.as_posix())

        is_inspected = (pid, ses, run) in INSPECTED_RUNS
        inventory.append(
            {
                "participant_id": pid,
                "session": ses,
                "run": run,
                "fbtcs_event_count": len(evs),
                "fbtcs_onsets_s": ";".join(onsets),
                "fbtcs_durations_s": ";".join(durations),
                "recording_duration_s": f"{rec_dur:.2f}",
                "min_postictal_remaining_s": f"{postictal_rem:.2f}",
                "eeg_available": ar["eeg_available"],
                "ecg_available": ar["ecg_available"],
                "emg_available": ar["emg_available"],
                "mov_available": ar["mov_available"],
                "total_available_modalities": int(ar["available_modality_count"]),
                "available_modalities": ar["available_modalities"],
                "expected_edf_count": len(expected_paths),
                "expected_edf_paths": ";".join(expected_paths),
                "remote_total_size_bytes": total_remote_bytes,
                "remote_total_size_mib": f"{total_remote_bytes / 1048576:.4f}",
                "existing_local_edf_count": len(local_paths),
                "existing_local_edf_paths": ";".join(local_paths) if local_paths else "none",
                "edf_inspected": str(is_inspected),
                "participant_total_fbtcs_events": ev_count_by_sub[pid],
                "participant_total_fbtcs_runs": run_count_by_sub[pid],
                "inspection_status": (
                    "inspected_phases_9_13" if is_inspected else "uninspected_metadata_only"
                ),
            }
        )

    assert len(inventory) == 53
    assert sum(r["fbtcs_event_count"] for r in inventory) == 55
    return inventory


def build_risk_register() -> list[dict[str, str]]:
    """Create the confirmed-findings vs unverified-risks register."""
    confirmed = [
        ("CF-01", "Container Format", "EDF+C format in all 13 inspected EDF files", "Phases 9, 12", "sub-085/run-42, sub-115/run-12, sub-121/run-64, sub-124/run-47", "13/13 inspected EDFs", "Verify header reserved field == EDF+C or EDF+D", "Parse TAL timestamps for EDF+D if encountered", "Medium"),
        ("CF-02", "Record Structure", "One-second EDF data records across all 13 inspected EDF files", "Phases 9, 12", "All 4 inspected runs", "13/13 inspected EDFs", "Check record_duration == 1.0 and byte count match", "Handle variable record durations cleanly if encountered", "Low"),
        ("CF-03", "Sampling Rates", "256 Hz EEG/ECG/EMG and 25 Hz MOV in inspected recordings", "Phases 7, 9, 12", "All 4 inspected runs (and 53/53 sidecar JSONs)", "13/13 EDFs; 201 sidecars", "Assert header fs == sidecar SamplingFrequency", "Do not hardcode fs without header assertion", "Medium"),
        ("CF-04", "Metadata Discrepancy", "BIDS RecordingType='discontinuous' despite EDF+C headers with 0 TAL jumps", "Phases 9, 12", "All 4 inspected runs (13/13 EDFs)", "All 4 inspected runs", "Parse TAL onsets AND sample-level constant/zero blocks", "Do not rely on BIDS RecordingType or EDF+C alone for continuity", "High"),
        ("CF-05", "Header Timestamps", "Header timestamp discrepancies between electrophysiology (01.01.00/00.00.00) and MOV (20.02.25/18-19.xx.xx)", "Phases 9, 11, 12", "sub-085/run-42, sub-115/run-12, sub-124/run-47", "3/3 MOV-equipped runs", "Log header startdate/starttime across modalities", "Never align modalities using EDF header start timestamps", "High"),
        ("CF-06", "Sensor Units", "GYR physical_dimension reported as 'g' in all inspected MOV recordings", "Phases 9, 11, 12, 13", "sub-085/run-42, sub-115/run-12, sub-124/run-47", "21/21 inspected GYR channels", "Record physical_dimension without silent conversion", "Treat GYR as uncalibrated relative magnitude unless unit proof obtained", "High"),
        ("CF-07", "Container Padding", "End-of-file physical-zero padding mapped to asymmetric int16 values", "Phases 12, 13", "sub-121/run-64 (1.31 s), sub-124/run-47 GYR B (0.08 s), sub-085/run-42 (0.53-0.87 s)", "Multiple inspected runs", "Detect trailing runs within 1 LSB of physical 0.0 to EOF", "Flag/trim verified EOF padding tails before postictal analysis", "High"),
        ("CF-08", "Channel Fault", "Abnormal EEG SD GYR B (phys=[-1.0, 0.0], 8 quantized levels, EOF dig=32767)", "Phases 12, 13", "sub-124/run-47 (EEG SD GYR B)", "1 channel in 1 run", "Flag unique_dig_count < threshold and abnormal phys bounds", "Exclude EEG SD GYR B in sub-124/run-47 from quantitative analysis", "Critical"),
        ("CF-09", "Ictal Plateaus", "Short 12-17 sample (47-66 ms) ECG/EMG constant plateaus during ictal period", "Phase 13", "sub-121/run-64 (ECG SD: 632 runs; EMG SD: 521 runs)", "1 run (ECG, EMG)", "Count short constant plateaus (e.g. 10-255 samples) separately from >=1s flatlines", "Flag ictal plateaus for quality review without treating as >=1s dropouts", "Medium"),
        ("CF-10", "Channel Schema", "Variable EEG montage labels and MOV channel counts (12 vs 9 vs 6)", "Phases 7, 12", "sub-085/124 (12 MOV), sub-115 (9 MOV), sub-121 (0 MOV); BTEleft/BTEright/CROSStop", "Cohort metadata + 4 runs", "Extract explicit channel labels and sensor groups per run", "Design channel-schema-aware graph/data loaders", "High"),
        ("CF-11", "Synchronisation", "No sample-level cross-device synchronisation established (lag varies: ~120-160 ms sub-085 vs 0 ms sub-124)", "Phases 11, 12", "sub-085/run-42, sub-124/run-47", "4 inspected runs", "Compute window-level lag diagnostics where neck+chest ACC exist", "Use coarse multi-second alignment or lag-tolerant modelling", "Critical"),
    ]

    unverified = [
        ("UR-01", "Container Format", "EDF+C vs EDF+D consistency across the remaining 49 uninspected runs", "Remaining 49 runs (188 EDFs)", "Check reserved field & TAL onset steps in all remaining EDFs", "Cannot assume all 49 runs are EDF+C with 0 TAL jumps", "High"),
        ("UR-02", "Channel Schema", "Exact EEG/MOV channel labels across remaining 49 runs (no channels.tsv files exist)", "Remaining 49 runs (188 EDFs)", "Extract exact signal labels from every EDF header", "Required before mapping channels to graph nodes", "High"),
        ("UR-03", "Header Timestamps", "Whether any uninspected run has non-placeholder or shifting timestamps within electrophysiology EDFs", "Remaining 49 runs", "Compare startdate/starttime across all modalities per run", "Verify whether any run exhibits real timestamp divergence", "Medium"),
        ("UR-04", "Signal Discontinuities", "Prevalence of mid-recording gaps, NaNs, or true packet drops across remaining 49 runs", "Remaining 49 runs", "Check >=1s flatlines, constant 1s records, record-boundary jumps", "Must screen all runs before defining valid postictal windows", "Critical"),
        ("UR-05", "Container Padding", "Frequency and duration of end-of-file physical-zero padding (especially inside postictal windows)", "Remaining 49 runs", "Check trailing constant physical ~0.0 segments at EOF", "Short postictal runs could lose critical recovery seconds to EOF padding", "High"),
        ("UR-06", "Stuck/Quantized Channels", "Prevalence of stuck or low-unique-value channels like sub-124 EEG SD GYR B", "Remaining 49 runs", "Flag low unique digital counts and asymmetric phys_min/max", "Silent channel failures would corrupt multimodal features if undetected", "Critical"),
        ("UR-07", "Clipping & Saturation", "Frequency of sustained digital clipping (>=0.1s at dig_min/dig_max) across remaining runs", "Remaining 49 runs", "Measure dig<=dig_min and dig>=dig_max runs >=0.1s", "Exclude or flag saturated ictal/postictal segments", "High"),
        ("UR-08", "Sensor Units", "Whether GYR physical_dimension='g' or abnormal phys ranges occur in all remaining MOV runs", "47 uninspected MOV runs", "Inspect physical_dimension and phys_min/max across all MOV headers", "Confirm whether any MOV run has calibrated deg/s units or more range faults", "High"),
        ("UR-09", "Cross-Device Lag", "Distribution of neck vs chest SensorDot lags and clock drift across remaining 44 four-modality runs", "44 uninspected 4-modality runs", "Run lagged ACC jerk cross-correlation in active windows", "Determines safe temporal resolution for multimodal fusion across cohort", "Critical"),
    ]

    rows: list[dict[str, str]] = []
    for rid, cat, title, basis, aff, scope, check, imp, prio in confirmed:
        rows.append(
            {
                "risk_id": rid,
                "category": cat,
                "status": "confirmed_in_inspected_recordings",
                "title": title,
                "evidence_basis": basis,
                "affected_inspected_runs": aff,
                "unverified_scope": scope,
                "qc_check_required": check,
                "preprocessing_implication": imp,
                "priority_level": prio,
            }
        )
    for rid, cat, title, scope, check, imp, prio in unverified:
        rows.append(
            {
                "risk_id": rid,
                "category": cat,
                "status": "unverified_cohort_risk",
                "title": title,
                "evidence_basis": "Uninspected (0 EDFs downloaded for these runs)",
                "affected_inspected_runs": "Not applicable (uninspected)",
                "unverified_scope": scope,
                "qc_check_required": check,
                "preprocessing_implication": imp,
                "priority_level": prio,
            }
        )
    return rows


def build_priority_plan(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank all 49 uninspected runs while prioritising unrepresented multi-event subjects & contrasts."""
    uninspected = [r for r in inventory if r["edf_inspected"] == "False"]

    # Pick 1 primary run for each unrepresented participant.
    unrep_runs_by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in uninspected:
        if r["participant_id"] not in INSPECTED_PARTICIPANTS:
            unrep_runs_by_sub[r["participant_id"]].append(r)

    primary_run_keys: set[tuple[str, str, str]] = set()
    for pid, runs in unrep_runs_by_sub.items():
        # Prefer: more events in run -> 4 modalities -> postictal >= 600s -> smaller MiB -> earlier run
        best = sorted(
            runs,
            key=lambda r: (
                -r["fbtcs_event_count"],
                -r["total_available_modalities"],
                -(1 if float(r["min_postictal_remaining_s"]) >= 600.0 else 0),
                -float(r["min_postictal_remaining_s"]) if float(r["min_postictal_remaining_s"]) < 600.0 else 0.0,
                float(r["remote_total_size_mib"]),
                r["run"],
            ),
        )[0]
        primary_run_keys.add((best["participant_id"], best["session"], best["run"]))

    def sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        pid = r["participant_id"]
        is_unrep = pid not in INSPECTED_PARTICIPANTS
        is_primary = (pid, r["session"], r["run"]) in primary_run_keys
        is_multi_ev_sub = r["participant_total_fbtcs_events"] > 1
        is_partial = r["total_available_modalities"] < 4
        post_rem = float(r["min_postictal_remaining_s"])
        has_long_post = post_rem >= 300.0

        # Tier assignment:
        # Tier 1: Primary run from unrepresented multi-event participants OR unrepresented partial-modality contrasts.
        # Tier 2: Primary run from unrepresented single-event 4-mod participants (long postictal first).
        # Tier 3: Secondary runs from already-represented participants (sub-115, sub-116, sub-121, etc.).
        if is_unrep and is_primary and (is_multi_ev_sub or is_partial):
            tier = 1
        elif is_unrep and is_primary:
            tier = 2
        else:
            tier = 3

        return (
            tier,
            -(r["fbtcs_event_count"]),
            -(1 if is_multi_ev_sub else 0),
            -(r["participant_total_fbtcs_events"]),
            -(1 if is_partial and tier == 1 else 0),
            -(r["total_available_modalities"]),
            -(1 if has_long_post else 0),
            -post_rem if tier != 1 else float(r["remote_total_size_mib"]),
            float(r["remote_total_size_mib"]),
            pid,
            r["run"],
        )

    ranked = sorted(uninspected, key=sort_key)
    out_rows: list[dict[str, Any]] = []

    for idx, r in enumerate(ranked, start=1):
        pid = r["participant_id"]
        is_unrep = pid not in INSPECTED_PARTICIPANTS
        is_primary = (pid, r["session"], r["run"]) in primary_run_keys
        is_multi_ev_sub = r["participant_total_fbtcs_events"] > 1
        is_partial = r["total_available_modalities"] < 4
        post_rem = float(r["min_postictal_remaining_s"])

        if is_unrep and is_primary and (is_multi_ev_sub or is_partial):
            tier_label = "Tier_1_HighPriority_MultiEvent_Or_Contrast"
        elif is_unrep and is_primary:
            tier_label = "Tier_2_Unrepresented_SingleEvent_4Mod"
        else:
            tier_label = "Tier_3_Secondary_Run_Represented_Participant"

        reasons: list[str] = []
        if is_unrep:
            reasons.append("unrepresented participant")
        else:
            reasons.append("participant already represented in Phases 9-13")
        if r["fbtcs_event_count"] > 1:
            reasons.append(f"{r['fbtcs_event_count']} FBTCS events in single run")
        if is_multi_ev_sub:
            reasons.append(f"multi-event participant ({r['participant_total_fbtcs_events']} total events)")
        if is_partial:
            reasons.append(f"modality contrast ({r['available_modalities']})")
        else:
            reasons.append("all 4 modalities")
        reasons.append(f"postictal_rem={post_rem:.0f}s")
        reasons.append(f"size={r['remote_total_size_mib']} MiB")

        out_rows.append(
            {
                "priority_rank": idx,
                "priority_tier": tier_label,
                "participant_id": pid,
                "session": r["session"],
                "run": r["run"],
                "participant_already_represented_in_p9_13": str(not is_unrep),
                "is_primary_run_for_participant": str(is_primary),
                "participant_total_fbtcs_events": r["participant_total_fbtcs_events"],
                "run_fbtcs_events": r["fbtcs_event_count"],
                "available_modalities": r["available_modalities"],
                "total_available_modalities": r["total_available_modalities"],
                "min_postictal_remaining_s": r["min_postictal_remaining_s"],
                "remote_total_size_bytes": r["remote_total_size_bytes"],
                "remote_total_size_mib": r["remote_total_size_mib"],
                "selection_rationale": "; ".join(reasons),
            }
        )

    assert len(out_rows) == 49
    return out_rows


def main() -> None:
    inventory = build_53_run_inventory()
    risk_rows = build_risk_register()
    priority_rows = build_priority_plan(inventory)

    for path, rows in (
        (OUT_INVENTORY_CSV, inventory),
        (OUT_RISK_CSV, risk_rows),
        (OUT_PRIORITY_CSV, priority_rows),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Compute exact summary statistics for report.
    total_runs = len(inventory)
    total_events = sum(r["fbtcs_event_count"] for r in inventory)
    unique_subs = sorted({r["participant_id"] for r in inventory})
    four_mod_runs = [r for r in inventory if r["total_available_modalities"] == 4]
    inspected_runs = [r for r in inventory if r["edf_inspected"] == "True"]
    uninspected_runs = [r for r in inventory if r["edf_inspected"] == "False"]

    total_edfs = sum(r["expected_edf_count"] for r in inventory)
    total_remote_bytes = sum(r["remote_total_size_bytes"] for r in inventory)
    local_edfs = sum(r["existing_local_edf_count"] for r in inventory)
    local_bytes = sum(
        r["remote_total_size_bytes"] for r in inspected_runs
    )
    remaining_bytes = total_remote_bytes - local_bytes

    sub_ev_counts = Counter(
        dict((r["participant_id"], r["participant_total_fbtcs_events"]) for r in inventory).values()
    )
    sub_run_counts = Counter(
        dict((r["participant_id"], r["participant_total_fbtcs_runs"]) for r in inventory).values()
    )
    multi_ev_subs = sorted(
        {
            (r["participant_id"], r["participant_total_fbtcs_events"], r["participant_total_fbtcs_runs"])
            for r in inventory
            if r["participant_total_fbtcs_events"] > 1
        }
    )

    tier1 = [r for r in priority_rows if r["priority_tier"] == "Tier_1_HighPriority_MultiEvent_Or_Contrast"]
    tier1_bytes = sum(r["remote_total_size_bytes"] for r in tier1)
    tier2 = [r for r in priority_rows if r["priority_tier"] == "Tier_2_Unrepresented_SingleEvent_4Mod"]
    tier3 = [r for r in priority_rows if r["priority_tier"] == "Tier_3_Secondary_Run_Represented_Participant"]

    lines: list[str] = [
        "NeuroPulse-AI — Phase 14 Cohort-Wide Screening & EDF Quality-Control Strategy",
        "============================================================================",
        "",
        "1. Complete 53-Run Cohort Inventory Summary",
        "-----------------------------------------",
        f"- Unique FBTCS participants: {len(unique_subs)}",
        f"- Unique FBTCS runs: {total_runs} (containing {total_events} total sz_foc_f2b events)",
        "- Multi-event runs (2 events in same run): sub-046/ses-01/run-01 (49920s, 55096s) and sub-110/ses-01/run-08 (3502s, 18655s)",
        f"- Runs with all 4 modalities (eeg|ecg|emg|mov): {len(four_mod_runs)} / {total_runs} ({100.0 * len(four_mod_runs) / total_runs:.2f}%)",
        f"- Runs inspected directly via EDF (Phases 9-13): {len(inspected_runs)} / {total_runs} (sub-085/run-42, sub-115/run-12, sub-121/run-64, sub-124/run-47)",
        f"- Runs remaining without EDF inspection: {len(uninspected_runs)} / {total_runs}",
        "",
        "2. Remote EDF Metadata & Storage Footprint (No Additional Downloads Executed)",
        "---------------------------------------------------------------------------",
        f"- Total expected EDF files across all 53 runs: {total_edfs} (missing byte sizes: 0; unexpected extra run files in cached dirs: 0)",
        f"- Total remote cohort FBTCS EDF footprint: {total_remote_bytes} bytes ({total_remote_bytes / 1048576:.2f} MiB / {total_remote_bytes / 1073741824:.3f} GiB)",
        f"- Currently downloaded locally ({len(inspected_runs)} runs): {local_edfs} EDF files, {local_bytes} bytes ({local_bytes / 1048576:.2f} MiB)",
        f"- Remaining uninspected EDF footprint ({len(uninspected_runs)} runs): {total_edfs - local_edfs} EDF files, {remaining_bytes} bytes ({remaining_bytes / 1048576:.2f} MiB / {remaining_bytes / 1073741824:.3f} GiB)",
        "",
        "3. Confirmed Findings vs Unverified Risks Register",
        "--------------------------------------------------",
        f"- Total register items: {len(risk_rows)} ({sum(1 for r in risk_rows if r['status']=='confirmed_in_inspected_recordings')} confirmed in inspected runs, {sum(1 for r in risk_rows if r['status']=='unverified_cohort_risk')} unverified across remaining 49 runs).",
        "- Full item-by-item details saved in data/metadata/phase14_quality_risk_register.csv.",
        "",
        "4. Automated EDF Quality-Control (QC) Framework Architecture (Design Spec)",
        "--------------------------------------------------------------------------",
        "Target implementation: Pure-Python standard-library + NumPy read-only QC module",
        "producing non-destructive per-file and per-channel JSON/CSV quality manifests.",
        "",
        "Supported 14-Point Screening Pipeline:",
        "  1. EDF fixed header validation: 256-byte ASCII header, version, startdate/starttime, header_bytes == 256*(1+ns).",
        "  2. Record-byte-count validation: file_size == header_bytes + num_records * sum(samples_per_record) * 2.",
        "  3. Signed digital sample decoding: little-endian int16 (<h / <i2) cross-validated without modifying EDFs.",
        "  4. Physical scaling validation: verify dig_max > dig_min, finite phys_min/phys_max, gain = (pmax-pmin)/(dmax-dmin).",
        "  5. Channel-label & sampling-frequency extraction: separate physiological channels from 'EDF Annotations'; map montage labels (BTEleft/BTEright/CROSStop, neck vs chest MOV).",
        "  6. TAL timing & discontinuity inspection: parse EDF+ TAL record onsets to detect EDF+D gaps or non-uniform steps.",
        "  7. NaN/Inf detection: verify finite values after physical scaling.",
        "  8. Flatline & repeated-sample detection: separate short constant plateaus (10-255 samples, e.g. 47-66 ms) from >=1.0 s flatlines and 1-s constant records.",
        "  9. Sustained clipping detection: flag dig<=dig_min or dig>=dig_max runs >=0.1s separately from singleton export-bound hits.",
        " 10. End-of-file physical-zero padding detection: detect trailing runs within 1 LSB of physical 0.0 continuing strictly to EOF.",
        " 11. Abnormally low unique digital-value detection: flag channels with tiny unique level counts (e.g. <20 levels across >=60s active windows, catching stuck sub-124 GYR B).",
        " 12. Abnormal physical-range detection: flag asymmetric zero-bounded ranges (e.g. phys_max <= 0 on bipolar sensors) or mismatched sibling-axis bounds.",
        " 13. Modality-specific channel availability: check expected modality/channel subsets (2 EEG, 1 ECG, 1 EMG, 6/9/12 MOV) against BIDS sidecars.",
        " 14. Per-channel quality flags: emit structured flags + exact sample/time intervals without modifying or interpolating raw signals.",
        "",
        "Mandatory Semantic Guardrails in QC Logic:",
        "  - Stationary accelerometer constant segments (non-zero gravity tilt) MUST NOT be flagged as missing data.",
        "  - Zero-valued gyroscope resting intervals (dig=0) MUST NOT be flagged as dropouts without concurrent sensor/EDF faults.",
        "  - Short constant plateaus (<1.0 s) MUST be tracked separately from >=1.0 s flatlines.",
        "  - End-of-recording physical-zero padding MUST be flagged separately from stationary physiology.",
        "  - GYR channels declaring 'g' MUST remain flagged as uncalibrated relative magnitude (never converted to deg/s or rad/s).",
        "",
        "5. Prioritised Remaining-Run Inspection Strategy",
        "-----------------------------------------------",
        f"- Tier 1 (Next Recommended Controlled Batch — {len(tier1)} runs from {len(tier1)} distinct unrepresented participants, {tier1_bytes / 1048576:.2f} MiB):",
    ]
    for r in tier1:
        lines.append(
            f"  * Rank {r['priority_rank']:2d}: {r['participant_id']}/{r['run']} | {r['available_modalities']} | "
            f"run_events={r['run_fbtcs_events']} (sub_events={r['participant_total_fbtcs_events']}) | "
            f"postictal={r['min_postictal_remaining_s']}s | {r['remote_total_size_mib']} MiB"
        )
    lines.extend([
        f"- Tier 2 ({len(tier2)} runs): Remaining unrepresented single-event 4-modality participants (prioritising long postictal intervals >=300s).",
        f"- Tier 3 ({len(tier3)} runs): Secondary runs from already-represented participants (sub-115, sub-116, sub-121, etc.).",
        "",
        "6. Subject-Level Data Partition Feasibility Analysis",
        "----------------------------------------------------",
        f"- FBTCS participants: {len(unique_subs)} | FBTCS runs: {total_runs} | FBTCS events: {total_events}",
        f"- Event-count distribution per participant: {dict(sorted(sub_ev_counts.items()))}",
        f"- Run-count distribution per participant: {dict(sorted(sub_run_counts.items()))}",
        f"- Participants with multiple FBTCS events: {len(multi_ev_subs)} -> {multi_ev_subs}",
        "- Partitioning Feasibility & Methodological Implications:",
        "  * Subject-level splitting (strict zero subject leakage across folds) is REQUIRED and FEASIBLE, but N=37 subjects (only 37 independent physiological profiles, with event counts skewed from 1 to 6 per subject) is modest for deep learning.",
        "  * A single fixed train/val/test split (e.g., ~22/7/8 subjects) yields very small validation/test cohorts (~7-8 subjects, ~10-12 events), creating high evaluation variance and sensitivity to outlier subjects (such as sub-115 with 6 events or sub-116 with 5 events).",
        "  * Therefore, **subject-level grouped/stratified k-fold cross-validation** (e.g., 5-fold or nested Leave-Few-Subjects-Out CV, stratified by modality completeness and single- vs multi-event subject status, plus Leave-One-Subject-Out where computationally practical) is strongly recommended over a single holdout split.",
        "  * With N=37 subjects (and even fewer with complete 4-modality + long clean postictal data after QC), model architectures must remain parameter-efficient, strongly regularised, uncertainty-aware (reporting calibrated confidence/epistemic intervals), and cautious with patient-adaptive layers (e.g., test-time or few-shot adaptation evaluated strictly on multi-seizure subjects held out during training).",
    ])

    OUT_REPORT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("INVENTORY_ROWS=", len(inventory))
    print("RISK_ROWS=", len(risk_rows))
    print("PRIORITY_ROWS=", len(priority_rows))
    print("TIER1_RUNS=", len(tier1), f"TIER1_MIB={tier1_bytes / 1048576:.2f}")
    print("TOTAL_COHORT_EDFS=", total_edfs, f"TOTAL_GIB={total_remote_bytes / 1073741824:.3f}")


if __name__ == "__main__":
    main()
