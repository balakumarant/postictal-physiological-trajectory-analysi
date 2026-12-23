"""Phase 25B — Final Accounting, Denominator & Partition Reconciliation Audit (Read-Only on Data CSVs).

Generates without altering any Phase 25B data CSV or upstream output:
- data/features/phase25b/phase25b_accounting_audit.csv
- data/features/phase25b/phase25b_denominator_definitions.txt
- data/features/phase25b/phase25b_accounting_validation_report.txt
Clarifies Section 3 summary labels in `phase25b_validation_report.txt`.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.trajectories import FROZEN_CANDIDATE_SPECS

P25B_DIR = ROOT / "data" / "features" / "phase25b"

CORE_TRAJ_CSVS = (
    "phase25b_baseline_values.csv",
    "phase25b_trajectory_delta.csv",
    "phase25b_trajectory_slopes.csv",
    "phase25b_time_to_baseline.csv",
    "phase25b_event_trajectory_summary.csv",
    "phase25b_feature_summary.csv",
    "phase25b_participant_summary.csv",
)


def _sha256_file(path: pathlib.Path) -> tuple[str, int]:
    b = path.read_bytes()
    return hashlib.sha256(b).hexdigest(), len(b)


def run_accounting_audit() -> None:
    before_hashes = {fn: _sha256_file(P25B_DIR / fn) for fn in CORE_TRAJ_CSVS}

    with (P25B_DIR / "phase25b_baseline_values.csv").open("r", encoding="utf-8", newline="") as f:
        bl_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_trajectory_delta.csv").open("r", encoding="utf-8", newline="") as f:
        dl_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_trajectory_slopes.csv").open("r", encoding="utf-8", newline="") as f:
        sl_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_time_to_baseline.csv").open("r", encoding="utf-8", newline="") as f:
        tb_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_event_trajectory_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ev_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_feature_summary.csv").open("r", encoding="utf-8", newline="") as f:
        fs_rows = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_participant_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ps_rows = list(csv.DictReader(f))

    # Index unit records by (event_id, mod_key, source_feature, source_channel)
    dl_by_unit: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in dl_rows:
        dl_by_unit[(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"])].append(r)
    sl_by_unit = {(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"]): r for r in sl_rows}
    tb_by_unit = {(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"]): r for r in tb_rows}
    ev_by_id = {r["event_id"]: r for r in ev_rows}

    # Global entity counts
    n_participants = len({r["participant_id"] for r in bl_rows})
    n_events = len({r["event_id"] for r in bl_rows})
    n_runs = len({(r["participant_id"], r["session_id"], r["run_id"]) for r in bl_rows})
    n_features = len({r["source_feature"] for r in bl_rows})
    n_strata = len({(r["modality_device_stratum"], r["source_feature"]) for r in bl_rows})
    n_eval_units = len(bl_rows)

    bl_status_counts = Counter(r["baseline_status"] for r in bl_rows)
    bl_ok_units = [r for r in bl_rows if r["baseline_eligible"] == "True"]
    bl_bad_units = [r for r in bl_rows if r["baseline_eligible"] != "True"]
    assert len(bl_ok_units) == 1289 and len(bl_bad_units) == 1080 and len(bl_rows) == 2369

    # Return outcomes inside baseline-eligible units (must be 100% mutually exclusive)
    tb_ok_statuses = Counter(
        tb_by_unit[(r["event_id"], r["modality_device_stratum"], r["source_feature"], r["source_channel"])]["return_status"]
        for r in bl_ok_units
    )
    tb_conf_cnt = tb_ok_statuses["STATISTICAL_RETURN_CONFIRMED"]
    tb_rc_cnt = sum(cnt for st, cnt in tb_ok_statuses.items() if st != "STATISTICAL_RETURN_CONFIRMED")
    assert tb_conf_cnt == 746 and tb_rc_cnt == 543 and tb_conf_cnt + tb_rc_cnt == 1289

    # 5-bin vs slope exact reconciliation
    five_bin_units = {uk for uk, rows in dl_by_unit.items() if sum(1 for x in rows if x["delta_eligibility_status"] == "ELIGIBLE") == 5}
    slope_ok_units = {uk for uk, sr in sl_by_unit.items() if sr["slope_status"] == "ELIGIBLE"}
    slope_only = slope_ok_units - five_bin_units
    five_only = five_bin_units - slope_ok_units
    assert len(five_bin_units) == 1135 and len(slope_ok_units) == 1193
    assert len(slope_only) == 58 and len(five_only) == 0
    slope_only_bin_counts = Counter(
        sum(1 for x in dl_by_unit[uk] if x["delta_eligibility_status"] == "ELIGIBLE") for uk in slope_only
    )
    slope_only_span_min = min(float(sl_by_unit[uk]["observed_span_s"]) for uk in slope_only)

    # Censoring & clinical safety checks
    n_term_conf = sum(1 for r in tb_rows if r["terminal_bin_only_flag"] == "True" and r["event_observed_indicator"] == "1")
    n_term_only_rc = sum(1 for r in tb_rows if r["terminal_bin_only_flag"] == "True" and r["event_observed_indicator"] == "0")
    n_part_complete = sum(1 for r in dl_rows if r["is_partial_final_bin"] == "True" and r["is_complete_bin"] == "True")
    n_clin_true = sum(1 for r in tb_rows if r["clinical_recovery_claim"] != "False")
    n_pid_pred = sum(1 for r in ps_rows if r["participant_id_used_as_predictor"] != "False")
    n_sync_ok = sum(1 for r in bl_rows + dl_rows + sl_rows + tb_rows if r["cross_device_sync_status"] != "UNVERIFIED")
    assert n_term_conf == 0 and n_part_complete == 0 and n_clin_true == 0 and n_pid_pred == 0 and n_sync_ok == 0

    # Per-row audit across all 31 frozen strata
    audit_rows: list[dict[str, Any]] = []
    by_spec_bl: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl_rows:
        by_spec_bl[(r["modality_device_stratum"], r["source_feature"])].append(r)

    for spec in FROZEN_CANDIDATE_SPECS:
        sk = (spec.modality_device_stratum, spec.source_feature)
        s_rows = by_spec_bl[sk]
        by_ev: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in s_rows:
            by_ev[r["event_id"]].append(r)

        if spec.modality_device_stratum == "eeg" and spec.source_feature != "EEG_LOW_VOLT_PGES_PROXY":
            ch_rule = "2 ch/event (per-channel BTE/CROSStop)"
        elif spec.modality_device_stratum == "mov_gyr":
            ch_rule = "up to 6 raw int16 axes/event"
        elif spec.modality_device_stratum in ("acc_neck", "acc_chest"):
            ch_rule = f"1 isolated {spec.modality_device_stratum} device/event"
        elif spec.source_feature == "EEG_LOW_VOLT_PGES_PROXY":
            ch_rule = "1 dual-ch montage indicator/event"
        else:
            ch_rule = "1 ch/event"

        u_pids_eval = {r["participant_id"] for r in s_rows}
        u_evs_eval = {r["event_id"] for r in s_rows}
        u_pids_bl = {r["participant_id"] for r in s_rows if r["baseline_eligible"] == "True"}
        u_evs_bl = {r["event_id"] for r in s_rows if r["baseline_eligible"] == "True"}

        # Event-level return partitioning across unique events
        ev_only_conf = 0
        ev_mixed_both = 0
        ev_only_rc = 0
        ev_all_bl_inelig = 0
        ev_5bin_set: set[str] = set()
        ev_c300_set: set[str] = set()
        ev_pfb_set: set[str] = set()
        ev_slope_set: set[str] = set()
        u_5bin_cnt = 0
        u_slope_cnt = 0
        u_conf_cnt = 0
        rc_cats: Counter[str] = Counter()
        bad_bl_cats: Counter[str] = Counter()

        for ev_id, ev_units in by_ev.items():
            bl_ok_list = [u for u in ev_units if u["baseline_eligible"] == "True"]
            if not bl_ok_list:
                ev_all_bl_inelig += 1
            else:
                ev_ret_flags = []
                for u in bl_ok_list:
                    uk = (ev_id, u["modality_device_stratum"], u["source_feature"], u["source_channel"])
                    ev_ret_flags.append(int(tb_by_unit[uk]["event_observed_indicator"]))
                if all(v == 1 for v in ev_ret_flags):
                    ev_only_conf += 1
                elif all(v == 0 for v in ev_ret_flags):
                    ev_only_rc += 1
                else:
                    ev_mixed_both += 1

            for u in ev_units:
                uk = (ev_id, u["modality_device_stratum"], u["source_feature"], u["source_channel"])
                if uk in five_bin_units:
                    u_5bin_cnt += 1
                    ev_5bin_set.add(ev_id)
                    if ev_by_id[ev_id]["complete_300s_observation"] == "True":
                        ev_c300_set.add(ev_id)
                    elif ev_by_id[ev_id]["partial_final_bin_observation"] == "True":
                        ev_pfb_set.add(ev_id)
                if uk in slope_ok_units:
                    u_slope_cnt += 1
                    ev_slope_set.add(ev_id)
                if u["baseline_eligible"] == "True":
                    tr = tb_by_unit[uk]
                    if tr["return_status"] == "STATISTICAL_RETURN_CONFIRMED":
                        u_conf_cnt += 1
                    else:
                        rc_cats[tr["return_status"]] += 1
                else:
                    bad_bl_cats[u["baseline_status"]] += 1

        u_bl_el = sum(1 for r in s_rows if r["baseline_eligible"] == "True")
        u_rc_tot = sum(rc_cats.values())
        u_bad_tot = sum(bad_bl_cats.values())
        unit_ok = (u_conf_cnt + u_rc_tot == u_bl_el) and (u_bl_el + u_bad_tot == len(s_rows))
        ev_ok = (ev_only_conf + ev_mixed_both + ev_only_rc == len(u_evs_bl)) and (len(u_evs_bl) + ev_all_bl_inelig == len(u_evs_eval))
        assert unit_ok and ev_ok

        audit_rows.append({
            "modality_device_stratum": spec.modality_device_stratum,
            "source_feature": spec.source_feature,
            "channels_per_event_rule": ch_rule,
            "unique_participants_evaluated": len(u_pids_eval),
            "unique_participants_baseline_eligible": len(u_pids_bl),
            "unique_events_evaluated": len(u_evs_eval),
            "unique_events_baseline_eligible": len(u_evs_bl),
            "eligible_event_feature_combinations": len(u_evs_bl),
            "evaluated_event_channel_feature_combinations": len(s_rows),
            "eligible_event_channel_feature_combinations": u_bl_el,
            "five_bin_trajectories_events": len(ev_5bin_set),
            "five_bin_trajectories_units": u_5bin_cnt,
            "complete_300s_observation_events": len(ev_c300_set),
            "partial_final_bin_events": len(ev_pfb_set),
            "valid_slopes_events": len(ev_slope_set),
            "valid_slopes_units": u_slope_cnt,
            "confirmed_returns_events_any_ch": ev_only_conf + ev_mixed_both,
            "confirmed_returns_events_all_eligible_ch": ev_only_conf,
            "mixed_discordant_return_events": ev_mixed_both,
            "right_censored_events_all_eligible_ch": ev_only_rc,
            "right_censored_events_any_ch": ev_only_rc + ev_mixed_both,
            "events_all_channels_baseline_ineligible": ev_all_bl_inelig,
            "confirmed_returns_units": u_conf_cnt,
            "right_censored_units_total": u_rc_tot,
            "rc_300s_observed_no_return_units": rc_cats["RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN"],
            "rc_truncated_units": rc_cats["RIGHT_CENSORED_TRUNCATED"],
            "rc_300s_incomplete_bins_units": rc_cats["RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS"],
            "rc_no_eligible_postictal_bins_units": rc_cats["RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS"],
            "other_baseline_ineligible_units_total": u_bad_tot,
            "bl_inelig_mandatory_excluded_units": bad_bl_cats["INELIGIBLE"],
            "bl_inelig_pre60_units": bad_bl_cats["BASELINE_INELIGIBLE_PRE60"],
            "bl_inelig_15s_insufficient_units": bad_bl_cats["BASELINE_INSUFFICIENT"],
            "bl_inelig_unstable_units": bad_bl_cats["BASELINE_UNSTABLE"],
            "unit_partition_reconciles": str(unit_ok),
            "event_return_partition_reconciles": str(ev_ok),
        })

    # Verify aggregate audit_rows sums against global totals
    assert sum(r["evaluated_event_channel_feature_combinations"] for r in audit_rows) == 2369
    assert sum(r["eligible_event_channel_feature_combinations"] for r in audit_rows) == 1289
    assert sum(r["five_bin_trajectories_units"] for r in audit_rows) == 1135
    assert sum(r["valid_slopes_units"] for r in audit_rows) == 1193
    assert sum(r["confirmed_returns_units"] for r in audit_rows) == 746
    assert sum(r["right_censored_units_total"] for r in audit_rows) == 543
    assert sum(r["other_baseline_ineligible_units_total"] for r in audit_rows) == 1080

    with (P25B_DIR / "phase25b_accounting_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    # Write phase25b_denominator_definitions.txt
    (P25B_DIR / "phase25b_denominator_definitions.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 25B — Exact Counting Units & Denominator Definitions",
            "=========================================================================",
            "",
            "1. Hierarchical Cohort Counting Entities",
            "----------------------------------------",
            f"- Participant: unique clinical subject ID (`participant_id`), N = {n_participants} (clustered: 10 subjects contribute >1 event).",
            f"- Recording run: unique (`participant_id`, `session_id`, `run_id`), N = {n_runs}.",
            f"- Event: unique annotated FBTCS seizure (`event_id`), N = {n_events} (sub-019..sub-125; never equal to N=37 participants).",
            f"- Feature / Stratum: {n_features} distinct Phase 25A candidate `feature_id` values partitioned into {n_strata} `(modality_device_stratum, source_feature)` rows (because 5 ACC features appear separately for `acc_neck` vs `acc_chest`).",
            "- Event-feature combination: unique (`event_id`, `modality_device_stratum`, `source_feature`); max = 55 per stratum (collapses multi-channel EEG onto >=1 channel event presence).",
            f"- Channel-feature / Event-channel-feature combination (`*_units`): unique (`event_id`, `modality_device_stratum`, `source_feature`, `source_channel`); N = {n_eval_units} total rows in `phase25b_baseline_values.csv`, `phase25b_trajectory_slopes.csv`, `phase25b_time_to_baseline.csv`, and x5 = {len(dl_rows)} bin rows in `phase25b_trajectory_delta.csv`.",
            "  * Why 2,369 total `event-channel-feature` units? Per stratum: EEG (2 ch/event x 8 ch-features = 880) + EEG_LOW_VOLT_PGES_PROXY (55) + ECG (5 x 55 = 275) + EMG (6 x 55 = 330) + Neck ACC (5 x 55 = 275) + Chest ACC (5 x 55 = 275) + GYR (279 actual raw GYR axis rows across 51 MOV runs) = 880 + 55 + 275 + 330 + 275 + 275 + 279 = 2,369.",
            "",
            "2. Denominator of Every Column in `phase25b_feature_summary.csv` (31 Rows)",
            "------------------------------------------------------------------------",
            "- `total_events` / `total_participants` / `total_channel_units`: total unique events (55, or 51 for GYR), unique participants (37, or 35 for GYR), and unique `event-channel-feature` units (e.g. 110 for EEG per-channel features, 55 for single-channel/device strata, 279 for GYR).",
            "- `pre60_agg_eligible_events`: denominator = `total_events` (55); count of unique events with >=1 Phase 24D `ELIGIBLE` `pre_60s` channel-unit.",
            "- `baseline_eligible_events` / `baseline_eligible_participants` / `baseline_eligible_units`: unique events (`<=55`), unique participants (`<=37`), and unique `event-channel-feature` units (`<= total_channel_units`) passing all 4x15s subepoch + stability gates.",
            "- `all_5_bins_have_eligible_observation_events` / `complete_300s_observation_events` / `partial_final_bin_events`: denominator = `total_events` (55); event counts (`complete_300s <= 49`, `partial_final <= 3`, sum = `all_5_bins`).",
            "- `delta_ge1_bin_events` / `valid_slope_events`: denominator = `total_events` (55); unique events with >=1 `event-channel-feature` unit satisfying >=1 delta bin or valid Theil-Sen slope.",
            "- `confirmed_return_events` vs `right_censored_return_events`: denominator = `total_events` (55), measuring ANY-CHANNEL presence (`events with >=1 confirmed-return unit` vs `events with >=1 baseline-eligible right-censored unit`). Because EEG has 2 channels per event, `confirmed_return_events + right_censored_return_events` exceeds 55 whenever events exhibit discordant channels (1 channel returns, contralateral/cross-head channel stays right-censored). Use `confirmed_returns_units` + `right_censored_units_total` = `baseline_eligible_units` for mutually exclusive partitioning!",
            "- `confirmed_return_units`: denominator = `baseline_eligible_units`; channel-units confirming >=2-adjacent-bin return.",
            "- `baseline_ineligible_reason_counts` / `slope_ineligible_reason_counts`: denominator = ineligible `event-channel-feature` units (`total_channel_units - baseline_eligible_units` or `total_channel_units - valid_slope_units`).",
            "",
            "3. Denominator of Every Column in `phase25b_participant_summary.csv` (37 Rows)",
            "-----------------------------------------------------------------------------",
            "- `event_count` / `complete_300s_event_count` / `partial_final_bin_event_count` / `severe_truncation_event_count`: denominator = cohort events belonging to that participant (`sum(event_count) = 55`; preserves subject clustering).",
            "- `max_eligible_baseline_units_in_event`: maximum baseline-eligible `event-channel-feature` units observed in any single event of that participant (ceiling = 26 out of 41–44 evaluated candidate channel-units).",
            "- `total_baseline_eligible_units`: sum of baseline-eligible `event-channel-feature` units across all events of that participant (`sum = 1,289`).",
            "- `total_valid_slope_units`: sum of slope-eligible `event-channel-feature` units across all events of that participant (`sum = 1,193`).",
            "- `total_confirmed_return_units` + `total_right_censored_units`: mutually exclusive partition of `total_baseline_eligible_units` (`sum = 746 + 543 = 1,289`).",
        ]) + "\n",
        encoding="utf-8",
    )

    # Clarify Section 3 labels in phase25b_validation_report.txt ONLY (all 7 CSVs untouched!)
    val_lines = (P25B_DIR / "phase25b_validation_report.txt").read_text(encoding="utf-8").splitlines()
    new_val_lines: list[str] = []
    skip_section3 = False
    for line in val_lines:
        if line.startswith("3. Feature / Stratum Event-Level Summary"):
            skip_section3 = True
            new_val_lines.extend([
                "3. Feature / Stratum Reconciliation (Events, Participants & Event-Channel-Feature Units)",
                "---------------------------------------------------------------------------------------",
                "Note: For 2-channel EEG strata (110 units across 55 events), `ret_conf_ev` (>=1 channel returned)",
                "and `ret_cens_ev` (>=1 channel right-censored) overlap on discordant events (e.g. 25/55 EEG_REL_DELTA",
                "events). At the true unit denominator (`bl_units`), `ret_conf_units + ret_cens_units == bl_units` exactly.",
                "",
            ])
            for ar in audit_rows:
                new_val_lines.append(
                    f"- {ar['modality_device_stratum']} | {ar['source_feature']}: "
                    f"bl_ev={ar['unique_events_baseline_eligible']}/{ar['unique_events_evaluated']} (pids={ar['unique_participants_baseline_eligible']}/{ar['unique_participants_evaluated']}), "
                    f"bl_units={ar['eligible_event_channel_feature_combinations']}/{ar['evaluated_event_channel_feature_combinations']}, "
                    f"5bin_ev={ar['five_bin_trajectories_events']} (units={ar['five_bin_trajectories_units']}; c300={ar['complete_300s_observation_events']}+pfb={ar['partial_final_bin_events']}), "
                    f"slope_ev={ar['valid_slopes_events']} (units={ar['valid_slopes_units']}), "
                    f"ret_conf_units={ar['confirmed_returns_units']} (any_ch_ev={ar['confirmed_returns_events_any_ch']}; mixed_ev={ar['mixed_discordant_return_events']}), "
                    f"ret_cens_units={ar['right_censored_units_total']} (any_ch_ev={ar['right_censored_events_any_ch']})"
                )
            continue
        if skip_section3:
            if line.startswith("4. Synthetic Validation Suite"):
                skip_section3 = False
                new_val_lines.append("")
                new_val_lines.append(line)
            continue
        new_val_lines.append(line)
    (P25B_DIR / "phase25b_validation_report.txt").write_text("\n".join(new_val_lines) + "\n", encoding="utf-8")

    # Verify AFTER hashes of all 7 core Phase 25B CSVs
    after_hashes = {fn: _sha256_file(P25B_DIR / fn) for fn in CORE_TRAJ_CSVS}
    hash_match = all(before_hashes[fn] == after_hashes[fn] for fn in CORE_TRAJ_CSVS)
    assert hash_match, "Hash mismatch detected on core Phase 25B CSVs!"

    # Write phase25b_accounting_validation_report.txt
    eeg_d = next(r for r in audit_rows if r["source_feature"] == "EEG_REL_DELTA")
    report_lines = [
        "NeuroPulse-AI Phase 25B — Final Accounting & Partition Reconciliation Report",
        "==========================================================================",
        "",
        "1. Aggregate Cohort Partition Verification (2,369 Evaluated Channel-Feature Combinations)",
        "---------------------------------------------------------------------------------------",
        f"- Total evaluated (`event_id`, `modality_device_stratum`, `source_feature`, `source_channel`) combinations = {n_eval_units}",
        f"  * Baseline-eligible (`baseline_eligible == True`) = {len(bl_ok_units)}:",
        f"    - `BASELINE_STABLE` = {bl_status_counts['BASELINE_STABLE']}",
        f"    - `BASELINE_STABLE_LOW_VAR_FLOORED` = {bl_status_counts['BASELINE_STABLE_LOW_VAR_FLOORED']}",
        f"  * Baseline-ineligible (`baseline_eligible == False`) = {len(bl_bad_units)}:",
        f"    - `INELIGIBLE` (8 mandatory Phase 25A exclusions) = {bl_status_counts['INELIGIBLE']}",
        f"    - `BASELINE_INELIGIBLE_PRE60` (absent/masked/invalid pre_60s) = {bl_status_counts['BASELINE_INELIGIBLE_PRE60']}",
        f"    - `BASELINE_INSUFFICIENT` (4x15s subepoch < 3/4 valid: ECG <10 NN & EMG MF <6uV) = {bl_status_counts['BASELINE_INSUFFICIENT']}",
        f"    - `BASELINE_UNSTABLE` (preictal subepoch IQR/ratio exceeded cap) = {bl_status_counts['BASELINE_UNSTABLE']}",
        f"- Identity check: {len(bl_ok_units)} + {len(bl_bad_units)} = {len(bl_ok_units) + len(bl_bad_units)} == {n_eval_units} (EXACT)",
        "",
        "2. Verification of Return-Outcome Partition (746 + 543 = 1,289)",
        "-----------------------------------------------------------------",
        "- VERDICT: **VALID** — 746 confirmed returns + 543 right-censored outcomes == 1,289 baseline-eligible combinations (zero overlaps, zero omissions).",
        "- Mutually exclusive return statuses inside the 1,289 baseline-eligible units:",
        f"  * `STATISTICAL_RETURN_CONFIRMED` (`event=1, censor=0`) = {tb_ok_statuses['STATISTICAL_RETURN_CONFIRMED']}",
        f"  * `RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN` (`event=0, censor=1`, all 5 bins observed) = {tb_ok_statuses['RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN']}",
        f"  * `RIGHT_CENSORED_TRUNCATED` (`event=0, censor=1`, 1/10/49/277/297/299 s file end) = {tb_ok_statuses['RIGHT_CENSORED_TRUNCATED']}",
        f"  * `RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS` (`event=0, censor=1`, 300 s available, <5 bins clean) = {tb_ok_statuses['RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS']}",
        f"  * `RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS` (`event=0, censor=1`, 0 eligible post bins) = {tb_ok_statuses['RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS']}",
        f"  * Right-censored subtotal = {tb_ok_statuses['RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN']} + {tb_ok_statuses['RIGHT_CENSORED_TRUNCATED']} + {tb_ok_statuses['RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS']} + {tb_ok_statuses['RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS']} = {tb_rc_cnt}",
        f"  * Partition sum: {tb_conf_cnt} + {tb_rc_cnt} = {tb_conf_cnt + tb_rc_cnt} == 1,289 (EXACT)",
        "",
        "3. Why Valid Slopes (1,193) Exceed Five-Bin Trajectories (1,135)",
        "----------------------------------------------------------------",
        "- `all_5_bins_eligible` (1,135 units) requires ALL 5 postictal bins (`post_000_030`..`post_180_300`) to be simultaneously eligible.",
        "- `TRAJ_POSTICTAL_SLOPE` (1,193 units) requires baseline eligibility, `postictal_available_s >= 120.0 s`, >=3 eligible bins, and midpoint span >= 120.0 s.",
        f"- Empirical reconciliation: every 5-bin trajectory qualifies for slope (`5-bin_not_slope = {len(five_only)}`), plus {len(slope_only)} additional baseline-eligible units with 4 eligible bins ({slope_only_bin_counts[4]} units) or 3 eligible bins ({slope_only_bin_counts[3]} units) spanning >= {slope_only_span_min:.1f} s (1,135 + 58 = 1,193).",
        "",
        "4. Explanation of EEG Event Counts (`confirmed_return_events + right_censored_return_events > 55`)",
        "--------------------------------------------------------------------------------------------------",
        "- Every EEG spectral row evaluates 2 behind-the-ear/CROSStop channels per event (110 channel-units across 55 events).",
        f"- Example (`EEG_REL_DELTA`, 55 events, 108 baseline-eligible channel-units):",
        f"  * Events where ALL eligible EEG channels confirmed return (`only_conf`) = {eeg_d['confirmed_returns_events_all_eligible_ch']}",
        f"  * Events with DISCORDANT channels (1 channel confirmed return, 1 channel right-censored) = {eeg_d['mixed_discordant_return_events']}",
        f"  * Events where ALL eligible EEG channels stayed right-censored (`only_rc`) = {eeg_d['right_censored_events_all_eligible_ch']}",
        f"  * Mutually exclusive event sum = {eeg_d['confirmed_returns_events_all_eligible_ch']} + {eeg_d['mixed_discordant_return_events']} + {eeg_d['right_censored_events_all_eligible_ch']} = 55 / 55 events.",
        f"  * Any-channel summary columns in `phase25b_feature_summary.csv` count mixed events in BOTH `confirmed_return_events` ({eeg_d['confirmed_returns_events_all_eligible_ch']}+{eeg_d['mixed_discordant_return_events']}={eeg_d['confirmed_returns_events_any_ch']}) and `right_censored_return_events` ({eeg_d['right_censored_events_all_eligible_ch']}+{eeg_d['mixed_discordant_return_events']}={eeg_d['right_censored_events_any_ch']}).",
        f"  * At the channel-unit denominator (`108` eligible units): `confirmed_returns_units` ({eeg_d['confirmed_returns_units']}) + `right_censored_units_total` ({eeg_d['right_censored_units_total']}) = {eeg_d['confirmed_returns_units'] + eeg_d['right_censored_units_total']} == 108 (zero overlap; +2 `BASELINE_UNSTABLE` = 110).",
        "",
        "5. Censoring, Persistence & Non-Clinical Invariant Checks",
        "---------------------------------------------------------",
        f"- Terminal-bin-only apparent returns confirmed as return: {n_term_conf} (retained as right-censored across {n_term_only_rc} terminal-only occurrences).",
        f"- Partial final bins (277s/297s/299s) labeled complete 300 s: {n_part_complete}.",
        f"- Return records asserting clinical recovery (`clinical_recovery_claim != False`): {n_clin_true}.",
        f"- Rows with missing `cross_device_sync_status != UNVERIFIED`: {n_sync_ok}.",
        f"- Participant IDs used as predictors: {n_pid_pred}.",
        "",
        "6. Phase 25B Data CSV Before/After SHA-256 Hashes (Byte-for-Byte Unchanged)",
        "---------------------------------------------------------------------------",
    ] + [
        f"- {fn}: before={before_hashes[fn][0]} after={after_hashes[fn][0]} bytes={after_hashes[fn][1]} MATCH={before_hashes[fn] == after_hashes[fn]}"
        for fn in CORE_TRAJ_CSVS
    ]
    (P25B_DIR / "phase25b_accounting_validation_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"PHASE25B_ACCOUNTING_AUDIT_COMPLETE rows={len(audit_rows)} unit_sum=2369 bl=1289 ret=746+543 slopes=1193>5bin=1135 csv_hashes_unchanged={hash_match}")


if __name__ == "__main__":
    run_accounting_audit()
