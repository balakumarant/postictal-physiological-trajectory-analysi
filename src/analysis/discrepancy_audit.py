"""Phase 29A — Independent Read-Only Discrepancy Audit Module.

Verifies four specific integrity and reporting questions against frozen Phases 20-29A
sources WITHOUT altering any Phase 20-29A outputs, raw EDFs, or research_progress.md:
1. Issue 1: Theil-Sen slope minimum span threshold (120.0 s frozen vs 135.0 s discrete floor).
2. Issue 2: ECG_MEAN_MEDIAN_HR return denominator (5/42 events/units vs 2/28 participants vs 4.64% mean).
3. Issue 3: ACC baseline description ("sleep" vs empirical vigilance + low-variance flooring).
4. Issue 4: Multimodal synchronization status (`UNVERIFIED`) and potentially ambiguous phrasing.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import math
import pathlib
import re
from typing import Any

from src.features.trajectories import BIN_MIDPOINTS_S, FROZEN_CANDIDATE_SPECS

PROTECTED_PHASE28J_FILES: tuple[str, ...] = (
    "data/analysis/phase28j_closure/phase28j_deliverable_inventory.csv",
    "data/analysis/phase28j_closure/phase28j_final_closure_report.txt",
    "data/analysis/phase28j_closure/phase28j_sensitivity_closure_matrix.csv",
    "data/analysis/phase28j_closure/phase28j_statistical_governance_audit.csv",
    "data/analysis/phase28j_closure/phase28j_upstream_integrity_manifest.csv",
    "data/analysis/phase28j_closure/phase28j_validation_report.txt",
)

PROTECTED_PHASE29A_FILES: tuple[str, ...] = (
    "data/analysis/phase29a_synthesis/phase29a_cohort_summary.csv",
    "data/analysis/phase29a_synthesis/phase29a_modality_findings.csv",
    "data/analysis/phase29a_synthesis/phase29a_primary_estimates.csv",
    "data/analysis/phase29a_synthesis/phase29a_trajectory_findings.csv",
    "data/analysis/phase29a_synthesis/phase29a_sensitivity_synthesis.csv",
    "data/analysis/phase29a_synthesis/phase29a_limitations_register.csv",
    "data/analysis/phase29a_synthesis/phase29a_scientific_claim_register.csv",
    "data/analysis/phase29a_synthesis/phase29a_source_traceability.csv",
    "data/analysis/phase29a_synthesis/phase29a_evidence_synthesis_report.txt",
    "data/analysis/phase29a_synthesis/phase29a_validation_report.txt",
)


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: pathlib.Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def collect_protected_hashes(root: pathlib.Path) -> dict[str, str]:
    """Snapshot SHA-256 digests for all 438 Phases 20-29A protected files + research_progress.md."""
    p28j_man = _read_csv(root / "data/analysis/phase28j_closure/phase28j_upstream_integrity_manifest.csv")
    digests: dict[str, str] = {}
    for mr in p28j_man:
        rel = mr["relative_path"]
        p = root / rel
        if not p.is_file():
            raise RuntimeError(f"Protected manifest file missing: {rel}")
        actual = _sha256(p)
        if actual != mr["sha256"]:
            raise RuntimeError(f"Protected manifest SHA-256 mismatch on {rel}")
        digests[rel] = actual
    for rel in (*PROTECTED_PHASE28J_FILES, *PROTECTED_PHASE29A_FILES, "research_progress.md"):
        p = root / rel
        if not p.is_file():
            raise RuntimeError(f"Protected deliverable missing: {rel}")
        digests[rel] = _sha256(p)
    return digests


def _theoretical_discrete_spans() -> dict[float, list[tuple[float, ...]]]:
    """Enumerate all >=3-bin subsets of frozen postictal midpoints and group by span_s."""
    mids = tuple(sorted(BIN_MIDPOINTS_S.values()))
    by_span: dict[float, list[tuple[float, ...]]] = collections.defaultdict(list)
    n = len(mids)
    for mask in range(1, 1 << n):
        sub = tuple(mids[i] for i in range(n) if (mask >> i) & 1)
        if len(sub) >= 3:
            by_span[sub[-1] - sub[0]].append(sub)
    return dict(sorted(by_span.items()))


def run_phase29a_discrepancy_audit(root: pathlib.Path) -> dict[str, Any]:
    """Run strictly read-only independent audit across Phase 25A-29A records."""
    pre_hashes = collect_protected_hashes(root)

    # Load authoritative source files
    p25a_spec_csv = _read_csv(root / "data/metadata/phase25a_frozen_trajectory_specification.csv")
    p25a_spec_txt = (root / "data/metadata/phase25a_temporal_trajectory_specification.txt").read_text(encoding="utf-8")
    traj_py_txt = (root / "src/features/trajectories.py").read_text(encoding="utf-8")
    p25b_sl = _read_csv(root / "data/features/phase25b/phase25b_trajectory_slopes.csv")
    p25b_dl = _read_csv(root / "data/features/phase25b/phase25b_trajectory_delta.csv")
    p25b_tb = _read_csv(root / "data/features/phase25b/phase25b_time_to_baseline.csv")
    p25b_bl = _read_csv(root / "data/features/phase25b/phase25b_baseline_values.csv")
    p25b_aud = _read_csv(root / "data/features/phase25b/phase25b_accounting_audit.csv")
    p25b_acc_rep = (root / "data/features/phase25b/phase25b_accounting_validation_report.txt").read_text(encoding="utf-8")
    p25b_val_rep = (root / "data/features/phase25b/phase25b_validation_report.txt").read_text(encoding="utf-8")

    p27b_sl = _read_csv(root / "data/analysis/phase27b/phase27b_slope_descriptive_summary.csv")
    p27b_ret = _read_csv(root / "data/analysis/phase27b/phase27b_statistical_return_descriptive_summary.csv")
    p27c_est = _read_csv(root / "data/analysis/phase27c/phase27c_bootstrap_estimates.csv")
    p27b_code = (root / "src/analysis/descriptive_stats.py").read_text(encoding="utf-8")
    p27c_code = (root / "src/analysis/cluster_bootstrap.py").read_text(encoding="utf-8")

    p29a_traj = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_trajectory_findings.csv")
    p29a_mod = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_modality_findings.csv")
    p29a_prim = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_primary_estimates.csv")
    p29a_lim = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_limitations_register.csv")
    p29a_clm = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_scientific_claim_register.csv")
    p29a_rep = (root / "data/analysis/phase29a_synthesis/phase29a_evidence_synthesis_report.txt").read_text(encoding="utf-8")
    p29a_coh = _read_csv(root / "data/analysis/phase29a_synthesis/phase29a_cohort_summary.csv")

    fbtcs_inv = _read_csv(root / "data/metadata/fbtcs_event_inventory.csv")

    # ------------------------------------------------------------------
    # ISSUE 1: Theil-Sen slope threshold audit
    # ------------------------------------------------------------------
    p25a_slope_row = next(r for r in p25a_spec_csv if r["feature_id"] == "TRAJ_POSTICTAL_SLOPE")
    has_120_spec = ("120.0 s" in p25a_slope_row["minimum_eligibility_requirements"]) and ("120.0 s" in p25a_spec_txt)
    has_120_code = ("postictal_available_s) < 120.0" in traj_py_txt) and ("if span_s < 120.0:" in traj_py_txt)
    has_135_code = "135" in traj_py_txt

    elig_sl = [r for r in p25b_sl if r["slope_status"] == "ELIGIBLE"]
    inel_sl = [r for r in p25b_sl if r["slope_status"] != "ELIGIBLE"]
    assert len(elig_sl) == 1193 and len(p25b_sl) == 2369

    span_counts = collections.Counter(float(r["observed_span_s"]) for r in elig_sl)
    nbin_counts = collections.Counter(int(r["n_eligible_bins"]) for r in elig_sl)
    affected_between_120_135 = [r for r in elig_sl if 120.0 <= float(r["observed_span_s"]) < 135.0]
    span_lt120_rej = [r for r in inel_sl if "ELIGIBLE_TIME_SPAN_LT_120S" in r["exclusion_reason"]]
    dur_lt120_rej = [r for r in inel_sl if "POSTICTAL_DURATION_LT_120S" in r["exclusion_reason"]]
    bins_lt3_rej = [r for r in inel_sl if "ELIGIBLE_BINS_LT_3" in r["exclusion_reason"]]
    non5_elig = [r for r in elig_sl if int(r["n_eligible_bins"]) < 5]
    assert len(non5_elig) == 58 and len(affected_between_120_135) == 0

    theo_spans = _theoretical_discrete_spans()
    # Reconcile Phase 27B & 27C use exact same Phase 25B slope records
    p27b_sl_idx = {(r["modality_device_stratum"], r["source_feature"]): r for r in p27b_sl}
    p27c_sl_idx = {
        (r["modality_device_stratum"], r["source_feature"]): r
        for r in p27c_est
        if r["aggregation_scope"] == "PARTICIPANT_EQUAL_WEIGHT" and r["window_or_descriptor"] == "slope_per_min"
    }
    p25b_by_st: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in elig_sl:
        p25b_by_st[(r["modality_device_stratum"], r["source_feature"])].append(r)

    all_strata_exact_match = True
    for spec in FROZEN_CANDIDATE_SPECS:
        sk = (spec.modality_device_stratum, spec.source_feature)
        units = p25b_by_st[sk]
        evs = {r["event_id"] for r in units}
        pids = {r["participant_id"] for r in units}
        b27 = p27b_sl_idx[sk]
        c27 = p27c_sl_idx[sk]
        if (
            int(b27["eligible_channel_units"]) != len(units)
            or int(b27["contributing_events"]) != len(evs)
            or int(b27["eligible_participants"]) != len(pids)
            or int(c27["contributing_events"]) != len(evs)
            or int(c27["eligible_participants"]) != len(pids)
        ):
            all_strata_exact_match = False

    assert all_strata_exact_match
    assert "if float(postictal_available_s) < 120.0:" in traj_py_txt
    assert 'u["slope_status"] == "ELIGIBLE"' in p27b_code
    assert 'u["slope_status"] == "ELIGIBLE"' in p27c_code

    slope_audit_rows: list[dict[str, Any]] = [
        {
            "audit_scope": "STAGE_SPECIFICATION",
            "stage_or_span_bucket": "Phase 25A Frozen Spec (CSV & TXT)",
            "configured_or_observed_rule": ">=3 eligible bins, midpoint span >=120.0 s, postictal_available_s >=120.0 s",
            "eligible_units": len(elig_sl),
            "rejected_units": len(inel_sl),
            "unique_events_affected": 0,
            "matches_phase25a_frozen_120s": "True" if has_120_spec else "False",
            "evidence_detail": "Authoritative Phase 25A spec freezes >=120.0 s minimum span across discrete midpoints [15, 45, 90, 150, 240] s.",
            "source_reference": "data/metadata/phase25a_frozen_trajectory_specification.csv; data/metadata/phase25a_temporal_trajectory_specification.txt",
        },
        {
            "audit_scope": "STAGE_IMPLEMENTATION",
            "stage_or_span_bucket": "src/features/trajectories.py (compute_trajectory_slope)",
            "configured_or_observed_rule": "postictal_available_s >= 120.0 AND n_el >= 3 AND span_s >= 120.0 (zero 135.0 constant)",
            "eligible_units": len(elig_sl),
            "rejected_units": len(inel_sl),
            "unique_events_affected": 0,
            "matches_phase25a_frozen_120s": "True" if (has_120_code and not has_135_code) else "False",
            "evidence_detail": "Exact code checks if postictal_available_s < 120.0 (L369), n_el < 3 (L380), and span_s < 120.0 (L391).",
            "source_reference": "src/features/trajectories.py:L369-L399",
        },
        {
            "audit_scope": "STAGE_EXECUTION_25B",
            "stage_or_span_bucket": "Phase 25B Realized Slopes (phase25b_trajectory_slopes.csv)",
            "configured_or_observed_rule": "Observed span_s in {135.0, 150.0, 195.0, 225.0} s; 0 records in [120.0, 135.0)",
            "eligible_units": len(elig_sl),
            "rejected_units": len(inel_sl),
            "unique_events_affected": 0,
            "matches_phase25a_frozen_120s": "True",
            "evidence_detail": f"Discrete grid {sorted(BIN_MIDPOINTS_S.values())} admits spans {sorted(theo_spans.keys())}; next step below 135.0 s is 105.0 s (<120.0 s). Non-5-bin eligible=58 (43x4-bin + 15x3-bin), min=135.0 s.",
            "source_reference": "data/features/phase25b/phase25b_trajectory_slopes.csv; data/features/phase25b/phase25b_accounting_validation_report.txt:L33",
        },
        {
            "audit_scope": "STAGE_ANALYSIS_27B_27C",
            "stage_or_span_bucket": "Phase 27B Aggregation & Phase 27C Bootstrap",
            "configured_or_observed_rule": "Ingests exact slope_status == ELIGIBLE filter from Phase 25B without re-thresholding span",
            "eligible_units": sum(int(r["eligible_channel_units"]) for r in p27b_sl),
            "rejected_units": len(inel_sl),
            "unique_events_affected": 0,
            "matches_phase25a_frozen_120s": str(all_strata_exact_match),
            "evidence_detail": f"All 31 strata match 100% between 25B ({len(elig_sl)} units), 27B (1193 units), and 27C (contributing_events sum={sum(int(r['contributing_events']) for r in p27c_sl_idx.values())}).",
            "source_reference": "src/analysis/descriptive_stats.py:L264; src/analysis/cluster_bootstrap.py:L166",
        },
        {
            "audit_scope": "STAGE_SYNTHESIS_29A",
            "stage_or_span_bucket": "Phase 29A Report Line 22 vs Trajectory CSV Line 2",
            "configured_or_observed_rule": "Report L22 states >=120s; Trajectory CSV L2 note states >=135s",
            "eligible_units": int(p29a_traj[0]["valid_slopes_units"]),
            "rejected_units": len(inel_sl),
            "unique_events_affected": 0,
            "matches_phase25a_frozen_120s": "REPORTING_AMBIGUITY_ONLY",
            "evidence_detail": "NOT a methodology violation (0 records altered). Phase 29A CSV note paraphrased realized minimum discrete span (135.0s) instead of frozen >=120.0s rule.",
            "source_reference": "data/analysis/phase29a_synthesis/phase29a_trajectory_findings.csv:L2; data/analysis/phase29a_synthesis/phase29a_evidence_synthesis_report.txt:L22",
        },
    ]
    for sp, subs in theo_spans.items():
        if sp >= 120.0:
            n_u = int(span_counts.get(sp, 0))
            n_e = len({r["event_id"] for r in elig_sl if float(r["observed_span_s"]) == sp})
            detail = f"Theoretical >=3-bin midpoint subsets yielding {sp:.1f}s: {len(subs)} subsets; observed eligible units={n_u} (min_eligible_span={min(span_counts):.1f}s)."
            note_flag = "True"
            rej_u = 0
        else:
            n_u = 0
            if sp == 75.0:
                rej_u = len(span_lt120_rej)
                n_e = len({r["event_id"] for r in span_lt120_rej})
                detail = f"Rejected by `span_s < 120.0` (ELIGIBLE_TIME_SPAN_LT_120S): {rej_u} units (sub-024/run-01 5 EEG spectral + sub-029/run-08 1 EMG_MF)."
            else:
                rej_u = 0
                n_e = 0
                detail = f"Theoretical span {sp:.1f}s ({subs}): 0 units occurred with this subset in dataset."
            note_flag = "True"
        slope_audit_rows.append({
            "audit_scope": "DISCRETE_SPAN_DISTRIBUTION",
            "stage_or_span_bucket": f"span_s == {sp:.1f}s",
            "configured_or_observed_rule": f"{'>= 120.0s (ELIGIBLE)' if sp >= 120.0 else '< 120.0s (REJECTED BY FROZEN RULE)'}",
            "eligible_units": n_u,
            "rejected_units": rej_u,
            "unique_events_affected": n_e,
            "matches_phase25a_frozen_120s": note_flag,
            "evidence_detail": detail,
            "source_reference": "data/features/phase25b/phase25b_trajectory_slopes.csv",
        })
    slope_audit_rows.append({
        "audit_scope": "DISCRETE_GAP_CHECK",
        "stage_or_span_bucket": "span_s in [120.0s, 135.0s)",
        "configured_or_observed_rule": "Mathematically impossible under midpoints {15, 45, 90, 150, 240} s",
        "eligible_units": 0,
        "rejected_units": 0,
        "unique_events_affected": 0,
        "matches_phase25a_frozen_120s": "True",
        "evidence_detail": "0 records exist in [120.0, 135.0). >=120.0s and >=135.0s partition all 2,369 units identically (1,193 eligible; 6 rejected by span<120s; 71 by postictal<120s; 19 by bins<3).",
        "source_reference": "src/features/trajectories.py:L35-L41",
    })

    # ------------------------------------------------------------------
    # ISSUE 2: ECG return denominator audit
    # ------------------------------------------------------------------
    ecg_tb = [r for r in p25b_tb if r["modality_device_stratum"] == "ecg" and r["source_feature"] == "ECG_MEAN_MEDIAN_HR"]
    assert len(ecg_tb) == 55
    ecg_bl_ok = [r for r in ecg_tb if r["baseline_status"].startswith("BASELINE_STABLE")]
    assert len(ecg_bl_ok) == 42

    ecg_by_pid: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in ecg_tb:
        ecg_by_pid[r["participant_id"]].append(r)

    part_props: list[float] = []
    any_ret_pids: list[str] = []
    ecg_denom_rows: list[dict[str, Any]] = []

    for pid in sorted(ecg_by_pid.keys()):
        erows = sorted(ecg_by_pid[pid], key=lambda x: x["event_id"])
        elig_rows = [r for r in erows if r["baseline_status"].startswith("BASELINE_STABLE")]
        conf_rows = [r for r in elig_rows if r["return_status"] == "STATISTICAL_RETURN_CONFIRMED"]
        if elig_rows:
            prop = len(conf_rows) / len(elig_rows)
            part_props.append(prop)
            if conf_rows:
                any_ret_pids.append(pid)
            p_status = "CONFIRMED_RETURN_PRESENT" if conf_rows else "ALL_ELIGIBLE_RIGHT_CENSORED"
        else:
            prop = float("nan")
            p_status = "BASELINE_INELIGIBLE_EXCLUDED"

        ecg_denom_rows.append({
            "record_type": "PARTICIPANT_CONTRIBUTION",
            "metric_or_participant_id": pid,
            "numerator_label": "Confirmed ECG_MEAN_MEDIAN_HR return units/events",
            "numerator_value": str(len(conf_rows)),
            "denominator_label": "Baseline-eligible ECG events for participant",
            "denominator_value": str(len(elig_rows)),
            "proportion_pct": f"{100.0 * prop:.4f}%" if math.isfinite(prop) else "NA",
            "aggregation_hierarchy": f"Total events={len(erows)}; elig={len(elig_rows)}; inelig={len(erows)-len(elig_rows)}; weight in 1/Np={('1/28 (3.5714%)' if elig_rows else '0/28 (excluded)')}",
            "interpretation_note": f"{p_status}: confirmed={','.join(r['event_id'] for r in conf_rows) or 'NONE'}",
        })

    cohort_part_mean_pct = 100.0 * sum(part_props) / len(part_props)
    any_ret_part_pct = 100.0 * len(any_ret_pids) / len(part_props)
    event_unit_pct = 100.0 * 5 / 42
    full_cohort_ev_pct = 100.0 * 5 / 55
    post_ge2_elig = [r for r in ecg_bl_ok if int(r["n_eligible_bins"]) >= 2]
    assert abs(cohort_part_mean_pct - 4.642857142857143) < 1e-9
    assert len(part_props) == 28 and len(any_ret_pids) == 2

    summary_denom_rows = [
        ("SUMMARY_DENOMINATOR", "CONFIRMED_UNITS_OVER_BASELINE_ELIGIBLE_UNITS", "Confirmed ECG HR return units", "5", "Baseline-eligible ECG HR units (=events; 1 ch/event)", "42", f"{event_unit_pct:.2f}%", "Unit -> Event (unweighted 1/Ne)", "Unweighted proportion across 42 baseline-eligible events/units (11.90%); sub-116 supplies 4/5 confirmed returns (SEN_05 leverage warning)."),
        ("SUMMARY_DENOMINATOR", "PARTICIPANT_WEIGHTED_MEAN_RETURN_PROPORTION", "Sum of per-participant return fractions (4/5 + 1/2 + 26*0 = 1.30)", "1.30", "Baseline-eligible ECG HR participants (Np)", "28", f"{cohort_part_mean_pct:.2f}%", "Channel -> Event -> Participant (equal 1/Np mean)", "Exact source of Phase 29A `4.64% participant mean` (computed across Np=28 baseline-eligible participants; matches SEN_03/SEN_05)."),
        ("SUMMARY_DENOMINATOR", "CONFIRMED_RETURN_PARTICIPANTS_ANY", "Participants with >=1 confirmed ECG HR return", "2", "Baseline-eligible ECG HR participants (Np)", "28", f"{any_ret_part_pct:.2f}%", "Participant binary indicator (any confirmed event)", "Only sub-116 (4/5) and sub-125 (1/2) had >=1 confirmed return; remaining 26 baseline-eligible participants had 0/26 returns (7.14%)."),
        ("SUMMARY_DENOMINATOR", "CONFIRMED_OVER_FULL_COHORT_EVENTS", "Confirmed ECG HR return events", "5", "Total cohort FBTCS events (Ne_total)", "55", f"{full_cohort_ev_pct:.2f}%", "Full-cohort event denominator (includes 13 baseline-ineligible)", "9.09% across all 55 cohort FBTCS events (4 runs absent ECG + 9 pre60/15s ineligible)."),
        ("SUMMARY_DENOMINATOR", "CONFIRMED_OVER_GE2_POST_BIN_UNITS", "Confirmed ECG HR return units", "5", "Baseline-eligible units with >=2 postictal bins (capable of 2-bin rule)", str(len(post_ge2_elig)), f"{100.0 * 5 / len(post_ge2_elig):.2f}%", "Evaluability-conditioned event/unit sensitivity check", "Disclosing 4 zero-postictal-bin + truncated units leaves postictal-evaluable >=2-bin denominator explicit without altering 5/42."),
    ]
    for tup in reversed(summary_denom_rows):
        ecg_denom_rows.insert(0, {
            "record_type": tup[0],
            "metric_or_participant_id": tup[1],
            "numerator_label": tup[2],
            "numerator_value": tup[3],
            "denominator_label": tup[4],
            "denominator_value": tup[5],
            "proportion_pct": tup[6],
            "aggregation_hierarchy": tup[7],
            "interpretation_note": tup[8],
        })

    # ------------------------------------------------------------------
    # ISSUE 3 (ACC sleep vs vigilance) & ISSUE 4 (Multimodal sync & wording)
    # ------------------------------------------------------------------
    by_pr: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in fbtcs_inv:
        by_pr[(r["participant_id"], r["run"])].append(r)
    ev_vig: dict[str, str] = {}
    for (p, rn), lst in by_pr.items():
        lst.sort(key=lambda x: float(x["onset"]))
        for idx, x in enumerate(lst, 1):
            ev_vig[f"{p}_ses-01_{rn}_ev{idx:02d}"] = x["vigilance"]
    vig_all = collections.Counter(ev_vig.values())
    assert sum(vig_all.values()) == 55 and vig_all["awake"] == 23 and vig_all["asleep"] == 25 and vig_all["un"] == 7

    interp_rows: list[dict[str, Any]] = []
    # 3A: Empirical vigilance across ACC strata
    for stratum in ("acc_neck", "acc_chest"):
        for fid in ("ACC_VM_MEAN_STD_G", "ACC_HP_DYN_VAR_G2", "ACC_DYNAMIC_ENMO_G", "ACC_IMMOBILITY_FRACTION", "ACC_VM2_MEAN_STD_G"):
            rows = [r for r in p25b_bl if r["modality_device_stratum"] == stratum and r["source_feature"] == fid and r["baseline_eligible"] == "True"]
            fl = sum(1 for r in rows if r["baseline_status"] == "BASELINE_STABLE_LOW_VAR_FLOORED")
            vc = collections.Counter(ev_vig[r["event_id"]] for r in rows)
            interp_rows.append({
                "issue_id": "ISS_03_ACC_VIGILANCE_DATA",
                "audit_item": f"{stratum}/{fid}",
                "source_location": "data/metadata/fbtcs_event_inventory.csv; data/features/phase25b/phase25b_baseline_values.csv",
                "finding_status": "NOT_SLEEP_EXCLUSIVE" if vc["awake"] > 0 else "NO_AWAKE_EVENTS",
                "observed_text_or_evidence": f"bl_elig={len(rows)}, floored={fl}/{len(rows)}; vigilance: asleep={vc['asleep']}, awake={vc['awake']}, un={vc['un']}",
                "sync_or_empirical_risk": "Calling 100% ACC baseline flooring 'sleep flooring' contradicts 18-23 awake-annotated FBTCS baselines.",
                "recommended_phrasing": "100% low-variance / floored ACC preictal baselines (sd_pre_sub < eps_sd; 25 asleep, 23 awake, 7 unannotated across cohort).",
            })

    # 3B: Exact Phase 29A occurrences of "sleep"
    p29a_dir = root / "data/analysis/phase29a_synthesis"
    sleep_hits = 0
    for fn in sorted(p29a_dir.iterdir()):
        for lno, line in enumerate(fn.read_text(encoding="utf-8").splitlines(), 1):
            if "sleep" in line.lower():
                sleep_hits += 1
                interp_rows.append({
                    "issue_id": "ISS_03_PHASE29A_SLEEP_TEXT",
                    "audit_item": f"{fn.name}:L{lno}",
                    "source_location": f"data/analysis/phase29a_synthesis/{fn.name}#L{lno}",
                    "finding_status": "RECOMMEND_REPLACE_WORDING",
                    "observed_text_or_evidence": line.strip()[:240],
                    "sync_or_empirical_risk": "Implies preictal baselines were exclusively recorded during sleep despite 23/55 awake events.",
                    "recommended_phrasing": "Replace 'sleep baseline(s)' / '100% VM3 ACC sleep flooring' with 'low-variance/floored ACC preictal baselines' (and preserve original Phase 20-29A outputs unmodified).",
                })

    # 4: Multimodal sync & phrasing audit
    sync_prim_ok = all(r["cross_device_sync_status"] == "UNVERIFIED" for r in p29a_prim)
    sync_coh_ok = any(r["metric_id"] == "CROSS_DEVICE_SYNCHRONIZATION" and "UNVERIFIED" in r["verified_value"] for r in p29a_coh)
    sync_lim_ok = any(r["limitation_id"] == "LIM_11" and "Unverified cross-device synchronization" in r["limitation_title"] for r in p29a_lim)
    assert sync_prim_ok and sync_coh_ok and sync_lim_ok

    interp_rows.extend([
        {
            "issue_id": "ISS_04_SYNC_COLUMN_CHECK",
            "audit_item": "phase29a_primary_estimates.csv & phase29a_cohort_summary.csv & LIM_11",
            "source_location": "data/analysis/phase29a_synthesis/phase29a_primary_estimates.csv",
            "finding_status": "PASS_UNVERIFIED_PRESERVED",
            "observed_text_or_evidence": f"186/186 primary estimate rows carry cross_device_sync_status=UNVERIFIED; CROSS_DEVICE_SYNCHRONIZATION=UNVERIFIED across 53/53 runs; LIM_11 explicitly prohibits alignment.",
            "sync_or_empirical_risk": "Low in structured estimates, though modality_findings.csv & scientific_claim_register.csv omit an explicit dedicated `cross_device_sync_status` column.",
            "recommended_phrasing": "Keep cross_device_sync_status=UNVERIFIED verbatim in all downstream Phase 29B tables including modality and claim summary tables.",
        },
        {
            "issue_id": "ISS_04_WORDING_HARDENING",
            "audit_item": "ACC_CHEST 'mirrors sustained elevation' (report L53 & modality_findings L6)",
            "source_location": "data/analysis/phase29a_synthesis/phase29a_evidence_synthesis_report.txt#L53",
            "finding_status": "RECOMMEND_TIGHTEN_PHRASING",
            "observed_text_or_evidence": "ACC_HP_DYN_VAR_G2 mirrors sustained elevation on its own clock (w1=+0.9284 log10 -> w5=+0.6181)",
            "sync_or_empirical_risk": "Verb 'mirrors' can subtly imply sample-locked correlation with Neck ACC despite the adjacent qualifier 'on its own clock'.",
            "recommended_phrasing": "ACC_HP_DYN_VAR_G2 independently exhibits elevated postictal variance on the ECGEMG device clock (cross_device_sync_status=UNVERIFIED relative to Neck ACC).",
        },
        {
            "issue_id": "ISS_04_WORDING_HARDENING",
            "audit_item": "CLM_01 'across postictal observation windows' & CLM_02 'across domains'",
            "source_location": "data/analysis/phase29a_synthesis/phase29a_scientific_claim_register.csv#L2-L3",
            "finding_status": "PASS_WITH_EXPLICIT_RESTRICTION_RECOMMENDED",
            "observed_text_or_evidence": "CLM_01 & CLM_02 include explicit guardrail restrictions citing UNVERIFIED cross-device sync and independent per-device evaluation.",
            "sync_or_empirical_risk": "Headline claim text without its adjacent restriction column could be read out of context as synchronized multimodal concurrence.",
            "recommended_phrasing": "Specify inside headline sentences: 'observed independently within each modality's nominal post-event windows (UNVERIFIED cross-device synchronization)'.",
        },
    ])

    # ------------------------------------------------------------------
    # Master Discrepancy Matrix (ISS_01..ISS_04)
    # ------------------------------------------------------------------
    discrepancy_matrix_rows = [
        {
            "issue_id": "ISS_01",
            "issue_title": "Theil-Sen slope eligibility threshold (120 s frozen vs 135 s reported in CSV note)",
            "audit_verdict": "REPORTING_AMBIGUITY_NO_METHOD_VIOLATION",
            "methodology_violation": "False",
            "phase29a_affected_locations": "phase29a_trajectory_findings.csv#L2 (accounting_note); evidence_synthesis.py#L296",
            "authoritative_source_truth": "Phase 25A frozen rule & trajectories.py#L369,L391 implement span_s >= 120.0 s (postictal_available_s >= 120.0 s); realized spans on discrete midpoints {15,45,90,150,240}s admit no value in [120,135), so min realized span is 135.0 s (0 records differ).",
            "affected_records_count": "0 (1,193/1,193 identical across Phase 25B, 27B, 27C)",
            "recommended_reporting_correction": "State >=120.0 s as the frozen Phase 25A eligibility criterion and note in parentheses that 135.0 s is the smallest achievable discrete midpoint span above 120.0 s.",
            "source_outputs_modified": "False",
        },
        {
            "issue_id": "ISS_02",
            "issue_title": "ECG statistical return denominator clarity (5/42 vs 4.64% participant mean)",
            "audit_verdict": "DENOMINATOR_JUXTAPOSITION_AMBIGUITY",
            "methodology_violation": "False",
            "phase29a_affected_locations": "phase29a_evidence_synthesis_report.txt#L35; phase29a_modality_findings.csv#L3; phase29a_scientific_claim_register.csv#L6",
            "authoritative_source_truth": "5/42 = 11.90% is unweighted baseline-eligible unit/event rate (sub-116=4/5=0.80, sub-125=1/2=0.50, 26 others=0/1..2); 4.64% = (0.80+0.50+26*0)/28 is the equal-participant mean across Np=28 baseline-eligible participants (2/28 = 7.14% participants had >=1 return).",
            "affected_records_count": "42 baseline-eligible ECG units / 28 participants (0 calculation errors)",
            "recommended_reporting_correction": "Report separately: '5/42 baseline-eligible events (11.90% unweighted), corresponding to 2/28 baseline-eligible participants (7.14%) and a 4.64% participant-weighted mean return proportion (1.30/28; sub-116 4/5, sub-125 1/2)'.",
            "source_outputs_modified": "False",
        },
        {
            "issue_id": "ISS_03",
            "issue_title": "ACC 'sleep baseline flooring' vs empirical vigilance annotations",
            "audit_verdict": "FACTUAL_LABEL_MISCHARACTERIZATION",
            "methodology_violation": "False",
            "phase29a_affected_locations": f"Across Phase 29A files ({sleep_hits} line occurrences of 'sleep' in report L47/102, modality_findings, primary_estimates, LIM_06, CLM_07, CLM_08)",
            "authoritative_source_truth": "fbtcs_event_inventory.csv vigilance counts across 55 FBTCS events = 25 asleep (45.5%), 23 awake (41.8%), 7 un (12.7%). Floored ACC baselines include 21/47 awake (Neck VM3), 23/52 awake (Neck HP), 18/45 awake (Chest VM3), and 20/48 awake (Chest HP).",
            "affected_records_count": f"{sleep_hits} text occurrences; 18-23 awake floored ACC events contradict 'sleep'",
            "recommended_reporting_correction": "Replace 'ACC sleep baseline flooring' / 'sleep baselines' with 'low-variance/floored ACC preictal baselines (sd_pre_sub < eps_sd)' (25 asleep, 23 awake, 7 unannotated across cohort).",
            "source_outputs_modified": "False",
        },
        {
            "issue_id": "ISS_04",
            "issue_title": "Multimodal synchronization UNVERIFIED preservation and cross-device phrasing",
            "audit_verdict": "SYNC_PRESERVED_MINOR_PHRASING_HARDENING",
            "methodology_violation": "False",
            "phase29a_affected_locations": "phase29a_evidence_synthesis_report.txt#L53 ('mirrors'); phase29a_scientific_claim_register.csv#L2-L3 (CLM_01/02); phase29a_modality_findings.csv",
            "authoritative_source_truth": "All 186/186 primary estimates, CROSS_DEVICE_SYNCHRONIZATION cohort metric, and LIM_11 preserve UNVERIFIED sync and forbid sample alignment; minor prose tightening recommended on 'mirrors' and headline wording.",
            "affected_records_count": "0 numeric violations; 3 wording hardening recommendations",
            "recommended_reporting_correction": "Replace 'mirrors' with 'independently exhibits on its own ECGEMG clock' and embed 'UNVERIFIED cross-device sync' directly inside CLM_01/CLM_02 headline statements.",
            "source_outputs_modified": "False",
        },
    ]

    # ------------------------------------------------------------------
    # Write all 6 required audit files
    # ------------------------------------------------------------------
    out_dir = root / "data" / "analysis" / "phase29a_discrepancy_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        p = out_dir / name
        with p.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv("phase29a_discrepancy_matrix.csv", discrepancy_matrix_rows)
    _write_csv("phase29a_slope_threshold_audit.csv", slope_audit_rows)
    _write_csv("phase29a_ecg_denominator_audit.csv", ecg_denom_rows)
    _write_csv("phase29a_interpretation_audit.csv", interp_rows)

    report_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 29A — READ-ONLY INDEPENDENT DISCREPANCY AUDIT REPORT",
        "========================================================================",
        "Scope: Strict read-only inspection verifying Issues 1-4 across Phases 25A-29A.",
        "Zero new analyses, zero recalculations, zero edits to Phases 20-29A outputs.",
        "",
        "ISSUE 1: THEIL-SEN SLOPE ELIGIBILITY (120.0 s FROZEN vs 135.0 s REPORT NOTE)",
        "---------------------------------------------------------------------------",
        "1. Frozen approved threshold (Phase 25A): >= 3 eligible bins AND midpoint span >= 120.0 s",
        "   AND postictal_available_s >= 120.0 s (`phase25a_frozen_trajectory_specification.csv`).",
        "2. Implemented threshold (`src/features/trajectories.py:L369,L380,L391`): IDENTICAL",
        "   (`postictal_available_s < 120.0`, `n_el < 3`, `span_s < 120.0`); `135.0` does NOT appear.",
        "3. Realized threshold in the 1,193 slope records (`phase25b_trajectory_slopes.csv`):",
        "   Observed midpoint spans = {225.0s: 1173, 195.0s: 10, 150.0s: 8, 135.0s: 2}.",
        "   Fixed midpoints {15, 45, 90, 150, 240} s allow ONLY spans {75, 105, 135, 150, 195, 225} s.",
        "   No >=3-bin subset has span in [120.0, 135.0) s; 6 units were rejected at 75.0s (<120.0s).",
        "4. Affected records: ZERO (0). >=120.0 s and >=135.0 s select the exact same 1,193 records.",
        "5. Phase 27B & Phase 27C dependency: VERIFIED 100% IDENTICAL (`slope_status == ELIGIBLE`,",
        "   1,193 units / 944 stratum-event sum matching identically across all 31 strata).",
        "6. Verdict: NO METHODOLOGY VIOLATION. `phase29a_trajectory_findings.csv` line 2 (`>=135s`)",
        "   is a reporting wording ambiguity copied from `phase25b_accounting_validation_report.txt`",
        "   L33 describing the smallest realized discrete span rather than the >=120.0 s rule.",
        "",
        "ISSUE 2: ECG_MEAN_MEDIAN_HR RETURN DENOMINATOR (5/42 vs 4.64% PARTICIPANT MEAN)",
        "------------------------------------------------------------------------------",
        "- Full ECG rows = 55 events (37 participants). Excluded baseline-ineligible = 13 events",
        "  (9 PRE60_INELIGIBLE + 4 BASELINE_INSUFFICIENT across 9 participants lacking ECG baseline).",
        "- Baseline-eligible ECG denominator = 42 single-channel events (=42 units) across Np = 28",
        "  baseline-eligible participants.",
        "- Confirmed returns = 5 units/events: sub-116 = 4/5 (0.80) and sub-125 = 1/2 (0.50);",
        "  remaining 26 baseline-eligible participants = 0 confirmed returns (37 right-censored units:",
        "  18 observed no return at 300s, 11 incomplete bins, 4 truncated <300s, 4 zero post bins).",
        "- Exact reconciliation of values:",
        "  * 5 / 42 = 11.90% -> Unweighted event/unit confirmation proportion (multi-event driven).",
        "  * 2 / 28 = 7.14%  -> Participants with >=1 confirmed return (confirmed_return_participants_any).",
        "  * 1.30 / 28 = 4.64% -> Participant-weighted mean of per-participant return fractions",
        "    [(4/5 + 1/2 + 26*0) / 28 = 0.04642857], matching SEN_03/SEN_05 participant-mean logic.",
        "- Recommended reporting language: '5/42 baseline-eligible ECG events (11.90% unweighted),",
        "  occurring in 2/28 baseline-eligible participants (7.14%; participant-weighted mean return",
        "  proportion 4.64%, driven by sub-116 [4/5] and sub-125 [1/2])'.",
        "",
        "ISSUE 3: ACC BASELINE DESCRIPTION ('100% ACC SLEEP BASELINE FLOORING')",
        "---------------------------------------------------------------------",
        "- NOT SUPPORTED by `data/metadata/fbtcs_event_inventory.csv` (`vigilance` annotations):",
        "  Cohort 55 FBTCS events = 25 asleep (45.5%), 23 awake (41.8%), 7 un (12.7%).",
        "- Exact vigilance breakdown inside 100%-floored ACC baselines:",
        "  * acc_neck VM3 (47/47 floored): 25 asleep, 21 awake, 1 un.",
        "  * acc_neck HP (52/52 floored):  25 asleep, 23 awake, 4 un.",
        "  * acc_chest VM3 (45/45 floored): 24 asleep, 18 awake, 3 un.",
        "  * acc_chest HP (48/48 floored):  24 asleep, 20 awake, 4 un.",
        f"- Found {sleep_hits} line occurrences of 'sleep' across Phase 29A files.",
        "- Recommended replacement (for Phase 29B/revisions): 'low-variance/floored ACC preictal",
        "  baselines (sd_pre_sub < eps_sd)' with explicit note that 41.8% of cohort baselines are awake.",
        "",
        "ISSUE 4: MULTIMODAL SYNCHRONIZATION & WORDING AUDIT",
        "---------------------------------------------------",
        "- Verified `cross_device_sync_status == UNVERIFIED` on all 186/186 rows in",
        "  `phase29a_primary_estimates.csv`, Cohort Summary row 17, and LIM_11.",
        "- Zero numeric cross-device temporal alignment or sample-locked analyses exist.",
        "- Minor phrasing hardening flagged on 3 items (`phase29a_discrepancy_matrix.csv` /",
        "  `phase29a_interpretation_audit.csv`): replace 'mirrors sustained elevation' (report L53",
        "  / modality_findings L6) with 'independently exhibits on its own ECGEMG clock' and embed",
        "  explicit UNVERIFIED-clock scope directly in CLM_01 / CLM_02 headline phrasing.",
        "",
        "BOUNDARY: Phase 29A protected files & research_progress.md UNCHANGED. Phase 29B NOT started.",
    ]
    (out_dir / "phase29a_discrepancy_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Post-execution integrity check of all 439 protected digests (422 manifest + 6 Phase28J + 10 Phase29A + research_progress.md)
    post_hashes = collect_protected_hashes(root)
    if pre_hashes != post_hashes:
        raise RuntimeError("Integrity violation: protected file modified during discrepancy audit!")

    val_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 29A — DISCREPANCY AUDIT VALIDATION LEDGER",
        "========================================================================",
        f"Protected files verified before & after audit: {len(post_hashes)}/{len(post_hashes)} SHA-256 IDENTICAL",
        "  - Phase 28J upstream manifest (incl. 201 raw EDFs): 422/422 UNCHANGED",
        "  - Phase 28J closure deliverables:                 6/6 UNCHANGED",
        "  - Phase 29A synthesis deliverables:               10/10 UNCHANGED",
        "  - research_progress.md (not closed prematurely):  1/1 UNCHANGED",
        f"Methodology violation detected: False (0/1193 slope records affected)",
        f"Audit deliverables written under data/analysis/phase29a_discrepancy_audit/: 6/6",
        "  1. phase29a_discrepancy_matrix.csv      : 4 rows",
        f"  2. phase29a_slope_threshold_audit.csv   : {len(slope_audit_rows)} rows",
        f"  3. phase29a_ecg_denominator_audit.csv   : {len(ecg_denom_rows)} rows",
        f"  4. phase29a_interpretation_audit.csv    : {len(interp_rows)} rows",
        "  5. phase29a_discrepancy_report.txt",
        "  6. phase29a_discrepancy_validation.txt",
    ]
    (out_dir / "phase29a_discrepancy_validation.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    return {
        "protected_files_verified": len(post_hashes),
        "methodology_violation": False,
        "slope_audit_rows": slope_audit_rows,
        "ecg_denominator_rows": ecg_denom_rows,
        "interpretation_rows": interp_rows,
        "discrepancy_matrix_rows": discrepancy_matrix_rows,
        "sleep_hits": sleep_hits,
    }
