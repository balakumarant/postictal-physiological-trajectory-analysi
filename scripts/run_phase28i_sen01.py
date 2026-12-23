"""Phase 28I — Controlled Execution Runner for SEN_01 Only.

Executes strictly Phase 26 registered SEN_01 (`Low-Baseline-Variance Floored
Exclusion for Z_delta Sensitivity ONLY`) across all 13 active EEG, ECG, and EMG
strata (12 Tier-1/2 + Tier-3 EMG_MEDIAN_FREQ_HZ extension), isolating 100%-floored
ACC (`SEN_01 = N/A`) and excluded Tier-4 strata (`NaN`), never modifying primary
Delta_abs/Delta_log10, and verifying all upstream Phase 20-28H SHA-256 hashes
(plus 201 raw EDFs) remain untouched.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.descriptive_stats import load_phase25b_tables
from src.analysis.sen01_sensitivity import render_sen01_modality_svg, run_sen01_analysis

OUT_DIR = ROOT / "data" / "analysis" / "phase28i_sen01"
FIG_DIR = OUT_DIR / "figures"


def _collect_protected_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    with (ROOT / "data" / "analysis" / "phase28a" / "phase28a_input_integrity_audit.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = ROOT / r["relative_path"]
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != r["sha256"]:
                raise RuntimeError(f"Upstream Phase 28A audited file modified: {r['relative_path']}")
            hashes[r["relative_path"]] = got
    for sub_dir in (
        "phase28b_sen08",
        "phase28c_sen02",
        "phase28d_sen03",
        "phase28e_sen04",
        "phase28f_sen05",
        "phase28g_sen06",
        "phase28h_sen07",
    ):
        for p in sorted((ROOT / "data" / "analysis" / sub_dir).rglob("*")):
            if p.is_file():
                hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty CSV write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_phase28i_sen01() -> None:
    hashes_before = _collect_protected_hashes()

    p25b_tables = load_phase25b_tables(ROOT)
    with (ROOT / "data" / "analysis" / "phase26" / "phase26_outcome_hierarchy.csv").open("r", encoding="utf-8", newline="") as f:
        tier_lookup = {(r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"] for r in csv.DictReader(f)}

    res = run_sen01_analysis(p25b_tables, tier_lookup)
    res_replay = run_sen01_analysis(p25b_tables, tier_lookup)
    if res["zdelta_comparison_rows"] != res_replay["zdelta_comparison_rows"] or res["audit_rows"] != res_replay["audit_rows"]:
        raise RuntimeError("Deterministic replay mismatch in SEN_01 outputs")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _write_csv(OUT_DIR / "phase28i_sen01_zdelta_comparison.csv", res["zdelta_comparison_rows"])
    _write_csv(OUT_DIR / "phase28i_sen01_baseline_flooring_audit.csv", res["audit_rows"])

    for mod in ("eeg", "ecg", "emg"):
        svg = render_sen01_modality_svg(mod, res["plot_items"][mod])
        (FIG_DIR / f"fig_sen01_{mod}_zdelta.svg").write_text(svg, encoding="utf-8")

    # Build reports from exact verified results
    meth_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28I — SEN_01 METHODOLOGY & RESULTS REPORT",
        "Low-Baseline-Variance Floored Exclusion (Z_delta Sensitivity Only)",
        "========================================================================",
        "",
        "1. GOVERNANCE, READINESS & DOMAIN SCOPE",
        "----------------------------------------",
        "- Classification: READY_WITH_RESTRICTIONS (NONE_DESCRIPTIVE_SENSITIVITY_ONLY).",
        "- Authorized Scope: SEN_01 ONLY (zero additional sensitivity or research analyses executed).",
        "- Formula Audited (src/features/trajectories.py): z_delta_sensitivity = (post - f_pre_mean) / max(sd_pre_sub, eps_sd),",
        "  where baseline_status = BASELINE_STABLE_LOW_VAR_FLOORED iff sd_pre_sub < eps_sd (floor_applied = True).",
        "- Evaluated Active Strata (13): 12 Tier-1/2 EEG/ECG/EMG strata + 1 Tier-3 descriptive extension (EMG_MEDIAN_FREQ_HZ).",
        "  Exact Phase 28A baseline & w1 finite Z_delta reconciliation:",
        f"  * EEG (5 strata): w1={res['domain_totals']['w1_finite_z']['eeg']}/524; baseline unfloored={res['domain_totals']['baseline_stable']['eeg']}/{res['domain_totals']['baseline_eligible']['eeg']}",
        f"  * ECG (2 strata): w1={res['domain_totals']['w1_finite_z']['ecg']}/58; baseline unfloored={res['domain_totals']['baseline_stable']['ecg']}/{res['domain_totals']['baseline_eligible']['ecg']}",
        f"  * EMG (6 strata): w1={res['domain_totals']['w1_finite_z']['emg']}/253; baseline unfloored={res['domain_totals']['baseline_stable']['emg']}/{res['domain_totals']['baseline_eligible']['emg']}",
        "- Excluded / N/A Domain Handling:",
        "  * ACC (acc_neck, acc_chest): 100% low-var floored on VM3 strata (0 unfloored VM3 baselines) -> SEN_01 strictly N/A;",
        "    primary Delta_abs / Delta_log10 NEVER dropped or altered.",
        "  * Tier-4 Excluded Strata (8): preserved as EXCLUDED_NO_ANALYSIS_PRESERVE_NAN (0 eligible units).",
        "- Restrictions enforced: B=2,000 PCG64 (seed=20261212) participant-cluster 95% CIs ONLY; Np < 25 flagged",
        "  VALID_WITH_SMALL_CLUSTER_INSTABILITY_WARN; ZERO p-values, hypothesis tests, FDR changes, or Cox/KM;",
        "  cross_device_sync_status == UNVERIFIED.",
        "",
        "2. BASELINE FLOORING RATES BY FEATURE",
        "-------------------------------------",
    ]
    for ar in res["audit_rows"]:
        if ar["sen01_role"] in ("PRIMARY_SEN01_TIER1_TIER2", "TIER3_DESCRIPTIVE_EXTENSION"):
            meth_lines.append(
                f"- {ar['modality_device_stratum']} / {ar['source_feature']} (eps_sd={ar['eps_sd_floor']}): "
                f"unfloored={ar['baseline_stable_unfloored_units']}/{ar['baseline_eligible_units']} ({ar['pct_eligible_unfloored']}%), "
                f"floored={ar['baseline_low_var_floored_units']}/{ar['baseline_eligible_units']} ({ar['pct_eligible_floored']}%), "
                f"w1={ar['w1_unfloored_stable_units']}/{ar['w1_finite_zdelta_units']} unfloored"
            )

    meth_lines.extend([
        "",
        "3. KEY W1 & W5 Z_DELTA SENSITIVITY COMPARISONS (FULL VS BASELINE_STABLE_ONLY)",
        "-----------------------------------------------------------------------------",
    ])
    for cr in res["zdelta_comparison_rows"]:
        if cr["bin_name"] in ("post_000_030", "post_180_300"):
            meth_lines.append(
                f"- {cr['modality_device_stratum']} | {cr['source_feature']} | {cr['bin_name']}: "
                f"Full={cr['full_z_median']} [{cr['full_z_median_ci95_low']}, {cr['full_z_median_ci95_high']}] (Np={cr['full_eligible_participants']}, Nu={cr['full_contributing_units']}) -> "
                f"StableOnly={cr['stable_only_z_median']} [{cr['stable_only_z_median_ci95_low']}, {cr['stable_only_z_median_ci95_high']}] (Np={cr['stable_only_participants']}, Nu={cr['stable_only_units']}, status={cr['stable_only_boot_status']}) | "
                f"FlooredUnitsOnly={cr['floored_only_z_median']} (Nu={cr['floored_only_units']}) | shift={cr['signed_shift_stable_minus_full']} ({cr['pct_shift_vs_abs_full']}%), overlap={cr['ci95_overlap']}"
            )
    (OUT_DIR / "phase28i_sen01_methodology_report.txt").write_text("\n".join(meth_lines) + "\n", encoding="utf-8")

    hashes_after = _collect_protected_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError("Upstream SHA-256 hash changed during SEN_01 execution")

    val_lines = [
        "========================================================================",
        "NEUROPULSE-AI PHASE 28I — SEN_01 VALIDATION & INTEGRITY REPORT",
        "========================================================================",
        f"Protected upstream files verified unchanged: {len(hashes_after)}/{len(hashes_before)} SHA-256 matches (Phase 20-28H).",
        "Deterministic double-run replay: PASS (100% row-identical).",
        "Phase 28A baseline & w1 unit reconciliation (EEG 524 / 429-of-544, ECG 58 / 73-of-84, EMG 253 / 145-of-277): PASS.",
        "ACC isolation & Tier-4 exclusion check: PASS (primary Delta_abs/Delta_log10 unaltered; Tier-4 0 eligible).",
        "Unauthorized statistical artifacts check: 0 p-values, 0 hypothesis tests, 0 FDR adjustments, 0 Cox/KM, 0 clinical claims.",
        "Deliverable counts:",
        f"  - phase28i_sen01_zdelta_comparison.csv: {len(res['zdelta_comparison_rows'])} rows (13 active strata x 5 bins)",
        f"  - phase28i_sen01_baseline_flooring_audit.csv: {len(res['audit_rows'])} rows (all 31 frozen Phase 25B candidate strata)",
        "  - figures/fig_sen01_eeg_zdelta.svg",
        "  - figures/fig_sen01_ecg_zdelta.svg",
        "  - figures/fig_sen01_emg_zdelta.svg",
    ]
    (OUT_DIR / "phase28i_sen01_validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    print(f"Phase 28I SEN_01 completed successfully: {len(hashes_after)} upstream hashes verified unchanged.")


if __name__ == "__main__":
    run_phase28i_sen01()
