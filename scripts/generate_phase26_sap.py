"""Phase 26 — Statistical Analysis Plan (SAP) Generator (Planning Only, Zero Hypothesis Testing).

Audits Phase 25A & Phase 25B read-only artifacts to construct and validate all 12 SAP
deliverables under `data/analysis/phase26/`. Never executes inferential hypothesis tests,
never computes final p-values, never trains ML models, and never alters Phase 25A/25B data.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

P25A_META = ROOT / "data" / "metadata"
P25B_DIR = ROOT / "data" / "features" / "phase25b"
OUT_DIR = ROOT / "data" / "analysis" / "phase26"

PHASE25B_CSVS = (
    "phase25b_baseline_values.csv",
    "phase25b_trajectory_delta.csv",
    "phase25b_trajectory_slopes.csv",
    "phase25b_time_to_baseline.csv",
    "phase25b_event_trajectory_summary.csv",
    "phase25b_feature_summary.csv",
    "phase25b_participant_summary.csv",
    "phase25b_accounting_audit.csv",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def audit_phase26_inputs() -> dict[str, Any]:
    """Read-only input verification of all Phase 25A/25B CSVs & exact empirical denominators."""
    for fn in PHASE25B_CSVS:
        if not (P25B_DIR / fn).is_file():
            raise RuntimeError(f"Missing Phase 25B input: {fn}")

    hashes_before = {fn: _sha256(P25B_DIR / fn) for fn in PHASE25B_CSVS}

    with (P25B_DIR / "phase25b_participant_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ps = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_event_trajectory_summary.csv").open("r", encoding="utf-8", newline="") as f:
        ev = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_accounting_audit.csv").open("r", encoding="utf-8", newline="") as f:
        audit = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_baseline_values.csv").open("r", encoding="utf-8", newline="") as f:
        bl = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_trajectory_slopes.csv").open("r", encoding="utf-8", newline="") as f:
        sl = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_time_to_baseline.csv").open("r", encoding="utf-8", newline="") as f:
        tb = list(csv.DictReader(f))
    with (P25B_DIR / "phase25b_trajectory_delta.csv").open("r", encoding="utf-8", newline="") as f:
        dl = list(csv.DictReader(f))

    assert len(ps) == 37 and len(ev) == 55 and len(audit) == 31
    assert len(bl) == 2369 and len(sl) == 2369 and len(tb) == 2369 and len(dl) == 11845

    cluster_sizes = Counter(int(r["event_count"]) for r in ps)
    multi_ev_pids = [(r["participant_id"], int(r["event_count"])) for r in ps if int(r["event_count"]) > 1]

    # Exact floored baseline counts per stratum (crucial for sensitivity planning)
    floored_by_stratum: dict[tuple[str, str], tuple[int, int]] = {}
    by_sk_bl: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bl:
        if r["baseline_eligible"] == "True":
            by_sk_bl[(r["modality_device_stratum"], r["source_feature"])].append(r)
    for sk, rows in by_sk_bl.items():
        n_ok = len(rows)
        n_non_floor = sum(1 for r in rows if r["baseline_status"] == "BASELINE_STABLE")
        floored_by_stratum[sk] = (n_ok, n_non_floor)

    # Exact per-stratum cluster availability (>=2 eligible events in same participant)
    multi_cluster_by_stratum: dict[tuple[str, str], tuple[int, int]] = {}
    for sk, rows in by_sk_bl.items():
        pe: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            pe[r["participant_id"]].add(r["event_id"])
        multi_cluster_by_stratum[sk] = (len(pe), sum(1 for s in pe.values() if len(s) >= 2))

    # Binwise availability for key primary features
    bin_avail: dict[tuple[str, str, str], int] = Counter()
    for r in dl:
        if r["delta_eligibility_status"] == "ELIGIBLE":
            bin_avail[(r["modality_device_stratum"], r["source_feature"], r["bin_name"])] += 1

    pkg_avail = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("numpy", "scipy", "statsmodels", "lifelines", "sklearn")
    }

    return {
        "hashes_before": hashes_before,
        "ps": ps,
        "ev": ev,
        "audit": audit,
        "cluster_sizes": cluster_sizes,
        "multi_ev_pids": multi_ev_pids,
        "floored_by_stratum": floored_by_stratum,
        "multi_cluster_by_stratum": multi_cluster_by_stratum,
        "bin_avail": bin_avail,
        "pkg_avail": pkg_avail,
    }


def generate_phase26_sap() -> None:
    info = audit_phase26_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = info["audit"]
    pkg_avail = info["pkg_avail"]

    # 1. phase26_research_questions.csv
    rq_rows = [
        {
            "rq_id": "RQ1",
            "research_question": "How do eligible physiological features change across the 5 postictal bins [0-30, 30-60, 60-120, 120-180, 180-300 s] relative to event-specific pre_60s baselines?",
            "scientific_rationale": "Quantifies direction, magnitude, and temporal profile of within-event physiological perturbation following FBTCS without pooling uncalibrated or unsynchronized modalities.",
            "designation": "Primary (Exploratory Cohort Characterization)",
            "outcome_variable": "TRAJ_DELTA_PREICTAL_BASELINE (Delta_abs or Delta_log10; floored Z_delta sensitivity)",
            "analysis_unit": "Event (single-device modalities) and Event-Channel-Feature (EEG 2-ch) clustered within Participant (N_p<=37)",
            "predictor_or_explanatory_variable": "Discrete postictal time bin w_k (5 levels, categorical/midpoint t_k); analyzed separately per modality/device stratum",
            "statistical_method": "Participant-clustered medians/IQR, participant-level aggregated one-sample Wilcoxon signed-rank / percentile cluster bootstrap CIs (B=2000 over N_p clusters), plus intercept + bin fixed-effects GEE/cluster-robust sensitivity",
            "required_assumptions": "Exchangeable within-subject deviations given bin; MAR missingness conditional on observed QC/noise covariates; pre_60s baseline stability",
            "missing_data_handling": "Complete-observation per bin without interpolation/LOCF/padding; missing reasons stratified (truncation vs artifact vs low-SNR floor); early-ECG informative missingness sensitivity check",
            "multiplicity_correction": "Benjamini-Hochberg FDR (q=0.05) strictly within prespecified Primary Modality-Bin family (Family A); secondary/exploratory descriptors reported unadjusted with CIs",
            "interpretation_limitations": "Preictal 60 s may reflect peri-ictal arousal/sleep rather than clinical resting wakefulness; exploratory only (N<=37); delta != clinical deficit",
        },
        {
            "rq_id": "RQ2",
            "research_question": "How much trajectory variability exists between events from the same participant vs between distinct participants?",
            "scientific_rationale": "28/55 events occur in 10 repeated-event participants (sub-115=6, sub-116=5, sub-121=3); quantifying within- vs between-participant variance is mandatory before generalizing event summaries.",
            "designation": "Primary Methodological / Secondary Trajectory Variance",
            "outcome_variable": "TRAJ_DELTA_PREICTAL_BASELINE (early post_000_030, late post_180_300) and TRAJ_POSTICTAL_SLOPE",
            "analysis_unit": "Repeated Event clustered within Multi-Event Participants (N_multi=9-10 clusters; singleton N_1=27 excluded from within-subject variance)",
            "predictor_or_explanatory_variable": "Participant random grouping factor (`participant_id` strictly as grouping factor, never predictor)",
            "statistical_method": "Descriptive within-cluster MAD/IQR vs between-cluster IQR; variance-component random-intercept decomposition (only where N_multi>=9 & N_p>=28: EEG, EMG primary, Neck/Chest ACC, ECG HR/RR); omitted where N_multi<=3 (EMG_MEDIAN_FREQ, ACC_VM2)",
            "required_assumptions": "Approximately balanced within-cluster variance across clusters of size 2-6; cautious interpretation given 73% singleton clusters (27/37)",
            "missing_data_handling": "Only participants with >=2 eligible baseline/trajectory events contribute to empirical within-participant dispersion; singletons contribute solely to overall participant-mean estimates",
            "multiplicity_correction": "None (descriptive variance-component / ICC estimation with participant-cluster bootstrap CIs)",
            "interpretation_limitations": "Only 10/37 participants have >1 event (with sub-115 & sub-116 providing 11/28 repeated events); ICC CIs are inherently wide and unstable.",
        },
        {
            "rq_id": "RQ3",
            "research_question": "How frequently do postictal trajectories exhibit monotonic, gradual, rapid, flat/ceiling, or non-monotonic rebound patterns?",
            "scientific_rationale": "Linear slopes attenuate biphasic dynamics (e.g. postictal EEG suppression -> delta surge -> decline); empirical shape classification prevents misreading zero/small slopes.",
            "designation": "Secondary (Exploratory Trajectory Shape Characterization)",
            "outcome_variable": "TRAJ_POSTICTAL_SLOPE (/min), Spearman rank rho, and discrete shape pattern over observed >=3-bin trajectories (N=1,193 units)",
            "analysis_unit": "Event-Channel-Feature unit clustered within Participant (separate from N=1,135 5-bin subset)",
            "predictor_or_explanatory_variable": "Joint distribution of (slope sign, |rho|, sign reversals across adjacent observed bins, zero-variance ceiling/floor)",
            "statistical_method": "Descriptive counts & participant-cluster proportions with exact distinction: (1) MONOTONIC_TREND (|rho|>=0.50), (2) NON_MONOTONIC_REBOUND (finite rho, |rho|<0.50 or interior extremum), (3) FLAT_FLOOR_OR_CEILING (std==0, NaN rho, e.g. ACC immobility=1.0 or ENMO=0.0), (4) INSUFFICIENT_SPAN (<120 s)",
            "required_assumptions": "No forced Gaussianity or linearity; exact preservation of unequal bin spacing via midpoints [15, 45, 90, 150, 240] s",
            "missing_data_handling": "Evaluated strictly on >=3 observed bins spanning >=120 s (zero extrapolation on 1s/10s/49s runs; no middle-bin imputation)",
            "multiplicity_correction": "Descriptive proportions & participant-cluster bootstrap 95% CIs only (no formal hypothesis test across arbitrary shape labels)",
            "interpretation_limitations": "Coarse 5-bin sampling blurs rapid sub-30s dynamics; floor/ceiling bounds on ACC_IMMOBILITY_FRACTION (100% rho=NaN) mimic non-monotonic flags unless explicitly separated.",
        },
        {
            "rq_id": "RQ4",
            "research_question": "What proportion of eligible combinations demonstrate confirmed statistical return vs right-censored non-return, and how do truncation and missingness affect estimates?",
            "scientific_rationale": "Evaluates empirical feasibility and administrative censoring burden of discrete >=2-adjacent-bin tolerance crossings before any clinical survival claims.",
            "designation": "Exploratory Descriptive (Censored Statistical Envelope Return)",
            "outcome_variable": "TRAJ_TIME_TO_BASELINE_CENSORED (binary confirmation indicator, first-return midpoint in {15, 45, 90, 150 s}, and right-censoring category among 1,289 baseline-eligible units)",
            "analysis_unit": "Event-Channel-Feature unit clustered within Participant (`746` confirmed + `543` right-censored = `1,289` exact partition); reported alongside participant-level summaries",
            "predictor_or_explanatory_variable": "Time bin / right-censoring mechanism (`OBSERVED_NO_RETURN_300S` vs `TRUNCATED_LT_300S` vs `INCOMPLETE_BINS_300S`)",
            "statistical_method": "Strictly descriptive cumulative discrete return tables & censoring-stratified counts with participant-cluster bootstrap CIs; conventional continuous-time Cox/KM EXPLICITLY DECLINED due to 4 discrete event points, 300 s administrative truncation, clustering, and informative modality missingness",
            "required_assumptions": "Statistical tolerance max(1.5*IQR_pre_sub, eps_floor) is purely a signal-processing convention; never bridge missing bins; never confirm lone terminal bin",
            "missing_data_handling": "Explicit separation of incomplete observation (truncated/masked bins) from observed non-return (all 5 bins outside tolerance); no administrative return assumption",
            "multiplicity_correction": "None (strictly descriptive exploratory tables; zero confirmatory survival p-values)",
            "interpretation_limitations": "CRITICAL: Statistical envelope return != clinical recovery, neurological awakening, or absence of postictal risk; coarse 4-point censoring & EEG dual-channel discordance (25/55 events) prevent clinical survival inference.",
        },
        {
            "rq_id": "RQ5",
            "research_question": "How do independently analyzed EEG, ECG, EMG, neck ACC, and chest ACC trajectories differ in completeness, perturbation stability, slope prevalence, and censoring?",
            "scientific_rationale": "Compares standalone measurement reliability, coverage attrition, and within-modality postictal dynamics across separate wearable sensors without assuming cross-device clock alignment.",
            "designation": "Secondary (Independent Cross-Modality Descriptive Comparison)",
            "outcome_variable": "Modality-specific distributions of baseline eligibility, post_000_030 vs post_180_300 deviations, valid slope prevalence, and censoring proportions",
            "analysis_unit": "Separate per-stratum summaries across N_p independent participants per modality (EEG=37, EMG=34, Neck-ACC=36/33, Chest-ACC=33/32, ECG=28; GYR excluded)",
            "predictor_or_explanatory_variable": "Modality / device stratum analyzed completely independently (NO paired within-window cross-device correlation or lag alignment)",
            "statistical_method": "Side-by-side descriptive summary tables with modality-specific participant-cluster bootstrap CIs & missingness decomposition; no omnibus cross-modality p-values mixing non-overlapping N_p",
            "required_assumptions": "Strict device independence (cross_device_sync_status == UNVERIFIED); neck ACC != chest ACC; VM2 != VM3; GYR uncalibrated",
            "missing_data_handling": "Explicit denominator tracking per stratum (`baseline_eligible_participants`, `baseline_eligible_units`); partial modalities never imputed to N=37",
            "multiplicity_correction": "Descriptive side-by-side comparison only (no pooled cross-modality hypothesis tests)",
            "interpretation_limitations": "Modality sample sizes differ non-randomly (ECG N_p=28 vs EEG N_p=37) due to absent ECG/MOV runs and early tachycardia/EMG artifact loss; synchronization unverified prohibits cross-device temporal fusion.",
        },
    ]
    _write_csv(OUT_DIR / "phase26_research_questions.csv", rq_rows)

    # 2. phase26_outcome_hierarchy.csv (all 31 candidate strata mapped cleanly)
    hier_rows: list[dict[str, Any]] = []
    for ar in audit:
        mod = ar["modality_device_stratum"]
        fid = ar["source_feature"]
        n_ok, n_nonfl = info["floored_by_stratum"].get((mod, fid), (0, 0))
        n_p, n_multi = info["multi_cluster_by_stratum"].get((mod, fid), (0, 0))
        bl_el_ev = int(ar["unique_events_baseline_eligible"])
        if bl_el_ev == 0:
            tier = "TIER_4_EXCLUDED_INELIGIBLE"
            study_role = "EXCLUDED_BY_PHASE25A_FROZEN_SPEC"
            allow_stat = "NO_ANALYSIS_PRESERVE_NAN"
        elif fid in ("EEG_REL_DELTA", "EEG_SPECTRAL_ENTROPY", "ECG_MEAN_MEDIAN_HR", "EMG_RMS_AMP_UV", "EMG_ZCR_HZ", "ACC_HP_DYN_VAR_G2", "ACC_VM_MEAN_STD_G", "ACC_DYNAMIC_ENMO_G"):
            tier = "TIER_1_PRIMARY_EXPLORATORY"
            study_role = "PRIMARY_WITHIN_MODALITY_TRAJECTORY"
            allow_stat = "PRESPECIFIED_EXPLORATORY_CLUSTER_INFERENCE"
        elif fid in ("EEG_REL_THETA", "EEG_REL_ALPHA", "EEG_REL_BETA", "ECG_RR_MEAN_STD", "EMG_MEDIAN_ABS_UV", "EMG_IEMG_RATE_UV_S", "EMG_WAVEFORM_LENGTH_RATE", "ACC_IMMOBILITY_FRACTION"):
            tier = "TIER_2_SECONDARY_EXPLORATORY"
            study_role = "SECONDARY_DESCRIPTIVE_AND_CONTEXT"
            allow_stat = "DESCRIPTIVE_WITH_CLUSTER_UNCERTAINTY"
        else:
            # EMG_MEDIAN_FREQ_HZ (22 ev, 19 pids), ACC_VM2_MEAN_STD_G (5 ev / 3 ev, 4/2 pids)
            tier = "TIER_3_SPARSE_DESCRIPTIVE_ONLY"
            study_role = "DEGRADED_OR_SPARSE_SUBSET_DESCRIPTIVE_ONLY"
            allow_stat = "DESCRIPTIVE_ONLY_NO_INFERENCE"

        hier_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "study_role": study_role,
            "baseline_eligible_events": bl_el_ev,
            "baseline_eligible_participants": n_p,
            "multi_event_eligible_participants": n_multi,
            "baseline_eligible_units": int(ar["eligible_event_channel_feature_combinations"]),
            "non_floored_baseline_units": n_nonfl,
            "low_var_floored_units": n_ok - n_nonfl,
            "valid_slope_units": int(ar["valid_slopes_units"]),
            "confirmed_return_units": int(ar["confirmed_returns_units"]),
            "permitted_statistical_scope": allow_stat,
            "traj_delta_role": "Excluded" if bl_el_ev == 0 else tier,
            "traj_slope_role": "Excluded" if bl_el_ev == 0 else ("Floor/Ceiling Warn (Immob/ENMO)" if fid in ("ACC_IMMOBILITY_FRACTION", "ACC_DYNAMIC_ENMO_G") else "Secondary Descriptor"),
            "traj_return_role": "Excluded" if bl_el_ev == 0 else "Strict Exploratory Descriptive Censored Summary Only",
        })
    _write_csv(OUT_DIR / "phase26_outcome_hierarchy.csv", hier_rows)

    # 3. phase26_hypothesis_register.csv (Registered prespecified exploratory + descriptive hypotheses; ZERO executed!)
    hyp_rows = [
        ("H_RQ1_EEG_01", "RQ1", "eeg", "EEG_REL_DELTA;EEG_SPECTRAL_ENTROPY", "TRAJ_DELTA_PREICTAL_BASELINE (bins w1..w5 vs 0)", "Participant-clustered event-channel units (N_p=37, N_u=108)", "Participant-level summary + cluster bootstrap CI + cluster-robust bin contrasts", "Family_A1_EEG_Primary", "Median Delta_abs & cluster-weighted mean Delta_abs + 95% cluster-boot CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ1_ECG_01", "RQ1", "ecg", "ECG_MEAN_MEDIAN_HR", "TRAJ_DELTA_PREICTAL_BASELINE (bins w1..w5 vs 0)", "Participant-clustered events (N_p=28, N_e=42)", "Participant-level summary + cluster bootstrap CI (MAR early-bin caution)", "Family_A2_ECG_Primary", "Median Delta_abs (bpm) + 95% cluster-boot CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ1_EMG_01", "RQ1", "emg", "EMG_RMS_AMP_UV;EMG_ZCR_HZ", "TRAJ_DELTA_PREICTAL_BASELINE (bins w1..w5 vs 0)", "Participant-clustered events (N_p=34, N_e=51)", "Participant-level summary + cluster bootstrap CI", "Family_A3_EMG_Primary", "Median Delta_log10 / geometric fold-ratio (RMS) & Delta_abs (ZCR) + 95% CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ1_ACCN_01", "RQ1", "acc_neck", "ACC_HP_DYN_VAR_G2;ACC_VM_MEAN_STD_G;ACC_DYNAMIC_ENMO_G", "TRAJ_DELTA_PREICTAL_BASELINE (bins w1..w5 vs 0)", "Participant-clustered events (N_p=36/33, N_e=52/47)", "Participant-level summary + cluster bootstrap CI (Z_delta sensitivity NOT applicable on 100% floored ACC)", "Family_A4_ACC_Neck_Primary", "Median Delta_log10 / Delta_abs + 95% cluster-boot CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ1_ACCC_01", "RQ1", "acc_chest", "ACC_HP_DYN_VAR_G2;ACC_VM_MEAN_STD_G;ACC_DYNAMIC_ENMO_G", "TRAJ_DELTA_PREICTAL_BASELINE (bins w1..w5 vs 0)", "Participant-clustered events (N_p=33/32, N_e=48/45)", "Participant-level summary + cluster bootstrap CI (never pooled with neck)", "Family_A5_ACC_Chest_Primary", "Median Delta_log10 / Delta_abs + 95% cluster-boot CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ2_VAR_01", "RQ2", "eeg;ecg;emg;acc_neck;acc_chest", "All Tier-1 Primary Features", "Within-participant vs between-participant variance (ICC) of Delta(w1), Delta(w5), Slope", "Multi-event participants (N_multi=9-10) vs singleton/between-subject (N_p=28-37)", "Random-intercept variance decomposition + empirical within-vs-between MAD/IQR", "Exploratory_Variance_Unadjusted", "Empirical ICC & within/between IQR ratio + cluster-boot CI (cautious: 73% singletons)", "EXPLORATORY_ESTIMATION", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ3_SHP_01", "RQ3", "eeg;ecg;emg;acc_neck;acc_chest", "All 23 Active Strata", "TRAJ_POSTICTAL_SLOPE & empirical shape categories (Monotonic, Non-monotonic, Flat floor/ceiling)", "Observed >=3-bin trajectories (N=1,193 units) vs 5-bin trajectories (N=1,135)", "Descriptive distribution + participant-cluster slope sign tests on Tier-1 slopes", "Family_B_Primary_Slopes", "Median slope (/min), IQR, Spearman rho strata, % non-monotonic & 95% cluster CI", "PRESPECIFIED_EXPLORATORY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ4_RET_01", "RQ4", "eeg;ecg;emg;acc_neck;acc_chest", "All 23 Active Strata", "TRAJ_TIME_TO_BASELINE_CENSORED (confirmed % vs 4 censored subcategories)", "Baseline-eligible units (N=1,289) & participant summaries (Cox/KM declined)", "Descriptive censored tables stratified by truncation & EEG dual-channel concordance", "Descriptive_Censored_No_Tests", "Proportion confirmed return, proportion truncated/non-return, median discrete bin time", "DESCRIPTIVE_ONLY", "REGISTERED_NOT_EXECUTED"),
        ("H_RQ5_MOD_01", "RQ5", "eeg vs ecg vs emg vs acc_neck vs acc_chest", "Tier-1 Modality Representatives", "Coverage attrition, early-vs-late delta magnitude, slope monotonicity, censoring burden", "Independent per-modality participant cohorts (UNVERIFIED sync; zero paired window tests)", "Descriptive cross-modality comparison table with separate N_p denominators", "Descriptive_No_CrossModal_Tests", "Side-by-side completeness %, slope direction, censoring %, and 95% cluster CIs", "DESCRIPTIVE_ONLY", "REGISTERED_NOT_EXECUTED"),
    ]
    hyp_dicts = [
        {
            "hypothesis_id": h[0], "rq_id": h[1], "modality_device_stratum": h[2], "source_features": h[3],
            "outcome_descriptor": h[4], "analysis_unit": h[5], "statistical_method": h[6],
            "multiplicity_family": h[7], "effect_size_metric": h[8], "classification": h[9], "execution_status": h[10],
        }
        for h in hyp_rows
    ]
    _write_csv(OUT_DIR / "phase26_hypothesis_register.csv", hyp_dicts)

    # 4. phase26_statistical_methods_assessment.csv
    np_v = pkg_avail["numpy"]
    sp_v = pkg_avail["scipy"]
    sm_v = pkg_avail["statsmodels"]
    ll_v = pkg_avail["lifelines"]
    meth_rows = [
        ("A. Descriptive", "Median, IQR, Range & Empirical Quantiles", "All 23 active strata & participant summaries", "No parametric minimum; reliable quantiles down to N_p>=10", "Non-parametric only; ordered observations", "Cannot ignore unequal event weights unless collapsed to participant level first", f"numpy={np_v}", "RECOMMENDED_PRIMARY_DESCRIPTIVE", "Mandatory foundation across all 5 RQs and both event and participant levels"),
        ("A. Descriptive", "Mean, SD & Trajectory Distribution Plots", "Symmetric / approximately continuous metrics (HR, spectral ratios, Delta_log10)", "N_p>=20 for stable SD", "Finite moments; skewed amplitude plotted on log10 scale", "Raw EMG/ACC amplitudes heavily right-skewed -> log10 scale required", f"numpy={np_v}", "RECOMMENDED_COMPANION_ONLY", "Always pair alongside medians/IQRs; never replace quantile robustness"),
        ("B. Repeated-Measures", "Complex Linear / Generalized Mixed-Effects Models (Random Slopes + Unstructured Cov)", "Multi-bin trajectories across 5 bins", "Typically requires >=25-30 clusters WITH multiple events each (>=2-6 per cluster)", "Normality of random effects & residuals; MCAR/MAR missingness; identifiable G-matrix", "VIOLATED/CONSTRAINED: 27/37 (73%) clusters are singletons (k=1); only 10 clusters have >=2 events, causing singular/unstable random-slope matrices", f"statsmodels={sm_v}, scipy={sp_v}", "NOT_RECOMMENDED_OVERPARAMETERIZED", "Retain simple random-intercept variance decomposition ONLY on Tier-1 features with N_multi>=9"),
        ("B. Repeated-Measures", "Simple Random-Intercept Variance Decomposition (Event within Participant)", "RQ2 within- vs between-participant variance on EEG, EMG primary, Neck/Chest ACC, ECG HR", "Requires N_p>=25 and N_multi>=7 repeated clusters", "Compound symmetry within participant; variance estimated strictly across N_multi clusters for within-subject term", "Small repeat count (10 clusters; sub-115=6 & sub-116=5 dominate); partial modalities drop to N_multi=1-3", f"numpy={np_v}", "FEASIBLE_EXPLORATORY_TIER1_ONLY", "Prohibited on EMG_MEDIAN_FREQ_HZ (N_multi=3) & ACC_VM2 (N_multi=1); report exact cluster counts"),
        ("B. Repeated-Measures", "Participant-Level Collapsed Summary (Mean/Median per Subject) + Nonparametric Signed-Rank / Friedman-Type", "Tier-1 features testing bin=0 departure or across-bin contrast", "N_p independent subjects (`37` EEG, `34` EMG, `28` ECG, `36/33` ACC)", "Exact independence once each participant contributes 1 aggregated trajectory", "Loses within-participant variance info unless paired with RQ2; Friedman drops incomplete 3-4 bin events", f"numpy={np_v}", "RECOMMENDED_PRIMARY_CLUSTER_SAFE", "Guarantees zero pseudoreplication by reducing cluster weights cleanly to 1/participant"),
        ("B. Repeated-Measures", "Participant-Cluster Bootstrap (B=2000, Resampling Participants with Replacement)", "Confidence intervals & uncertainty across all Tier-1/2 descriptors", "Resample N_p independent participants (never individual events or 5 bins!)", "Independent participant clusters; percentile / BCa intervals", "Percentile CI slightly anti-conservative when N_p < 25 (e.g. ECG N_p=28 marginal, EMG-MF N_p=19 unstable)", f"numpy={np_v}", "RECOMMENDED_PRIMARY_UNCERTAINTY", "Enforces exact participant-level clustering; warn instability whenever N_p < 25"),
        ("C. Trajectory Descriptors", "Frozen Phase 25B Theil-Sen Slopes + Spearman rho Shape Decomposition", "All 1,193 valid slopes across 23 active strata", "Already frozen in Phase 25B (>=3 bins spanning >=120 s)", "Exact discrete midpoints [15, 45, 90, 150, 240] s; no gap bridging", "Must distinguish std==0 floor/ceiling plateaus (ACC immobility/ENMO NaN rho) from true biphasic rebound", f"numpy={np_v}", "FROZEN_AUTHORITATIVE_USE_AS_IS", "Consume directly from phase25b_trajectory_slopes.csv without recalculation"),
        ("D. Statistical Return", "Conventional Continuous-Time Kaplan-Meier & Cox Proportional Hazards Regression", "TRAJ_TIME_TO_BASELINE_CENSORED (N=1,289)", "Continuous event times, i.i.d. subjects (or robust frailty across many events), non-informative censoring", "Continuous risk set; proportional hazards; independent censoring", "FOUR VIOLATIONS: (1) 4 discrete points {15,45,90,150 s}; (2) heavy 300 s administrative truncation; (3) clustering (73% singletons); (4) informative early artifact missingness (ECG)", f"lifelines={ll_v}", "DECLINED_NOT_DEFENSIBLE", "Explicitly prohibited per Phase 25A censoring audit; retain strictly descriptive censored tables"),
        ("D. Statistical Return", "Descriptive Right-Censored Proportions & Discrete Midpoint Tabulation", "All 1,289 baseline-eligible units (746 confirmed vs 543 right-censored)", "Exact partition across 5 return statuses", "Statistical envelope only; no clinical inference", "EEG dual-channel discordance (25/55 mixed events) requires channel-unit + event-level dual reporting", f"numpy={np_v}", "RECOMMENDED_DESCRIPTIVE_ONLY", "Separately reports observed 300s non-return vs truncated vs incomplete-bin censoring"),
        ("E. Sensitivity Suite", "Pre-Planned Sensitivity Stratifications (Floored Z_delta, Partial Final Bins, Complete 300s, K3 vs K2, Cluster Weighting)", "Tier-1 & Tier-2 trajectories", "Must preserve original Phase 25A definitions unchanged", "Subsetting must not change frozen primary definitions", "Excluding LOW_VAR_FLOORED leaves 0/55 ACC runs (must apply ONLY to Z_delta, NOT Delta_abs/Delta_log10!)", f"numpy={np_v}", "RECOMMENDED_MANDATORY_AUDIT", "8 pre-registered sensitivity checks isolating artifact, censoring, and flooring impacts"),
    ]
    meth_dicts = [
        {
            "method_category": m[0], "method_name": m[1], "applicability_scope": m[2],
            "sample_size_and_cluster_requirements": m[3], "key_assumptions": m[4],
            "violated_or_constrained_aspects": m[5], "package_availability_in_venv": m[6],
            "verdict": m[7], "rationale_and_fallback": m[8],
        }
        for m in meth_rows
    ]
    _write_csv(OUT_DIR / "phase26_statistical_methods_assessment.csv", meth_dicts)

    # 5. phase26_sensitivity_analysis_plan.csv
    sen_rows = [
        ("SEN_01", "Low-Baseline-Variance Floored Exclusion (Z_delta Sensitivity ONLY)", "Compare baseline_status == BASELINE_STABLE vs full (BASELINE_STABLE + BASELINE_STABLE_LOW_VAR_FLOORED)", "Z_delta sensitivity estimates ONLY on EEG, ECG, EMG", "Does NOT drop Delta_abs/Delta_log10 or ACC! Empirical check proved 100% of ACC_HP_DYN_VAR (52/52 neck, 48/48 chest) and ACC_VM/ENMO/Immob are floored because sleep baselines vary < eps_sd", "Quantify whether eps_sd floor dampens or stabilizes Z_delta magnitudes on EEG (95% non-floored Delta vs 63% Alpha) and EMG (53% RMS non-floored)"),
        ("SEN_02", "Exclude Partially Observed Final Bins (post_180_300 < 120.0 s)", "Compare all 5-bin trajectories (N=52 EEG) vs excluding 277s (sub-025), 297s (sub-116), 299s (sub-121) partial bin-5 runs", "All Tier-1/2 post_180_300 & 5-bin trajectories", "Strict Phase 25B right-censoring invariant: partial final bins retain valid [70%-99.2%] coverage in primary bins yet != complete 300 s", "Verify shift in bin-5 medians, slopes, and 5-bin proportions (e.g. EEG 52 -> 49)"),
        ("SEN_03", "Complete 300-Second Observation Cohort Only (`FULL_WINDOW_OBSERVED`)", "Restrict strictly to the <=49/55 events having complete 0-300 s physical observation (`complete_300s_observation == True`)", "All Tier-1/2 descriptors & censored return tables", "Eliminates all 6 administrative right-censored runs (1s, 10s, 49s, 277s, 297s, 299s)", "Assess sensitivity of median recovery trajectory and 300 s return % when conditioning on full 5-min recording survival"),
        ("SEN_04", "Include vs Exclude Severely Truncated Runs (< 120 s: 1s, 10s, 49s)", "Compare early bins (post_000_030 & post_030_060) with vs without sub-115/52 (1s), sub-125/37 (10s), sub-093/63 (49s)", "Early postictal bins w1-w2 (Delta & return)", "Slopes already exclude <120 s runs per Phase 25A; early bins retain observed portions without extrapolation", "Check whether early-stopping runs bias early bin estimates"),
        ("SEN_05", "Participant-Level Equal Weighting vs Event-Level Cluster-Weighted / Inverse-Weighting", "Compare 1-summary-per-participant (equal weight per N_p=37) vs unweighted event-unit estimates (where sub-115=6, sub-116=5, sub-121=3 hold 25.5% weight)", "All Tier-1/2 descriptors across RQ1-RQ5", "Addresses severe unequal cluster sizing (`27` size-1 vs `10` size-2..6 clusters)", "Detect whether multi-event subjects (sub-115, sub-116, sub-121) drive cohort-wide medians"),
        ("SEN_06", "Dual-Channel EEG Aggregation vs Channel-Specific Sensitivity", "Compare per-channel `event-channel-feature` summary vs intra-event average (only where montage subset matches) vs BTEleft/BTEright/CROSStop stratified", "EEG Spectral features (108-110/110 units across 55 events)", "Addresses 25/55 events on EEG_REL_DELTA showing discordant channel return across BTE vs CROSStop", "Quantify local electrode placement heterogeneity without erasing discordant channel behaviour"),
        ("SEN_07", "Accelerometry K3 Intact-3-Axis vs K3+K2 Degraded Axis Stratification", "Compare `ACC_HP_DYN_VAR_G2` restricted to K3_INTACT_3AXIS (`VM3`-capable: 47 neck, 45 chest) vs all K3+K2 (52 neck, 48 chest)", "Neck ACC and Chest ACC independently (NEVER pooled together or with VM2)", "Phase 24C/25A mandates keeping K2 degraded runs (5 neck, 3 chest) isolated from VM3", "Verify whether missing-axis K2 runs alter HPF dynamic variance trajectory summaries"),
        ("SEN_08", "Informative Artifact Missingness Sensitivity (ECG & EMG Median Freq)", "Compare full available bins (e.g. ECG 29/55 w1 -> 33/55 w5) vs balanced complete-5-bin ECG subset (N_e=20)", "ECG_MEAN_MEDIAN_HR, ECG_RR_MEAN_STD, EMG_MEDIAN_FREQ_HZ", "Early postictal ECG missingness (47-51%) is non-ignorable (associated with intense movement/tachycardia)", "Separate genuine physiological HR deceleration from survivor-selection artifact across bins"),
    ]
    sen_dicts = [
        {
            "sensitivity_id": s[0], "sensitivity_title": s[1], "definition": s[2],
            "target_features_and_outcomes": s[3], "methodological_rule": s[4], "diagnostic_purpose": s[5],
        }
        for s in sen_rows
    ]
    _write_csv(OUT_DIR / "phase26_sensitivity_analysis_plan.csv", sen_dicts)

    # 6. phase26_clustering_strategy.txt
    c_sizes = info["cluster_sizes"]
    (OUT_DIR / "phase26_clustering_strategy.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Participant Clustering & Repeated-Events Strategy",
            "==========================================================================",
            "",
            "1. Exact Empirical Clustering Structure (55 Events / 37 Participants)",
            "--------------------------------------------------------------------",
            "- Independent participant clusters: N_p = 37 (participant_id is ALWAYS the top-level cluster).",
            f"- Events per participant distribution: 1 event = {c_sizes[1]} participants (73.0%); 2 events = {c_sizes[2]}; 3 events = {c_sizes[3]}; 5 events = {c_sizes[5]}; 6 events = {c_sizes[6]}.",
            "- Multi-event contributors (10/37 subjects = 28/55 events = 50.9%): " + ", ".join(f"{pid}({cnt})" for pid, cnt in info["multi_ev_pids"]) + ".",
            "- Extreme leverage risk: 3 participants (sub-115=6, sub-116=5, sub-121=3) contribute 14/55 (25.5%) of all events.",
            "- Intra-event sub-clustering in EEG: Every EEG event contains 2 channel-units (BTEleft/BTEright/CROSStop -> 110 units across 55 events).",
            "- Intra-event time correlation: The 5 postictal bins within an event are repeated observations over time — NEVER independent.",
            "",
            "2. Prohibited Practices",
            "-----------------------",
            "- NEVER treat the 55 events or 2,369 channel-units as i.i.d. observations.",
            "- NEVER run ordinary event-level or row-level bootstrap (underestimates SEs by ignoring within-participant correlation).",
            "- NEVER use `participant_id` as a fixed-effect predictor in inferential or predictive models.",
            "- NEVER fit overparameterized multi-random-slope / unstructured GLMMs: with 73% singleton clusters (k=1) and partial modalities dropping to 19-28 clusters (and only 1-9 multi-event clusters), complex random-effects covariance matrices are statistically unidentifiable.",
            "",
            "3. Prespecified Clustering & Variance Plan",
            "------------------------------------------",
            "- Tier-1 Primary Estimation: Reduce repeated observations deterministically to 1 within-participant summary (participant median/mean across eligible events and intra-event channels) so N_p independent clusters carry equal unit weight (exact independence).",
            "- Uncertainty Quantification: Participant-Cluster Bootstrap (B = 2,000 resamples sampling N_p participants with replacement, retaining all events/channels/bins belonging to each sampled participant; fixed deterministic RNG seed). Flag small-cluster CI instability explicitly whenever N_p < 25.",
            "- RQ2 Within- vs Between-Participant Variance Assessment: Compute purely descriptive random-intercept variance decomposition & empirical within-cluster IQR vs between-cluster IQR strictly on modalities with >=7 multi-event eligible clusters (EEG N_multi=10, EMG primary N_multi=10, ECG HR/RR N_multi=9, Neck/Chest ACC N_multi=7-9). Explicitly prohibit variance-component modeling on EMG_MEDIAN_FREQ_HZ (N_multi=3) and ACC_VM2 (N_multi=1).",
            "- Sensitivity Check (SEN_05): Always compare participant-equal-weighted estimates against event-level cluster-weighted estimates to reveal whether sub-115/116/121 drive cohort medians.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 7. phase26_missingness_and_censoring_plan.txt
    ba = info["bin_avail"]
    (OUT_DIR / "phase26_missingness_and_censoring_plan.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Missingness & Right-Censoring Governance Plan",
            "======================================================================",
            "",
            "1. Observed Baseline & Modality Missingness Profile (Verified from Phase 25B)",
            "-----------------------------------------------------------------------------",
            "- Structural device/channel absence (per 55 events): ECG absent=4, EMG absent=4, Neck ACC absent=3, Chest ACC absent=6.",
            "- Frozen 4x15s preictal subepoch exclusions (`pre_60s` -> Phase 25B baseline): ECG HR/RR drops 46->42/55 (4 bradycardic <10-NN/SQI rejections); EMG Median Freq drops 31->22/55 (8 quiet <6 uV subepoch drops + 1 unstable).",
            "- Observed postictal bin eligibility counts (out of 55 events, or 110 EEG channel-units) for representative features:",
            "  * EEG_REL_DELTA (110 units): w1=" + str(ba[("eeg","EEG_REL_DELTA","post_000_030")]) + ", w2=" + str(ba[("eeg","EEG_REL_DELTA","post_030_060")]) + ", w3=" + str(ba[("eeg","EEG_REL_DELTA","post_060_120")]) + ", w4=" + str(ba[("eeg","EEG_REL_DELTA","post_120_180")]) + ", w5=" + str(ba[("eeg","EEG_REL_DELTA","post_180_300")]) + " (near-complete; dropout dominated by 6 right-censored runs).",
            "  * ECG_MEAN_MEDIAN_HR (55 units): w1=" + str(ba[("ecg","ECG_MEAN_MEDIAN_HR","post_000_030")]) + ", w2=" + str(ba[("ecg","ECG_MEAN_MEDIAN_HR","post_030_060")]) + ", w3=" + str(ba[("ecg","ECG_MEAN_MEDIAN_HR","post_060_120")]) + ", w4=" + str(ba[("ecg","ECG_MEAN_MEDIAN_HR","post_120_180")]) + ", w5=" + str(ba[("ecg","ECG_MEAN_MEDIAN_HR","post_180_300")]) + " (NON-RANDOM EARLY LOSS: early bins suffer ~47-51% missingness due to postictal movement/EMG/tachycardia QRS rejection vs 40% late!).",
            "  * EMG_RMS_AMP_UV (55 units): w1=" + str(ba[("emg","EMG_RMS_AMP_UV","post_000_030")]) + ", w2=" + str(ba[("emg","EMG_RMS_AMP_UV","post_030_060")]) + ", w3=" + str(ba[("emg","EMG_RMS_AMP_UV","post_060_120")]) + ", w4=" + str(ba[("emg","EMG_RMS_AMP_UV","post_120_180")]) + ", w5=" + str(ba[("emg","EMG_RMS_AMP_UV","post_180_300")]) + ".",
            "  * EMG_MEDIAN_FREQ_HZ (55 units): w1=" + str(ba[("emg","EMG_MEDIAN_FREQ_HZ","post_000_030")]) + ", w2=" + str(ba[("emg","EMG_MEDIAN_FREQ_HZ","post_030_060")]) + ", w3=" + str(ba[("emg","EMG_MEDIAN_FREQ_HZ","post_060_120")]) + ", w4=" + str(ba[("emg","EMG_MEDIAN_FREQ_HZ","post_120_180")]) + ", w5=" + str(ba[("emg","EMG_MEDIAN_FREQ_HZ","post_180_300")]) + " (heavy MNAR/floor exclusion when muscle tone falls below 6.0 uV thermal noise floor!).",
            "  * Neck ACC_HP_DYN_VAR_G2 (55 units): w1=" + str(ba[("acc_neck","ACC_HP_DYN_VAR_G2","post_000_030")]) + ", w2=" + str(ba[("acc_neck","ACC_HP_DYN_VAR_G2","post_030_060")]) + ", w3=" + str(ba[("acc_neck","ACC_HP_DYN_VAR_G2","post_060_120")]) + ", w4=" + str(ba[("acc_neck","ACC_HP_DYN_VAR_G2","post_120_180")]) + ", w5=" + str(ba[("acc_neck","ACC_HP_DYN_VAR_G2","post_180_300")]) + ".",
            "",
            "2. Missing-Data Mechanism & Governance Rules",
            "--------------------------------------------",
            "- Do NOT assume MCAR: Early ECG SQI loss and EMG <6.0 uV atonia floor exclusion are informative (state-dependent).",
            "- Strictly PROHIBITED: multiple imputation of missing waveform bins, LOCF, zero-padding, or smoothing across masked intervals.",
            "- Every bin estimate in RQ1 reports exact observed numerator & participant denominator (`n_events`, `n_participants`) alongside missing-reason counts.",
            "- Sensitivity SEN_08 compares available-case early ECG bins vs complete-5-bin ECG subset (N=20 events) to diagnose selection shift.",
            "",
            "3. Right-Censoring Governance (543 Right-Censored Units = Exact 4 Subcategories)",
            "------------------------------------------------------------------------------",
            "- Preserve Phase 25B mutual exclusivity among the 543 right-censored units:",
            "  1) `RIGHT_CENSORED_AT_300S_OBSERVED_NO_RETURN` (397 units): true observed non-return across all 5 complete/eligible bins to 300 s.",
            "  2) `RIGHT_CENSORED_TRUNCATED` (76 units): administrative/EDF-end truncation (1s, 10s, 49s, 277s, 297s, 299s) — incomplete observation.",
            "  3) `RIGHT_CENSORED_AT_300S_INCOMPLETE_BINS` (62 units): full 300 s window observed, yet >=1 bin masked/ineligible preventing adjacent-pair confirmation.",
            "  4) `RIGHT_CENSORED_NO_ELIGIBLE_POSTICTAL_BINS` (8 units): baseline stable, 0 postictal bins usable.",
            "- Partial-final-bin rule: `sub-025/run-04 (277 s)`, `sub-116/run-24 (297 s)`, and `sub-121/run-80 (299 s)` NEVER receive a `complete_300s` label and NEVER confirm return on a lone final bin.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 8. phase26_multiplicity_strategy.txt
    (OUT_DIR / "phase26_multiplicity_strategy.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Multiplicity & False Discovery Rate Strategy",
            "=====================================================================",
            "",
            "1. Why Confirmatory Study-Wide Alpha Control Is Not Warranted",
            "-------------------------------------------------------------",
            "- Across 23 active strata x 5 bins + slopes + returns (>160 potential comparisons) within only N<=37 independent participants (some N_p=19-28), study-wide Bonferroni or naive pooled FDR across unrelated modalities destroys sensitivity OR inflates false positives depending on family boundaries.",
            "- Moreover, Phase 26 designates this retrospective cohort strictly as an EXPLORATORY CHARACTERIZATION STUDY (no clinical hypothesis confirmation).",
            "",
            "2. Prespecified Hypothesis Families & Benjamini-Hochberg FDR Control (q = 0.05)",
            "-----------------------------------------------------------------------------",
            "- When formal exploratory hypothesis tests are computed in an approved Phase 27, multiplicity is controlled via Benjamini-Hochberg FDR (q = 0.05) WITHIN clearly separated modality families ONLY (never pooled across distinct modalities):",
            "  * Family A1 (EEG Primary Deviation, m <= 10): Delta(w_1..w_5) != 0 on `EEG_REL_DELTA` and `EEG_SPECTRAL_ENTROPY` (participant-level).",
            "  * Family A2 (ECG Primary Deviation, m <= 5): Delta(w_1..w_5) != 0 on `ECG_MEAN_MEDIAN_HR` (participant-level).",
            "  * Family A3 (EMG Primary Deviation, m <= 10): Delta(w_1..w_5) != 0 on `EMG_RMS_AMP_UV` and `EMG_ZCR_HZ` (participant-level).",
            "  * Family A4 (Neck ACC Primary Deviation, m <= 15): Delta(w_1..w_5) != 0 on Neck `ACC_HP_DYN_VAR_G2`, `ACC_VM_MEAN_STD_G`, `ACC_DYNAMIC_ENMO_G`.",
            "  * Family A5 (Chest ACC Primary Deviation, m <= 15): Delta(w_1..w_5) != 0 on Chest `ACC_HP_DYN_VAR_G2`, `ACC_VM_MEAN_STD_G`, `ACC_DYNAMIC_ENMO_G`.",
            "  * Family B (Primary Slope Direction, m = 8): Theil-Sen slope != 0 across the 8 Tier-1 Primary representatives.",
            "- Every secondary feature (`THETA/ALPHA/BETA`, `ECG_RR`, remaining EMG amplitudes, `ACC_IMMOBILITY_FRACTION`), sparse subset (`EMG_MEDIAN_FREQ_HZ`, `ACC_VM2`), variance component (RQ2), shape count (RQ3), and statistical return table (RQ4) is UNTESTED / UNADJUSTED EXPLORATORY EFFECT ESTIMATION ONLY (effect sizes + 95% participant-cluster CIs without confirmatory p-value claims).",
        ]) + "\n",
        encoding="utf-8",
    )

    # 9. phase26_effect_size_and_uncertainty_plan.txt
    (OUT_DIR / "phase26_effect_size_and_uncertainty_plan.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Effect Sizes & Uncertainty Quantification Plan",
            "=======================================================================",
            "",
            "1. Mandatory Rule: Zero Unaccompanied P-Values",
            "----------------------------------------------",
            "- Every exploratory statistical estimate MUST report an interpretable scale-appropriate effect size alongside a 95% uncertainty interval. P-values alone (or significance dichotomization without effect magnitudes) are prohibited.",
            "",
            "2. Prespecified Effect Sizes by Descriptor Scale",
            "------------------------------------------------",
            "- Arithmetic Difference Metrics (`EEG_REL_*`, `SPECTRAL_ENTROPY`, `ECG_HR/RR`, `EMG_ZCR/MF`, `ACC_VM/VM2/Immob`):",
            "  * Primary Effect Size: Median `Delta_abs(w_k)` and IQR (`Q25, Q75`) across N_p participant summaries.",
            "  * Standardized Sensitivity: Floored `Z_delta(w_k)` ONLY where baseline isn't 100% low-var floored (excluded on ACC per SEN_01).",
            "  * Nonparametric Rank Effect: Matched-pairs rank-biserial correlation `r_rb` (Wilcoxon effect magnitude in [-1, 1]) on participant medians.",
            "- Log10-Ratio Metrics (`EMG_RMS/MAV/IEMG/WL`, `ACC_DYNAMIC_ENMO_G`, `ACC_HP_DYN_VAR_G2`):",
            "  * Primary Effect Size: Median `Delta_log10(w_k)` AND geometric fold-change `10^(median(Delta_log10))` relative to preictal baseline.",
            "- Recovery Slope (`TRAJ_POSTICTAL_SLOPE`):",
            "  * Effect Size: Median Theil-Sen slope (feature units/min or log10 units/min), IQR, paired with Spearman monotonicity `rho` median/IQR.",
            "- Variance Decomposition (RQ2): Intra-class correlation `ICC = sigma_b^2 / (sigma_b^2 + sigma_w^2)` and empirical median within-participant IQR vs between-participant IQR.",
            "- Censored Statistical Return (RQ4): Empirical confirmation proportion (% of `baseline_eligible_units` and % of N_p participants), median discrete midpoint among confirmed returns, and exact censoring-subcategory proportions.",
            "",
            "3. Uncertainty Estimation & Small-Cluster Limitations",
            "-----------------------------------------------------",
            "- Primary Interval Estimator: Participant-Cluster Bootstrap (B = 2,000 resamples of N_p independent participants with replacement; 2.5th-97.5th percentile CIs).",
            "- Instability Disclosure Thresholds:",
            "  * When N_p >= 28 (EEG=37, EMG=34, Neck-ACC=36/33, Chest-ACC=33/32, ECG=28): Cluster bootstrap intervals are usable for exploratory precision bounds.",
            "  * When N_p < 25 (`EMG_MEDIAN_FREQ_HZ` N_p=19, `ACC_VM2` N_p=2-4) OR within-subject variance N_multi <= 10: Bootstrap CIs are explicitly marked `SMALL_CLUSTER_UNSTABLE_DESCRIPTIVE_ONLY` and never used for hypothesis rejection.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 10. phase26_power_and_feasibility_assessment.txt
    (OUT_DIR / "phase26_power_and_feasibility_assessment.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Sample Size, Effective N & Feasibility Assessment",
            "==========================================================================",
            "",
            "1. Why 55 Events Does Not Equal N = 55 Independent Samples",
            "----------------------------------------------------------",
            "- Independent clusters: N_p = 37 participants (27 with 1 event; 10 with 2-6 events -> 28 repeated events).",
            "- Under positive intra-participant correlation (ICC > 0), clustered observations yield an effective sample size N_eff < 55 via uneven cluster variance inflation (plus extreme weighting by sub-115=6 and sub-116=5).",
            "- Furthermore, effective sample size shrinks unevenly by modality and bin due to missingness & censoring:",
            "  * EEG spectral: N_p = 37 (55 events; 52 5-bin; 49 complete 300 s) -> highest precision in cohort.",
            "  * Neck ACC (`HP_DYN_VAR`): N_p = 36 (52 events; 48 5-bin; 47 complete 300 s); `VM3/ENMO/Immob`: N_p = 33 (47 events).",
            "  * EMG primary (`RMS/MAV/IEMG/WL/ZCR`): N_p = 34 (51 events; 42 5-bin; 39 complete 300 s).",
            "  * Chest ACC (`HP_DYN_VAR`): N_p = 33 (48 events; 44 5-bin); `VM3/ENMO/Immob`: N_p = 32 (45 events).",
            "  * ECG (`HR/RR`): N_p = 28 (42 baseline events, ONLY 27-29 eligible early bins w1-w2, and ONLY 20 5-bin trajectories -> severe power loss & selection risk).",
            "  * EMG Median Frequency (`EMG_MEDIAN_FREQ_HZ`): N_p = 19 (22 baseline events; 12 5-bin; 3 multi-event clusters) -> underpowered.",
            "  * ACC VM2 (`ACC_VM2_MEAN_STD_G`): N_p = 4 neck / 2 chest (5 / 3 events) -> descriptive anecdote only.",
            "",
            "2. Four-Tier Statistical Feasibility Classification (No Power Inflation)",
            "----------------------------------------------------------------------",
            "1) POTENTIALLY CONFIRMATORY ANALYSES: **NONE** in this retrospective 37-participant FBTCS subset.",
            "   - Rationale: Absent clinical outcome measures (no postictal clinical exam/SpO2/respiratory ground truth), modest cluster count (N_p=37), unverified cross-device clock synchronization, and heavy early ECG/300 s censoring preclude confirmatory clinical inference.",
            "2) PRESPECIFIED EXPLORATORY ANALYSES (With Cluster-Robust / Participant-Aggregated CIs & Within-Family BH-FDR):",
            "   - Tier-1 within-modality trajectory estimation (`EEG_REL_DELTA`, `EEG_SPECTRAL_ENTROPY`, `EMG_RMS_AMP_UV`, `EMG_ZCR_HZ`, Neck/Chest `ACC_HP_DYN_VAR_G2`/`VM3`/`ENMO`, and `ECG_MEAN_MEDIAN_HR` with explicit MAR caution).",
            "3) STRICTLY DESCRIPTIVE CHARACTERIZATION ONLY:",
            "   - Tier-2 secondary context features (`THETA/ALPHA/BETA`, `ECG_RR`, etc.), RQ3 trajectory shape frequencies, RQ4 `TRAJ_TIME_TO_BASELINE_CENSORED` tables, RQ5 side-by-side modality comparison, `EMG_MEDIAN_FREQ_HZ` (N_p=19), `ACC_VM2` (N_p=2-4), and RQ2 empirical within-cluster dispersion.",
            "4) NOT STATISTICALLY DEFENSIBLE WITH THIS COHORT (EXPLICITLY PROHIBITED):",
            "   - Complex random-slope mixed models (73% singletons); conventional continuous-time Cox/KM survival analysis; cross-device synchronized correlation / multimodal temporal graphs; GYR physical-unit models; and all 8 excluded Phase 25A descriptors (`EEG_HJORTH_*`, `EEG_AMP_IQR_UV`, `EEG_LOW_VOLT_PGES_PROXY`, `ECG_HRV_RMSSD`, `SDNN`, `LF/HF`, `GYR`).",
            "",
            "3. Study Recommendation",
            "-----------------------",
            "- Proceed in Phase 27 strictly as an **Exploratory Physiological Trajectory Characterization Study** using the registered Tier 1-3 framework and all 8 pre-planned sensitivity analyses.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 11. phase26_final_statistical_analysis_plan.txt
    (OUT_DIR / "phase26_final_statistical_analysis_plan.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Master Statistical Analysis Plan (SAP v1.0 — FROZEN FOR REVIEW)",
            "========================================================================================",
            "",
            "1. Authoritative Scope & Non-Clinical Guardrail",
            "---------------------------------------------",
            "- Dataset: SeizeIT2 (NEMAR on005873 v1.0.0) FBTCS subset — 37 participants, 53 runs, 55 events, 2,369 evaluated channel-units (1,289 baseline-eligible; 1,135 five-bin; 1,193 slopes; 746 confirmed + 543 right-censored return units).",
            "- Study Designation: Retrospective **Exploratory Physiological Characterization Study** (NOT confirmatory clinical trial, NOT seizure prediction, NOT SUDEP/diagnosis/treatment evaluation).",
            "- Upstream Lock: Consumes Phase 25B frozen CSVs verbatim; zero recalculation of Phase 24D/25B values, zero ML, and `cross_device_sync_status == UNVERIFIED` everywhere.",
            "",
            "2. Strict Modality & Device Separation",
            "--------------------------------------",
            "- Analyze five domains independently without temporal alignment: (1) EEG spectral (`EEG_REL_DELTA` 1-4 Hz primary + `SPECTRAL_ENTROPY` + context bands), (2) ECG (`HR` & `RR` with early-artifact caution), (3) EMG (`RMS`, `ZCR`, etc.), (4) Neck ACC (EEG SD), and (5) Chest ACC (ECGEMG SD).",
            "- Maintain strict separation of `acc_neck` vs `acc_chest`, `VM3` vs `VM2`, `K3` vs `K2`, and exclude raw int16 `GYR` + all 8 Phase 25A rejected descriptors (`RMSSD`, `SDNN`, `LF/HF`, `EEG_HJORTH_*`, `EEG_AMP_IQR`, `PGES_PROXY`).",
            "",
            "3. Analysis Execution Blueprint (Upon Explicit Phase 27 Approval)",
            "----------------------------------------------------------------",
            "- Step A (RQ1 Primary Deviation): Reduce each participant's eligible events/channels to 1 participant-level summary per bin w_k for each Tier-1 feature -> report median, IQR, matched rank-biserial effect, 2,000-rep participant-cluster bootstrap 95% CI, and within-family BH-FDR q-values (Families A1-A5). Compare equal participant weight vs event-level cluster weights (SEN_05).",
            "- Step B (RQ2 Variability): On modalities with N_multi >= 7 clusters, compute empirical within-participant vs between-participant IQRs and random-intercept ICCs with cluster bootstrap CIs.",
            "- Step C (RQ3 Trajectory Shape): Stratify the 1,193 valid Phase 25B slopes strictly by finite Spearman `rho` vs zero-variance floor/ceiling plateaus (`ACC_IMMOBILITY_FRACTION`, near-zero `ENMO`) and report cluster-bootstrapped shape proportions.",
            "- Step D (RQ4 Exploratory Statistical Return): Tabulate exact discrete return timing and 4-category right-censoring distributions (397 non-return, 76 truncated, 62 incomplete-bin, 8 zero-post-bin) + EEG discordant dual-channel splits (SEN_06); decline Cox/KM.",
            "- Step E (RQ5 Cross-Modality Comparison & SEN_01..08): Present side-by-side completeness, perturbation scale, and censoring tables preserving distinct N_p denominators; execute all 8 sensitivity analyses without altering primary definitions.",
            "",
            "4. Statistical Environment Note",
            "-------------------------------",
            f"- Installed in `.venv`: numpy={pkg_avail['numpy']}, scipy={pkg_avail['scipy']}, statsmodels={pkg_avail['statsmodels']}, lifelines={pkg_avail['lifelines']}.",
            "- All planned nonparametric tests (Wilcoxon signed-rank, Mann-Whitney/rank-biserial, BH-FDR, 2000-rep participant-cluster bootstrap, random-intercept ANOVA variance components) are deterministically implementable in pure Python + NumPy without external statistical packages.",
            "",
            "5. Pre-Registration Lock",
            "------------------------",
            "- Zero hypothesis tests or p-values have been generated in Phase 26.",
            "- Explicit user approval of Phase 26 deliverables is required prior to authorizing Phase 27 execution.",
        ]) + "\n",
        encoding="utf-8",
    )

    # 12. Verify hashes & emit phase26_validation_report.txt
    hashes_after = {fn: _sha256(P25B_DIR / fn) for fn in PHASE25B_CSVS}
    p25b_unchanged = all(info["hashes_before"][fn] == hashes_after[fn] for fn in PHASE25B_CSVS)
    p25a_cnt = len(list(P25A_META.glob("phase25a_*")))
    p24d_rows = sum(1 for _ in (ROOT / "data" / "features" / "phase24" / "phase24d_feature_values.csv").open("r", encoding="utf-8")) - 1
    raw_edfs = len(list((ROOT / "data" / "raw").rglob("*.edf")))

    sap_deliverables = (
        "phase26_research_questions.csv",
        "phase26_hypothesis_register.csv",
        "phase26_outcome_hierarchy.csv",
        "phase26_statistical_methods_assessment.csv",
        "phase26_clustering_strategy.txt",
        "phase26_missingness_and_censoring_plan.txt",
        "phase26_multiplicity_strategy.txt",
        "phase26_effect_size_and_uncertainty_plan.txt",
        "phase26_power_and_feasibility_assessment.txt",
        "phase26_sensitivity_analysis_plan.csv",
        "phase26_final_statistical_analysis_plan.txt",
    )
    all_11 = all((OUT_DIR / fn).is_file() for fn in sap_deliverables)
    checks = [
        ("all_11_sap_files_written", all_11, str(all_11)),
        ("rqs_all_5_present", len(rq_rows) == 5, str([r["rq_id"] for r in rq_rows])),
        ("hypotheses_registered_not_executed", all(r["execution_status"] == "REGISTERED_NOT_EXECUTED" for r in hyp_dicts), f"count={len(hyp_dicts)}"),
        ("outcome_hierarchy_all_31_strata", len(hier_rows) == 31, f"count={len(hier_rows)}"),
        ("excluded_strata_tier4_locked", sum(1 for r in hier_rows if r["outcome_tier"] == "TIER_4_EXCLUDED_INELIGIBLE") == 8, "8/8"),
        ("sensitivity_plan_8_checks_incl_acc_floor_guard", len(sen_dicts) == 8, f"count={len(sen_dicts)}"),
        ("phase25b_all_8_csv_hashes_unchanged", p25b_unchanged, str(p25b_unchanged)),
        ("upstream_raw_201_p24d_27288_p25a_9_unchanged", raw_edfs == 201 and p24d_rows == 27288 and p25a_cnt == 9, f"raw={raw_edfs} p24d={p24d_rows} p25a={p25a_cnt}"),
    ]

    (OUT_DIR / "phase26_validation_report.txt").write_text(
        "\n".join([
            "NeuroPulse-AI Phase 26 — Statistical Analysis Plan (SAP) Validation Report",
            "==========================================================================",
            "",
            "1. Planning-Only & Immutability Verification",
            "--------------------------------------------",
            "- Confirmatory tests executed in Phase 26: 0 (STRICTLY PLANNING ONLY).",
            "- Final p-values generated in Phase 26: 0.",
            "- ML models / predictive training executed: 0.",
            "- Phase 25B trajectories recalculated: 0 (8/8 Phase 25B CSV SHA-256 hashes MATCH=True).",
            f"- Upstream counts intact: raw_edfs={raw_edfs}/201, phase24d_rows={p24d_rows}/27288, phase25a_files={p25a_cnt}/9.",
            "",
            "2. Section 13 Checklist Verification",
            "----------------------------------",
        ] + [f"- {name}: PASS={ok} ({detail})" for name, ok, detail in checks] + [
            "",
            f"Overall Phase 26 SAP Status: {'ALL_PASS_READY_FOR_REVIEW' if all(ok for _, ok, _ in checks) else 'FAILED'}",
        ]) + "\n",
        encoding="utf-8",
    )

    if not all(ok for _, ok, _ in checks):
        raise RuntimeError(f"Phase 26 validation failed: {[c for c in checks if not c[1]]}")

    print(f"PHASE26_SAP_COMPLETE 12_deliverables=OK p25b_hashes_unchanged={p25b_unchanged}")


if __name__ == "__main__":
    generate_phase26_sap()
