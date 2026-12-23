"""Phase 27D — Registered Exploratory Hypothesis Evaluation Engine.

Evaluates strictly the 9 hypotheses registered in Phase 26 (`phase26_hypothesis_register.csv`)
consuming frozen Phase 25B/27B/27C outputs verbatim:
- Family A1..A5 (`H_RQ1_*`): Pure-NumPy one-sample Wilcoxon signed-rank test on
  participant-collapsed equal-weight medians `S_p` (omitting undefined all-zero-difference
  ACC_DYNAMIC_ENMO_G without treating missing p-values as zero), BH-FDR q=0.05 within family.
- Family B (`H_RQ3_SHP_01` Tier-1 slopes): Exact two-sided Binomial Sign Test per Phase 26
  `phase26_hypothesis_register.csv` L8 (omitting zero-variance ENMO), BH-FDR q=0.05 across
  valid modality-specific slopes; shape counts retained strictly descriptive.
- `H_RQ2_VAR_01` (RQ2): Strictly unadjusted exploratory variance estimation (empirical within-
  vs between-participant IQR + unbalanced one-way random-intercept ANOVA ICC where N_p >= 25
  and N_multi >= 7; zero p-values).
- `H_RQ4_RET_01` & `H_RQ5_MOD_01`: Strictly descriptive only (zero inferential p-values,
  zero survival models, zero cross-device tests, `cross_device_sync_status == UNVERIFIED`).
"""

from __future__ import annotations

import csv
import math
import pathlib
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from src.analysis.descriptive_stats import EXCLUDED_STRATA_KEYS, fmt_val
from src.features.trajectories import FROZEN_CANDIDATE_SPECS, POSTICTAL_BINS

ZERO_DIFF_EPS = 1e-15
RQ2_MIN_PARTICIPANTS = 25
RQ2_MIN_MULTI_CLUSTERS = 7

# Exact mapping of Phase 26 registered hypothesis IDs -> active modality families & features
FAMILY_SPEC_MAP: dict[str, dict[str, Any]] = {
    "H_RQ1_EEG_01": {
        "family": "Family_A1_EEG_Primary",
        "stratum_features": [("eeg", "EEG_REL_DELTA"), ("eeg", "EEG_SPECTRAL_ENTROPY")],
        "windows": list(POSTICTAL_BINS),
        "expected_registered_tests": 10,
    },
    "H_RQ1_ECG_01": {
        "family": "Family_A2_ECG_Primary",
        "stratum_features": [("ecg", "ECG_MEAN_MEDIAN_HR")],
        "windows": list(POSTICTAL_BINS),
        "expected_registered_tests": 5,
    },
    "H_RQ1_EMG_01": {
        "family": "Family_A3_EMG_Primary",
        "stratum_features": [("emg", "EMG_RMS_AMP_UV"), ("emg", "EMG_ZCR_HZ")],
        "windows": list(POSTICTAL_BINS),
        "expected_registered_tests": 10,
    },
    "H_RQ1_ACCN_01": {
        "family": "Family_A4_ACC_Neck_Primary",
        "stratum_features": [
            ("acc_neck", "ACC_HP_DYN_VAR_G2"),
            ("acc_neck", "ACC_VM_MEAN_STD_G"),
            ("acc_neck", "ACC_DYNAMIC_ENMO_G"),
        ],
        "windows": list(POSTICTAL_BINS),
        "expected_registered_tests": 15,
    },
    "H_RQ1_ACCC_01": {
        "family": "Family_A5_ACC_Chest_Primary",
        "stratum_features": [
            ("acc_chest", "ACC_HP_DYN_VAR_G2"),
            ("acc_chest", "ACC_VM_MEAN_STD_G"),
            ("acc_chest", "ACC_DYNAMIC_ENMO_G"),
        ],
        "windows": list(POSTICTAL_BINS),
        "expected_registered_tests": 15,
    },
}

FAMILY_B_SLOPE_STRATA: list[tuple[str, str]] = [
    ("eeg", "EEG_REL_DELTA"),
    ("eeg", "EEG_SPECTRAL_ENTROPY"),
    ("ecg", "ECG_MEAN_MEDIAN_HR"),
    ("emg", "EMG_RMS_AMP_UV"),
    ("emg", "EMG_ZCR_HZ"),
    ("acc_neck", "ACC_VM_MEAN_STD_G"),
    ("acc_neck", "ACC_DYNAMIC_ENMO_G"),
    ("acc_neck", "ACC_HP_DYN_VAR_G2"),
    ("acc_chest", "ACC_VM_MEAN_STD_G"),
    ("acc_chest", "ACC_DYNAMIC_ENMO_G"),
    ("acc_chest", "ACC_HP_DYN_VAR_G2"),
]


def _rank_average_ties(abs_vals: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute 1..n average ranks for ties and exact tie variance correction sum(t^3 - t)."""
    n = int(abs_vals.size)
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_vals = abs_vals[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_cubed_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        t = j - i
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if t > 1:
            tie_cubed_sum += float(t * t * t - t)
        i = j
    return ranks, tie_cubed_sum


def _exact_wilcoxon_two_sided_no_ties(n: int, w_min: int) -> float:
    """Exact two-sided signed-rank p-value when there are zero ties among non-zero diffs."""
    max_s = n * (n + 1) // 2
    dp = np.zeros(max_s + 1, dtype=np.float64)
    dp[0] = 1.0
    cur_max = 0
    for r in range(1, n + 1):
        dp[r : cur_max + r + 1] += dp[0 : cur_max + 1]
        cur_max += r
    tail = float(np.sum(dp[0 : w_min + 1]))
    total = float(2.0 ** n)
    return min(1.0, 2.0 * tail / total)


def wilcoxon_signed_rank_one_sample(values: list[float]) -> dict[str, Any]:
    """Pure-NumPy two-sided one-sample Wilcoxon signed-rank test (H0: median = 0).

    Uses zero_method='wilcox' (drop zero differences). Never treats all-zero
    differences as p=0; instead emits p=NaN and status='NOT_EVALUABLE_ALL_ZERO_DIFFERENCES'.
    """
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n_total = len(finite)
    nonzero = [v for v in finite if abs(v) > ZERO_DIFF_EPS]
    n_nz = len(nonzero)
    n_pos = sum(1 for v in nonzero if v > 0.0)
    n_neg = sum(1 for v in nonzero if v < 0.0)
    n_zero = n_total - n_nz

    if n_nz == 0:
        return {
            "n_eligible_participants": n_total,
            "n_nonzero_participants": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_zero": n_zero,
            "w_plus": float("nan"),
            "w_minus": float("nan"),
            "test_statistic_w": float("nan"),
            "z_statistic": float("nan"),
            "p_value": float("nan"),
            "p_method": "NONE_ALL_ZERO_DIFFERENCES",
            "test_status": "NOT_EVALUABLE_ALL_ZERO_DIFFERENCES",
        }
    if n_nz < 5:
        return {
            "n_eligible_participants": n_total,
            "n_nonzero_participants": n_nz,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_zero": n_zero,
            "w_plus": float("nan"),
            "w_minus": float("nan"),
            "test_statistic_w": float("nan"),
            "z_statistic": float("nan"),
            "p_value": float("nan"),
            "p_method": "NONE_INSUFFICIENT_NONZERO_N_LT_5",
            "test_status": "INSUFFICIENT_NONZERO_SUPPORT",
        }

    arr = np.asarray(nonzero, dtype=np.float64)
    ranks, tie_cubed_sum = _rank_average_ties(np.abs(arr))
    w_plus = float(np.sum(ranks[arr > 0.0]))
    w_total = 0.5 * n_nz * (n_nz + 1)
    w_minus = w_total - w_plus
    w_min = min(w_plus, w_minus)

    mean_w = 0.25 * n_nz * (n_nz + 1)
    var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1)) / 24.0 - tie_cubed_sum / 48.0
    if var_w <= 0.0:
        return {
            "n_eligible_participants": n_total,
            "n_nonzero_participants": n_nz,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_zero": n_zero,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "test_statistic_w": w_min,
            "z_statistic": float("nan"),
            "p_value": float("nan"),
            "p_method": "NONE_DEGENERATE_RANK_VARIANCE",
            "test_status": "NOT_EVALUABLE_DEGENERATE_VARIANCE",
        }

    sd_w = math.sqrt(var_w)
    diff = abs(w_plus - mean_w)
    z_val = (w_plus - mean_w - math.copysign(min(0.5, diff), w_plus - mean_w)) / sd_w
    if tie_cubed_sum == 0.0 and n_nz <= 25:
        p_val = _exact_wilcoxon_two_sided_no_ties(n_nz, int(round(w_min)))
        p_method = "exact_signed_rank_no_ties"
    else:
        p_val = math.erfc(abs(z_val) / math.sqrt(2.0))
        p_method = "normal_approx_tie_and_continuity_corrected"

    return {
        "n_eligible_participants": n_total,
        "n_nonzero_participants": n_nz,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "test_statistic_w": w_min,
        "z_statistic": z_val,
        "p_value": p_val,
        "p_method": p_method,
        "test_status": "EXECUTED",
    }


def binomial_sign_test_two_sided(values: list[float]) -> dict[str, Any]:
    """Exact two-sided Binomial Sign Test (H0: P(value > 0) = 0.5 among nonzero diffs)."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n_total = len(finite)
    nonzero = [v for v in finite if abs(v) > ZERO_DIFF_EPS]
    n_nz = len(nonzero)
    n_pos = sum(1 for v in nonzero if v > 0.0)
    n_neg = sum(1 for v in nonzero if v < 0.0)
    n_zero = n_total - n_nz

    if n_nz == 0:
        return {
            "n_eligible_participants": n_total,
            "n_nonzero_participants": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_zero": n_zero,
            "test_statistic_k_pos": float("nan"),
            "p_value": float("nan"),
            "p_method": "NONE_ALL_ZERO_DIFFERENCES",
            "test_status": "NOT_EVALUABLE_ALL_ZERO_DIFFERENCES",
        }

    k_min = min(n_pos, n_neg)
    tail = sum(math.comb(n_nz, i) for i in range(0, k_min + 1)) * (0.5 ** n_nz)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_eligible_participants": n_total,
        "n_nonzero_participants": n_nz,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "test_statistic_k_pos": float(n_pos),
        "p_value": p_val,
        "p_method": "exact_binomial_two_sided",
        "test_status": "EXECUTED",
    }


def apply_benjamini_hochberg_fdr(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Compute BH-FDR q-values strictly on valid finite p-values (leaving NaN untouched)."""
    valid_indices = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m_valid = len(valid_indices)
    out: list[dict[str, Any]] = [
        {"fdr_rank": "NA", "bh_q_value": float("nan"), "rejected_fdr_05": "NOT_APPLICABLE"}
        for _ in p_values
    ]
    if m_valid == 0:
        return out

    sorted_idx = sorted(valid_indices, key=lambda idx: float(p_values[idx]))
    raw_q = [float(p_values[idx]) * m_valid / (rank + 1) for rank, idx in enumerate(sorted_idx)]
    adj_q = [0.0] * m_valid
    running_min = 1.0
    for rev in range(m_valid - 1, -1, -1):
        running_min = min(running_min, raw_q[rev])
        adj_q[rev] = min(1.0, running_min)

    for rank, idx in enumerate(sorted_idx):
        q_val = adj_q[rank]
        out[idx] = {
            "fdr_rank": rank + 1,
            "bh_q_value": q_val,
            "rejected_fdr_05": str(q_val <= alpha),
        }
    return out


def compute_unbalanced_random_intercept_icc(groups: list[list[float]]) -> dict[str, Any]:
    """Pure-NumPy classical unbalanced one-way random-intercept ANOVA ICC (zero p-values)."""
    non_empty = [np.asarray([float(x) for x in g if math.isfinite(float(x))], dtype=np.float64) for g in groups]
    non_empty = [g for g in non_empty if g.size > 0]
    k_clusters = len(non_empty)
    multi = [g for g in non_empty if g.size >= 2]
    n_multi = len(multi)
    sizes = np.asarray([g.size for g in non_empty], dtype=np.float64)
    n_obs = int(np.sum(sizes))
    if k_clusters < 2 or n_obs <= k_clusters or n_multi == 0:
        return {
            "n_participants": k_clusters,
            "n_multi_event_participants": n_multi,
            "n_events": n_obs,
            "sigma_between_sq": float("nan"),
            "sigma_within_sq": float("nan"),
            "icc": float("nan"),
        }

    all_y = np.concatenate(non_empty)
    if float(np.ptp(all_y)) <= ZERO_DIFF_EPS:
        return {
            "n_participants": k_clusters,
            "n_multi_event_participants": n_multi,
            "n_events": n_obs,
            "sigma_between_sq": float("nan"),
            "sigma_within_sq": float("nan"),
            "icc": float("nan"),
        }

    grand_mean = float(np.mean(all_y))
    ss_between = float(sum(g.size * (float(np.mean(g)) - grand_mean) ** 2 for g in non_empty))
    ss_within = float(sum(float(np.sum((g - float(np.mean(g))) ** 2)) for g in multi))
    ms_between = ss_between / (k_clusters - 1)
    ms_within = ss_within / (n_obs - k_clusters)
    n_zero = (n_obs - float(np.sum(sizes ** 2)) / n_obs) / (k_clusters - 1)
    sigma_b_sq = max(0.0, (ms_between - ms_within) / n_zero) if n_zero > 0 else 0.0
    sigma_w_sq = max(0.0, ms_within)
    denom = sigma_b_sq + sigma_w_sq
    icc = (sigma_b_sq / denom) if denom > 0 else float("nan")
    return {
        "n_participants": k_clusters,
        "n_multi_event_participants": n_multi,
        "n_events": n_obs,
        "sigma_between_sq": sigma_b_sq,
        "sigma_within_sq": sigma_w_sq,
        "icc": icc,
    }


def load_phase27b_and_27c_tables(root: pathlib.Path) -> dict[str, Any]:
    """Load frozen Phase 27B and Phase 27C CSVs and JSON metadata read-only."""
    p27b = root / "data" / "analysis" / "phase27b"
    p27c = root / "data" / "analysis" / "phase27c"
    p26 = root / "data" / "analysis" / "phase26"
    p27a = root / "data" / "analysis" / "phase27a"

    def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    return {
        "p26_hyp": _read_csv(p26 / "phase26_hypothesis_register.csv"),
        "p26_hier": _read_csv(p26 / "phase26_outcome_hierarchy.csv"),
        "p27a_ready": _read_csv(p27a / "phase27a_hypothesis_readiness.csv"),
        "p27a_fam": _read_csv(p27a / "phase27a_multiplicity_family_audit.csv"),
        "p27b_part": _read_csv(p27b / "phase27b_participant_level_values.csv"),
        "p27b_cohort": _read_csv(p27b / "phase27b_cohort_descriptive_summary.csv"),
        "p27b_traj": _read_csv(p27b / "phase27b_trajectory_descriptive_summary.csv"),
        "p27b_slope": _read_csv(p27b / "phase27b_slope_descriptive_summary.csv"),
        "p27b_ret": _read_csv(p27b / "phase27b_statistical_return_descriptive_summary.csv"),
        "p27b_mod": _read_csv(p27b / "phase27b_modality_descriptive_summary.csv"),
        "p27b_miss": _read_csv(p27b / "phase27b_missingness_summary.csv"),
        "p27c_est": _read_csv(p27c / "phase27c_bootstrap_estimates.csv"),
    }


def evaluate_all_registered_hypotheses(
    data: dict[str, Any],
    p25b_tables: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    """Execute Phase 27D strictly obeying the Section 3 methodology compliance gate."""
    # Map participant-level frozen values from Phase 27B
    p_rows_by_sk: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in data["p27b_part"]:
        p_rows_by_sk[(r["modality_device_stratum"], r["source_feature"])].append(r)

    p27c_by_key: dict[tuple[str, str, str, str], dict[str, str]] = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in data["p27c_est"]
    }
    p27b_traj_by_key = {
        (r["modality_device_stratum"], r["source_feature"], r["bin_name"]): r
        for r in data["p27b_traj"]
    }
    p27b_slope_by_sk = {
        (r["modality_device_stratum"], r["source_feature"]): r
        for r in data["p27b_slope"]
    }
    p27b_ret_by_sk = {
        (r["modality_device_stratum"], r["source_feature"]): r
        for r in data["p27b_ret"]
    }
    tier_lookup = {
        (r["modality_device_stratum"], r["source_feature"]): r["outcome_tier"]
        for r in data["p26_hier"]
    }

    bin_col_map = {
        "post_000_030": "delta_w1_0_30_median",
        "post_030_060": "delta_w2_30_60_median",
        "post_060_120": "delta_w3_60_120_median",
        "post_120_180": "delta_w4_120_180_median",
        "post_180_300": "delta_w5_180_300_median",
    }

    # 1) Methodology Compliance Audit & Hypothesis Mapping rows (all 9 registered hypotheses)
    p27a_by_h = {r["hypothesis_id"]: r for r in data["p27a_ready"]}
    mapping_rows: list[dict[str, Any]] = []
    compliance_rows: list[dict[str, Any]] = []

    for hr in data["p26_hyp"]:
        hid = hr["hypothesis_id"]
        ar = p27a_by_h[hid]
        if hid.startswith("H_RQ1_"):
            gate_status = "AUTHORIZED_PRIMARY_ONLY_OMIT_UNPARAMETERIZED_GEE"
            exec_proc = "Wilcoxon signed-rank on participant medians S_p + BH-FDR q=0.05 within family + Phase 27C bootstrap 95% CI"
            per_h_notes = {
                "H_RQ1_EEG_01": (
                    "Unparameterized GEE/cluster-robust bin contrasts omitted (no link/working-correlation specified)",
                    "N_p=36-37; intra-event 2-ch medians keep equal weight while Phase 27C SEN_06 preserves BTEleft/BTEright/CROSStop heterogeneity",
                ),
                "H_RQ1_ECG_01": (
                    "Unparameterized GEE/cluster-robust bin contrasts omitted (no link/working-correlation specified)",
                    "N_p=20-23 < 25 carries SMALL_CLUSTER_INSTABILITY_WARN and 47-51% early postictal QRS MAR loss caution; SEN_08 balanced subset reported alongside",
                ),
                "H_RQ1_EMG_01": (
                    "Unparameterized GEE/cluster-robust bin contrasts omitted; EMG_MEDIAN_FREQ_HZ (Tier 3, N_p=15-19) kept descriptive",
                    "N_p=32-34; RMS reported as Delta_log10 and geometric fold-change; rail saturation masks bound peak maxima; noise-floor masks never zero-filled",
                ),
                "H_RQ1_ACCN_01": (
                    "Unparameterized GEE/cluster-robust bin contrasts omitted; 5 ACC_DYNAMIC_ENMO_G zero-difference bins left p=NaN, q=NaN (m_valid=10/15)",
                    "N_p=33-36; 100% of ACC baselines are LOW_VAR_FLOORED so Z_delta SEN_01 N/A; isolated from Chest ACC and VM2 (N_p=3-4)",
                ),
                "H_RQ1_ACCC_01": (
                    "Unparameterized GEE/cluster-robust bin contrasts omitted; 5 ACC_DYNAMIC_ENMO_G zero-difference bins left p=NaN, q=NaN (m_valid=10/15)",
                    "N_p=31-33; 100% of ACC baselines are LOW_VAR_FLOORED so Z_delta SEN_01 N/A; isolated from Neck ACC and VM2 (N_p=2)",
                ),
            }
            omitted_part, notes = per_h_notes[hid]
        elif hid == "H_RQ2_VAR_01":
            gate_status = "DESCRIPTIVE_ESTIMATION_ONLY_NO_HYPOTHESIS_TEST"
            exec_proc = "Descriptive empirical within-vs-between participant IQR + pure-NumPy unbalanced ANOVA ICC (zero p-values) where N_p>=25 & N_multi>=7"
            omitted_part = "No formal inferential p-value test authorized per Phase 26; excluded on EMG_MEDIAN_FREQ_HZ (N_multi=3) & ACC_VM2 (N_multi=1) & zero-variance ENMO"
            notes = "73% singleton clusters (27/37); sub-115(6) and sub-116(5) dominate multi-event variance degrees of freedom"
        elif hid == "H_RQ3_SHP_01":
            gate_status = "AUTHORIZED_SIGN_TEST_FAMILY_B_AND_DESCRIPTIVE_SHAPES"
            exec_proc = "Exact two-sided Binomial Sign Test on Tier-1 participant-level slopes (Phase 26 L8) + BH-FDR q=0.05 in Family_B (9 non-zero of 11); shape counts descriptive only"
            omitted_part = "No p-values on shape classification counts (Phase 26 L4/L18); ACC_DYNAMIC_ENMO_G zero slopes left p=NaN; Phase 27A 'Wilcoxon' variant not substituted over Phase 26 'sign test'"
            notes = "Phase 26 multiplicity note wrote m=8 feature names whereas Phase 27A correctly tracks m=11 modality-specific Tier-1 slopes (separating neck & chest ACC)"
        else:
            gate_status = "DESCRIPTIVE_ONLY_PRESERVED"
            exec_proc = "Descriptive tables and Phase 27B/27C summaries only; zero inferential hypothesis tests"
            omitted_part = "Cox/KM declined (H_RQ4_RET_01); cross-modality pooled/paired tests prohibited (H_RQ5_MOD_01)"
            notes = "cross_device_sync_status=UNVERIFIED; statistical envelope return != clinical recovery"

        mapping_rows.append({
            "hypothesis_id": hid,
            "rq_id": hr["rq_id"],
            "modality_device_stratum": hr["modality_device_stratum"],
            "source_features": hr["source_features"],
            "outcome_descriptor": hr["outcome_descriptor"],
            "unit_of_analysis": hr["analysis_unit"],
            "multiplicity_family": hr["multiplicity_family"],
            "phase26_classification": hr["classification"],
            "phase27a_readiness_status": ar["feasibility_status"],
            "phase27d_execution_decision": gate_status,
            "approved_statistical_procedure": exec_proc,
            "effect_size_metric": hr["effect_size_metric"],
            "missingness_and_censoring_restrictions": ar["unresolved_assumptions"],
            "cross_device_sync_status": "UNVERIFIED",
        })
        compliance_rows.append({
            "hypothesis_id": hid,
            "phase27a_readiness_status": ar["feasibility_status"],
            "null_and_alt_specified": str(hid.startswith("H_RQ1_") or hid == "H_RQ3_SHP_01"),
            "test_statistic_specified": "True (W signed-rank)" if hid.startswith("H_RQ1_") else ("True (Exact binomial sign count k vs Phase 27A Wilcoxon note)" if hid == "H_RQ3_SHP_01" else "N/A (Descriptive/Estimation)"),
            "unit_of_analysis_specified": "True",
            "participant_cluster_rule_specified": "True (1/N_p equal weight via median collapse)",
            "repeated_events_rule_specified": "True",
            "missingness_rule_specified": "True (no imputation / no zero-fill / MAR caution)",
            "minimum_support_specified": "True",
            "effect_size_specified": "True",
            "multiplicity_family_specified": "True",
            "gate_verdict": gate_status,
            "omitted_or_blocked_components": omitted_part,
            "compliance_notes": notes,
        })

    # 2) Execute Families A1..A5 (H_RQ1_*) and Family B (H_RQ3_SHP_01)
    hypothesis_result_rows: list[dict[str, Any]] = []
    multiplicity_summary_rows: list[dict[str, Any]] = []

    for hid, fspec in FAMILY_SPEC_MAP.items():
        fam = fspec["family"]
        fam_entries: list[dict[str, Any]] = []
        fam_pvals: list[float] = []
        for mod, fid in fspec["stratum_features"]:
            p_rows = p_rows_by_sk[(mod, fid)]
            for b in fspec["windows"]:
                col = bin_col_map[b]
                vals = [float(r[col]) for r in p_rows if r[col] != "NaN"]
                wt = wilcoxon_signed_rank_one_sample(vals)
                boot = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", b)]
                traj = p27b_traj_by_key[(mod, fid, b)]
                fam_pvals.append(wt["p_value"])
                fam_entries.append({
                    "hypothesis_id": hid,
                    "multiplicity_family": fam,
                    "modality_device_stratum": mod,
                    "source_feature": fid,
                    "outcome_tier": tier_lookup[(mod, fid)],
                    "window_or_descriptor": b,
                    "statistical_test": "One-sample Wilcoxon signed-rank (H0: median Delta = 0)",
                    "n_eligible_participants": wt["n_eligible_participants"],
                    "n_nonzero_participants": wt["n_nonzero_participants"],
                    "n_positive": wt["n_positive"],
                    "n_negative": wt["n_negative"],
                    "n_zero": wt["n_zero"],
                    "contributing_events": int(traj["contributing_events"]),
                    "observed_participant_median": boot["observed_participant_median"],
                    "observed_participant_iqr": boot["observed_participant_iqr"],
                    "median_ci95_low": boot["median_ci95_low"],
                    "median_ci95_high": boot["median_ci95_high"],
                    "bootstrap_ci_status": boot["bootstrap_ci_status"],
                    "test_statistic": fmt_val(wt["test_statistic_w"]),
                    "z_statistic": fmt_val(wt["z_statistic"]),
                    "raw_p_value": fmt_val(wt["p_value"], 6),
                    "p_method": wt["p_method"],
                    "test_status": wt["test_status"],
                    "cross_device_sync_status": "UNVERIFIED",
                    "_raw_p_num": wt["p_value"],
                })

        fdr_res = apply_benjamini_hochberg_fdr(fam_pvals, alpha=0.05)
        n_valid_tests = sum(1 for p in fam_pvals if math.isfinite(p))
        n_rej = 0
        for row, fdr in zip(fam_entries, fdr_res):
            row["fdr_family_registered_tests"] = len(fam_entries)
            row["fdr_family_valid_tests"] = n_valid_tests
            row["bh_fdr_rank"] = fdr["fdr_rank"]
            row["bh_fdr_q_value"] = fmt_val(fdr["bh_q_value"], 6)
            row["rejected_fdr_05"] = fdr["rejected_fdr_05"]
            if fdr["rejected_fdr_05"] == "True":
                n_rej += 1
            row.pop("_raw_p_num", None)
            hypothesis_result_rows.append(row)

        multiplicity_summary_rows.append({
            "multiplicity_family": fam,
            "hypothesis_id": hid,
            "fdr_method": "Benjamini-Hochberg (q = 0.05)",
            "registered_tests": fspec["expected_registered_tests"],
            "valid_finite_tests": n_valid_tests,
            "uncomputable_zero_diff_tests": len(fam_entries) - n_valid_tests,
            "rejected_at_q_05": n_rej,
            "fdr_applied": "True" if n_valid_tests > 0 else "False",
            "audit_note": "Zero-diff ENMO bins excluded cleanly (p=NaN, q=NaN, never treated as 0)" if n_valid_tests < len(fam_entries) else ("Small-cluster N_p=20-23 & MAR early-loss caution" if fam == "Family_A2_ECG_Primary" else "All registered tests evaluated"),
        })

    # Family B: Tier-1 slopes (Exact Binomial Sign Test per Phase 26 hypothesis_register L8)
    fam_b_entries: list[dict[str, Any]] = []
    fam_b_pvals: list[float] = []
    for mod, fid in FAMILY_B_SLOPE_STRATA:
        p_rows = p_rows_by_sk[(mod, fid)]
        vals = [float(r["participant_slope_per_min_median"]) for r in p_rows if r["participant_slope_per_min_median"] != "NaN"]
        st = binomial_sign_test_two_sided(vals)
        boot = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "slope_per_min")]
        srow = p27b_slope_by_sk[(mod, fid)]
        fam_b_pvals.append(st["p_value"])
        fam_b_entries.append({
            "hypothesis_id": "H_RQ3_SHP_01",
            "multiplicity_family": "Family_B_Primary_Slopes",
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier_lookup[(mod, fid)],
            "window_or_descriptor": "slope_per_min",
            "statistical_test": "Exact two-sided Binomial Sign Test (H0: P(slope > 0) = 0.5; Phase 26 L8)",
            "n_eligible_participants": st["n_eligible_participants"],
            "n_nonzero_participants": st["n_nonzero_participants"],
            "n_positive": st["n_positive"],
            "n_negative": st["n_negative"],
            "n_zero": st["n_zero"],
            "contributing_events": int(srow["contributing_events"]),
            "observed_participant_median": boot["observed_participant_median"],
            "observed_participant_iqr": boot["observed_participant_iqr"],
            "median_ci95_low": boot["median_ci95_low"],
            "median_ci95_high": boot["median_ci95_high"],
            "bootstrap_ci_status": boot["bootstrap_ci_status"],
            "test_statistic": fmt_val(st["test_statistic_k_pos"]),
            "z_statistic": "NA",
            "raw_p_value": fmt_val(st["p_value"], 6),
            "p_method": st["p_method"],
            "test_status": st["test_status"],
            "cross_device_sync_status": "UNVERIFIED",
        })

    fdr_b = apply_benjamini_hochberg_fdr(fam_b_pvals, alpha=0.05)
    n_valid_b = sum(1 for p in fam_b_pvals if math.isfinite(p))
    n_rej_b = 0
    for row, fdr in zip(fam_b_entries, fdr_b):
        row["fdr_family_registered_tests"] = len(fam_b_entries)
        row["fdr_family_valid_tests"] = n_valid_b
        row["bh_fdr_rank"] = fdr["fdr_rank"]
        row["bh_fdr_q_value"] = fmt_val(fdr["bh_q_value"], 6)
        row["rejected_fdr_05"] = fdr["rejected_fdr_05"]
        if fdr["rejected_fdr_05"] == "True":
            n_rej_b += 1
        hypothesis_result_rows.append(row)

    multiplicity_summary_rows.append({
        "multiplicity_family": "Family_B_Primary_Slopes",
        "hypothesis_id": "H_RQ3_SHP_01",
        "fdr_method": "Benjamini-Hochberg (q = 0.05)",
        "registered_tests": 11,
        "valid_finite_tests": n_valid_b,
        "uncomputable_zero_diff_tests": len(fam_b_entries) - n_valid_b,
        "rejected_at_q_05": n_rej_b,
        "fdr_applied": "True",
        "audit_note": "11 modality-specific Tier-1 slopes per Phase 27A reconciliation (9 finite sign tests + 2 zero-slope ENMO strata p=NaN)",
    })

    # Record descriptive-only families explicitly in multiplicity_summary (FDR NOT applied)
    for fam_name, h_id, note in [
        ("Exploratory_Variance_Unadjusted", "H_RQ2_VAR_01", "Variance decomposition / ICC descriptive estimation ONLY; ZERO hypothesis tests"),
        ("Descriptive_Censored_No_Tests", "H_RQ4_RET_01", "Right-censored statistical return descriptive tables ONLY; ZERO tests, Cox/KM declined"),
        ("Descriptive_No_CrossModal_Tests", "H_RQ5_MOD_01", "Cross-modality side-by-side descriptive comparison ONLY; ZERO tests, UNVERIFIED sync"),
    ]:
        multiplicity_summary_rows.append({
            "multiplicity_family": fam_name,
            "hypothesis_id": h_id,
            "fdr_method": "NONE_DESCRIPTIVE_OR_UNADJUSTED",
            "registered_tests": 0,
            "valid_finite_tests": 0,
            "uncomputable_zero_diff_tests": 0,
            "rejected_at_q_05": 0,
            "fdr_applied": "False",
            "audit_note": note,
        })

    # 3) Effect Size Summary across all 23 active strata (Phase 27B/27C + Log10 fold-change + RQ2 Variance)
    # Build RQ2 variance lookup from Phase 25B event-level collapsed values strictly for Tier-1 strata
    dl_by_sk_ev_bin: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    ev_to_pid: dict[str, str] = {}
    for r in p25b_tables["dl"]:
        ev_to_pid[r["event_id"]] = r["participant_id"]
        if r["delta_eligibility_status"] == "ELIGIBLE":
            dl_by_sk_ev_bin[(r["modality_device_stratum"], r["source_feature"], r["event_id"], r["bin_name"])].append(float(r["delta_value"]))
    sl_by_sk_ev: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in p25b_tables["sl"]:
        if r["slope_status"] == "ELIGIBLE":
            sl_by_sk_ev[(r["modality_device_stratum"], r["source_feature"], r["event_id"])].append(float(r["slope_per_min"]))

    evs_by_pid: dict[str, list[str]] = defaultdict(list)
    for er in p25b_tables["ev"]:
        evs_by_pid[er["participant_id"]].append(er["event_id"])
    all_pids = sorted(evs_by_pid.keys())

    rq2_rows: list[dict[str, Any]] = []
    for mod, fid in FAMILY_B_SLOPE_STRATA:
        for target_desc in ("post_000_030", "post_180_300", "slope_per_min"):
            groups: list[list[float]] = []
            within_iqrs: list[float] = []
            part_meds: list[float] = []
            for pid in all_pids:
                ev_vals: list[float] = []
                for ev_id in sorted(evs_by_pid[pid]):
                    raw_list = sl_by_sk_ev[(mod, fid, ev_id)] if target_desc == "slope_per_min" else dl_by_sk_ev_bin[(mod, fid, ev_id, target_desc)]
                    if raw_list:
                        ev_vals.append(float(np.median(raw_list)))
                if ev_vals:
                    groups.append(ev_vals)
                    part_meds.append(float(np.median(ev_vals)))
                    if len(ev_vals) >= 2:
                        within_iqrs.append(float(np.percentile(ev_vals, 75) - np.percentile(ev_vals, 25)))
            icc_res = compute_unbalanced_random_intercept_icc(groups)
            n_p = icc_res["n_participants"]
            n_multi = icc_res["n_multi_event_participants"]
            between_iqr = float(np.percentile(part_meds, 75) - np.percentile(part_meds, 25)) if n_p >= 2 else float("nan")
            med_within_iqr = float(np.median(within_iqrs)) if within_iqrs else float("nan")
            iqr_ratio = (med_within_iqr / between_iqr) if (math.isfinite(between_iqr) and between_iqr > ZERO_DIFF_EPS and math.isfinite(med_within_iqr)) else float("nan")
            if n_p < RQ2_MIN_PARTICIPANTS or n_multi < RQ2_MIN_MULTI_CLUSTERS:
                rq2_status = f"OMITTED_BELOW_RQ2_MIN_SUPPORT (Np={n_p}, N_multi={n_multi})"
                icc_val = float("nan")
            elif not math.isfinite(icc_res["icc"]):
                rq2_status = "UNDEFINED_ZERO_VARIANCE_FLOOR_OR_CEILING"
                icc_val = float("nan")
            else:
                rq2_status = "DESCRIPTIVE_ESTIMATION_ONLY_NO_TEST"
                icc_val = icc_res["icc"]
            rq2_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "window_or_descriptor": target_desc,
                "eligible_participants": n_p,
                "multi_event_participants": n_multi,
                "contributing_events": icc_res["n_events"],
                "within_participant_iqr_median": fmt_val(med_within_iqr),
                "between_participant_iqr": fmt_val(between_iqr),
                "within_to_between_iqr_ratio": fmt_val(iqr_ratio),
                "anova_icc_unbalanced": fmt_val(icc_val),
                "rq2_status": rq2_status,
            })

    effect_summary_rows: list[dict[str, Any]] = []
    for spec in FROZEN_CANDIDATE_SPECS:
        mod = spec.modality_device_stratum
        fid = spec.source_feature
        tier = tier_lookup[(mod, fid)]
        if (mod, fid) in EXCLUDED_STRATA_KEYS:
            effect_summary_rows.append({
                "modality_device_stratum": mod,
                "source_feature": fid,
                "outcome_tier": tier,
                "normalization_mode": spec.normalization_mode,
                "eligible_participants_w1": 0,
                "eligible_participants_w5": 0,
                "eligible_participants_slope": 0,
                "w1_median_and_ci95": "NaN [NaN, NaN]",
                "w1_fold_change_if_log10": "NA",
                "w5_median_and_ci95": "NaN [NaN, NaN]",
                "w5_fold_change_if_log10": "NA",
                "slope_median_and_ci95": "NaN [NaN, NaN]",
                "confirmed_return_units_of_eligible": "0/0",
                "analysis_classification": "TIER_4_EXCLUDED_NO_ANALYSIS_PRESERVE_NAN",
                "cross_device_sync_status": "UNVERIFIED",
            })
            continue

        b_w1 = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "post_000_030")]
        b_w5 = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "post_180_300")]
        b_sl = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "slope_per_min")]
        ret = p27b_ret_by_sk[(mod, fid)]
        is_log = "LOG10" in spec.normalization_mode

        def _fmt_est(r: dict[str, str]) -> str:
            return f"{r['observed_participant_median']} [{r['median_ci95_low']}, {r['median_ci95_high']}]"

        def _fold(r: dict[str, str]) -> str:
            if not is_log:
                return "NA"
            v = float(r["observed_participant_median"])
            return fmt_val(10.0 ** v) if math.isfinite(v) else "NaN"

        cls = "TIER_3_DESCRIPTIVE_ONLY" if tier == "TIER_3_SPARSE_DESCRIPTIVE_ONLY" else (
            "TIER_2_DESCRIPTIVE_WITH_CLUSTER_CI" if tier == "TIER_2_SECONDARY_EXPLORATORY" else "TIER_1_PRIMARY_EXPLORATORY"
        )
        effect_summary_rows.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "outcome_tier": tier,
            "normalization_mode": spec.normalization_mode,
            "eligible_participants_w1": int(b_w1["eligible_participants"]),
            "eligible_participants_w5": int(b_w5["eligible_participants"]),
            "eligible_participants_slope": int(b_sl["eligible_participants"]),
            "w1_median_and_ci95": _fmt_est(b_w1),
            "w1_fold_change_if_log10": _fold(b_w1),
            "w5_median_and_ci95": _fmt_est(b_w5),
            "w5_fold_change_if_log10": _fold(b_w5),
            "slope_median_and_ci95": _fmt_est(b_sl),
            "confirmed_return_units_of_eligible": f"{ret['confirmed_return_units']}/{ret['baseline_eligible_units']}",
            "analysis_classification": cls,
            "cross_device_sync_status": "UNVERIFIED",
        })

    # 4) Missingness and Exclusion Summary preserving all Phase 25B/27B/27C categories
    fs_by_sk = {(r["modality_device_stratum"], r["source_feature"]): r for r in p25b_tables["fs"]}
    miss_excl_rows: list[dict[str, Any]] = []
    for mr in data["p27b_miss"]:
        sk = (mr["modality_device_stratum"], mr["source_feature"])
        tier = tier_lookup[sk]
        boot_w1 = p27c_by_key.get((sk[0], sk[1], "PARTICIPANT_EQUAL_WEIGHT", "post_000_030"))
        ret = p27b_ret_by_sk[sk]
        srow = p27b_slope_by_sk[sk]
        frow = fs_by_sk[sk]
        ev_u = int(mr["evaluated_units"])
        bl_u = int(mr["baseline_eligible_units"])
        miss_excl_rows.append({
            "modality_device_stratum": sk[0],
            "source_feature": sk[1],
            "outcome_tier": tier,
            "evaluated_units": ev_u,
            "baseline_eligible_units": bl_u,
            "baseline_ineligible_units": ev_u - bl_u,
            "low_var_floored_baseline_units": mr["baseline_stable_low_var_floored_units"],
            "all_5_bin_events": frow["all_5_bins_have_eligible_observation_events"],
            "complete_300s_events": frow["complete_300s_observation_events"],
            "slope_eligible_units": srow["eligible_channel_units"],
            "confirmed_return_units": ret["confirmed_return_units"],
            "right_censored_units_total": ret["right_censored_units_total"],
            "rc_observed_no_return_300s_units": ret["rc_observed_no_return_300s_units"],
            "rc_truncated_lt_300s_units": ret["rc_truncated_lt_300s_units"],
            "rc_incomplete_bins_300s_units": ret["rc_incomplete_bins_300s_units"],
            "rc_no_eligible_postictal_bins_units": ret["rc_no_eligible_postictal_bins_units"],
            "w1_bootstrap_ci_status": boot_w1["bootstrap_ci_status"] if boot_w1 else "EXCLUDED_TIER4",
            "imputation_or_zero_fill_applied": "False",
            "exclusion_or_caution_note": (
                "Tier-4 mandatory exclusion preserved as NaN"
                if tier == "TIER_4_EXCLUDED_INELIGIBLE"
                else ("Tier-3 sparse descriptive only" if tier == "TIER_3_SPARSE_DESCRIPTIVE_ONLY" else ("47-51% early postictal QRS loss MAR caution" if sk[0] == "ecg" else "Active"))
            ),
        })

    # 5) Mandatory Descriptive Sensitivity Checks (SEN_05 equal-weight vs event unweighted & SEN_08 balanced ECG)
    sen08_ecg_summary = _compute_sen08_balanced_ecg(p25b_tables)
    sen05_comparison = _compute_sen05_weight_comparison(p25b_tables, p27c_by_key)

    return {
        "mapping_rows": mapping_rows,
        "compliance_rows": compliance_rows,
        "hypothesis_result_rows": hypothesis_result_rows,
        "rq2_rows": rq2_rows,
        "effect_summary_rows": effect_summary_rows,
        "multiplicity_summary_rows": multiplicity_summary_rows,
        "miss_excl_rows": miss_excl_rows,
        "sen08_ecg": sen08_ecg_summary,
        "sen05_weight": sen05_comparison,
    }


def _compute_sen08_balanced_ecg(p25b_tables: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """SEN_08 descriptive sensitivity: balanced 5-bin ECG_MEAN_MEDIAN_HR subset vs available case."""
    by_ev: dict[str, dict[str, float]] = defaultdict(dict)
    ev_pid: dict[str, str] = {}
    for r in p25b_tables["dl"]:
        if r["modality_device_stratum"] == "ecg" and r["source_feature"] == "ECG_MEAN_MEDIAN_HR":
            ev_pid[r["event_id"]] = r["participant_id"]
            if r["delta_eligibility_status"] == "ELIGIBLE":
                by_ev[r["event_id"]][r["bin_name"]] = float(r["delta_value"])

    balanced_evs = sorted(ev for ev, bmap in by_ev.items() if len(bmap) == len(POSTICTAL_BINS))
    bal_by_pid: dict[str, list[str]] = defaultdict(list)
    for ev in balanced_evs:
        bal_by_pid[ev_pid[ev]].append(ev)

    bin_meds: dict[str, float] = {}
    for b in POSTICTAL_BINS:
        p_meds = [float(np.median([by_ev[ev][b] for ev in evs])) for evs in bal_by_pid.values()]
        bin_meds[b] = float(np.median(p_meds)) if p_meds else float("nan")
    return {
        "balanced_5bin_events": len(balanced_evs),
        "balanced_5bin_participants": len(bal_by_pid),
        "balanced_bin_medians": bin_meds,
    }


def _compute_sen05_weight_comparison(
    p25b_tables: dict[str, list[dict[str, str]]],
    p27c_by_key: dict[tuple[str, str, str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """SEN_05 descriptive sensitivity: equal participant weight vs unweighted event median."""
    targets = [
        ("eeg", "EEG_REL_DELTA", "post_180_300"),
        ("eeg", "EEG_SPECTRAL_ENTROPY", "post_180_300"),
        ("ecg", "ECG_MEAN_MEDIAN_HR", "post_000_030"),
        ("emg", "EMG_RMS_AMP_UV", "post_000_030"),
        ("acc_neck", "ACC_HP_DYN_VAR_G2", "post_000_030"),
        ("acc_chest", "ACC_HP_DYN_VAR_G2", "post_000_030"),
    ]
    by_skev: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for r in p25b_tables["dl"]:
        if r["delta_eligibility_status"] == "ELIGIBLE":
            by_skev[(r["modality_device_stratum"], r["source_feature"], r["bin_name"], r["event_id"])].append(float(r["delta_value"]))

    out: list[dict[str, Any]] = []
    for mod, fid, wbin in targets:
        ev_vals = [float(np.median(vals)) for (m, f, b, _), vals in by_skev.items() if m == mod and f == fid and b == wbin]
        p_row = p27c_by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", wbin)]
        out.append({
            "modality_device_stratum": mod,
            "source_feature": fid,
            "bin_name": wbin,
            "participant_equal_weight_median": p_row["observed_participant_median"],
            "n_participants": int(p_row["eligible_participants"]),
            "unweighted_event_median": fmt_val(float(np.median(ev_vals))) if ev_vals else "NaN",
            "n_events": len(ev_vals),
        })
    return out
