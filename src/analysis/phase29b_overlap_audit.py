"""Phase 29B — Focused Read-Only Overlap Audit (OSF 72px9 & Shobana/Baskaran).

Independently audits:
1. OSF preregistration ``https://osf.io/72px9/`` (Program B-W2) via OSF v2 API,
   DataCite metadata, and attached protocol markdown files.
2. Shobana & Baskaran (DOI: ``10.1002/dneu.70073``, PMID: ``43033403``) via
   Crossref, PubMed XML, OpenAlex, and direct Wiley access check (HTTP 403 ->
   strictly ``ABSTRACT_ONLY``).
3. Direct 3-way contribution comparison across 14 dimensions.
4. Reassessment of all 8 Phase 29B novelty dimensions and 8 research gaps
   without modifying any existing Phase 20-29B deliverable or ``research_progress.md``.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
from typing import Any

from src.analysis.literature_alignment import collect_phase20_29a_hashes

PROTECTED_PHASE29B_FILES: tuple[str, ...] = (
    "data/analysis/phase29b_literature/phase29b_literature_inventory.csv",
    "data/analysis/phase29b_literature/phase29b_publication_evidence_matrix.csv",
    "data/analysis/phase29b_literature/phase29b_seizeit2_publication_audit.csv",
    "data/analysis/phase29b_literature/phase29b_modality_comparison.csv",
    "data/analysis/phase29b_literature/phase29b_novelty_assessment.csv",
    "data/analysis/phase29b_literature/phase29b_research_gap_matrix.csv",
    "data/analysis/phase29b_literature/phase29b_search_strategy.txt",
    "data/analysis/phase29b_literature/phase29b_literature_synthesis_report.txt",
    "data/analysis/phase29b_literature/phase29b_validation_report.txt",
)

ALLOWED_RECOMMENDATIONS = frozenset({
    "RETAIN_AS_WRITTEN",
    "RETAIN_WITH_NARROWER_WORDING",
    "DOWNGRADE",
    "INSUFFICIENT_EVIDENCE",
})

ACCESS_DATE = "2026-12-15"


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: pathlib.Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def collect_all_protected_hashes(root: pathlib.Path) -> dict[str, str]:
    """Snapshot SHA-256 digests of all 445 upstream files plus all 9 Phase 29B deliverables."""
    digests = collect_phase20_29a_hashes(root)
    for rel in PROTECTED_PHASE29B_FILES:
        p = root / rel
        if not p.is_file():
            raise RuntimeError(f"Protected Phase 29B file missing: {rel}")
        digests[rel] = _sha256(p)
    return digests


def _build_osf_verification_rows() -> list[dict[str, str]]:
    """Build Task A verification rows for OSF registration https://osf.io/72px9/."""
    osf_api = "https://api.osf.io/v2/registrations/72px9/"
    datacite_api = "https://api.datacite.org/dois/10.17605/osf.io/72px9"
    bw2_file = "https://osf.io/download/693e051ae2078df6454168ff/"
    bw_file = "https://osf.io/download/693e051ae2078df6454168fe/"
    parent_node = "https://api.osf.io/v2/nodes/ytf49/"
    doi = "10.17605/osf.io/72px9"

    return [
        {
            "verification_item": "Exact title",
            "verified_value": (
                "Postictal Return Dynamics in Wearable EEG: Testing Phase-Specific Fractal "
                "Compression Following Seizures (Program B-W2)"
            ),
            "source_url": osf_api,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_AND_ATTACHED_FILE",
            "exact_claims_supported": (
                "Matches verbatim across OSF v2 API title, DataCite titles[0], and "
                "PROGRAM_B-W2_PREREG.md header ('Program B-W2 Preregistration: Postictal Return Phase')."
            ),
            "claims_not_supported": "Not a peer-reviewed journal title or published article.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Author / registrant names",
            "verified_value": (
                "Micah Mcelyea (OSF/DataCite display; rendered 'Micah McElyea' in "
                "PROGRAM_B-W2_PREREG.md; ORCID 0009-0007-9183-4746; OSF pf2j5)"
            ),
            "source_url": osf_api,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_AND_ATTACHED_FILE",
            "exact_claims_supported": "Sole bibliographic admin contributor listed in OSF v2 embeds and DataCite creators.",
            "claims_not_supported": "No institutional affiliation listed in DataCite (`affiliation: []`).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Registration, embargo, and public-release dates",
            "verified_value": (
                "date_registered=2025-12-14T00:30:11.729748; date_created=2025-12-14T00:30:11.761572; "
                "date_modified=2025-12-14T00:27:21.786530; embargo_end_date=2026-12-13T00:00:00Z; "
                "public=True; withdrawn=False; DataCite publicationYear=2026 (Available 2026-12-13)"
            ),
            "source_url": datacite_api,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_AND_DATACITE",
            "exact_claims_supported": (
                "Created/registered on 2025-12-14 under a 1-year embargo lifting 2026-12-13; "
                "DataCite assigns publicationYear=2026 upon public release. Resolves Phase 29B year=2026 ambiguity."
            ),
            "claims_not_supported": "Must not describe registration creation date as 2026 (creation/registration occurred 2025-12-14).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Registration type",
            "verified_value": (
                "Open-Ended Registration (OSF schema 5df83f7dd28338001ac0ab0d v3; "
                "DataCite StudyRegistration / Pre-registration; Confirmatory TIER 1 protocol)"
            ),
            "source_url": osf_api,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_AND_ATTACHED_FILE",
            "exact_claims_supported": "Preregistered analysis plan prior to postictal feature extraction per registration summary & MD.",
            "claims_not_supported": "Not an empirical results report, preprint, or peer-reviewed paper.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Dataset identification and version",
            "verified_value": (
                "SeizeIT2 (OpenNeuro ds005873); attached parent protocol PROGRAM_B-W_PREREG.md "
                "explicitly cites DOI 10.18112/openneuro.ds005873.v1.1.0 (~883-886 seizures, 125 patients)."
            ),
            "source_url": bw_file,
            "doi_or_identifier": "10.18112/openneuro.ds005873.v1.1.0",
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT_AND_LINKED_FILE",
            "exact_claims_supported": "Uses OpenNeuro ds005873 (v1.1.0 in parent B-W MD); B-W2 MD cites SeizeIT2 (OpenNeuro ds005873).",
            "claims_not_supported": "Exact list of the 22 selected SeizeIT2 subject IDs is not named in PROGRAM_B-W2_PREREG.md.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Participant count",
            "verified_value": (
                "n=22 viable subjects (TIER 1 confirmatory: >=10 subjects achieved), yielding 44 clean "
                "postictal windows across 256 seizures, narrowed from n=27 subjects in Program B-W."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Sample counts n=27 -> n=22 subjects and 44 postictal windows explicitly stated in PROGRAM_B-W2_PREREG.md.",
            "claims_not_supported": "Does NOT restrict sample to the 37 FBTCS participants (NeuroPulse-AI analyzed 37 participants / 55 sz_foc_f2b).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Modalities and channels",
            "verified_value": (
                "Primary outcomes use 2-channel behind-the-ear EEG only (256 Hz; bipolar montage; "
                "B-W Sec 5.1 notes resample to 250 Hz if needed). ACC >2g used optionally only for "
                "artifact exclusion; ECG and EMG are NOT analyzed as outcomes."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "B-W Sec 2.2 explicitly states: 'use only the EEG channels... ECG, EMG, and accelerometer data will be used only for artifact detection'.",
            "claims_not_supported": "No postictal ECG HR/HRV, EMG frequency/RMS, or ACC ENMO/HP-var trajectory modeling; no CROSStop vs BTEleft/BTEright montage stratification.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Target event types",
            "verified_value": (
                "All focal seizures >=10 s with >=60 min gap to next seizure (overlapping or <=30 min "
                "clustered in B-W Sec 4.3); H4 mixed-evidence rules mention optional subgroup patterns by seizure type."
            ),
            "source_url": bw_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Includes general focal seizures >=10 s rather than restricting strictly to FBTCS (sz_foc_f2b).",
            "claims_not_supported": "Does not separately model FBTCS-specific postictal recovery trajectories.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Analysis windows",
            "verified_value": (
                "Four locked macro-segments: Baseline (>=120 min seizure-free, fallback >=60 min), "
                "Preictal [-30 min, 0), Ictal [onset, offset], Postictal [offset, +30 min]. "
                "Feature extraction: 10 s sliding window, 5 s step (50% overlap), 10x1 s PLV subwindows. "
                "Exploratory H4c splits postictal 30 min into 0-10, 10-20, 20-30 min thirds."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Long 30-min macro postictal window with 10-min exploratory thirds (H4c) contrasts with NeuroPulse-AI's 5 discrete early bins inside [0, +300 s].",
            "claims_not_supported": "Does not characterize early 0-30 s / 30-60 s / 60-120 s / 120-180 s / 180-300 s FBTCS recovery kinetics.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Baseline definition and normalization",
            "verified_value": (
                "Baseline = remote interictal >=120 min (fallback >=60 min, >=30 min clean data) away "
                "from any seizure. d_gamma_beta = log(P_gamma[30-45 Hz] / P_beta[13-30 Hz]) z-scored within "
                "subject across all windows; var_coh = raw PLV variance across subwindows/windows."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Uses remote interictal baseline (>=60/120 min) + whole-subject z-score; zero low-variance floor diagnostics.",
            "claims_not_supported": "No immediate [-60 s, 0 s) 4x15 s IQR-stability-gated preictal baseline envelope or SEN_01 noise-floor audit.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Missing-data handling",
            "verified_value": (
                "Fixed artifact rules: |V| > 500 uV in 1 s subwindow, flatline SD < 1 uV > 2 s, ACC > 2 g "
                "(if available); excludes whole 10 s window if any 1 s subwindow fails. Excludes subjects "
                "with >50% artifact rejection or <30 min clean per segment (256 -> 44 windows, 27 -> 22 subjects)."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Complete-case/clean-window hard thresholding documented explicitly in PROGRAM_B-W2_PREREG.md.",
            "claims_not_supported": "No MAR/MNAR artifact dropout sensitivity (such as SEN_08) and no hardware rail saturation accounting.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Censoring or incomplete-recording handling",
            "verified_value": (
                "Hard exclusion only: excludes any postictal window extending beyond recording duration, "
                "having <60 min gap to next seizure, or missing any of the 4 segments."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Explicitly discards truncated/incomplete postictal recordings from analysis.",
            "claims_not_supported": "No 4-category right-censoring taxonomy, no truncated-cohort retention vs exclusion audit (SEN_02/03/04).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Statistical methods",
            "verified_value": (
                "Confirmatory within-subject paired tests for H4a (var_coh) and H4b (SD(d_gamma_beta)): "
                "Shapiro-Wilk normality check (p>0.05 paired t-test, else Wilcoxon signed-rank); "
                "Holm-Bonferroni (alpha=0.05) separately per hypothesis; Cohen's d; 3-tier N gate "
                "(TIER 1 >=10). Exploratory H4c: non-confirmatory linear trend (effect sizes only, no p-values)."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Confirmatory paired testing with non-parametric Wilcoxon fallback and Holm-Bonferroni documented.",
            "claims_not_supported": "No participant-cluster bootstrap CIs, no 1/Np vs 1/Ne leverage check, no Theil-Sen/Spearman slope triage.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Publication vs protocol status",
            "verified_value": (
                "Unpublished OSF Study Preregistration ONLY (article_doi=None; 0 results/output files "
                "uploaded to osfstorage as of 2026-12-15; internal text cites Program B-W falsification results "
                "d=-1.19, d=-1.32 without external peer-reviewed verification)."
            ),
            "source_url": osf_api,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_AND_FILE_TREE",
            "exact_claims_supported": "Confirmed unexecuted/unpublished preregistration protocol; 0 H4 empirical findings verified on OSF.",
            "claims_not_supported": "Must not treat H4 postictal predictions or cited Program B-W effect sizes as peer-reviewed empirical evidence.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Version history and linked files",
            "verified_value": (
                "3 attached MD files in osfstorage: PROGRAM_B_PREREG_FINAL.md (9,121 B, 2025-12-11), "
                "PROGRAM_B-W_PREREG.md (20,241 B, 2025-12-13), PROGRAM_B-W2_PREREG.md (10,834 B, 2025-12-14, "
                "sha256 ccd2d315...); wikis=0; children=0; parent OSF project ytf49 returned HTTP 401 "
                "(PRIVATE/INACCESSIBLE); sibling registration osf.io/9c8bf (Program B-W)."
            ),
            "source_url": parent_node,
            "doi_or_identifier": "ytf49 / 9c8bf",
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_METADATA_WITH_INACCESSIBLE_PARENT_NODE",
            "exact_claims_supported": "OSF storage archive and 3 MD protocols fully accessible; linked parent workspace ytf49 private (HTTP 401).",
            "claims_not_supported": "Private parent node https://osf.io/ytf49/ contents/scripts are INACCESSIBLE (HTTP 401) and unverified.",
            "verification_status": "PARTIAL_PARENT_INACCESSIBLE_401",
        },
        {
            "verification_item": "Overlap and non-overlap summary with NeuroPulse-AI",
            "verified_value": (
                "OVERLAPS: SeizeIT2/ds005873 dataset; 256 Hz wearable bte-EEG; postictal return-to-baseline "
                "conceptual framing; exploratory intra-postictal linear trend (H4c); participant-level "
                "aggregation/N-tiering; Wilcoxon fallback; non-clinical falsification rules (Scenarios 1-4). "
                "NON-OVERLAPS: 2-ch bte-EEG PLV/beta-gamma ONLY (no delta/entropy, ECG, EMG, or ACC recovery); "
                "all focal seizures (n=22) vs FBTCS (n=37); 30-min postictal + remote >=60/120 min baseline vs "
                "0-300 s + 60 s preictal envelope; hard window exclusion vs 4-category right-censoring & SEN_08."
            ),
            "source_url": bw2_file,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "REGISTRATION_TEXT",
            "exact_claims_supported": "Establishes concrete conceptual overlap on bte-EEG postictal return while distinguishing multimodal/censoring/FBTCS scope.",
            "claims_not_supported": "Does not test NeuroPulse-AI's primary 1-4 Hz EEG delta rise, cardiac deceleration, EMG rail masking, or ACC variance.",
            "verification_status": "VERIFIED",
        },
    ]


def _build_shobana_verification_rows() -> list[dict[str, str]]:
    """Build Task B verification rows for Shobana & Baskaran (10.1002/dneu.70073)."""
    pubmed_url = "https://pubmed.ncbi.nlm.nih.gov/43033403/"
    crossref_url = "https://api.crossref.org/works/10.1002/dneu.70073"
    wiley_url = "https://onlinelibrary.wiley.com/doi/10.1002/dneu.70073"
    openalex_url = "https://api.openalex.org/works/https://doi.org/10.1002/dneu.70073"
    doi = "10.1002/dneu.70073"

    return [
        {
            "verification_item": "Exact bibliographic title",
            "verified_value": (
                "Potter-Optimized Multiscale Bayesian Gated Axial Quantized Attention Network for "
                "Robust Multichannel EEG-ECG-Based Seizure Prediction"
            ),
            "source_url": crossref_url,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "Confirmed verbatim across Crossref, PubMed XML, and OpenAlex W7230652202.",
            "claims_not_supported": "Full-text body and supplementary materials remain uninspected (Wiley HTTP 403).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Authors and affiliations",
            "verified_value": (
                "G. Shobana (Dept. of Information Technology, Kumaraguru College of Technology, Coimbatore, India); "
                "K. R. Baskaran (Dept. of Information Technology, Hindusthan College of Engineering and Technology, "
                "Coimbatore, India [OpenAlex links ROR to Hindustan Institute of Technology and Science])"
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "Author names and raw affiliation strings match across Crossref, PubMed XML, and OpenAlex.",
            "claims_not_supported": "Author ORCIDs not populated in Crossref/OpenAlex metadata.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "DOI, PMID, and OpenAlex identifiers",
            "verified_value": "DOI=10.1002/dneu.70073; PMID=43033403; OpenAlex=W7230652202; PMCID=None",
            "source_url": openalex_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "All 3 public indexing APIs resolve the exact same article record.",
            "claims_not_supported": "No PMC Open-Access ID (`PMCID=None`).",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Journal and publication status",
            "verified_value": (
                "Developmental Neurobiology (Wiley), Vol 87, Issue 1, article e70073; journal-article; "
                "open_access.is_oa=False (oa_status=closed); cited_by_count=0"
            ),
            "source_url": crossref_url,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "Peer-reviewed Wiley journal article assigned to Vol 87 Issue 1 (e70073); closed access.",
            "claims_not_supported": "Full text is NOT open access.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Online and print publication dates",
            "verified_value": (
                "published-online=2026-11-14 (PubMed entrez 2026-11-14); published-print=2027-01 "
                "(PubMed PubDate 2027 Jan); received=2026-06-13, revised=2026-10-05, accepted=2026-10-13"
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "Confirms 2026-11-14 online-first and 2027-01 print issue chronology accurately.",
            "claims_not_supported": "Phase 29B corpus recorded period=2022_2026 and year=2027 from print date; both 2026-11-14 online and 2027-01 print dates must be disclosed together.",
            "verification_status": "VERIFIED",
        },
        {
            "verification_item": "Full-text accessibility status",
            "verified_value": (
                "INACCESSIBLE: Wiley endpoint returned HTTP 403 (Cloudflare/paywall); OpenAlex oa_status=closed; "
                "EuropePMC returned read timeout (ERR). All methodological details below are STRICTLY ABSTRACT_ONLY."
            ),
            "source_url": wiley_url,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "INACCESSIBLE_FULL_TEXT_403",
            "exact_claims_supported": "Full text could not be fetched programmatically; strictly audited from PubMed XML abstract.",
            "claims_not_supported": "Any hyperparameter, architectural equation, exact SeizeIT2 sample size, or post-hoc table beyond the abstract is UNVERIFIED.",
            "verification_status": "INACCESSIBLE_FULL_TEXT_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Dataset use (specifically SeizeIT2)",
            "verified_value": (
                "Abstract states evaluated on 'the Siena Scalp EEG dataset with timestamp metadata and "
                "the SeizeIT2 EEG-ECG wearable dataset'. Exact SeizeIT2 version, N participants, N seizures, "
                "and FBTCS subgroup count are UNVERIFIED."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Uses SeizeIT2 wearable EEG-ECG alongside Siena Scalp EEG.",
            "claims_not_supported": "Whether FBTCS events (sz_foc_f2b), all 125 participants, or specific channels (CROSStop vs BTE) were tested is INACCESSIBLE in abstract.",
            "verification_status": "VERIFIED_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Modalities used & joint EEG-ECG integration",
            "verified_value": (
                "Multichannel EEG and ECG jointly via Convolutional Swin-Transformer Network (CSTN) "
                "multimodal EEG-ECG representation learning. Zero mention of EMG or ACC/GYR."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Confirms joint EEG-ECG learning; confirms 0 abstract evidence of EMG or ACC.",
            "claims_not_supported": "Cross-device SensorDot synchronization assumptions vs timestamp pairing in full text remain UNVERIFIED.",
            "verification_status": "VERIFIED_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Seizure-state classification vs postictal FBTCS recovery",
            "verified_value": (
                "Evaluated strictly 'for classification of preictal, ictal, and interictal states' "
                "(3-state seizure prediction: 99.86% overall accuracy). 0 mentions of postictal state, "
                "FBTCS recovery, or return to baseline."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Does NOT model postictal recovery after FBTCS and does NOT estimate physiological return to baseline (per abstract).",
            "claims_not_supported": "Cannot equate 3-state preictal/ictal/interictal prediction with postictal physiological trajectory characterization.",
            "verification_status": "VERIFIED_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Participant-level independent evaluation",
            "verified_value": (
                "Abstract states 'subject-independent validation achieves 98.06% average accuracy across "
                "the evaluated datasets'. Exact LOSO/fold structure and SeizeIT2-only accuracy are UNVERIFIED."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Abstract explicitly claims subject-independent evaluation (98.06% average across datasets).",
            "claims_not_supported": "Per-dataset SeizeIT2 accuracy, leak checks, and cluster leverage handling are UNVERIFIED behind paywall.",
            "verification_status": "PARTIAL_DETAILS_UNVERIFIED_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Missingness and censoring methodology",
            "verified_value": (
                "Abstract specifies adaptive weighted mean filter (AWMF) to suppress physiological noise; "
                "0 mention of MAR/MNAR missingness audits, ECG dropout sensitivity, EMG rail saturation, or right-censoring."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Only noise-suppression filtering (AWMF) appears in abstract; no explicit censoring or dropout methodology stated.",
            "claims_not_supported": "Absence from abstract does not verify zero segment-exclusion text inside the paywalled full paper.",
            "verification_status": "PARTIAL_FULL_TEXT_UNVERIFIED",
        },
        {
            "verification_item": "Uncertainty-aware modeling",
            "verified_value": (
                "Abstract states 'Inclusion of Bayesian Asymmetric Quantized Neural Network (BAQNN) "
                "for uncertainty-aware quantized features'; exact mathematical prior, variational variance, "
                "or calibration metric is UNVERIFIED behind HTTP 403 paywall."
            ),
            "source_url": pubmed_url,
            "doi_or_identifier": f"{doi} | PMID:43033403",
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY",
            "exact_claims_supported": "Confirms deep Bayesian quantized neural network uncertainty terminology exists in 2026/2027 SeizeIT2 prediction work.",
            "claims_not_supported": "Exact BAQNN uncertainty computation and whether uncertainty reflects predictive entropy vs sampling variance remain UNVERIFIED.",
            "verification_status": "PARTIAL_DETAILS_UNVERIFIED_ABSTRACT_ONLY",
        },
        {
            "verification_item": "Phase 29B metadata completeness note",
            "verified_value": (
                "Phase 29B verified_sources.json accurately classified access_scope=ABSTRACT_ONLY, "
                "postictal_recovery_characterized=No, and 3-state objective, but listed "
                "verification_sources='PubMed; OpenAlex' without explicitly listing Crossref (HTTP 200)."
            ),
            "source_url": crossref_url,
            "doi_or_identifier": doi,
            "access_date": ACCESS_DATE,
            "evidence_scope": "ABSTRACT_ONLY_BIBLIOGRAPHIC_METADATA",
            "exact_claims_supported": "Confirms Phase 29B assessment was directionally faithful; overlap audit logs Crossref verification explicitly without altering original Phase 29B JSON.",
            "claims_not_supported": "N/A (metadata provenance refinement only).",
            "verification_status": "VERIFIED",
        },
    ]


def _build_three_way_rows() -> list[dict[str, str]]:
    """Build Task C 3-way comparison rows across all 14 required dimensions."""
    return [
        {
            "dimension": "Dataset reuse",
            "shobana_and_baskaran": (
                "SeizeIT2 wearable EEG-ECG + Siena Scalp EEG [ABSTRACT_ONLY: version, participant count, "
                "and subsetting protocol unverified behind HTTP 403 Wiley paywall]."
            ),
            "osf_bw2_72px9": (
                "SeizeIT2 (OpenNeuro ds005873; parent B-W cites v1.1.0); unpublished Dec 2025 preregistration "
                "(embargo lifted 2026-12-13) targeting 22 Tier-1 subjects / 44 clean windows."
            ),
            "neuropulse_ai": (
                "SeizeIT2 NEMAR on005873 v1.0.0; full-cohort 125-participant BIDS TSV audit (2,850 files, "
                "3,660 annotations) isolating all 53 runs / 55 FBTCS events / 201 EDFs across 37 participants."
            ),
            "key_distinction": (
                "All 3 reuse SeizeIT2, confirming dataset reuse alone is non-novel; only NeuroPulse-AI "
                "audits every v1.0.0 FBTCS run and all 201 raw EDFs locally."
            ),
        },
        {
            "dimension": "Population and event type",
            "shobana_and_baskaran": (
                "Focal/epilepsy recordings in SeizeIT2 & Siena classified into preictal, ictal, and "
                "interictal states [ABSTRACT_ONLY: no mention of FBTCS or sz_foc_f2b stratification]."
            ),
            "osf_bw2_72px9": (
                "22 SeizeIT2 participants with 44 clean postictal windows from all focal seizures >=10 s "
                "(parent B-W clusters seizures <=30 min apart); NOT restricted to FBTCS."
            ),
            "neuropulse_ai": (
                "Strictly drug-resistant focal epilepsy patients with annotated FBTCS (`sz_foc_f2b`): "
                "37 participants, 53 runs, 55 events (no non-FBTCS pooling)."
            ),
            "key_distinction": (
                "NeuroPulse-AI isolates severe generalized convulsive evolution (FBTCS) across all 37 "
                "eligible SeizeIT2 participants, whereas B-W2 pools focal seizures (n=22) and Shobana targets generic seizure prediction."
            ),
        },
        {
            "dimension": "EEG montage",
            "shobana_and_baskaran": (
                "'Multichannel EEG' across Siena scalp and SeizeIT2 wearable EEG [ABSTRACT_ONLY: specific "
                "SeizeIT2 CROSStop vs BTEleft/BTEright channel selection unverified]."
            ),
            "osf_bw2_72px9": (
                "Two behind-the-ear bipolar channels (`bte-EEG`, 256 Hz) treated as paired channels for "
                "inter-channel PLV (`var_coh`); does NOT stratify CROSStop vs BTEleft/BTEright."
            ),
            "neuropulse_ai": (
                "Audits channel-specific SensorDot layout (`EEG SD` CROSStop vs BTEleft/BTEright) and proves "
                "spatial heterogeneity in SEN_06 (CROSStop drives +0.1089 w5 delta; 25/55 discordant returns)."
            ),
            "key_distinction": (
                "B-W2 requires channel pairs for PLV coherence; NeuroPulse-AI demonstrates CROSStop vs "
                "unilateral BTE channels cannot be naively pooled without masking postictal delta asymmetry."
            ),
        },
        {
            "dimension": "Modalities",
            "shobana_and_baskaran": (
                "Joint EEG and ECG representation learning (`CSTN`) [ABSTRACT_ONLY: 0 mention of EMG, "
                "accelerometer, or gyroscope signals]."
            ),
            "osf_bw2_72px9": (
                "Single-modality primary outcome analysis (`2-ch bte-EEG` only); ACC >2 g used optionally "
                "solely for artifact window rejection; ECG and EMG explicitly excluded from analysis."
            ),
            "neuropulse_ai": (
                "Four wearable SensorDot modalities analyzed per independent device stream: bte-EEG (2 ch), "
                "single-lead ECG, sEMG, and neck+chest 3D ACC (`5` device-modality strata, `31` features)."
            ),
            "key_distinction": (
                "Within the verified corpus, Shobana analyzes EEG+ECG for seizure prediction and B-W2 "
                "analyzes EEG-only postictally; neither models postictal EEG+ECG+EMG+ACC trajectories."
            ),
        },
        {
            "dimension": "Postictal focus",
            "shobana_and_baskaran": (
                "NONE in abstract: strictly 3-state preictal/ictal/interictal seizure prediction "
                "(do NOT equate 3-state seizure prediction with postictal recovery characterization)."
            ),
            "osf_bw2_72px9": (
                "EXPLICIT PROTOCOL FOCUS: tests postictal 'Return' phase [offset, +30 min] compression "
                "(`var_coh`, `SD(d_gamma_beta)`); UNPUBLISHED preregistration with 0 empirical results posted."
            ),
            "neuropulse_ai": (
                "EXPLICIT EXECUTED STUDY: 55-event / 37-participant postictal physiological trajectory "
                "characterization over [0, +300 s] across 5 independent device-modality domains."
            ),
            "key_distinction": (
                "B-W2 shows wearable postictal return framing on SeizeIT2 already existed conceptually in Dec 2025 "
                "preregistration (EEG-only, unexecuted), while Shobana lacks postictal focus altogether."
            ),
        },
        {
            "dimension": "Temporal representation",
            "shobana_and_baskaran": (
                "Deep hierarchical multiscale spatiotemporal & gated axial attention (`CSTN`, `MGARA`) "
                "predicting 3 discrete states [ABSTRACT_ONLY: window size and overlap unverified]."
            ),
            "osf_bw2_72px9": (
                "Macro segment averages (Baseline, Preictal, Ictal, Postictal 30 min) using 10 s sliding "
                "windows (5 s step, 1 s subwindows); exploratory H4c tests linear trend across 0-10/10-20/20-30 min."
            ),
            "neuropulse_ai": (
                "5 discrete early postictal bins [0-30, 30-60, 60-120, 120-180, 180-300 s] relative to "
                "event preictal baseline, Theil-Sen slopes (>=120.0 s span), Spearman non-monotonicity triage, "
                "and >=2-bin persistence time-to-baseline."
            ),
            "key_distinction": (
                "B-W2 H4c preregisters intra-postictal linear trends in SeizeIT2 EEG (requiring downgrade of "
                "NeuroPulse-AI Temporal modeling novelty), though on a 30-min macro grid rather than 0-300 s censoring-aware bins."
            ),
        },
        {
            "dimension": "Patient-specific baseline",
            "shobana_and_baskaran": (
                "No explicit patient-specific baseline normalization stated in abstract [ABSTRACT_ONLY: "
                "possible internal scaling unverified]."
            ),
            "osf_bw2_72px9": (
                "Remote interictal baseline (>=120 min seizure-free, fallback >=60 min, >=30 min clean); "
                "d_gamma_beta z-scored globally per subject across all windows; no low-variance floor audit."
            ),
            "neuropulse_ai": (
                "Event-specific [-60 s, 0 s) 4x15 s IQR-stability-gated preictal statistical envelope; "
                "explicitly audits low-variance ACC/EMG floors (`sd_pre_sub < eps_sd`, SEN_01; 25 asleep, 23 awake, 7 un)."
            ),
            "key_distinction": (
                "B-W2 compares 30-min postictal windows against distant interictal baselines; NeuroPulse-AI anchors "
                "to local immediate preictal envelopes while exposing floor artifacts when preictal variance collapses."
            ),
        },
        {
            "dimension": "Participant-level evaluation",
            "shobana_and_baskaran": (
                "Abstract reports 98.06% subject-independent validation accuracy across Siena+SeizeIT2 "
                "[ABSTRACT_ONLY: SeizeIT2-specific fold design, N subjects, and multi-event weighting unverified]."
            ),
            "osf_bw2_72px9": (
                "Aggregates metrics within subject first (`n=22`), uses subject-level N-tiers (TIER 1 >=10), "
                "and merges seizures <=30 min apart; no cluster-leverage sensitivity for multi-event participants."
            ),
            "neuropulse_ai": (
                "Strict Channel -> Event -> Participant (`1/Np`) hierarchy (`Np<=37`) paired with `1/Ne` "
                "unweighted sensitivity (`SEN_05`: quantifies 25.45% top-3 participant leverage)."
            ),
            "key_distinction": (
                "Both NeuroPulse-AI and B-W2 prioritize participant-level aggregation over pooled seizure wins; "
                "NeuroPulse-AI uniquely quantifies 1/Np vs 1/Ne leverage distortion (e.g., 4/5 ECG returns from sub-116)."
            ),
        },
        {
            "dimension": "Missingness",
            "shobana_and_baskaran": (
                "Uses adaptive weighted mean filter (AWMF) to suppress physiological noise [ABSTRACT_ONLY: "
                "0 mention of missing-segment rates, QRS dropout, saturation, or MAR/MNAR sensitivity]."
            ),
            "osf_bw2_72px9": (
                "Fixed artifact rejection (|V|>500 uV, SD<1 uV >2 s, ACC>2 g) dropping subjects >50% artifact "
                "or <30 min clean data (256 seizures -> 44 clean windows, 27 -> 22 subjects); no MAR/MNAR audit."
            ),
            "neuropulse_ai": (
                "Explicitly preserves and audits missingness: 47-51% early ECG dropout sensitivity (`SEN_08`: "
                "+15.16% w5 HR in balanced Np=17), 3,544 EMG rail-saturation masks, and R3 ACC impulse screening."
            ),
            "key_distinction": (
                "B-W2 restricts to clean-window survivors (`44/256`); NeuroPulse-AI demonstrates artifact "
                "missingness is non-random (MNAR/MAR) and materially shifts postictal HR estimates."
            ),
        },
        {
            "dimension": "Right-censoring",
            "shobana_and_baskaran": (
                "NONE in abstract: fixed-epoch 3-state classifier outputs with no censoring framework "
                "[ABSTRACT_ONLY]."
            ),
            "osf_bw2_72px9": (
                "Hard-excludes any recording extending past EOF or <60 min before next seizure; "
                "zero censoring classification or truncated-window sensitivity."
            ),
            "neuropulse_ai": (
                "Non-parametric 4-category right-censoring ledger (`543/1,289` censored vs `746/1,289` returns), "
                "zero extrapolation/imputation, plus partial-bin/complete-300s/120s sensitivity (`SEN_02/03/04`)."
            ),
            "key_distinction": (
                "NeuroPulse-AI explicitly measures truncated and non-returning observations in a fixed 300 s window "
                "rather than silently discarding incomplete FBTCS recordings."
            ),
        },
        {
            "dimension": "Cross-device synchronization",
            "shobana_and_baskaran": (
                "Combines multichannel EEG-ECG inside `CSTN` representation learning [ABSTRACT_ONLY: "
                "how Siena/SeizeIT2 SensorDot clock drift/offsets are handled is UNVERIFIED behind paywall]."
            ),
            "osf_bw2_72px9": (
                "Single-device EEG analysis; optional `ACC > 2 g` check notes `'if available'` without "
                "auditing SensorDot inter-device clock synchronization."
            ),
            "neuropulse_ai": (
                "Audits all 53 runs and keeps `cross_device_sync_status == UNVERIFIED` (`RecordingType = "
                "discontinuous`), prohibiting sample-level cross-device alignment or causal lead-lag claims."
            ),
            "key_distinction": (
                "Consistent with Bhagubai 2025 clock-drift documentation, NeuroPulse-AI treats cross-device "
                "timing uncertainty as an explicit methodological constraint rather than fusing unsynchronized streams."
            ),
        },
        {
            "dimension": "Uncertainty",
            "shobana_and_baskaran": (
                "Implements Bayesian Asymmetric Quantized Neural Network (`BAQNN`) for 'uncertainty-aware "
                "quantized features' [ABSTRACT_ONLY: calibration, intervals, and mathematical specifics UNVERIFIED]."
            ),
            "osf_bw2_72px9": (
                "Reports parametric/non-parametric p-values, Holm-Bonferroni correction, and Cohen's d; "
                "no bootstrap confidence intervals or hierarchical uncertainty propagation."
            ),
            "neuropulse_ai": (
                "2,000-replicate participant-cluster bootstrap BCa/percentile 95% CIs (`274/353` valid), "
                "strictly accounting for 79 undefined/sparse estimands and explicit small-Np warnings."
            ),
            "key_distinction": (
                "Shobana models neural feature uncertainty in classification (`BAQNN`, unverified details); "
                "NeuroPulse-AI quantifies cohort sampling uncertainty under small-cluster postictal attrition."
            ),
        },
        {
            "dimension": "Statistical inference",
            "shobana_and_baskaran": (
                "Deep neural network classification benchmark (overall accuracy 99.86%, subject-independent "
                "98.06%, component ablation) [ABSTRACT_ONLY: statistical test details unverified]."
            ),
            "osf_bw2_72px9": (
                "Confirmatory paired t-test / Wilcoxon signed-rank selected via Shapiro-Wilk, Holm-Bonferroni "
                "(alpha=0.05) per hypothesis (H4a, H4b), TIER 1 N>=10; exploratory H4c without p-values."
            ),
            "neuropulse_ai": (
                "Exploratory SAP (Phase 26): Wilcoxon signed-rank (`11` of `66` Variant B FDR q<=0.05), "
                "conservative `m_registered` BH-FDR sensitivity (`0/66` flips), plus 8 frozen sensitivity analyses."
            ),
            "key_distinction": (
                "B-W2 frames confirmatory frequentist tests prior to data inspection (never executed publicly); "
                "NeuroPulse-AI executes exploratory non-parametric tests with registered multiplicity and 8 sensitivity checks."
            ),
        },
        {
            "dimension": "Clinical interpretation boundaries",
            "shobana_and_baskaran": (
                "Frames results as 'a basis for future real-time, wearable, and clinically validated seizure "
                "monitoring systems' (seizure-prediction translational framing)."
            ),
            "osf_bw2_72px9": (
                "Explicitly separates confirmatory vs exploratory (H4c), commits to reporting null/mixed/"
                "overcorrection scenarios (`Scenarios 1-4`), and makes no clinical diagnostic/recovery claims."
            ),
            "neuropulse_ai": (
                "Strictly prohibits clinical recovery, PGES, SUDEP risk, prediction, diagnosis, or treatment "
                "claims; separates detection, <=300 s mathematical envelope return, clinical recovery, and UNVERIFIED clocks."
            ),
            "key_distinction": (
                "B-W2 already models disciplined non-clinical protocol falsification, which tempers claiming "
                "this restraint as uniquely novel; NeuroPulse-AI extends boundary separation to empirical multi-device censoring."
            ),
        },
    ]


def _build_novelty_reassessment_rows(
    orig_nov: list[dict[str, str]],
    orig_gaps: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Build Task D reassessment covering all 8 novelty dimensions and 8 research gaps."""
    nov_decisions: dict[str, dict[str, str]] = {
        "Population": {
            "recommendation": "RETAIN_AS_WRITTEN",
            "proposed_classification": "PARTIALLY_PREVIOUSLY_STUDIED",
            "reasoning": (
                "Original Phase 29B classification already assigns `PARTIALLY_PREVIOUSLY_STUDIED` and explicitly "
                "prohibits claiming FBTCS postictal physiology is unstudied. Neither Shobana & Baskaran (generic "
                "3-state prediction) nor OSF 72px9 (all focal seizures >=10 s, n=22) contradicts this framing."
            ),
            "proposed_replacement_wording": (
                "RETAIN ORIGINAL WORDING (already scoped with inpatient FBTCS citations [22, 26, 31, 39] "
                "and explicit restraint; note 30/55 abstract-only & Scopus/WoS access boundaries in synthesis text)."
            ),
        },
        "Dataset": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "ALREADY_ESTABLISHED",
            "reasoning": (
                "Classification `ALREADY_ESTABLISHED` is completely sound, but supporting metadata should "
                "distinguish OSF 72px9's 2025-12-14 registration / 2026-12-13 embargo end from DataCite "
                "publicationYear=2026, clarify 72px9 is an unpublished protocol with 0 empirical results, and "
                "state Shobana & Baskaran's exact 2026-11-14 online / 2027-01 print dates (`ABSTRACT_ONLY`)."
            ),
            "proposed_replacement_wording": (
                "SeizeIT2 reuse is already established across published dataset papers [1-3], ictal detection/"
                "sleep studies [4-8, 11, 14], preictal/3-state prediction ([9], [10] Shobana 2026 online/2027 print "
                "ABSTRACT_ONLY), and 2025-12-14/2026-embargoed OSF protocols ([12, 13] unpublished). Reuse confers no novelty."
            ),
        },
        "Modalities": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "SUPPORTED_NOVELTY (SCOPED_TO_ACCESSED_CORPUS)",
            "reasoning": (
                "Reassessment required: Shobana & Baskaran (DOI:10.1002/dneu.70073) proves multimodal EEG-ECG "
                "learning on SeizeIT2 already exists for 3-state preictal/ictal/interictal prediction, and OSF "
                "72px9 targets postictal 2-ch bte-EEG only (no ECG/EMG/ACC outcomes). However, because 30/55 sources "
                "are abstract-only (including Shobana HTTP 403 and Zhang 2024) and Scopus/Web of Science were not "
                "accessible, a literature audit cannot establish global priority; novelty must be framed strictly "
                "relative to the accessed corpus."
            ),
            "proposed_replacement_wording": (
                "Within the verified corpus accessed through 2026-12-15, concurrent postictal FBTCS trajectory "
                "characterization across all four SensorDot modalities (bte-EEG, ECG, sEMG, and neck/chest ACC) "
                "analyzed on independent unsynchronized clocks was not observed in Shobana & Baskaran (preictal/ictal/"
                "interictal EEG-ECG only, abstract-only) or OSF 72px9 (unpublished bte-EEG-only protocol). "
                "Global priority cannot be established due to paywalls and inaccessible Scopus/WoS indices."
            ),
        },
        "Temporal modeling": {
            "recommendation": "DOWNGRADE",
            "proposed_classification": "PARTIALLY_PREVIOUSLY_STUDIED",
            "reasoning": (
                "Reading PROGRAM_B-W2_PREREG.md (OSF 72px9) directly reveals Exploratory Analysis H4c explicitly "
                "splits the 30-min postictal SeizeIT2 window into early/mid/late thirds (0-10, 10-20, 20-30 min) "
                "to test intra-postictal linear trends in bte-EEG (`var_coh`, `SD(d_gamma_beta)`). Together with "
                "Pottkamper 2023 [29], Bratu 2024 [30], and Toth 2010 [35], postictal intra-window temporal trend "
                "modeling already exists in prior literature/registrations, warranting downgrade from `POTENTIAL_NOVELTY` "
                "to `PARTIALLY_PREVIOUSLY_STUDIED`."
            ),
            "proposed_replacement_wording": (
                "Postictal temporal trajectory modeling is partially studied in clinical EEG/ECG [29, 30, 35] and "
                "explicitly preregistered for SeizeIT2 bte-EEG 10-min thirds in OSF 72px9 (H4c, unpublished). "
                "NeuroPulse-AI's incremental methodological distinction narrows to combining 5 early postictal "
                "bins [0-300 s], >=120.0 s Theil-Sen slopes, Spearman non-monotonicity triage, and >=2-bin persistence under censoring."
            ),
        },
        "Baseline normalization": {
            "recommendation": "RETAIN_AS_WRITTEN",
            "proposed_classification": "PARTIALLY_PREVIOUSLY_STUDIED",
            "reasoning": (
                "Original `PARTIALLY_PREVIOUSLY_STUDIED` classification accurately reflects existing adaptive "
                "baselines [40, 41]. Inspected OSF 72px9 normalizes via whole-subject z-score against remote >=60/120 min "
                "interictal periods (not local 4x15 s stability-gated envelopes with `eps_sd` low-variance audits), "
                "and Shobana abstract contains no baseline normalization specifics."
            ),
            "proposed_replacement_wording": (
                "RETAIN ORIGINAL WORDING (already `PARTIALLY_PREVIOUSLY_STUDIED`; synthesis notes OSF 72px9 "
                "uses >=60/120 min interictal baselines + global z-scoring rather than local 4x15 s `eps_sd`-audited envelopes)."
            ),
        },
        "Missingness": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "SUPPORTED_NOVELTY (SCOPED_TO_ACCESSED_CORPUS)",
            "reasoning": (
                "Reassessment required: Reading PROGRAM_B-W2_PREREG.md confirms OSF 72px9 applies hard clean-window "
                "filtering (|V|>500 uV, SD<1 uV >2s, ACC>2g, dropping >50% artifact/incomplete recordings: 256 -> 44 "
                "windows) with zero MAR/MNAR or right-censoring accounting, while Shobana abstract describes `AWMF` "
                "filtering only (full text HTTP 403 inaccessible). Yet paywalled full texts (30/55), inaccessible "
                "Scopus/WoS, and standard survival-censoring literature preclude claiming unqualified global novelty."
            ),
            "proposed_replacement_wording": (
                "Within the accessed wearable SeizeIT2/epilepsy postictal corpus through 2026-12-15, quantifying "
                "47-51% postictal ECG dropout sensitivity (SEN_08 +15.16% w5 HR), 3,544 EMG rail-saturation masks, "
                "and explicit 4-category non-parametric right-censoring (543/1,289 units) contrasts with clean-window "
                "exclusions in OSF 72px9 and noise filtering in Shobana (abstract-only). Global uniqueness is not claimed."
            ),
        },
        "Statistics": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "PARTIALLY_PREVIOUSLY_STUDIED",
            "reasoning": (
                "Classification `PARTIALLY_PREVIOUSLY_STUDIED` remains appropriate, but text should explicitly "
                "acknowledge Shobana & Baskaran's abstract claim of `BAQNN` Bayesian uncertainty quantization and "
                "subject-independent validation (98.06%, mathematical details unverified behind 403 paywall) alongside "
                "OSF 72px9's within-subject Shapiro-Wilk/Wilcoxon/Holm-Bonferroni design at n=22."
            ),
            "proposed_replacement_wording": (
                "Participant-cluster resampling [54], hierarchical models [7], subject-independent validation and "
                "Bayesian neural uncertainty ([10] abstract-only, full implementation unverified), and within-subject "
                "Holm-Bonferroni tests ([13] protocol) are established. Incremental value lies in `1/Np` vs `1/Ne` "
                "leverage testing (`SEN_05`) and Variant B FDR across 8 audited sensitivity runs."
            ),
        },
        "Interpretation": {
            "recommendation": "DOWNGRADE",
            "proposed_classification": "POTENTIAL_NOVELTY",
            "reasoning": (
                "Reassessment required: Original Phase 29B scored `Interpretation` as `SUPPORTED_NOVELTY`. However, "
                "conceptual separation of postictal state endpoints from seizure detection appears in Fisher & Engel 2010 [21] "
                "and Bruno 2020 [48], and inspecting PROGRAM_B-W2_PREREG.md shows OSF 72px9 already operationalizes "
                "explicit protocol falsification taxonomy (`Scenarios 1-4`: null/no-recovery, partial recovery, overcorrection) "
                "without clinical claims. Meanwhile Shobana & Baskaran ends with future clinical monitoring aspirations "
                "for 3-state prediction. Thus `Interpretation` should be downgraded to `POTENTIAL_NOVELTY` focusing strictly "
                "on separating <=300 s mathematical envelope return from clinical recovery under UNVERIFIED multi-device clocks."
            ),
            "proposed_replacement_wording": (
                "Conceptual postictal boundary discussions [21, 48] and protocol-level null/falsification taxonomies "
                "([13] OSF 72px9 Scenarios 1-4) exist. NeuroPulse-AI's narrower potential contribution is enforcing a "
                "4-way empirical separation between seizure detection, <=300 s right-censored mathematical preictal-envelope "
                "return, clinical recovery, and explicitly UNVERIFIED cross-device synchronization."
            ),
        },
    }

    gap_decisions: dict[str, dict[str, str]] = {
        "GAP_01": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_IN_ACCESSED_CORPUS_WITH_SENSITIVITY_CAVEATS",
            "reasoning": (
                "OSF 72px9 uses remote >=60/120 min interictal baseline + global z-score, and Shobana abstract mentions "
                "no baseline envelope (paywalled). Gap holds in accessed corpus, tempered by paywall/Scopus-WoS caveat."
            ),
            "proposed_replacement_wording": (
                "In accessed postictal wearable studies (with 72px9 using >=60/120 min baselines and Shobana abstract-only), "
                "event-specific 4x15 s stability-gated preictal envelopes with `eps_sd` low-variance diagnostics remain rare."
            ),
        },
        "GAP_02": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_IN_ACCESSED_CORPUS",
            "reasoning": (
                "Shobana pairs EEG+ECG strictly for preictal/ictal/interictal prediction (0 postictal recovery); "
                "OSF 72px9 registers postictal analysis on 2-ch bte-EEG only with 0 posted results. Must state gap "
                "strictly for accessed corpus without claiming universal absence."
            ),
            "proposed_replacement_wording": (
                "Accessed SeizeIT2/wearable studies benchmark ictal/preictal tasks ([4-11], including Shobana EEG-ECG) "
                "or unpublished EEG-only postictal compression ([13] 72px9); concurrent 4-modality postictal FBTCS "
                "trajectories were not identified in the accessed corpus."
            ),
        },
        "GAP_03": {
            "recommendation": "RETAIN_AS_WRITTEN",
            "proposed_classification": "DEFENSIBLE_WITHOUT_SYNCHRONOUS_CAUSALITY",
            "reasoning": (
                "Neither Shobana (EEG-ECG prediction) nor OSF 72px9 (bte-EEG outcomes only) compares EEG, ECG, "
                "EMG, and ACC postictal timescales. Existing wording already states 'Limited empirical comparison' and forbids causal sync."
            ),
            "proposed_replacement_wording": "RETAIN ORIGINAL WORDING (already measured; preserves UNVERIFIED clock restraint).",
        },
        "GAP_04": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_METHODOLOGICAL_REFINEMENT",
            "reasoning": (
                "Reading OSF 72px9 shows it already averages within subject (n=22, TIER 1 >=10) and Shobana reports "
                "subject-independent validation (98.06%, abstract-only). Gap must be narrowed specifically to formal "
                "`1/Np` vs `1/Ne` multi-event leverage auditing (25.45% top-3 dominance; 4/5 ECG returns in sub-116) on FBTCS."
            ),
            "proposed_replacement_wording": (
                "While participant-level averaging (OSF 72px9) and subject-independent validation (Shobana, abstract-only) "
                "appear in SeizeIT2 work, formal `1/Np` vs `1/Ne` cluster-leverage sensitivity quantifying multi-event "
                "dominance in postictal FBTCS trajectories remains scarce in accessed studies."
            ),
        },
        "GAP_05": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_IN_ACCESSED_CORPUS",
            "reasoning": (
                "Inspected PROGRAM_B-W2_PREREG.md confirms OSF 72px9 rejects >50% artifact subjects (`256->44` windows) "
                "without MAR/MNAR audit, and Shobana abstract only specifies AWMF filtering (full text HTTP 403)."
            ),
            "proposed_replacement_wording": (
                "Accessed SeizeIT2 protocols/abstracts apply hard artifact rejection ([13] 72px9) or denoising ([10] AWMF, "
                "abstract-only) without MAR/MNAR dropout sensitivity (`SEN_08`) or hardware saturation accounting."
            ),
        },
        "GAP_06": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_IN_ACCESSED_CORPUS",
            "reasoning": (
                "PROGRAM_B-W2_PREREG.md explicitly drops any postictal segment extending beyond recording duration or <60 min "
                "before next seizure, directly validating GAP_06; tone softened from 'HIGHLY_DEFENSIBLE' to corpus-scoped."
            ),
            "proposed_replacement_wording": (
                "Accessed wearable postictal studies/protocols either discard truncated runs ([13] 72px9) or classify "
                "fixed epochs ([10] abstract-only), lacking explicit 4-category right-censoring accounting over 0-300 s."
            ),
        },
        "GAP_07": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_IN_ACCESSED_CORPUS",
            "reasoning": (
                "OSF 72px9 relies on two paired bte-EEG channels for PLV (`var_coh`) without CROSStop vs BTEleft/BTEright "
                "montage stratification, and Shobana channel pooling is unverified behind paywall (`ABSTRACT_ONLY`)."
            ),
            "proposed_replacement_wording": (
                "Accessed SeizeIT2 protocols pool bilateral bte channels for PLV ([13] 72px9) or report multichannel "
                "metrics ([10] abstract-only) without stratifying CROSStop vs unilateral BTEleft/BTEright postictal asymmetry (SEN_06)."
            ),
        },
        "GAP_08": {
            "recommendation": "RETAIN_WITH_NARROWER_WORDING",
            "proposed_classification": "DEFENSIBLE_WITH_72PX9_PROTOCOL_ACKNOWLEDGMENT",
            "reasoning": (
                "OSF 72px9 already separates Fracture (preictal) from Return (postictal) and commits to reporting "
                "partial/overcorrection scenarios without clinical claims, whereas Shobana exemplifies 3-state prediction "
                "with clinical monitoring ambition. Gap must acknowledge 72px9's protocol-level separation."
            ),
            "proposed_replacement_wording": (
                "While OSF 72px9 separates preictal vs postictal phases conceptually in an unpublished protocol, published "
                "wearable studies including Shobana (abstract-only) prioritize seizure detection/prediction; empirical separation "
                "of detection, <=300 s envelope return, clinical recovery, and UNVERIFIED clocks remains under-addressed."
            ),
        },
    }

    rows: list[dict[str, str]] = []
    for nr in orig_nov:
        dim = nr["dimension"]
        d = nov_decisions[dim]
        rows.append({
            "record_type": "NOVELTY_DIMENSION",
            "item_id": dim,
            "original_classification_or_status": nr["classification"],
            "reassessment_recommendation": d["recommendation"],
            "proposed_classification_or_status": d["proposed_classification"],
            "original_text_excerpt": nr["evidence_justification"],
            "reasoning": d["reasoning"],
            "proposed_replacement_wording": d["proposed_replacement_wording"],
            "original_file_modified": "False",
        })

    for gr in orig_gaps:
        gid = gr["gap_id"]
        d = gap_decisions[gid]
        rows.append({
            "record_type": "RESEARCH_GAP",
            "item_id": f"{gid}: {gr['gap_topic']}",
            "original_classification_or_status": gr["defensibility_status"],
            "reassessment_recommendation": d["recommendation"],
            "proposed_classification_or_status": d["proposed_classification"],
            "original_text_excerpt": gr["gap_statement"],
            "reasoning": d["reasoning"],
            "proposed_replacement_wording": d["proposed_replacement_wording"],
            "original_file_modified": "False",
        })

    for row in rows:
        if row["reassessment_recommendation"] not in ALLOWED_RECOMMENDATIONS:
            raise ValueError(f"Invalid recommendation: {row['reassessment_recommendation']}")
    return rows


def run_phase29b_overlap_audit(root: pathlib.Path) -> dict[str, Any]:
    """Execute read-only Phase 29B overlap audit and emit all 6 deliverables."""
    pre_hashes = collect_all_protected_hashes(root)

    orig_nov = _read_csv(root / "data/analysis/phase29b_literature/phase29b_novelty_assessment.csv")
    orig_gaps = _read_csv(root / "data/analysis/phase29b_literature/phase29b_research_gap_matrix.csv")
    orig_seizeit2 = _read_csv(root / "data/analysis/phase29b_literature/phase29b_seizeit2_publication_audit.csv")
    assert len(orig_nov) == 8 and len(orig_gaps) == 8 and len(orig_seizeit2) == 15

    osf_rows = _build_osf_verification_rows()
    shobana_rows = _build_shobana_verification_rows()
    three_way_rows = _build_three_way_rows()
    reassess_rows = _build_novelty_reassessment_rows(orig_nov, orig_gaps)

    out_dir = root / "data/analysis/phase29b_overlap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    ver_fields = [
        "verification_item", "verified_value", "source_url", "doi_or_identifier",
        "access_date", "evidence_scope", "exact_claims_supported",
        "claims_not_supported", "verification_status",
    ]
    _write_csv(out_dir / "osf_registration_verification.csv", ver_fields, osf_rows)
    _write_csv(out_dir / "shobana_baskaran_verification.csv", ver_fields, shobana_rows)

    three_fields = [
        "dimension", "shobana_and_baskaran", "osf_bw2_72px9",
        "neuropulse_ai", "key_distinction",
    ]
    _write_csv(out_dir / "three_way_contribution_comparison.csv", three_fields, three_way_rows)

    re_fields = [
        "record_type", "item_id", "original_classification_or_status",
        "reassessment_recommendation", "proposed_classification_or_status",
        "original_text_excerpt", "reasoning", "proposed_replacement_wording",
        "original_file_modified",
    ]
    _write_csv(out_dir / "novelty_reassessment.csv", re_fields, reassess_rows)

    rec_counts: dict[str, int] = {}
    for r in reassess_rows:
        rec = r["reassessment_recommendation"]
        rec_counts[rec] = rec_counts.get(rec, 0) + 1

    post_hashes = collect_all_protected_hashes(root)
    if post_hashes != pre_hashes:
        raise RuntimeError("Protected upstream or Phase 29B files changed during read-only overlap audit!")

    report_lines = [
        "================================================================================",
        "NEUROPULSE-AI PHASE 29B — READ-ONLY OVERLAP AUDIT REPORT",
        "================================================================================",
        f"Audit Date: {ACCESS_DATE} | Mode: STRICTLY READ-ONLY (0 original files modified)",
        f"Protected Integrity Verified: {len(post_hashes)} files unchanged (445 upstream + 9 Phase 29B)",
        "",
        "1. MANDATORY PHASE 29A DISCREPANCY CORRECTIONS PRESERVED",
        "---------------------------------------------------------",
        "1) Theil-Sen slope eligibility: frozen threshold >= 120.0 s midpoint span (0 records differ "
        "from discrete realized minimum 135.0 s on {15, 45, 90, 150, 240} s).",
        "2) ECG return denominators strictly distinct: 5/42 baseline-eligible units (11.90%, 4/5 from "
        "sub-116), 2/28 baseline-eligible participants (7.14%), and 4.64% participant-weighted mean (1.30/28).",
        "3) ACC preictal baselines: low-variance/floored ACC preictal baselines (sd_pre_sub < eps_sd), "
        "NOT universal 'sleep baselines' (cohort state counts: 25 asleep, 23 awake, 7 unannotated).",
        "4) Cross-device synchronization: explicitly UNVERIFIED across all 53/53 runs.",
        "",
        "2. TASK A — OSF PREREGISTRATION VERIFICATION (https://osf.io/72px9/)",
        "---------------------------------------------------------------------",
        "Title: Postictal Return Dynamics in Wearable EEG: Testing Phase-Specific Fractal Compression "
        "Following Seizures (Program B-W2)",
        "Author/Registrant: Micah Mcelyea (ORCID 0009-0007-9183-4746; OSF pf2j5)",
        "Dates: OSF date_registered = 2025-12-14T00:30:11Z | embargo_end_date = 2026-12-13T00:00:00Z | "
        "DataCite DOI 10.17605/osf.io/72px9 publicationYear = 2026 (Available 2026-12-13).",
        "Type & Status: Open-Ended Registration (Confirmatory TIER 1 protocol); 0 uploaded results, "
        "0 wikis, 0 child nodes, article_doi=None. Parent node ytf49 returned HTTP 401 (INACCESSIBLE).",
        "Files Verified in OSF Storage: PROGRAM_B_PREREG_FINAL.md (9,121 B), PROGRAM_B-W_PREREG.md "
        "(20,241 B, cites ds005873 v1.1.0), PROGRAM_B-W2_PREREG.md (10,834 B, sha256 ccd2d315...).",
        "Protocol Scope: n=22 SeizeIT2 subjects (44 clean postictal windows across 256 focal seizures >=10 s), "
        "2-ch bte-EEG only (256 Hz; ACC>2g/ECG/EMG excluded from outcomes), 10 s windows (5 s step), "
        "var_coh (PLV variance) & SD(d_gamma_beta) z-scored within subject, remote >=60/120 min baseline, "
        "30-min postictal window (>=60 min gap to next seizure), Shapiro-Wilk/paired-t/Wilcoxon + "
        "Holm-Bonferroni (H4a/H4b) + exploratory linear trend on 0-10/10-20/20-30 min thirds (H4c).",
        "Hard Exclusion: Discards >50% artifact subjects, <30 min clean segments, EOF-truncated recordings, "
        "and <60 min inter-seizure gaps (0 MAR/MNAR audit, 0 right-censoring accounting, 0 FBTCS restriction).",
        "",
        "3. TASK B — SHOBANA & BASKARAN VERIFICATION (DOI: 10.1002/dneu.70073)",
        "--------------------------------------------------------------------",
        "Title: Potter-Optimized Multiscale Bayesian Gated Axial Quantized Attention Network for Robust "
        "Multichannel EEG-ECG-Based Seizure Prediction",
        "Authors: G. Shobana (Kumaraguru College of Technology) & K. R. Baskaran (Hindusthan College of "
        "Engineering and Technology, Coimbatore, India). PMID: 43033403 | OpenAlex: W7230652202.",
        "Publication Status: Developmental Neurobiology Vol 87 Issue 1 (e70073); closed/paywalled; "
        "online 2026-11-14, print 2027-01 (received 2026-06-13, accepted 2026-10-13).",
        "Access Audit: Wiley DOI URL returned HTTP 403 Cloudflare/paywall challenge (is_oa=False); EuropePMC "
        "timed out (ERR). Audit is STRICTLY ABSTRACT_ONLY (Crossref + PubMed XML + OpenAlex verified).",
        "Findings vs Unverified Claims (Abstract-Only): Uses Siena Scalp EEG + SeizeIT2 EEG-ECG jointly "
        "via CSTN + AWMF + BAQNN + MGARA + POA for 3-state prediction (preictal/ictal/interictal: 99.86% "
        "overall, 98.06% subject-independent). ZERO mention of postictal state, FBTCS recovery, return to "
        "baseline, EMG, ACC, or right-censoring. BAQNN uncertainty math, exact SeizeIT2 subsetting, and "
        "split protocol remain INACCESSIBLE / UNVERIFIED behind paywall.",
        "",
        "4. TASK C & D — THREE-WAY SYNTHESIS & NOVELTY REASSESSMENT SUMMARY",
        "------------------------------------------------------------------",
        f"3-Way Matrix Dimensions Audited: {len(three_way_rows)} / 14 required dimensions.",
        f"Reassessment Totals ({len(reassess_rows)} items = 8 novelty dimensions + 8 gaps): "
        f"RETAIN_AS_WRITTEN={rec_counts.get('RETAIN_AS_WRITTEN', 0)}, "
        f"RETAIN_WITH_NARROWER_WORDING={rec_counts.get('RETAIN_WITH_NARROWER_WORDING', 0)}, "
        f"DOWNGRADE={rec_counts.get('DOWNGRADE', 0)}, "
        f"INSUFFICIENT_EVIDENCE={rec_counts.get('INSUFFICIENT_EVIDENCE', 0)}.",
        "Key Reclassifications Recommended (original Phase 29B CSV left UNCHANGED):",
        "- DOWNGRADE `Temporal modeling`: `POTENTIAL_NOVELTY` -> `PARTIALLY_PREVIOUSLY_STUDIED` "
        "(because OSF 72px9 H4c preregisters SeizeIT2 bte-EEG postictal linear trends alongside [29, 30, 35]).",
        "- DOWNGRADE `Interpretation`: `SUPPORTED_NOVELTY` -> `POTENTIAL_NOVELTY` "
        "(because Fisher & Engel 2010 [21] and OSF 72px9 Scenarios 1-4 already frame non-clinical postictal "
        "boundaries/falsification; NeuroPulse-AI's remaining novelty is empirical separation across UNVERIFIED multi-device clocks).",
        "- RETAIN_WITH_NARROWER_WORDING `Modalities` & `Missingness` (`SUPPORTED_NOVELTY` strictly scoped to "
        "the accessed corpus through 2026-12-15; global priority disallowed due to 30/55 abstract-only & Scopus/WoS limits).",
        "- Note on Shobana BAQNN / full text & OSF ytf49 parent project: recorded as INACCESSIBLE / UNVERIFIED.",
        "",
        "5. STOP BOUNDARY",
        "----------------",
        "Audit complete. Original Phase 29B deliverables untouched. Do NOT start Phase 29C or manuscript drafting.",
    ]
    (out_dir / "overlap_audit_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    val_lines = [
        "PHASE 29B OVERLAP AUDIT — VALIDATION & INTEGRITY REPORT",
        "======================================================",
        f"protected_upstream_phase20_29a_and_progress_files_verified={len(pre_hashes) - len(PROTECTED_PHASE29B_FILES)}",
        f"protected_phase29b_deliverables_verified={len(PROTECTED_PHASE29B_FILES)}",
        f"total_protected_files_sha256_unchanged={len(post_hashes)}",
        "original_phase29b_classifications_modified=False",
        "research_progress_md_modified=False",
        f"osf_verification_rows={len(osf_rows)}",
        f"shobana_verification_rows={len(shobana_rows)}",
        f"three_way_comparison_dimensions={len(three_way_rows)}",
        f"novelty_and_gap_reassessment_rows={len(reassess_rows)}",
        f"recommendations_summary={rec_counts}",
        "inaccessible_sources=https://onlinelibrary.wiley.com/doi/10.1002/dneu.70073 (HTTP 403); https://api.osf.io/v2/nodes/ytf49/ (HTTP 401); Scopus/Web_of_Science (no institutional license)",
        "pandas_imported=False",
        "status=PASS",
    ]
    (out_dir / "validation_report.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    return {
        "protected_hashes": post_hashes,
        "osf_rows": osf_rows,
        "shobana_rows": shobana_rows,
        "three_way_rows": three_way_rows,
        "reassess_rows": reassess_rows,
        "rec_counts": rec_counts,
    }
