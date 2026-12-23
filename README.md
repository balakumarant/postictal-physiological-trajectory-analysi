# NeuroPulse-AI

**Research Title:**  
A Patient-Adaptive, Uncertainty-Aware Multimodal Temporal Graph Learning Framework for Physiological Recovery Characterisation Following Focal-to-Bilateral Tonic-Clonic Seizures in Drug-Resistant Focal Epilepsy.

## Research Objective

Develop a modular, reproducible scientific research framework to characterise patient-specific physiological recovery patterns following focal-to-bilateral tonic-clonic seizures (FBTCS) using multimodal physiological recordings.

## Dataset Summary

- **Dataset Name:** SeizeIT2
- **Repository:** NEMAR
- **Dataset ID:** `on005873`
- **Version:** `v1.0.0`
- **Approximate Size:** ~117 GB
- **Available Modalities:**
  1. Electroencephalography (EEG)
  2. Electrocardiography (ECG)
  3. Electromyography (EMG)
  4. Accelerometer and gyroscope movement signals
- **Unavailable Modalities:** The dataset does **not** provide SpO₂ or dedicated respiratory recordings.

## Project Principles & Methodological Safeguards

- **Scientific Research Focus:** Purely a reproducible biomedical AI research codebase (not a commercial product, web app, mobile app, or agentic AI system).
- **Staged Data Access:** Do not download the complete 117 GB dataset or EDF recordings during initial setup; inspect dataset metadata first.
- **Synchronisation Verification:** Cross-modality recording synchronisation must be explicitly verified from metadata and recording headers rather than assumed.
- **Subject-Level Data Splitting:** All future training, validation, and evaluation protocols must enforce strict subject-level splits to prevent subject leakage.
- **Empirical Integrity:** No dataset statistics, channel specifications, or experimental results are fabricated or assumed prior to verification.

## Directory Structure

- `src/`: Core modular Python source code for metadata handling, physiological data loading, synchronisation checks, graph construction, modelling, uncertainty estimation, and evaluation (currently empty; to be implemented in subsequent stages).
- `notebooks/`: Exploratory Jupyter notebooks for metadata inspection, signal verification, and reproducible analysis figures.
- `scripts/`: Standalone reproducible command-line scripts for dataset metadata retrieval, verification pipelines, and experiment execution.
- `tests/`: Unit and integration test suite (e.g., verifying subject-level split integrity, configuration parsing, and synchronisation checks).
- `data/metadata/`: Local storage for lightweight dataset metadata files (e.g., BIDS descriptors, participant/event tables, and header summaries) without storing raw EDF recordings during initial stages.
- `results/`: Generated experimental outputs, figures, evaluation summaries, and logs (excluded from version control where appropriate).
- `docs/`: Technical documentation, experimental protocols, synchronisation audit notes, and methodological design specifications.

## Root Files

- `dataset_config.yaml`: Declarative configuration recording SeizeIT2 identification, known modalities, and methodological constraints.
- `research_progress.md`: Chronological research and engineering progress log.
- `requirements.txt`: Python dependency specification (kept minimal and deferred until each stage is approved).
- `.gitignore`: Version control exclusion rules for Python caches, environments, large physiological recordings, and local artifacts.
