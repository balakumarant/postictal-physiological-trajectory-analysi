"""Stages 8 & 9: Reproducible serialized storage under data/processed/phase22/ and integrity checks."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np


def _sanitize_name(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_").replace("[", "").replace("]", "").replace(",", "_")


def save_processed_bundle(
    bundle: dict[str, Any],
    processed_root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Save NPZ numeric segments + paired JSON metadata sidecar cleanly outside data/raw/."""
    meta = bundle["meta"]
    arrays: dict[str, np.ndarray] = bundle["arrays"]

    # Guard: NEVER write into data/raw/
    resolved_str = processed_root.resolve().as_posix().lower()
    if "/data/raw" in resolved_str or resolved_str.endswith("data/raw"):
        raise ValueError(f"Refusing to write processed outputs inside data/raw: {processed_root}")

    out_dir = processed_root / meta["participant_id"] / meta["session_id"] / meta["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{meta['participant_id']}_{meta['session_id']}_{meta['run_id']}_{meta['modality']}_{_sanitize_name(meta['channel_name'])}"
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}_meta.json"

    np.savez_compressed(npz_path, **arrays)
    meta_out = dict(meta)
    meta_out["processed_npz_path"] = npz_path.as_posix()
    json_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return npz_path, json_path
