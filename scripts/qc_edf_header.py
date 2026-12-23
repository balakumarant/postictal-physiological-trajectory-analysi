"""Component 1-5 & 9: Read-only EDF/EDF+ header, payload decoding, TAL, and BIDS structural validation."""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_edf as edf_hdr  # noqa: E402

MODALITIES = ("eeg", "ecg", "emg", "mov")


def validate_and_decode_edf(edf_path: pathlib.Path, sidecar_path: pathlib.Path | None = None) -> dict[str, Any]:
    """Validate EDF header, data-record layout, TAL timing, int16 decoding, and scaling read-only.

    Reuses ``inspect_sub085_run42_edf.parse_edf_header`` for fixed/signal header & TAL parsing,
    adds structural error trapping, reads int16 samples strictly read-only, verifies physical scaling
    endpoints, and cross-checks BIDS JSON sidecar fields when supplied.
    """
    result: dict[str, Any] = {
        "edf_path": edf_path.as_posix(),
        "edf_file": edf_path.name,
        "structural_ok": False,
        "structural_errors": [],
        "sidecar_discrepancies": [],
        "header": None,
        "sidecar": None,
        "channels": [],
    }

    if not edf_path.exists():
        result["structural_errors"].append("FILE_NOT_FOUND")
        return result

    try:
        hdr = edf_hdr.parse_edf_header(edf_path)
    except Exception as exc:
        result["structural_errors"].append(f"HEADER_OR_TAL_PARSE_ERROR: {exc}")
        return result

    result["header"] = hdr
    errs: list[str] = result["structural_errors"]

    if not hdr["file_size_matches_header"]:
        errs.append(
            f"FILE_SIZE_MISMATCH: actual={hdr['file_size_bytes']} expected={hdr['expected_file_size_bytes']}"
        )
    if hdr["header_bytes"] != 256 * (1 + hdr["num_signals"]):
        errs.append(
            f"HEADER_BYTES_MISMATCH: header_bytes={hdr['header_bytes']} expected={256 * (1 + hdr['num_signals'])}"
        )
    if hdr["num_data_records"] <= 0 or hdr["record_duration_s"] <= 0:
        errs.append(
            f"INVALID_RECORD_TIMING: num_records={hdr['num_data_records']} rec_dur={hdr['record_duration_s']}"
        )

    tal = hdr.get("tal_summary", {})
    if hdr["format_classification"].startswith("EDF+D"):
        errs.append("EDF_PLUS_D_DISCONTINUOUS_CONTAINER")
    if tal.get("present") and int(tal.get("discontinuity_count", 0)) > 0:
        errs.append(f"TAL_DISCONTINUITIES_DETECTED:{tal['discontinuity_count']}")

    # Sidecar cross-check (without silently trusting sidecar over EDF binary).
    if sidecar_path is not None and sidecar_path.exists():
        try:
            sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
            result["sidecar"] = sc
            sc_rt = str(sc.get("RecordingType", "n/a")).lower()
            if hdr["format_classification"].startswith("EDF+C") and sc_rt == "discontinuous":
                result["sidecar_discrepancies"].append("EDF+C_VS_BIDS_DISCONTINUOUS")
            sc_dur = sc.get("RecordingDuration")
            if sc_dur is not None and hdr["nominal_duration_s"] is not None:
                if abs(float(sc_dur) - float(hdr["nominal_duration_s"])) > 1e-3:
                    result["sidecar_discrepancies"].append(
                        f"SIDECAR_DURATION_MISMATCH: sc={sc_dur} edf={hdr['nominal_duration_s']}"
                    )
        except Exception as exc:
            result["sidecar_discrepancies"].append(f"SIDECAR_READ_ERROR: {exc}")

    if errs and any(e.startswith(("FILE_SIZE", "HEADER_BYTES", "INVALID_RECORD")) for e in errs):
        return result

    # Signed 16-bit payload decoding strictly read-only.
    signals = hdr["signals"]
    num_records = hdr["num_data_records"]
    rec_dur = hdr["record_duration_s"]
    samples_per_record = [s["samples_per_record"] for s in signals]
    samples_in_record = sum(samples_per_record)

    try:
        with edf_path.open("rb") as f:
            f.seek(hdr["header_bytes"])
            raw = np.fromfile(f, dtype="<i2", count=num_records * samples_in_record)
        if raw.size != num_records * samples_in_record:
            errs.append(f"PAYLOAD_TRUNCATED: read={raw.size} expected={num_records * samples_in_record}")
            return result
        records_2d = raw.reshape(num_records, samples_in_record)
    except Exception as exc:
        errs.append(f"INT16_DECODE_ERROR: {exc}")
        return result

    sc_fs = None
    if result["sidecar"] and result["sidecar"].get("SamplingFrequency") is not None:
        sc_fs = float(result["sidecar"]["SamplingFrequency"])

    col0 = 0
    for sig in signals:
        spr = sig["samples_per_record"]
        col1 = col0 + spr
        dig_2d = records_2d[:, col0:col1]
        dig_1d = dig_2d.reshape(-1)
        col0 = col1

        is_ann = sig["label"] == "EDF Annotations"
        if is_ann:
            result["channels"].append(
                {
                    "index": sig["index"],
                    "label": sig["label"],
                    "is_annotation": True,
                    "samples_per_record": spr,
                    "dig_2d": dig_2d,
                }
            )
            continue

        try:
            dmin = int(sig["digital_min"])
            dmax = int(sig["digital_max"])
            pmin = float(sig["physical_min"])
            pmax = float(sig["physical_max"])
        except ValueError as exc:
            errs.append(f"SIGNAL_SCALING_PARSE_ERROR({sig['label']}): {exc}")
            return result

        if dmax <= dmin:
            errs.append(f"INVALID_DIGITAL_BOUNDS({sig['label']}): [{dmin}, {dmax}]")
            return result

        gain = (pmax - pmin) / float(dmax - dmin)
        phys_1d = pmin + (dig_1d.astype(np.float64) - float(dmin)) * gain
        fs = spr / rec_dur

        if not math.isclose(pmin + (dmax - dmin) * gain, pmax, rel_tol=1e-9, abs_tol=1e-9):
            errs.append(f"SCALING_ENDPOINT_MISMATCH({sig['label']})")
            return result

        if sc_fs is not None and not math.isclose(fs, sc_fs, rel_tol=1e-6, abs_tol=1e-6):
            result["sidecar_discrepancies"].append(f"FS_MISMATCH({sig['label']}): edf={fs} sc={sc_fs}")

        result["channels"].append(
            {
                "index": sig["index"],
                "label": sig["label"],
                "is_annotation": False,
                "transducer": sig["transducer"],
                "physical_dimension": sig["physical_dimension"],
                "phys_min": pmin,
                "phys_max": pmax,
                "dig_min": dmin,
                "dig_max": dmax,
                "gain": gain,
                "prefiltering": sig["prefiltering"],
                "samples_per_record": spr,
                "fs": fs,
                "dig_2d": dig_2d,
                "dig_1d": dig_1d,
                "phys_1d": phys_1d,
            }
        )

    result["structural_ok"] = len(errs) == 0
    return result


def inspect_run_modalities(
    run_dir: pathlib.Path,
    sidecar_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Validate all modality EDFs in a single recording run without assuming cross-modal sync."""
    parts = run_dir.as_posix().split("/")
    pid, ses, run = parts[-3], parts[-2], parts[-1]
    mod_data: dict[str, dict[str, Any]] = {}
    hdr_clocks: dict[str, tuple[str, str]] = {}
    durations: dict[str, float] = {}
    avail: list[str] = []

    for mod in MODALITIES:
        edfs = sorted(run_dir.glob(f"*_{mod}.edf"))
        if not edfs:
            continue
        ep = edfs[0]
        avail.append(mod)
        sc_path = None
        if sidecar_root is not None:
            sc_path = sidecar_root / pid / ses / mod / ep.with_suffix(".json").name
        decoded = validate_and_decode_edf(ep, sc_path)
        mod_data[mod] = decoded
        if decoded["header"] is not None:
            hdr_clocks[mod] = (decoded["header"]["startdate"], decoded["header"]["starttime"])
            durations[mod] = float(decoded["header"]["nominal_duration_s"] or 0.0)

    unique_clocks = sorted(set(hdr_clocks.values()))
    timestamp_discrepancy = len(unique_clocks) > 1
    dur_vals = sorted(set(round(v, 6) for v in durations.values()))
    duration_match = len(dur_vals) <= 1

    sync_status = (
        f"UNVERIFIED (header clock mismatch across modalities: {hdr_clocks}; duration_match={duration_match} does not prove sample sync)"
        if timestamp_discrepancy
        else f"UNVERIFIED (uniform placeholder clocks {unique_clocks[0] if unique_clocks else 'n/a'}; duration_match={duration_match} does not prove sample sync)"
    )

    return {
        "participant_id": pid,
        "session": ses,
        "run": run,
        "available_modalities": avail,
        "mod_data": mod_data,
        "header_clocks": hdr_clocks,
        "durations_s": durations,
        "timestamp_discrepancy": timestamp_discrepancy,
        "duration_match": duration_match,
        "cross_modal_sync_status": sync_status,
    }
