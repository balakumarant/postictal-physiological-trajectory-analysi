"""Phase 9: Controlled EDF download and read-only EDF/EDF+ header inspection.

Downloads ONLY the 4 EDF files for sub-085 / ses-01 / run-42 listed in
data/metadata/representative_recording_plan.csv into
data/raw/sub-085/ses-01/run-42/, verifies HTTP 200 and exact byte sizes,
parses the EDF/EDF+ binary headers (and EDF+ TAL data-record onset timestamps
if present) using Python's standard library, and writes:
  data/metadata/sub085_run42_edf_header_report.txt

Does NOT modify EDF files, install packages, use Pandas, or perform signal
processing.
"""

from __future__ import annotations

import csv
import pathlib
import re
from typing import Any

import requests

PLAN_CSV_PATH = pathlib.Path("data/metadata/representative_recording_plan.csv")
RAW_DIR = pathlib.Path("data/raw/sub-085/ses-01/run-42")
REPORT_PATH = pathlib.Path("data/metadata/sub085_run42_edf_header_report.txt")

TARGET_SUBJECT = "sub-085"
TARGET_SESSION = "ses-01"
TARGET_RUN = "run-42"


def load_target_plan_rows() -> list[dict[str, str]]:
    """Load only the 4 planned EDF rows for sub-085/ses-01/run-42."""
    with PLAN_CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if r["participant_id"] == TARGET_SUBJECT
            and r["session"] == TARGET_SESSION
            and r["run"] == TARGET_RUN
        ]
    if len(rows) != 4:
        raise ValueError(f"Expected 4 planned EDF rows, found {len(rows)}")
    return rows


def download_edf_streaming(url: str, dest_path: pathlib.Path, expected_bytes: int) -> dict[str, Any]:
    """Stream-download an EDF file if not already cached with exact expected size."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        actual = dest_path.stat().st_size
        if actual == expected_bytes:
            return {
                "file": str(dest_path),
                "status": "cached_skip",
                "http_status": "n/a (cached)",
                "expected_bytes": expected_bytes,
                "actual_bytes": actual,
                "size_match": True,
            }

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        status = resp.status_code
        if status != 200:
            raise RuntimeError(f"HTTP {status} downloading {url}")
        with tmp_path.open("wb") as out_f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    out_f.write(chunk)

    actual = tmp_path.stat().st_size
    if actual != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Byte size mismatch for {dest_path.name}: expected {expected_bytes}, got {actual}"
        )

    tmp_path.replace(dest_path)
    return {
        "file": str(dest_path),
        "status": "downloaded",
        "http_status": status,
        "expected_bytes": expected_bytes,
        "actual_bytes": actual,
        "size_match": True,
    }


def _decode_ascii_chunks(buf: bytes, count: int, width: int) -> list[str]:
    return [
        buf[i * width : (i + 1) * width].decode("ascii", errors="replace").strip()
        for i in range(count)
    ]


def parse_edf_header(edf_path: pathlib.Path) -> dict[str, Any]:
    """Parse EDF/EDF+ fixed and signal headers plus EDF+ TAL record timing."""
    file_size = edf_path.stat().st_size
    with edf_path.open("rb") as handle:
        main = handle.read(256)
        if len(main) < 256:
            raise ValueError(f"Truncated EDF main header in {edf_path}")

        version = main[0:8].decode("ascii", errors="replace").strip()
        patient_id = main[8:88].decode("ascii", errors="replace").strip()
        recording_id = main[88:168].decode("ascii", errors="replace").strip()
        startdate = main[168:176].decode("ascii", errors="replace").strip()
        starttime = main[176:184].decode("ascii", errors="replace").strip()
        header_bytes = int(main[184:192].decode("ascii").strip())
        reserved = main[192:236].decode("ascii", errors="replace").strip()
        num_records = int(main[236:244].decode("ascii").strip())
        record_duration = float(main[244:252].decode("ascii").strip())
        num_signals = int(main[252:256].decode("ascii").strip())

        sig_bytes = handle.read(num_signals * 256)
        if len(sig_bytes) < num_signals * 256:
            raise ValueError(f"Truncated EDF signal headers in {edf_path}")

        offset = 0
        def take(width: int) -> list[str]:
            nonlocal offset
            chunk = sig_bytes[offset : offset + num_signals * width]
            offset += num_signals * width
            return _decode_ascii_chunks(chunk, num_signals, width)

        labels = take(16)
        transducers = take(80)
        phys_dims = take(8)
        phys_mins = take(8)
        phys_maxs = take(8)
        dig_mins = take(8)
        dig_maxs = take(8)
        prefilters = take(80)
        samples_per_record = [int(x) for x in take(8)]
        sig_reserved = take(32)

        bytes_per_record = sum(samples_per_record) * 2
        expected_file_size = header_bytes + (num_records * bytes_per_record if num_records >= 0 else 0)

        signals = []
        for i in range(num_signals):
            sr = samples_per_record[i]
            fs = (sr / record_duration) if record_duration > 0 else None
            signals.append(
                {
                    "index": i,
                    "label": labels[i],
                    "transducer": transducers[i],
                    "physical_dimension": phys_dims[i],
                    "physical_min": phys_mins[i],
                    "physical_max": phys_maxs[i],
                    "digital_min": dig_mins[i],
                    "digital_max": dig_maxs[i],
                    "prefiltering": prefilters[i],
                    "samples_per_record": sr,
                    "sampling_frequency_hz": fs,
                    "total_samples": sr * num_records if num_records >= 0 else None,
                    "reserved": sig_reserved[i],
                }
            )

        # Inspect EDF+ TAL timestamps if this is EDF+ and has an EDF Annotations signal.
        tal_summary: dict[str, Any] = {"present": False}
        if reserved.startswith("EDF+") and "EDF Annotations" in labels and num_records > 0:
            ann_idx = labels.index("EDF Annotations")
            ann_byte_offset_in_rec = sum(samples_per_record[:ann_idx]) * 2
            ann_byte_len = samples_per_record[ann_idx] * 2

            record_onsets: list[float] = []
            tal_texts: list[tuple[float, str]] = []
            discontinuities: list[dict[str, float]] = []

            handle.seek(header_bytes)
            for rec_i in range(num_records):
                rec_buf = handle.read(bytes_per_record)
                if len(rec_buf) < bytes_per_record:
                    break
                tal_raw = rec_buf[
                    ann_byte_offset_in_rec : ann_byte_offset_in_rec + ann_byte_len
                ]
                # First TAL in each record gives the record start offset: +<num>\x14\x14\x00
                m = re.match(rb"([+-]\d+(?:\.\d+)?)\x14", tal_raw)
                if m:
                    onset_sec = float(m.group(1).decode("ascii"))
                    record_onsets.append(onset_sec)
                    if rec_i > 0 and len(record_onsets) >= 2:
                        prev = record_onsets[-2]
                        delta = onset_sec - prev
                        if abs(delta - record_duration) > 1e-6:
                            discontinuities.append(
                                {
                                    "record_index": rec_i,
                                    "prev_onset_s": prev,
                                    "curr_onset_s": onset_sec,
                                    "gap_s": delta - record_duration,
                                }
                            )
                # Extract non-empty TAL annotations (entries after \x14 with text).
                for entry in tal_raw.split(b"\x00"):
                    if b"\x14" in entry:
                        parts = entry.split(b"\x14")
                        texts = [p.decode("utf-8", errors="replace") for p in parts[1:] if p]
                        if texts:
                            ts_part = parts[0].decode("ascii", errors="replace")
                            tal_texts.append((ts_part, "|".join(texts)))

            tal_summary = {
                "present": True,
                "records_parsed": len(record_onsets),
                "first_record_onset_s": record_onsets[0] if record_onsets else None,
                "last_record_onset_s": record_onsets[-1] if record_onsets else None,
                "discontinuity_count": len(discontinuities),
                "discontinuities": discontinuities,
                "annotation_entries_count": len(tal_texts),
                "annotation_entries_sample": tal_texts[:10],
            }

    if reserved.startswith("EDF+D"):
        fmt = "EDF+D (EDF+ Discontinuous)"
    elif reserved.startswith("EDF+C"):
        fmt = "EDF+C (EDF+ Continuous)"
    elif reserved.startswith("EDF+"):
        fmt = f"EDF+ ({reserved})"
    else:
        fmt = "EDF (Classic / non-EDF+)"

    nominal_duration = (
        num_records * record_duration if num_records >= 0 and record_duration > 0 else None
    )

    return {
        "file_name": edf_path.name,
        "file_size_bytes": file_size,
        "expected_file_size_bytes": expected_file_size,
        "file_size_matches_header": file_size == expected_file_size,
        "version": version,
        "patient_id": patient_id,
        "recording_id": recording_id,
        "startdate": startdate,
        "starttime": starttime,
        "header_bytes": header_bytes,
        "reserved": reserved,
        "format_classification": fmt,
        "num_data_records": num_records,
        "record_duration_s": record_duration,
        "nominal_duration_s": nominal_duration,
        "num_signals": num_signals,
        "signals": signals,
        "tal_summary": tal_summary,
    }


def main() -> None:
    plan_rows = load_target_plan_rows()
    download_logs: list[dict[str, Any]] = []
    parsed_headers: dict[str, dict[str, Any]] = {}

    for row in plan_rows:
        mod = row["modality"]
        url = row["edf_download_url"]
        expected_bytes = int(row["edf_size_bytes"])
        filename = pathlib.Path(row["edf_relative_path"]).name
        dest_path = RAW_DIR / filename

        dl_info = download_edf_streaming(url, dest_path, expected_bytes)
        dl_info["modality"] = mod
        download_logs.append(dl_info)

        parsed_headers[mod] = parse_edf_header(dest_path)

    # Cross-modality comparison.
    startdates = {m: parsed_headers[m]["startdate"] for m in parsed_headers}
    starttimes = {m: parsed_headers[m]["starttime"] for m in parsed_headers}
    rec_ids = {m: parsed_headers[m]["recording_id"] for m in parsed_headers}
    formats = {m: parsed_headers[m]["format_classification"] for m in parsed_headers}
    num_recs = {m: parsed_headers[m]["num_data_records"] for m in parsed_headers}
    rec_durs = {m: parsed_headers[m]["record_duration_s"] for m in parsed_headers}
    nom_durs = {m: parsed_headers[m]["nominal_duration_s"] for m in parsed_headers}
    first_tal_onsets = {
        m: parsed_headers[m]["tal_summary"].get("first_record_onset_s")
        for m in parsed_headers
    }
    disc_counts = {
        m: parsed_headers[m]["tal_summary"].get("discontinuity_count")
        for m in parsed_headers
    }

    lines: list[str] = [
        "NeuroPulse-AI — Controlled EDF Download & Header Inspection Report",
        "==================================================================",
        "",
        "1. Target Recording & Download Verification",
        "-------------------------------------------",
        f"- Subject / Session / Run: {TARGET_SUBJECT} / {TARGET_SESSION} / {TARGET_RUN}",
        f"- Destination Directory: {RAW_DIR.as_posix()}",
        "- EDF Reader Tooling: Pure Python standard library binary EDF/EDF+ header parser (no external EDF package installed)",
        "",
    ]

    total_dl_bytes = 0
    for dl in download_logs:
        total_dl_bytes += dl["actual_bytes"]
        lines.append(
            f"- [{dl['modality'].upper()}] {pathlib.Path(dl['file']).name}: "
            f"status={dl['status']}, http_status={dl['http_status']}, "
            f"bytes={dl['actual_bytes']} (expected={dl['expected_bytes']}, match={dl['size_match']})"
        )
    lines.append(f"- Total EDF bytes on disk: {total_dl_bytes} ({total_dl_bytes / 1048576:.4f} MiB)")

    lines.extend([
        "",
        "2. Per-Modality EDF/EDF+ Header Details",
        "--------------------------------------",
    ])
    for mod in ("eeg", "ecg", "emg", "mov"):
        h = parsed_headers[mod]
        lines.extend([
            f"### {mod.upper()} — {h['file_name']}",
            f"  - Format: {h['format_classification']} (reserved='{h['reserved']}')",
            f"  - Version: '{h['version']}' | Header bytes: {h['header_bytes']}",
            f"  - Patient ID: '{h['patient_id']}'",
            f"  - Recording ID: '{h['recording_id']}'",
            f"  - Start Date: '{h['startdate']}' | Start Time: '{h['starttime']}'",
            f"  - Data Records: {h['num_data_records']} | Record Duration: {h['record_duration_s']} s | Nominal Duration (records * rec_dur): {h['nominal_duration_s']} s",
            f"  - File Size Check: actual={h['file_size_bytes']} B, header_expected={h['expected_file_size_bytes']} B, match={h['file_size_matches_header']}",
            f"  - Number of Signals: {h['num_signals']}",
        ])
        for sig in h["signals"]:
            lines.append(
                f"    * Signal {sig['index']}: label='{sig['label']}', fs={sig['sampling_frequency_hz']} Hz, "
                f"samples/record={sig['samples_per_record']}, total_samples={sig['total_samples']}, "
                f"dim='{sig['physical_dimension']}', phys=[{sig['physical_min']}, {sig['physical_max']}], "
                f"dig=[{sig['digital_min']}, {sig['digital_max']}], prefilter='{sig['prefiltering']}'"
            )
        tal = h["tal_summary"]
        if tal.get("present"):
            lines.append(
                f"  - EDF+ TAL Summary: records_parsed={tal['records_parsed']}, "
                f"first_record_onset_s={tal['first_record_onset_s']}, "
                f"last_record_onset_s={tal['last_record_onset_s']}, "
                f"discontinuity_count={tal['discontinuity_count']}, "
                f"annotation_entries={tal['annotation_entries_count']}"
            )
            if tal["discontinuities"]:
                lines.append(f"    * Discontinuities (first 10): {tal['discontinuities'][:10]}")
            if tal["annotation_entries_sample"]:
                lines.append(f"    * TAL text entries sample: {tal['annotation_entries_sample']}")
        else:
            lines.append("  - EDF+ TAL Summary: Not an EDF+ file or no 'EDF Annotations' channel")
        lines.append("")

    lines.extend([
        "3. Cross-Modality Header Comparison",
        "-----------------------------------",
        f"- Start Dates by Modality: {startdates}",
        f"- Start Times by Modality: {starttimes}",
        f"- Recording IDs by Modality: {rec_ids}",
        f"- Formats by Modality: {formats}",
        f"- Number of Data Records by Modality: {num_recs}",
        f"- Data Record Duration (s) by Modality: {rec_durs}",
        f"- Nominal Data Duration (s) by Modality: {nom_durs}",
        f"- EDF+ TAL First-Record Onsets (s): {first_tal_onsets}",
        f"- EDF+ TAL Discontinuity Counts: {disc_counts}",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("DOWNLOAD_COUNT=", len(download_logs))
    print("TOTAL_BYTES=", total_dl_bytes)
    print("STARTDATES=", startdates)
    print("STARTTIMES=", starttimes)
    print("FORMATS=", formats)
    print("NUM_RECORDS=", num_recs)
    print("NOMINAL_DURATIONS=", nom_durs)
    print("TAL_DISCONTINUITIES=", disc_counts)


if __name__ == "__main__":
    main()
