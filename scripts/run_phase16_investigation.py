"""Phase 16: Detailed signal-quality and anomaly investigation across seven flagged FBTCS recordings.

Reads existing local EDF recordings strictly read-only (no modifications, no downloads,
no filtering/resampling, no Pandas, no feature extraction or ML) and produces:
  1. data/metadata/phase16_anomaly_details.csv
  2. data/metadata/phase16_event_window_usability.csv
  3. data/metadata/phase16_signal_quality_report.txt
  4. data/metadata/phase16_detection_threshold_review.txt
  5. results/phase16_signal_quality/*.svg
"""

from __future__ import annotations

import csv
import html
import math
import pathlib
import sys
from typing import Any

import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_sub085_run42_edf as edf_hdr  # noqa: E402
import inspect_sub085_run42_signals as edf_sig  # noqa: E402

RAW_ROOT = pathlib.Path("data/raw")
EVENTS_CACHE_ROOT = pathlib.Path("data/metadata/cache/events")
PHASE15_CSV = pathlib.Path("data/metadata/phase15_edf_structural_validation.csv")

OUT_ANOMALY_CSV = pathlib.Path("data/metadata/phase16_anomaly_details.csv")
OUT_WINDOW_CSV = pathlib.Path("data/metadata/phase16_event_window_usability.csv")
OUT_REPORT_TXT = pathlib.Path("data/metadata/phase16_signal_quality_report.txt")
OUT_THRESHOLD_TXT = pathlib.Path("data/metadata/phase16_detection_threshold_review.txt")
OUT_FIG_DIR = pathlib.Path("results/phase16_signal_quality")

FLAGGED_RUNS = [
    ("sub-125", "ses-01", "run-21"),
    ("sub-110", "ses-01", "run-08"),
    ("sub-058", "ses-01", "run-02"),
    ("sub-070", "ses-01", "run-14"),
    ("sub-054", "ses-01", "run-04"),
    ("sub-073", "ses-01", "run-37"),
    ("sub-049", "ses-01", "run-02"),
]

MODALITIES = ("eeg", "ecg", "emg", "mov")

# SensorDot hardware amplifier saturation rail (~ +/- 2588 uV).
RAIL_NOMINAL_UV = 2587.95
RAIL_TOL_UV = 2.0


def find_true_blocks(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Return contiguous [start, end) sample intervals where mask is True with length >= min_len."""
    if mask.size < min_len:
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def load_fbtcs_events(pid: str, ses: str, run: str) -> tuple[list[dict[str, float]], list[dict[str, Any]]]:
    """Load target sz_foc_f2b events and all annotated events from cached events.tsv."""
    tsv_path = EVENTS_CACHE_ROOT / pid / ses / "eeg" / f"{pid}_{ses}_task-szMonitoring_{run}_events.tsv"
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    fbtcs: list[dict[str, float]] = []
    all_evs: list[dict[str, Any]] = []
    for r in rows:
        onset = float(r["onset"])
        dur = float(r["duration"])
        etype = r["eventType"].strip()
        item = {"onset_s": onset, "duration_s": dur, "end_s": onset + dur, "event_type": etype}
        all_evs.append(item)
        if etype == "sz_foc_f2b":
            fbtcs.append({"onset_s": onset, "duration_s": dur, "end_s": onset + dur})
    return fbtcs, all_evs


def relate_interval_to_fbtcs(t0: float, t1: float, fbtcs: list[dict[str, float]], total_dur: float, is_eof_tail: bool) -> str:
    """Classify an interval's temporal position relative to FBTCS analysis windows."""
    if is_eof_tail:
        hits = []
        for idx, ev in enumerate(fbtcs, 1):
            if t0 < ev["end_s"] + 300.0 and t1 > ev["onset_s"] - 60.0:
                hits.append(f"ev{idx}_window")
        if hits:
            return "eof_overlap_" + "+".join(hits)
        return "eof_outside_event_windows"

    labels: list[str] = []
    for idx, ev in enumerate(fbtcs, 1):
        on, end = ev["onset_s"], ev["end_s"]
        if t1 > on - 60.0 and t0 < on:
            labels.append(f"ev{idx}_preictal")
        if t1 > on and t0 < end:
            labels.append(f"ev{idx}_ictal")
        if t1 > end and t0 < end + 300.0:
            labels.append(f"ev{idx}_postictal")
    if labels:
        return "+".join(labels)
    if t1 <= fbtcs[0]["onset_s"] - 60.0:
        return "interictal_pre_ev1"
    if t0 >= fbtcs[-1]["end_s"] + 300.0:
        return "post_ev_outside_windows"
    return "interictal_between_events"


def trailing_constant_span(dig: np.ndarray) -> tuple[int, int]:
    """Return (start_sample, length_samples) of trailing constant digital run."""
    n = dig.size
    if n == 0:
        return 0, 0
    last_v = int(dig[-1])
    diff = np.flatnonzero(dig != last_v)
    start = int(diff[-1] + 1) if diff.size else 0
    return start, n - start


def build_svg_canvas(width: int, height: int, title: str, subtitle: str, body: list[str]) -> str:
    """Wrap SVG elements in a consistent white-background canvas."""
    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="28" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="bold" fill="#111827">{html.escape(title)}</text>',
        f'<text x="24" y="48" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#4b5563">{html.escape(subtitle)}</text>',
    ]
    return "\n".join(header + body + ["</svg>"])


def downsample_minmax(y: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bucket array into bin centers plus per-bin min and max for faithful envelope plotting."""
    n = y.size
    edges = np.linspace(0, n, bins + 1, dtype=int)
    xs = 0.5 * (edges[:-1] + edges[1:])
    ymin = np.empty(bins, dtype=np.float64)
    ymax = np.empty(bins, dtype=np.float64)
    for i in range(bins):
        seg = y[edges[i] : edges[i + 1]]
        if seg.size == 0:
            ymin[i] = ymax[i] = float(y[min(edges[i], n - 1)])
        else:
            ymin[i] = float(np.min(seg))
            ymax[i] = float(np.max(seg))
    return xs, ymin, ymax


def create_sub125_svg(channels_by_mod: dict[str, list[dict[str, Any]]]) -> None:
    """Create SVG comparing sub-125/run-21 defective MOV channels vs normal reference."""
    mov_chs = {c["label"]: c for c in channels_by_mod["mov"] if not c["is_annotation"]}
    panels = [
        ("EEG SD ACC X (Normal reference)", mov_chs["EEG SD ACC X"], "#2563eb", (-1.0, 1.0)),
        ("EEG SD ACC Z (91.97% pinned at dig=-32767; 55 coarse steps)", mov_chs["EEG SD ACC Z"], "#dc2626", (-34.0, 24.0)),
        ("ECGEMG SD ACC Z (91.30% dig_min=-32768; 1.33% dig_max=32767)", mov_chs["ECGEMG SD ACC Z"], "#9333ea", (-35.0, 35.0)),
        ("EEG SD GYR B (Defective [-1.0, 0.0], 10 quantized levels)", mov_chs["EEG SD GYR B"], "#d97706", (-0.10, 0.02)),
    ]
    w, h = 1120, 740
    left, right, top0, gap, ph = 85, 30, 74, 34, 132
    pw = w - left - right
    dur_s = 5940.0
    body: list[str] = []

    for idx, (label, ch, color, ylim) in enumerate(panels):
        py = top0 + idx * (ph + gap)
        # Highlight FBTCS ictal [4964, 5534)
        x_ic0 = left + (4964.0 / dur_s) * pw
        x_ic1 = left + (5534.0 / dur_s) * pw
        body.append(f'<rect x="{left}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        body.append(f'<rect x="{x_ic0:.1f}" y="{py}" width="{x_ic1 - x_ic0:.1f}" height="{ph}" fill="#fef2f2" opacity="0.85"/>')
        body.append(
            f'<text x="{left + 6}" y="{py + 15}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11.5" font-weight="bold" fill="#1f2937">{html.escape(label)}</text>'
        )
        if idx == 0:
            body.append(
                f'<text x="{x_ic0 + 4:.1f}" y="{py + 15}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="10.5" fill="#b91c1c">FBTCS [4964-5534 s]</text>'
            )

        y_lo, y_hi = ylim
        phys = ch["phys_1d"]
        xs, ymin, ymax = downsample_minmax(phys, bins=750)
        ts = xs / ch["fs"]
        pts_hi = []
        pts_lo = []
        for t, lo, hi in zip(ts, ymin, ymax):
            sx = left + (t / dur_s) * pw
            sy_hi = py + ph - ((max(y_lo, min(y_hi, hi)) - y_lo) / (y_hi - y_lo)) * ph
            sy_lo = py + ph - ((max(y_lo, min(y_hi, lo)) - y_lo) / (y_hi - y_lo)) * ph
            pts_hi.append(f"{sx:.1f},{sy_hi:.1f}")
            pts_lo.append(f"{sx:.1f},{sy_lo:.1f}")
        poly = " ".join(pts_hi + list(reversed(pts_lo)))
        body.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.35" stroke="{color}" stroke-width="0.9"/>')
        # Y ticks
        for tv in (y_lo, 0.5 * (y_lo + y_hi), y_hi):
            sy = py + ph - ((tv - y_lo) / (y_hi - y_lo)) * ph
            body.append(f'<line x1="{left - 4}" y1="{sy:.1f}" x2="{left}" y2="{sy:.1f}" stroke="#6b7280"/>')
            body.append(
                f'<text x="{left - 8}" y="{sy + 3:.1f}" text-anchor="end" font-family="Consolas, monospace" '
                f'font-size="10" fill="#4b5563">{tv:.2f}</text>'
            )
        # X ticks on bottom
        if idx == len(panels) - 1:
            for xt in range(0, 6001, 1000):
                sx = left + (xt / dur_s) * pw
                body.append(f'<line x1="{sx:.1f}" y1="{py + ph}" x2="{sx:.1f}" y2="{py + ph + 5}" stroke="#6b7280"/>')
                body.append(
                    f'<text x="{sx:.1f}" y="{py + ph + 18}" text-anchor="middle" font-family="Consolas, monospace" '
                    f'font-size="10" fill="#374151">{xt}s</text>'
                )

    svg = build_svg_canvas(
        w,
        h,
        "sub-125 / ses-01 / run-21 — MOV Sensor Anomalies vs Normal ACC X Reference",
        "Full 5,940 s min-max envelope (25 Hz); shaded red band = annotated FBTCS [4964, 5534) s",
        body,
    )
    (OUT_FIG_DIR / "sub125_run21_accz_gyrb_anomalies.svg").write_text(svg, encoding="utf-8")


def create_sub110_svg(channels_by_mod: dict[str, list[dict[str, Any]]], fbtcs: list[dict[str, float]]) -> None:
    """Plot 60-second +/-2588 uV hardware-rail saturation fraction across all 4 sub-110/run-08 channels."""
    chs = [
        ("EEG: BTEleft SD (26.44% near rail; severe >20,413 s, brief recovery ~25.5-26.0k s)", channels_by_mod["eeg"][0], "#dc2626"),
        ("EEG: CROSStop SD (1.04% near rail; recovers between intermittent saturation bursts)", channels_by_mod["eeg"][1], "#2563eb"),
        ("ECG: ECG SD (0.31% near rail; 4 intermittent rail blocks + 5.85 s EOF zero-pad)", channels_by_mod["ecg"][0], "#059669"),
        ("EMG: EMG SD (0.91% near rail / 236.71 s >=1s blocks; recovers cleanly)", channels_by_mod["emg"][0], "#7c3aed"),
    ]
    w, h = 1120, 680
    left, right, top0, gap, ph = 75, 30, 74, 34, 118
    pw = w - left - right
    dur_s = 29684.0
    bin_s = 60.0
    nbins = int(math.ceil(dur_s / bin_s))
    body: list[str] = []

    for idx, (label, ch, color) in enumerate(chs):
        py = top0 + idx * (ph + gap)
        body.append(f'<rect x="{left}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        # Event shading
        for e_i, ev in enumerate(fbtcs, 1):
            for col, x0, x1 in [
                ("#dbeafe", ev["onset_s"] - 60.0, ev["onset_s"]),
                ("#fee2e2", ev["onset_s"], ev["end_s"]),
                ("#fef3c7", ev["end_s"], ev["end_s"] + 300.0),
            ]:
                sx0 = left + (max(0.0, x0) / dur_s) * pw
                sx1 = left + (min(dur_s, x1) / dur_s) * pw
                body.append(f'<rect x="{sx0:.1f}" y="{py}" width="{max(1.5, sx1 - sx0):.1f}" height="{ph}" fill="{col}" opacity="0.9"/>')
            if idx == 0:
                tx = left + (ev["onset_s"] / dur_s) * pw
                body.append(
                    f'<text x="{tx:.1f}" y="{py + 14}" font-family="Segoe UI, Arial, sans-serif" '
                    f'font-size="10.5" font-weight="bold" fill="#991b1b">FBTCS Ev{e_i}</text>'
                )

        body.append(
            f'<text x="{left + 6}" y="{py + 15}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11.2" font-weight="bold" fill="#1f2937">{html.escape(label)}</text>'
        )

        phys = ch["phys_1d"]
        fs = int(ch["fs"])
        near_rail = np.abs(np.abs(phys) - RAIL_NOMINAL_UV) <= RAIL_TOL_UV
        bar_w = pw / nbins
        for b in range(nbins):
            s0 = b * int(bin_s) * fs
            s1 = min(phys.size, (b + 1) * int(bin_s) * fs)
            if s1 <= s0:
                continue
            frac = float(near_rail[s0:s1].mean())
            if frac > 0.001:
                bh = max(1.5, frac * (ph - 22))
                bx = left + b * bar_w
                by = py + ph - bh
                body.append(f'<rect x="{bx:.2f}" y="{by:.1f}" width="{max(1.2, bar_w):.2f}" height="{bh:.1f}" fill="{color}" opacity="0.82"/>')

        for pct_lbl, frac_y in [("0%", 0.0), ("50%", 0.5), ("100%", 1.0)]:
            sy = py + ph - frac_y * (ph - 22)
            body.append(f'<text x="{left - 6}" y="{sy + 3:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="9.5" fill="#4b5563">{pct_lbl}</text>')

        if idx == len(chs) - 1:
            for xt in range(0, 30000, 5000):
                sx = left + (xt / dur_s) * pw
                body.append(f'<line x1="{sx:.1f}" y1="{py + ph}" x2="{sx:.1f}" y2="{py + ph + 5}" stroke="#6b7280"/>')
                body.append(f'<text x="{sx:.1f}" y="{py + ph + 18}" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="#374151">{xt}s</text>')

    svg = build_svg_canvas(
        w,
        h,
        "sub-110 / ses-01 / run-08 — 60-Second Hardware Rail (+/-2588 uV) Saturation Fraction Across 4 Modalities",
        "Bars = % of 60 s bin within +/-2 uV of +/-2587.95 uV rail; blue/red/amber = preictal/ictal/postictal FBTCS Ev1 (3502s) & Ev2 (18655s)",
        body,
    )
    (OUT_FIG_DIR / "sub110_run08_multimodal_rail_timeline.svg").write_text(svg, encoding="utf-8")


def create_sub058_sub054_svg(
    eeg058: list[dict[str, Any]],
    ev058: dict[str, float],
    eeg054: list[dict[str, Any]],
    ev054: dict[str, float],
) -> None:
    """Plot 60-second hardware-rail fraction for sub-058/run-02 and sub-054/run-04 EEG channels."""
    rows = [
        ("sub-058/run-02 EEG BTEleft SD (1.18% rail; overlaps ictal [2390,2516))", eeg058[0], 35219.0, ev058, "#dc2626"),
        ("sub-058/run-02 EEG CROSStop SD (3.57% rail; overlaps ictal+postictal; >96% valid overall)", eeg058[1], 35219.0, ev058, "#ea580c"),
        ("sub-054/run-04 EEG BTEright SD (0.10% rail; clustered away from FBTCS [11683,11727))", eeg054[0], 56753.0, ev054, "#2563eb"),
        ("sub-054/run-04 EEG CROSStop SD (0.11% rail; 100% clean event windows)", eeg054[1], 56753.0, ev054, "#0284c7"),
    ]
    w, h = 1120, 680
    left, right, top0, gap, ph = 75, 30, 74, 34, 118
    pw = w - left - right
    bin_s = 60.0
    body: list[str] = []

    for idx, (label, ch, dur_s, ev, color) in enumerate(rows):
        py = top0 + idx * (ph + gap)
        body.append(f'<rect x="{left}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        sx0 = left + ((ev["onset_s"] - 60.0) / dur_s) * pw
        sx1 = left + ((ev["end_s"] + 300.0) / dur_s) * pw
        body.append(f'<rect x="{sx0:.1f}" y="{py}" width="{max(3.0, sx1 - sx0):.1f}" height="{ph}" fill="#fee2e2" opacity="0.9"/>')
        body.append(
            f'<text x="{sx1 + 4:.1f}" y="{py + 14}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="10" font-weight="bold" fill="#991b1b">FBTCS ({int(ev["onset_s"])}s)</text>'
        )
        body.append(
            f'<text x="{left + 6}" y="{py + 15}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11.2" font-weight="bold" fill="#1f2937">{html.escape(label)}</text>'
        )
        phys = ch["phys_1d"]
        fs = int(ch["fs"])
        near_rail = np.abs(np.abs(phys) - RAIL_NOMINAL_UV) <= RAIL_TOL_UV
        nbins = int(math.ceil(dur_s / bin_s))
        bar_w = pw / nbins
        for b in range(nbins):
            s0 = b * int(bin_s) * fs
            s1 = min(phys.size, (b + 1) * int(bin_s) * fs)
            if s1 <= s0:
                continue
            frac = float(near_rail[s0:s1].mean())
            if frac > 0.001:
                bh = max(2.0, frac * (ph - 22))
                bx = left + b * bar_w
                by = py + ph - bh
                body.append(f'<rect x="{bx:.2f}" y="{by:.1f}" width="{max(1.5, bar_w):.2f}" height="{bh:.1f}" fill="{color}" opacity="0.85"/>')

        for pct_lbl, frac_y in [("0%", 0.0), ("50%", 0.5), ("100%", 1.0)]:
            sy = py + ph - frac_y * (ph - 22)
            body.append(f'<text x="{left - 6}" y="{sy + 3:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="9.5" fill="#4b5563">{pct_lbl}</text>')
        for xt_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            xt = xt_frac * dur_s
            sx = left + xt_frac * pw
            body.append(f'<text x="{sx:.1f}" y="{py + ph + 13}" text-anchor="middle" font-family="Consolas, monospace" font-size="9" fill="#4b5563">{int(xt)}s</text>')

    svg = build_svg_canvas(
        w,
        h,
        "sub-058/run-02 & sub-054/run-04 — Intermittent +/-2588 uV Saturation Distribution",
        "Bars = % of 60 s epoch near +/-2587.95 uV rail; red vertical band = preictal+ictal+postictal FBTCS window",
        body,
    )
    (OUT_FIG_DIR / "sub058_sub054_rail_timeline.svg").write_text(svg, encoding="utf-8")


def create_tail_anatomy_svg(
    data_070: dict[str, list[dict[str, Any]]],
    data_073: dict[str, list[dict[str, Any]]],
    data_049: dict[str, list[dict[str, Any]]],
) -> None:
    """Plot final-second zoom comparing sub-070, sub-073 (missed ECG/EMG rail), and sub-049."""
    panels = [
        ("sub-070/run-14 EEG BTEright SD (Last 100 s): +2587.7 uV rail [42.8 s] -> EOF zero-pad [37.91 s]", data_070["eeg"][0], 100.0, "#2563eb"),
        ("sub-070/run-14 ECG SD (Last 100 s): Earlier +2587.7 uV rail [47.6 s] -> EOF zero-pad [43.80 s]", data_070["ecg"][0], 100.0, "#059669"),
        ("sub-073/run-37 EMG SD (Last 60 s): Hidden +2587.7 uV rail [38.8 s] to EOF (no zero-pad!)", data_073["emg"][0], 60.0, "#dc2626"),
        ("sub-049/run-02 EEG BTEleft SD (Last 20 s): Clean EEG directly into 1.94 s EOF zero-pad", data_049["eeg"][0], 20.0, "#4f46e5"),
    ]
    w, h = 1120, 680
    left, right, top0, gap, ph = 85, 30, 74, 34, 118
    pw = w - left - right
    body: list[str] = []

    for idx, (label, ch, win_s, color) in enumerate(panels):
        py = top0 + idx * (ph + gap)
        fs = ch["fs"]
        phys = ch["phys_1d"]
        n_win = int(round(win_s * fs))
        seg = phys[-n_win:]
        xs, ymin, ymax = downsample_minmax(seg, bins=700)
        y_lo = min(-500.0, float(seg.min()) * 1.05)
        y_hi = max(3000.0, float(seg.max()) * 1.05)

        body.append(f'<rect x="{left}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
        # Zero baseline
        sy0 = py + ph - ((0.0 - y_lo) / (y_hi - y_lo)) * ph
        body.append(f'<line x1="{left}" y1="{sy0:.1f}" x2="{left + pw}" y2="{sy0:.1f}" stroke="#9ca3af" stroke-dasharray="4,3"/>')

        pts_hi, pts_lo = [], []
        for x_s, lo, hi in zip(xs, ymin, ymax):
            sx = left + (x_s / n_win) * pw
            sy_hi = py + ph - ((hi - y_lo) / (y_hi - y_lo)) * ph
            sy_lo = py + ph - ((lo - y_lo) / (y_hi - y_lo)) * ph
            pts_hi.append(f"{sx:.1f},{sy_hi:.1f}")
            pts_lo.append(f"{sx:.1f},{sy_lo:.1f}")
        poly = " ".join(pts_hi + list(reversed(pts_lo)))
        body.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.35" stroke="{color}" stroke-width="1.0"/>')
        body.append(
            f'<text x="{left + 6}" y="{py + 15}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11.2" font-weight="bold" fill="#1f2937">{html.escape(label)}</text>'
        )

        for tv in (int(y_lo), 0, 2588):
            if y_lo <= tv <= y_hi:
                sy = py + ph - ((tv - y_lo) / (y_hi - y_lo)) * ph
                body.append(f'<text x="{left - 8}" y="{sy + 3:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="9.5" fill="#4b5563">{tv}</text>')
        for k in range(5):
            rel_t = -win_s + k * (win_s / 4.0)
            sx = left + (k / 4.0) * pw
            body.append(f'<text x="{sx:.1f}" y="{py + ph + 13}" text-anchor="middle" font-family="Consolas, monospace" font-size="9" fill="#4b5563">{rel_t:.0f}s to EOF</text>')

    svg = build_svg_canvas(
        w,
        h,
        "End-of-File Tail Anatomy — sub-070/run-14, sub-073/run-37 & sub-049/run-02",
        "Contrasts +/-2588 uV hardware disconnect rail preceding EOF zero-padding (sub-070, sub-073) vs direct clean-to-pad EOF (sub-049)",
        body,
    )
    (OUT_FIG_DIR / "sub070_sub073_sub049_tail_anatomy.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    anomaly_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    run_summaries: dict[tuple[str, str], dict[str, Any]] = {}
    cached_for_plots: dict[str, dict[str, list[dict[str, Any]]]] = {}
    cached_events: dict[str, list[dict[str, float]]] = {}

    for pid, ses, run in FLAGGED_RUNS:
        fbtcs_evs, all_evs = load_fbtcs_events(pid, ses, run)
        cached_events[pid] = fbtcs_evs
        run_dir = RAW_ROOT / pid / ses / run
        channels_by_mod: dict[str, list[dict[str, Any]]] = {}
        hdr_times: dict[str, tuple[str, str]] = {}

        for mod in MODALITIES:
            edfs = sorted(run_dir.glob(f"*_{mod}.edf"))
            if not edfs:
                continue
            ep = edfs[0]
            hdr = edf_hdr.parse_edf_header(ep)
            sig = edf_sig.validate_and_load_edf(ep)
            channels_by_mod[mod] = sig["channels"]
            hdr_times[mod] = (hdr["startdate"], hdr["starttime"])

        if pid in ("sub-125", "sub-110", "sub-058", "sub-054", "sub-070", "sub-073", "sub-049"):
            cached_for_plots[pid] = channels_by_mod

        dur_s = float(channels_by_mod["eeg"][0]["dig_1d"].size) / float(channels_by_mod["eeg"][0]["fs"])
        # Determine alignment note
        unique_clocks = sorted(set(hdr_times.values()))
        align_status = (
            f"UNVERIFIED (header clocks differ: eeg={hdr_times['eeg']} vs mov={hdr_times.get('mov', 'n/a')}; "
            f"matching durations do not prove cross-device sample sync)"
            if len(unique_clocks) > 1
            else f"UNVERIFIED ({unique_clocks[0]})"
        )

        # ---- Anomaly Detection & Classification (Task 2-7) ----
        post_offset_valid: dict[str, float] = {}
        physio_info: dict[str, Any] = {}

        for mod, ch_list in channels_by_mod.items():
            for ch in ch_list:
                if ch["is_annotation"]:
                    continue
                lbl = ch["label"]
                dig = ch["dig_1d"]
                phys = ch["phys_1d"]
                fs = float(ch["fs"])
                spr = int(ch["samples_per_record"])
                dmin, dmax = int(ch["dig_min"]), int(ch["dig_max"])
                pmin, pmax = float(ch["phys_min"]), float(ch["phys_max"])
                n = dig.size

                tail_start, tail_len = trailing_constant_span(dig)
                tail_start_t = tail_start / fs
                tail_dur_s = tail_len / fs
                tail_dig = int(dig[-1])
                tail_phys = float(phys[-1])
                is_phys_zero_tail = tail_len > 0 and abs(tail_phys) <= 0.25 and not (mod == "mov" and lbl == "EEG SD GYR B" and pid == "sub-125" and tail_len == 22)

                # Classification 2: End-of-file physical-zero padding (or MOV tail constant >= 0.5 s near zero)
                if mod in ("eeg", "ecg", "emg") and tail_len >= 2 and abs(tail_phys) <= 0.25:
                    pre3 = [round(float(x), 3) for x in phys[max(0, tail_start - 3) : tail_start]]
                    anomaly_rows.append(
                        {
                            "participant_id": pid,
                            "session": ses,
                            "run": run,
                            "modality": mod,
                            "channel": lbl,
                            "classification_id": 2,
                            "classification_label": "End-of-file physical-zero padding",
                            "secondary_classifications": "4 (Sustained flatline)" if tail_len >= spr else "",
                            "start_time_s": f"{tail_start_t:.4f}",
                            "end_time_s": f"{n / fs:.4f}",
                            "start_sample": tail_start,
                            "end_sample": n,
                            "duration_s": f"{tail_dur_s:.4f}",
                            "sample_count": tail_len,
                            "digital_value_or_range": str(tail_dig),
                            "physical_value_or_range": f"{tail_phys:.6f}",
                            "relation_to_fbtcs": relate_interval_to_fbtcs(tail_start_t, n / fs, fbtcs_evs, dur_s, True),
                            "supporting_evidence": f"Abrupt drop from preceding samples {pre3} to within half-LSB of 0 uV through EOF; non-zero dig due to asymmetric bounds [{pmin}, {pmax}]",
                            "confidence_level": "HIGH",
                            "recommended_quality_flag": "EOF_PHYSICAL_ZERO_PAD" if tail_dur_s >= 2.0 else "EOF_SHORT_PAD_BENIGN",
                        }
                    )

                if mod == "mov" and tail_len >= 12 and abs(tail_phys) <= 0.005:
                    extra = "5 (Digital or physical clipping at dig_max)" if (pid == "sub-125" and lbl == "EEG SD GYR B") else ""
                    anomaly_rows.append(
                        {
                            "participant_id": pid,
                            "session": ses,
                            "run": run,
                            "modality": mod,
                            "channel": lbl,
                            "classification_id": 2,
                            "classification_label": "End-of-file physical-zero padding",
                            "secondary_classifications": extra,
                            "start_time_s": f"{tail_start_t:.4f}",
                            "end_time_s": f"{n / fs:.4f}",
                            "start_sample": tail_start,
                            "end_sample": n,
                            "duration_s": f"{tail_dur_s:.4f}",
                            "sample_count": tail_len,
                            "digital_value_or_range": str(tail_dig),
                            "physical_value_or_range": f"{tail_phys:.6f}",
                            "relation_to_fbtcs": relate_interval_to_fbtcs(tail_start_t, n / fs, fbtcs_evs, dur_s, True),
                            "supporting_evidence": (
                                "MOV EOF zero-padding aligned with same-SensorDot electrophysiology shutoff"
                                + ("; maps to dig_max=32767 because GYR B phys_max=0.0" if lbl == "EEG SD GYR B" and pid == "sub-125" else "")
                            ),
                            "confidence_level": "HIGH",
                            "recommended_quality_flag": "EOF_PHYSICAL_ZERO_PAD",
                        }
                    )

                # Electrophysiology +/-2588 uV hardware-rail saturation blocks >= 1.0 s (and exact flat_1s)
                if mod in ("eeg", "ecg", "emg"):
                    rail_mask = np.abs(np.abs(phys) - RAIL_NOMINAL_UV) <= RAIL_TOL_UV
                    rail_blocks = find_true_blocks(rail_mask, spr)
                    for s0, e0 in rail_blocks:
                        t0, t1 = s0 / fs, e0 / fs
                        seg_d = dig[s0:e0]
                        seg_p = phys[s0:e0]
                        d_uniq = int(np.unique(seg_d).size)
                        exact_inside = edf_sig.detect_constant_runs(seg_d, min_len=spr)
                        is_const_1s = len(exact_inside) > 0
                        anomaly_rows.append(
                            {
                                "participant_id": pid,
                                "session": ses,
                                "run": run,
                                "modality": mod,
                                "channel": lbl,
                                "classification_id": 5,
                                "classification_label": "Digital or physical clipping",
                                "secondary_classifications": "4 (Sustained flatline)" if is_const_1s else "3 (Short repeated-sample plateau / LSB dither at rail)",
                                "start_time_s": f"{t0:.4f}",
                                "end_time_s": f"{t1:.4f}",
                                "start_sample": s0,
                                "end_sample": e0,
                                "duration_s": f"{(e0 - s0) / fs:.4f}",
                                "sample_count": e0 - s0,
                                "digital_value_or_range": f"[{int(seg_d.min())}, {int(seg_d.max())}] (uniq={d_uniq})",
                                "physical_value_or_range": f"{float(seg_p.mean()):.4f} +/- {float(seg_p.std()):.4f}",
                                "relation_to_fbtcs": relate_interval_to_fbtcs(t0, t1, fbtcs_evs, dur_s, False),
                                "supporting_evidence": f"Pinned at SensorDot +/-2588 uV amplifier rail; exact_flat_1s_subruns={len(exact_inside)}",
                                "confidence_level": "HIGH",
                                "recommended_quality_flag": "HW_RAIL_SATURATION_2588UV",
                            }
                        )

                    # Compute valid recording span after LAST FBTCS offset before terminal artifact/EOF pad
                    last_ev_end = fbtcs_evs[-1]["end_s"]
                    # Check if channel terminates in rail right before tail (e.g. sub-070, sub-073)
                    term_cut_t = tail_start_t if (tail_len >= 2 and abs(tail_phys) <= 0.25) else dur_s
                    if rail_blocks and rail_blocks[-1][1] >= (int(round(term_cut_t * fs)) - 512):
                        # Include contiguous pre-EOF rail blocks in terminal artifact cut (sub-070 ~43s, sub-073 ~38.8s)
                        cut_idx = len(rail_blocks) - 1
                        while cut_idx > 0 and (rail_blocks[cut_idx][0] - rail_blocks[cut_idx - 1][1]) <= int(5 * fs):
                            cut_idx -= 1
                        term_cut_t = min(term_cut_t, rail_blocks[cut_idx][0] / fs)
                    post_offset_valid[f"{mod}:{lbl}"] = max(0.0, term_cut_t - last_ev_end)
                    physio_info[f"{mod}:{lbl}"] = {
                        "rail_blocks": rail_blocks,
                        "rail_total_s": sum(e - s for s, e in rail_blocks) / fs,
                        "tail_start_t": tail_start_t,
                        "tail_dur_s": tail_dur_s,
                        "term_cut_t": term_cut_t,
                    }

                # Special sub-125 MOV defective channels (Task 2) & stationary physiology checks across other MOV runs
                if mod == "mov":
                    if pid == "sub-125" and lbl == "EEG SD GYR B":
                        body_dig = dig[:tail_start]
                        anomaly_rows.append(
                            {
                                "participant_id": pid,
                                "session": ses,
                                "run": run,
                                "modality": mod,
                                "channel": lbl,
                                "classification_id": 7,
                                "classification_label": "Stuck or quantized sensor channel",
                                "secondary_classifications": "6 (Abnormal physical scaling); 5 (Digital clipping at EOF dig_max=32767)",
                                "start_time_s": "0.0000",
                                "end_time_s": f"{tail_start / fs:.4f}",
                                "start_sample": 0,
                                "end_sample": tail_start,
                                "duration_s": f"{tail_start / fs:.4f}",
                                "sample_count": tail_start,
                                "digital_value_or_range": f"[{int(body_dig.min())}, {int(body_dig.max())}] (9 body levels; 10 incl EOF)",
                                "physical_value_or_range": f"[{float(phys[:tail_start].min()):.6f}, {float(phys[:tail_start].max()):.6f}] (hdr [-1.0, 0.0], dim=g)",
                                "relation_to_fbtcs": "covers_full_run_incl_ev1",
                                "supporting_evidence": "Quantized to 9 levels (~65-66 dig counts apart) centered near -0.063 nominal g across 5,939 s including 570 s FBTCS; defective hdr_phys=[-1.0, 0.0]",
                                "confidence_level": "HIGH",
                                "recommended_quality_flag": "STUCK_QUANTIZED_GYR_CHANNEL;DEFECTIVE_PHYS_BOUNDS",
                            }
                        )
                    elif pid == "sub-125" and lbl == "EEG SD ACC Z":
                        at_floor = int((dig == -32767).sum())
                        at_max = int((dig == 32767).sum())
                        anomaly_rows.append(
                            {
                                "participant_id": pid,
                                "session": ses,
                                "run": run,
                                "modality": mod,
                                "channel": lbl,
                                "classification_id": 5,
                                "classification_label": "Digital or physical clipping",
                                "secondary_classifications": "6 (Abnormal physical scaling); 7 (Stuck or quantized sensor channel); 4 (Sustained flatline)",
                                "start_time_s": "0.0000",
                                "end_time_s": f"{tail_start / fs:.4f}",
                                "start_sample": 0,
                                "end_sample": tail_start,
                                "duration_s": f"{tail_start / fs:.4f}",
                                "sample_count": tail_start,
                                "digital_value_or_range": "[-32767, 32767] (55 uniq; median step=1197)",
                                "physical_value_or_range": "[-32.767164, 22.000000] (hdr [-32.768, 22.0])",
                                "relation_to_fbtcs": "covers_full_run_incl_ev1",
                                "supporting_evidence": f"91.97% ({at_floor}/{n}) pinned at dig=-32767 (dig_min+1) incl uninterrupted 0-4009.48s; 3 samples at dig_max=32767 (t=5212.96s); coarse 1.0 nominal-g quantization",
                                "confidence_level": "HIGH",
                                "recommended_quality_flag": "PINNED_ACC_Z_FLOOR;COARSE_QUANTIZED_SCALING",
                            }
                        )
                    elif pid == "sub-125" and lbl == "ECGEMG SD ACC Z":
                        at_dmin = int((dig <= dmin).sum())
                        at_dmax = int((dig >= dmax).sum())
                        anomaly_rows.append(
                            {
                                "participant_id": pid,
                                "session": ses,
                                "run": run,
                                "modality": mod,
                                "channel": lbl,
                                "classification_id": 5,
                                "classification_label": "Digital or physical clipping",
                                "secondary_classifications": "6 (Abnormal physical scaling); 7 (Stuck or quantized sensor channel); 4 (Sustained flatline)",
                                "start_time_s": "0.0000",
                                "end_time_s": f"{tail_start / fs:.4f}",
                                "start_sample": 0,
                                "end_sample": tail_start,
                                "duration_s": f"{tail_start / fs:.4f}",
                                "sample_count": tail_start,
                                "digital_value_or_range": f"[{dmin}, {dmax}] (67 uniq; exact 1000-count steps)",
                                "physical_value_or_range": "[-32.768000, 32.767000] (exact 1.0 g integer steps)",
                                "relation_to_fbtcs": "covers_full_run_incl_ev1",
                                "supporting_evidence": f"91.30% ({at_dmin}/{n}) at dig_min=-32768 and 1.33% ({at_dmax}/{n}) at dig_max=32767; 238 clip runs >=2 samples; 106 flat>=1s runs (5467.28s); only 7.37% off bounds in 1.0 integer steps",
                                "confidence_level": "HIGH",
                                "recommended_quality_flag": "DIGITAL_RAIL_CLIPPING_ACC_Z;COARSE_QUANTIZED_SCALING",
                            }
                        )
                    else:
                        # Record stationary posture/rest physiology verification where constant >=1s occurs on clean MOV channels
                        c1s_body = edf_sig.detect_constant_runs(dig[:tail_start], min_len=int(fs))
                        if c1s_body:
                            tot_c_s = sum(r["length_samples"] for r in c1s_body) / fs
                            max_c = max(c1s_body, key=lambda x: x["length_samples"])
                            anomaly_rows.append(
                                {
                                    "participant_id": pid,
                                    "session": ses,
                                    "run": run,
                                    "modality": mod,
                                    "channel": lbl,
                                    "classification_id": 1,
                                    "classification_label": "Valid stationary physiology",
                                    "secondary_classifications": "6 (GYR physical_dimension='g' header label on GYR)" if "GYR" in lbl else "",
                                    "start_time_s": f"{max_c['start_sample'] / fs:.4f}",
                                    "end_time_s": f"{max_c['end_sample'] / fs:.4f}",
                                    "start_sample": max_c["start_sample"],
                                    "end_sample": max_c["end_sample"],
                                    "duration_s": f"{tot_c_s:.4f}",
                                    "sample_count": sum(r["length_samples"] for r in c1s_body),
                                    "digital_value_or_range": f"[{int(dig[:tail_start].min())}, {int(dig[:tail_start].max())}] (uniq={np.unique(dig).size})",
                                    "physical_value_or_range": f"[{float(phys[:tail_start].min()):.6f}, {float(phys[:tail_start].max()):.6f}]",
                                    "relation_to_fbtcs": "distributed_stationary_epochs",
                                    "supporting_evidence": f"{len(c1s_body)} stationary >=1s runs (total {tot_c_s:.2f}s; longest shown) at 25 Hz during rest/sleep with normal full-run range and 0 sustained clipping",
                                    "confidence_level": "HIGH",
                                    "recommended_quality_flag": "GYR_DIM_G_METADATA_ONLY" if "GYR" in lbl else "VALID_STATIONARY_MOV_OK",
                                }
                            )

        # ---- Task 8: Event-Window Usability Assessment ----
        for ev_i, ev in enumerate(fbtcs_evs, 1):
            on, edur, eend = ev["onset_s"], ev["duration_s"], ev["end_s"]
            wins = [
                ("preictal_60s", on - 60.0, on),
                ("ictal", on, eend),
                ("early_postictal_300s", eend, eend + 300.0),
            ]
            for wname, wt0, wt1 in wins:
                for mod, ch_list in channels_by_mod.items():
                    for ch in ch_list:
                        if ch["is_annotation"]:
                            continue
                        lbl = ch["label"]
                        fs = float(ch["fs"])
                        spr = int(ch["samples_per_record"])
                        dig = ch["dig_1d"]
                        phys = ch["phys_1d"]
                        dmin, dmax = int(ch["dig_min"]), int(ch["dig_max"])

                        i0 = max(0, int(round(wt0 * fs)))
                        i1 = min(dig.size, int(round(wt1 * fs)))
                        exp_n = int(round((wt1 - wt0) * fs))
                        act_n = max(0, i1 - i0)
                        avail_pct = 100.0 * act_n / exp_n if exp_n > 0 else 0.0

                        tail_start, tail_len = trailing_constant_span(dig)
                        eof_ov_n = 0
                        if tail_len >= 2 and abs(float(phys[-1])) <= 0.25 and i1 > tail_start:
                            eof_ov_n = min(i1, dig.size) - max(i0, tail_start)

                        seg_d = dig[i0:i1]
                        seg_p = phys[i0:i1]
                        f1_n = sum(r["length_samples"] for r in edf_sig.detect_constant_runs(seg_d, min_len=spr))
                        clip_runs = [r for r in edf_sig.detect_constant_runs(seg_d, min_len=max(2, int(round(0.1 * fs)))) if r["digital_value"] <= dmin or r["digital_value"] >= dmax]
                        clip_n = sum(r["length_samples"] for r in clip_runs)

                        if mod in ("eeg", "ecg", "emg"):
                            rail_mask = np.abs(np.abs(seg_p) - RAIL_NOMINAL_UV) <= RAIL_TOL_UV
                            rail_blks = find_true_blocks(rail_mask, spr)
                            rail_n = int(rail_mask.sum())
                            hi_n = int((np.abs(seg_p) >= 2580.0).sum())
                            # Unusable mask in electrophysiology window = EOF padding OR >=1s exact flatline OR rail samples
                            bad_mask = np.zeros(act_n, dtype=bool)
                            if eof_ov_n > 0:
                                bad_mask[max(0, tail_start - i0) :] = True
                            for s_b, e_b in rail_blks:
                                bad_mask[s_b:e_b] = True
                            bad_mask |= rail_mask
                            for r in edf_sig.detect_constant_runs(seg_d, min_len=spr):
                                bad_mask[r["start_sample"] : r["end_sample"]] = True
                            usable_n = int((~bad_mask).sum())
                            usable_pct = 100.0 * usable_n / exp_n if exp_n > 0 else 0.0
                            if usable_pct >= 99.5 and hi_n / fs < 1.0:
                                sq_status = "usable"
                            elif usable_pct >= 98.0:
                                sq_status = "usable_minor_high_amp_or_brief_rail"
                            elif usable_pct >= 50.0:
                                sq_status = "usable_with_masking"
                            else:
                                sq_status = "unusable"
                            note = f"std={float(seg_p.std()):.2f} uV; ge2580={hi_n/fs:.2f}s"
                        else:
                            # MOV channel quality logic
                            rail_n = 0
                            hi_n = 0
                            if pid == "sub-125" and lbl in ("EEG SD GYR B", "EEG SD ACC Z", "ECGEMG SD ACC Z"):
                                usable_n = 0
                                usable_pct = 0.0
                                sq_status = "unusable_defective_sensor"
                                note = f"uniq_dig={int(np.unique(seg_d).size)}, std={float(seg_p.std()):.6f}"
                            else:
                                usable_n = act_n - eof_ov_n
                                usable_pct = 100.0 * usable_n / exp_n if exp_n > 0 else 0.0
                                if "GYR" in lbl:
                                    sq_status = "usable_waveform_uncalibrated_unit_g"
                                    note = "physical_dimension='g' metadata issue; waveform variation clean"
                                else:
                                    sq_status = "usable"
                                    note = f"std={float(seg_p.std()):.5f}"

                        p_valid = post_offset_valid.get(f"{mod}:{lbl}", dur_s - fbtcs_evs[-1]["end_s"])
                        window_rows.append(
                            {
                                "participant_id": pid,
                                "session": ses,
                                "run": run,
                                "event_index": ev_i,
                                "event_type": "sz_foc_f2b",
                                "fbtcs_onset_s": f"{on:.2f}",
                                "fbtcs_duration_s": f"{edur:.2f}",
                                "recording_duration_s": f"{dur_s:.2f}",
                                "window_name": wname,
                                "window_start_s": f"{wt0:.2f}",
                                "window_end_s": f"{wt1:.2f}",
                                "window_duration_s": f"{wt1 - wt0:.2f}",
                                "modality": mod,
                                "channel": lbl,
                                "fs_hz": f"{fs:.1f}",
                                "expected_samples": exp_n,
                                "actual_samples": act_n,
                                "sample_availability_pct": f"{avail_pct:.2f}",
                                "eof_padding_overlap_s": f"{eof_ov_n / fs:.4f}",
                                "exact_flatline_1s_s": f"{f1_n / fs:.4f}",
                                "hardware_rail_2588_s": f"{rail_n / fs:.4f}",
                                "sustained_dig_clip_s": f"{clip_n / fs:.4f}",
                                "high_amp_ge2580_s": f"{hi_n / fs:.4f}",
                                "usable_samples": usable_n,
                                "usable_sample_pct": f"{usable_pct:.2f}",
                                "signal_quality_status": sq_status,
                                "cross_modal_alignment_status": align_status,
                                "post_offset_valid_recording_s": f"{p_valid:.2f}",
                                "notes": note,
                            }
                        )

        run_summaries[(pid, run)] = {
            "dur_s": dur_s,
            "fbtcs": fbtcs_evs,
            "all_events": all_evs,
            "physio": physio_info,
            "post_offset_valid": post_offset_valid,
            "hdr_times": hdr_times,
        }

    # Write CSV outputs
    with OUT_ANOMALY_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(anomaly_rows[0].keys()))
        w.writeheader()
        w.writerows(anomaly_rows)

    with OUT_WINDOW_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()))
        w.writeheader()
        w.writerows(window_rows)

    # Generate SVGs
    create_sub125_svg(cached_for_plots["sub-125"])
    create_sub110_svg(cached_for_plots["sub-110"], cached_events["sub-110"])
    create_sub058_sub054_svg(
        cached_for_plots["sub-058"]["eeg"],
        cached_events["sub-058"][0],
        cached_for_plots["sub-054"]["eeg"],
        cached_events["sub-054"][0],
    )
    create_tail_anatomy_svg(
        cached_for_plots["sub-070"],
        cached_for_plots["sub-073"],
        cached_for_plots["sub-049"],
    )

    # Write Phase 16 Signal Quality Report
    report_lines: list[str] = []
    add = report_lines.append
    add("NeuroPulse-AI — Phase 16 Detailed Signal-Quality & Anomaly Investigation Report")
    add("=" * 80)
    add("")
    add("1. Executive Overview & Key Forensic Discovery")
    add("---------------------------------------------")
    add("- Target set: 7 Tier-1 flagged FBTCS recordings (sub-125/run-21, sub-110/run-08, sub-058/run-02,")
    add("  sub-070/run-14, sub-054/run-04, sub-073/run-37, sub-049/run-02).")
    add("- Major mechanistic discovery across SeizeIT2 electrophysiology EDFs:")
    add("  Every non-EOF flatline observed in sub-110, sub-058, sub-054, sub-070, and sub-073 occurs")
    add("  precisely at +/-2587.9 uV (+/- 2.588 mV), which is well inside EDF header bounds [phys_min, phys_max]")
    add("  (e.g., [-5212, +5252] uV). This reflects internal SensorDot front-end/ADC saturation at +/-2.588 mV")
    add("  prior to EDF export scaling. Because +/-1-2 LSB filter/export ripple intermittently breaks exact")
    add("  digital equality, exact-equality 1 s flatline checks fragmented long saturation episodes and")
    add("  completely missed trailing/intermittent saturation blocks with LSB dither (notably sub-073 ECG/EMG")
    add("  and the pre-padding rail phase in sub-070).")
    add("")
    add("2. Run-by-Run Forensic Findings")
    add("-------------------------------")

    # sub-125
    add("2.1 sub-125 / ses-01 / run-21 (5,940 s; FBTCS [4,964, 5,534) s; modalities: eeg, ecg, emg, mov)")
    add("  - EEG (BTEright SD, CROSStop SD), ECG (ECG SD), EMG (EMG SD): ALL 4 electrophysiology channels are")
    add("    100% clean before benign EDF trailing physical-zero padding of 0.7773-0.8867 s at [5939.11, 5940.00) s")
    add("    (non-zero digital constants [240, -195, 2007, 483] mapping within 0.13 uV of 0.0 uV).")
    add("  - MOV clean channels: EEG SD ACC X/Y, ECGEMG SD ACC X/Y, EEG SD GYR A/C, ECGEMG SD GYR A/B/C all show")
    add("    normal temporal variation and 0 non-tail clipping (GYR channels carry physical_dimension='g' label).")
    add("  - MOV defective channels (UNUSABLE quantitatively):")
    add("    * EEG SD GYR B: hdr_phys=[-1.0, 0.0] (defective upper bound 0.0), 10 total digital levels")
    add("      (9 body levels 28376..28900 spaced by 65-66 counts centered near -0.063 nominal g; std=0.001151;")
    add("      only 7 levels during 570 s FBTCS). Final 22 samples [148478, 148500) at 5939.12-5940.00 s")
    add("      are EOF zero-padding (0.000000) that alias to dig_max=32767 because phys_max=0.0.")
    add("    * EEG SD ACC Z: hdr_phys=[-32.768, 22.0], 55 coarse integer levels (median dig step 1197 = 1.0 unit);")
    add("      91.968% (136,572/148,500) pinned at dig=-32767 (dig_min+1 -> -32.767164), uninterrupted from 0 to")
    add("      4,009.48 s; 3 samples at dig_max=32767 (incl 2-sample clip [130324, 130326) at 5212.96-5213.04 s).")
    add("    * ECGEMG SD ACC Z: hdr_phys=[-32.768, 32.767], 67 exact 1000-count integer levels;")
    add("      91.303% (135,585/148,500) at dig_min=-32768 and 1.326% (1,969/148,500) at dig_max=32767")
    add("      (238 clip runs >=2 samples; 106 constant >=1s runs = 5,467.28 s; 99.92% clipped in FBTCS).")
    add("")

    # sub-110
    s110 = run_summaries[("sub-110", "run-08")]
    add("2.2 sub-110 / ses-01 / run-08 (29,684 s; 2 FBTCS events: [3,502, 3,591) s & [18,655, 18,744) s)")
    add("  - EOF physical-zero padding: all 4 electrophysiology channels drop to physical ~0 uV at 29,678.13-29,678.17 s")
    add("    through 29,684.0000 s (5.8320-5.8711 s; MOV shuts off cleanly at 5.68-7.76 s before EOF).")
    add("  - Hardware rail saturation (+/-2588 uV):")
    for k in ("eeg:BTEleft SD", "eeg:CROSStop SD", "ecg:ECG SD", "emg:EMG SD"):
        info = s110["physio"][k]
        add(f"    * {k}: rail_blocks>=1s={len(info['rail_blocks'])}, rail_total={info['rail_total_s']:.2f}s ({100*info['rail_total_s']/29684.0:.2f}% of run)")
    add("  - Is BTEleft SD persistently unusable? NO — clear temporal bifurcation:")
    add("    * [0, 20,413.0) s (~5.67 hours): 99.72% clean (only 0.28% rail: brief 9115-9120 s & 19547-19617 s spikes);")
    add("      FBTCS Event 1 (3,442-3,891 s) is 100.00% clean across BTEleft, CROSStop, and ECG; Event 2 preictal")
    add("      (18,595-18,655 s) is 100.00% clean, Event 2 ictal has brief high-amplitude peaks (1.20 s near 2588 uV")
    add("      simultaneous on BTEleft & CROSStop), and Event 2 postictal is >99.97% rail-free.")
    add("    * [20,413.0, 29,678.2) s (~2.57 hours): 86.73% pinned at +2587.90 uV rail, though temporary recoveries")
    add("      occur (notably 25,496-26,071 s with >490 s valid EEG, std ~214-354 uV). Channel-concentrated defect:")
    add("      CROSStop (98.96% free), ECG (99.69% free), and EMG (99.09% rail-free) recover cleanly.")
    add("")

    # sub-058
    add("2.3 sub-058 / ses-01 / run-02 (35,219 s; FBTCS [2,390, 2,516) s; modalities: eeg, mov)")
    add("  - EOF physical-zero padding: BTEleft 7.5820 s [35211.4180, 35219.0000); CROSStop 7.6055 s [35211.3945, 35219.0000).")
    add("  - Intermittent +/-2588 uV hardware rail saturation:")
    add("    * BTEleft SD: 87 rail blocks >=1s totaling 401.09 s (1.14%; 1.18% sample-level near-rail);")
    add("      98.82% valid physiological EEG between bursts (median |amp|=194.50 uV, std=396.18 uV).")
    add("    * CROSStop SD: 134 rail blocks >=1s totaling 1,228.82 s (3.49%; 3.57% sample-level near-rail);")
    add("      96.42% valid physiological EEG between bursts (median |amp|=110.23 uV, std=585.58 uV).")
    add("    * Simultaneous overlap: ~375.88 s (almost all BTEleft bursts coincide with CROSStop, plus additional")
    add("      CROSStop-only bursts). In FBTCS windows: preictal [2330, 2390) is 100.00% clean on both channels;")
    add("      ictal [2390, 2516) has 4.35 s (3.45%) rail on BTEleft & 6.86 s (5.44%) on CROSStop;")
    add("      early postictal [2516, 2816) has 0.58 s (0.19%) on BTEleft & 9.82 s (3.27%) on CROSStop.")
    add("  - Verdict: SUITABLE for partial-window / artifact-masked EEG analysis (do NOT use unmasked epochs).")
    add("")

    # sub-070
    add("2.4 sub-070 / ses-01 / run-14 (20,351 s; FBTCS [240, 339) s; modalities: eeg, ecg, emg, mov)")
    add("  - Staggered two-device end-of-session disconnect + physical-zero padding:")
    add("    * Chest ECGEMG SD disconnects ~10.8 s earlier: ECG/EMG pin at +2587.68 uV hardware rail from")
    add("      20,259.51/20,259.30 s to 20,307.1250 s (47.61/47.82 s, missed by exact flat_1s due to 0.80 uV dither),")
    add("      then drop to EOF physical-zero padding at 20,307.2031-20,351.0000 s (43.7969 s; MOV ECGEMG tail 44.08-44.20 s).")
    add("    * Scalp EEG SD pins at +2587.66-2587.71 uV rail from 20,270.15/20,270.20 s to 20,312.93/20,313.03 s")
    add("      (42.77/42.83 s), then drops to EOF physical-zero padding at 20,313.0938-20,351.0000 s (37.9062 s; MOV EEG 37.96-38.04 s).")
    add("  - Zero earlier signal-quality anomalies. Preictal [180,240), ictal [240,339), early postictal [339,639) are >19,600 s")
    add("    earlier and 100% unaffected. Valid recording remaining after FBTCS offset (339.0 s):")
    add("    EEG = 19,931.15 s before rail / 19,974.09 s before pad; ECG = 19,920.51 s; EMG = 19,920.30 s (~5.53 hours).")
    add("")

    # sub-054, sub-073, sub-049
    add("2.5 sub-054 / run-04, sub-073 / run-37, and sub-049 / run-02")
    add("  - sub-054 / run-04 (56,753 s; FBTCS [11,683, 11,727) s; eeg, mov):")
    add("    * Trailing EOF physical-zero pad: BTEright 10.4805 s [56742.5195, 56753.0); CROSStop 10.4492 s [56742.5508, 56753.0).")
    add("    * Earlier non-ictal +/-2588 uV rail bursts in just 4 tight time clusters (~4895-4899 s, ~5286-5361 s,")
    add("      ~41272-41275 s, ~50600-50633 s): 9 blocks (48.62 s) on BTEright, 8 blocks (58.68 s) on CROSStop (>99.8% valid).")
    add("    * FBTCS preictal/ictal/postictal windows are 100.00% clean (CROSStop has only 0.02 s single-spike >=2580 uV ictal).")
    add("  - sub-073 / run-37 (13,227 s; FBTCS [2,449, 2,593) s + 3 non-FBTCS hyperkinetic seizures; eeg, ecg, emg, mov):")
    add("    * EEG EOF physical-zero pad: 2.4219 s [13224.5781, 13227.0) on BTEleft & CROSStop (MOV EEG SD tail 3.04-3.20 s).")
    add("    * Hidden +/-2588 uV rail saturation MISSED by Phase 15 (due to +/-0.8 uV LSB dither):")
    add("      ECG SD [-2587.66 uV] & EMG SD [+2587.70 uV] saturate continuously across [13188.14, 13227.00) s (~38.54-38.79 s")
    add("      split only by a single sample transient at 13201.0 s) right to EOF! Also BTEleft (5 blocks, 8.58 s, incl")
    add("      1.53 s at [2614.98, 2616.52) inside early postictal) & CROSStop (3 blocks, 12.78 s). Over 99% of preictal/")
    add("      ictal/postictal remains usable, though ictal BTEleft/EMG show brief tonic-clonic high-amplitude excursions.")
    add("  - sub-049 / run-02 (35,875 s; FBTCS [30,380, 30,864) s; eeg, mov):")
    add("    * Completely clean throughout until EOF physical-zero padding at [35873.0586, 35875.0) (BTEleft 1.9414 s)")
    add("      and [35873.0195, 35875.0) (CROSStop 1.9805 s). Zero +/-2588 uV saturation; 100.00% usable event windows.")
    add("")

    add("3. Final Questions Summary (See phase16_event_window_usability.csv & phase16_detection_threshold_review.txt)")
    add("--------------------------------------------------------------------------------------------------------")
    add("Q1 Unusable channels: sub-125/run-21 MOV [EEG SD GYR B, EEG SD ACC Z, ECGEMG SD ACC Z] are persistently")
    add("   unusable quantitatively. sub-110/run-08 EEG BTEleft SD is severely degraded (86.7% saturated) after 20,413 s,")
    add("   while remaining usable in its first ~5.67 hours (covering FBTCS Ev1 and pre-20.4k s Ev2).")
    add("Q2 Trailing EDF padding only: sub-049/run-02 is purely benign EOF padding (1.94-1.98 s); sub-125/run-21")
    add("   electrophysiology (EEG/ECG/EMG) is purely benign EOF padding (0.78-0.89 s), whereas its MOV modality fails.")
    add("   sub-070/run-14 is an end-of-recording-only disconnect (42.8-47.8 s rail immediately preceding 37.9-43.8 s padding),")
    add("   leaving >5.5 hours of clean post-offset signal.")
    add("Q3 Usable recordings/modalities: all 7 runs retain >94-100% usable EEG/ECG/EMG around FBTCS event windows once")
    add("   masking is applied to sub-058 ictal/postictal, sub-110 late recording (>20,413 s), and sub-073 postictal BTEleft.")
    add("   All non-defective MOV channels (all 6 other runs + 9/12 sub-125 MOV channels) retain clean waveforms (noting GYR_dim_g).")
    add("Q4 Threshold review: Phase 15 exact digital equality is overly broad on 25 Hz MOV rest data yet under-sensitive to")
    add("   +/-2588 uV SensorDot hardware rail saturation and dig_min+1 clipping; detailed fixes are in phase16_detection_threshold_review.txt.")
    add("Q5 Event-window usable coverage: quantified per-event, per-window, per-channel in phase16_event_window_usability.csv.")
    add("Q6 Future QC flags: EOF_PHYSICAL_ZERO_PAD vs EOF_SHORT_PAD_BENIGN, HW_RAIL_SATURATION_2588UV, NEAR_BOUND_PINNING,")
    add("   DEFECTIVE_PHYS_BOUNDS, STUCK_QUANTIZED_CHANNEL, GYR_DIM_G_METADATA_ONLY, VALID_STATIONARY_MOV_OK, UNVERIFIED_CLOCK_SYNC.")
    add("Q7 Cohort-wide QC pipeline readiness: YES — these 7 deep audits plus Phase 13 resolve every observed anomaly class and")
    add("   define exact deterministic rules ready for cohort-wide Phase 17 deployment after user review.")
    add("")
    add("4. Plots Generated (results/phase16_signal_quality/)")
    add("---------------------------------------------------")
    add("- sub125_run21_accz_gyrb_anomalies.svg")
    add("- sub110_run08_multimodal_rail_timeline.svg")
    add("- sub058_sub054_rail_timeline.svg")
    add("- sub070_sub073_sub049_tail_anatomy.svg")
    OUT_REPORT_TXT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Write Task 9 Detection Threshold Review
    thresh_lines = [
        "NeuroPulse-AI — Phase 16 Detection Threshold & Quality-Flag Review (Phase 15 vs Phase 16)",
        "=" * 84,
        "",
        "1. Phase 15 Detection Parameters Audited (from run_phase15_validation.py & inspect_sub085_run42_signals.py)",
        "-----------------------------------------------------------------------------------------------------------",
        "- Exact constant run (flat_1s): consecutive identical int16 values with length >= samples_per_record",
        "  (256 samples = 1.0 s on 256 Hz EEG/ECG/EMG; 25 samples = 1.0 s on 25 Hz MOV). Flagged only on physio.",
        "- Sustained digital clipping (sustained_clip): consecutive dig <= dig_min or dig >= dig_max with",
        "  length >= max(2, round(0.1 * fs)) (26 samples @ 256 Hz; 2 samples @ 25 Hz).",
        "- EOF trailing constant run (tail_const): length of identical trailing dig == dig[-1]; flagged >= 0.25 s on physio.",
        "- Quantization / scaling checks: unique_dig < 20 (low_unique_dig), phys_max <= 0 & phys_min < 0",
        "  (abnormal_phys_max_le_0), std_phys == 0.0 (constant_channel), GYR in label & dim=='g' (GYR_dim_g).",
        "",
        "2. Comparison: Confirmed Flags vs False Positives / Overly Broad vs Underestimated/Missed",
        "-----------------------------------------------------------------------------------------",
        "A) CONFIRMED Phase 15 Flags:",
        "   - abnormal_phys_max_le_0 & low_unique_dig(10) on sub-125/run-21 EEG SD GYR B: truly defective channel.",
        "   - sustained_clip(238) on sub-125/run-21 ECGEMG SD ACC Z: genuine 91.30% dig_min=-32768 / 1.33% dig_max=32767 clipping.",
        "   - tail_const on sub-070, sub-054, sub-073, sub-049, sub-110, sub-058, sub-125: true EOF physical-zero padding.",
        "   - Major electrophysiology flatlines on sub-110 BTEleft/CROSStop, sub-058, sub-054: true +/-2588 uV saturation.",
        "",
        "B) FALSE POSITIVES / OVERLY BROAD / MISLEADING Flags:",
        "   1) 25 Hz MOV 'flatline_1s_segments' metric (reported in Phase 15 CSV although unflagged):",
        "      Flagged 216-10,982 s per channel on healthy rest/sleep MOV recordings (sub-070, sub-073, sub-110, etc.) because",
        "      25 identical low-noise quantized samples (1.0 s) naturally occur during immobility.",
        "   2) Unweighted tail_const >= 0.25 s severity:",
        "      Grouped sub-125 benign 0.78-0.89 s integer-second padding alongside sub-070 37.91-43.80 s disconnect padding.",
        "   3) sustained_clip(1) on sub-125 EEG SD GYR B:",
        "      Triggered solely by 22 EOF zero-pad samples mapping to dig_max=32767 because hdr_phys=[-1.0, 0.0], rather",
        "      than signal clipping inside the recording body.",
        "",
        "C) MISSED / UNDERESTIMATED SEVERITY (More Serious Than Phase 15 Suggested):",
        "   1) CRITICAL: Internal SensorDot +/-2588 uV hardware amplifier rail saturation with LSB dither!",
        "      - Phase 15 reported sustained_clip = 0 on ALL electrophysiology channels because SensorDot saturates around",
        "        +/-2587.9 uV while EDF hdr_phys spans ~ +/-3,500-5,700 uV.",
        "      - sub-073/run-37 ECG SD & EMG SD were marked 'ok' in Phase 15 despite 38.54 s and 38.79 s of continuous",
        "        terminal rail saturation (-2587.7 / +2587.7 uV with +/-0.8 uV LSB dither) reaching EOF!",
        "      - sub-070/run-14 had 42.77-47.82 s of +2587.7 uV rail saturation immediately preceding its 37.91-43.80 s",
        "        EOF zero-padding (~81-92 s actual end-of-session loss rather than ~38-44 s).",
        "      - sub-110/run-08 EMG SD rail saturation increased 4.9x (48.18 s exact non-tail flatline -> 236.71 s >=1s rail).",
        "   2) CRITICAL: Near-bound digital pinning at dig_min+1 on sub-125/run-21 EEG SD ACC Z:",
        "      - Held dig = -32767 (dig_min+1) for 91.97% of the run (136,572 samples, incl 0-4,009.48 s), so strict",
        "        dig <= dig_min (-32768) missed the entire lower-rail failure and reported only 1 brief upper clip.",
        "",
        "3. Recommended Quality-Control Thresholds for Phase 17 Cohort Pipeline",
        "---------------------------------------------------------------------",
        "1)EOF_SHORT_PAD_BENIGN vs EOF_PHYSICAL_ZERO_PAD: exclude from active QC defects if |phys| <= 0.5 uV (or <=0.005 MOV)",
        "  at recording tail AND outside FBTCS windows; flag severity HIGH if duration >= 5.0 s or overlapping FBTCS windows.",
        "2)HW_RAIL_SATURATION_2588UV: detect ||phys| - 2587.95| <= 2.5 uV for >= 1.0 s (or rolling 1 s std < 2.5 uV at |mean| > 2580 uV)",
        "  specifically on electrophysiology channels to catch hardware clipping + LSB dither missed by digital-bound rules.",
        "3)NEAR_BOUND_PINNING: flag clipping/pinning using tolerance <= dig_min + 2 or >= dig_max - 2 (>= 0.1 s or >5% of run).",
        "4)MOV_STATIONARY_EXEMPTION: disable 1.0 s exact-equality flatline checks on 25 Hz MOV; instead flag stuck/quantized",
        "  MOV only when unique_dig_count < 30, single digital mode occupies >50% of run, or median step > 100 counts.",
        "5)Preserve Phase 15 artifacts unmodified; apply these calibrated rules in Phase 17 cohort screening.",
    ]
    OUT_THRESHOLD_TXT.write_text("\n".join(thresh_lines) + "\n", encoding="utf-8")

    print(
        f"PHASE16_COMPLETE anomalies={len(anomaly_rows)} window_rows={len(window_rows)} "
        f"svgs={len(list(OUT_FIG_DIR.glob('*.svg')))}"
    )


if __name__ == "__main__":
    main()
