"""Generate Figure 1 publication-quality scientific workflow diagram (SVG + 300-DPI PNG).

Outputs saved to repository root:
- Figure_1_NeuroPulse_AI_Research_Framework.svg
- Figure_1_NeuroPulse_AI_Research_Framework.png (4500 x 2550 px, 300 DPI pHYs metadata)

Strictly uses pure Python standard library + headless Chromium vector rasterization.
"""

from __future__ import annotations

import html
import pathlib
import shutil
import struct
import subprocess
import tempfile
import zlib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent

VIEW_W = 1800
VIEW_H = 1020
PNG_SCALE = 2.5  # 4500 x 2550 px = 15.0 in x 8.5 in at 300 DPI
DPI = 300
PPM_300_DPI = int(round(DPI / 0.0254))  # 11811 pixels per meter

FONT_FAMILY = "Arial, Helvetica, 'Segoe UI', sans-serif"


@dataclass(frozen=True)
class Box:
    """Layout bounding box in SVG logical coordinates."""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _stage_card(
    parts: list[str],
    box: Box,
    stage_num: int,
    title_lines: list[str],
    header_fill: str,
    border_color: str,
    badge_fill: str,
) -> float:
    """Draw a rounded stage card with restrained header bar and return header bottom y."""
    header_h = 46.0 if len(title_lines) == 1 else 58.0
    parts.append(
        f'<rect x="{box.x:.1f}" y="{box.y:.1f}" width="{box.w:.1f}" height="{box.h:.1f}" '
        f'rx="7" ry="7" fill="#F8FAFC" stroke="{border_color}" stroke-width="1.6"/>'
    )
    parts.append(
        f'<rect x="{box.x:.1f}" y="{box.y:.1f}" width="{box.w:.1f}" height="{header_h:.1f}" '
        f'rx="7" ry="7" fill="{header_fill}"/>'
    )
    parts.append(
        f'<rect x="{box.x:.1f}" y="{box.y + header_h - 8:.1f}" width="{box.w:.1f}" height="8" '
        f'fill="{header_fill}"/>'
    )
    parts.append(
        f'<line x1="{box.x:.1f}" y1="{box.y + header_h:.1f}" x2="{box.right:.1f}" '
        f'y2="{box.y + header_h:.1f}" stroke="{border_color}" stroke-width="1.2"/>'
    )

    pill_x = box.x + 11.0
    pill_y = box.y + (header_h - 22.0) / 2.0
    parts.append(
        f'<rect x="{pill_x:.1f}" y="{pill_y:.1f}" width="66" height="22" rx="4" ry="4" '
        f'fill="{badge_fill}"/>'
    )
    parts.append(
        f'<text x="{pill_x + 33:.1f}" y="{pill_y + 15:.1f}" text-anchor="middle" '
        f'font-size="11.2" font-weight="700" fill="#FFFFFF" letter-spacing="0.3">'
        f'STAGE {stage_num}</text>'
    )

    tx = pill_x + 76.0
    if len(title_lines) == 1:
        parts.append(
            f'<text x="{tx:.1f}" y="{box.y + header_h / 2.0 + 4.8:.1f}" '
            f'font-size="13.8" font-weight="700" fill="#0F172A">{_esc(title_lines[0])}</text>'
        )
    else:
        parts.append(
            f'<text x="{tx:.1f}" y="{box.y + 24:.1f}" '
            f'font-size="13.4" font-weight="700" fill="#0F172A">{_esc(title_lines[0])}</text>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{box.y + 43:.1f}" '
            f'font-size="13.4" font-weight="700" fill="#0F172A">{_esc(title_lines[1])}</text>'
        )
    return box.y + header_h


def _sub_block(
    parts: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    title: str,
    subtitle: str | None = None,
    fill: str = "#FFFFFF",
    border: str = "#CBD5E1",
) -> None:
    """Draw an internal structured block with a thin left accent strip."""
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="5" ry="5" fill="{fill}" stroke="{border}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="4.5" height="{h:.1f}" '
        f'rx="2" ry="2" fill="{accent}"/>'
    )
    if subtitle is None:
        parts.append(
            f'<text x="{x + 14:.1f}" y="{y + h / 2.0 + 4.6:.1f}" '
            f'font-size="12.8" font-weight="600" fill="#0F172A">{_esc(title)}</text>'
        )
    else:
        parts.append(
            f'<text x="{x + 14:.1f}" y="{y + 20.5:.1f}" '
            f'font-size="12.8" font-weight="700" fill="#0F172A">{_esc(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 14:.1f}" y="{y + 38.5:.1f}" '
            f'font-size="12.2" font-weight="400" fill="#334155">{_esc(subtitle)}</text>'
        )


def _bullet_card_list(
    parts: list[str],
    box: Box,
    body_top: float,
    items: list[list[str]],
    bullet_color: str,
    font_size: float = 13.0,
    line_step: float = 18.0,
) -> None:
    """Evenly distribute crisp bullet items vertically within the available card body."""
    n = len(items)
    pad_top = 28.0
    pad_bottom = 22.0
    avail_h = (box.bottom - pad_bottom) - (body_top + pad_top)
    total_text_h = sum((len(lines) - 1) * line_step for lines in items)
    gap = max(14.0, (avail_h - total_text_h) / max(1, n - 1)) if n > 1 else 0.0

    cy = body_top + pad_top + 6.0
    x = box.x + 15.0
    for lines in items:
        parts.append(
            f'<circle cx="{x + 4:.1f}" cy="{cy - 4.2:.1f}" r="2.8" fill="{bullet_color}"/>'
        )
        for idx, line in enumerate(lines):
            is_key = any(k in line for k in ("SeizeIT2", "125 ", "37 ", "55 ", "53 ", "2,000-"))
            weight = "600" if is_key else "400"
            parts.append(
                f'<text x="{x + 15:.1f}" y="{cy:.1f}" font-size="{font_size:.1f}" '
                f'font-weight="{weight}" fill="#1E293B">{_esc(line)}</text>'
            )
            if idx < len(lines) - 1:
                cy += line_step
        cy += gap


def _arrow_h(parts: list[str], x1: float, x2: float, y: float) -> None:
    """Horizontal directional arrow between workflow stages."""
    parts.append(
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" '
        f'stroke="#334155" stroke-width="2.1" marker-end="url(#arrowhead)"/>'
    )


def build_svg() -> str:
    """Construct the complete Figure 1 SVG document."""
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="15in" height="8.5in" '
        f'viewBox="0 0 {VIEW_W} {VIEW_H}" font-family="{FONT_FAMILY}">',
        "<defs>",
        '  <marker id="arrowhead" markerWidth="9" markerHeight="7" refX="7.5" refY="3.5" orient="auto">',
        '    <polygon points="0 0.6, 8 3.5, 0 6.4" fill="#334155"/>',
        "  </marker>",
        '  <marker id="arrowhead-accent" markerWidth="9" markerHeight="7" refX="7.5" refY="3.5" orient="auto">',
        '    <polygon points="0 0.6, 8 3.5, 0 6.4" fill="#1E3A5F"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{VIEW_W}" height="{VIEW_H}" fill="#FFFFFF"/>',
        # Header title block
        '<text x="46" y="34" font-size="21.5" font-weight="700" fill="#0F172A">'
        "Overall Research Framework for Multimodal Postictal Physiological Trajectory Characterisation</text>",
        '<text x="46" y="57" font-size="13.2" font-weight="400" fill="#475569">'
        "Multimodal Characterisation of Postictal Physiological Trajectories Following "
        "Focal-to-Bilateral Tonic-Clonic Seizures (NeuroPulse-AI)</text>",
        '<line x1="46" y1="71" x2="1754" y2="71" stroke="#CBD5E1" stroke-width="1.3"/>',
        # Row 1 section caption
        '<text x="46" y="92" font-size="11.2" font-weight="700" fill="#2B5B84" letter-spacing="0.8">'
        "DATASET SELECTION, SIGNAL ACQUISITION, QUALITY CONTROL &amp; FEATURE EXTRACTION</text>",
    ]

    # Row 1 geometry (y=102..452, h=350)
    r1_y, r1_h = 102.0, 350.0
    s1 = Box(46.0, r1_y, 240.0, r1_h)
    s2 = Box(326.0, r1_y, 236.0, r1_h)
    s3 = Box(602.0, r1_y, 376.0, r1_h)
    s4 = Box(1018.0, r1_y, 316.0, r1_h)
    s5 = Box(1374.0, r1_y, 380.0, r1_h)

    # Stage 1 – Dataset Selection
    b1 = _stage_card(parts, s1, 1, ["Dataset Selection"], "#EBF3FA", "#93B4D4", "#1E3A5F")
    _bullet_card_list(
        parts,
        s1,
        b1,
        [
            ["Dataset: SeizeIT2"],
            ["125 participants inspected"],
            ["Publicly available wearable", "physiological recordings"],
        ],
        bullet_color="#1E3A5F",
    )

    # Stage 2 – Study Cohort Identification
    b2 = _stage_card(parts, s2, 2, ["Study Cohort", "Identification"], "#EBF3FA", "#93B4D4", "#1E3A5F")
    _bullet_card_list(
        parts,
        s2,
        b2,
        [
            ["37 participants"],
            ["55 annotated FBTCS events"],
            ["53 recording runs"],
        ],
        bullet_color="#1E3A5F",
    )

    # Stage 3 – Multimodal Signal Acquisition
    b3 = _stage_card(parts, s3, 3, ["Multimodal Signal Acquisition"], "#EBF3FA", "#93B4D4", "#1E3A5F")
    bx = s3.x + 14.0
    bw = s3.w - 28.0
    _sub_block(parts, bx, b3 + 14.0, bw, 39.0, "#1D4ED8", "EEG – Electroencephalography")
    _sub_block(parts, bx, b3 + 61.0, bw, 39.0, "#B91C1C", "ECG – Electrocardiography")
    _sub_block(parts, bx, b3 + 108.0, bw, 39.0, "#047857", "EMG – Electromyography")
    _sub_block(parts, bx, b3 + 155.0, bw, 39.0, "#6D28D9", "ACC – Accelerometry")

    gyr_y = b3 + 209.0
    gyr_h = s3.bottom - gyr_y - 14.0
    parts.append(
        f'<rect x="{bx:.1f}" y="{gyr_y:.1f}" width="{bw:.1f}" height="{gyr_h:.1f}" '
        f'rx="5" ry="5" fill="#FEF2F2" stroke="#B91C1C" stroke-width="1.2" stroke-dasharray="5,3"/>'
    )
    parts.append(
        f'<rect x="{bx + 10:.1f}" y="{gyr_y + 9:.1f}" width="72" height="19" rx="3.5" ry="3.5" fill="#991B1B"/>'
    )
    parts.append(
        f'<text x="{bx + 46:.1f}" y="{gyr_y + 22:.1f}" text-anchor="middle" '
        f'font-size="10.2" font-weight="700" fill="#FFFFFF">EXCLUDED</text>'
    )
    parts.append(
        f'<text x="{bx + 91:.1f}" y="{gyr_y + 22.5:.1f}" font-size="12.5" '
        f'font-weight="700" fill="#7F1D1D">GYR – Gyroscope</text>'
    )
    parts.append(
        f'<text x="{bx + 10:.1f}" y="{gyr_y + 44:.1f}" font-size="11.4" fill="#7F1D1D">'
        "Excluded for physical-unit-dependent analysis</text>"
    )
    parts.append(
        f'<text x="{bx + 10:.1f}" y="{gyr_y + 60:.1f}" font-size="11.4" fill="#7F1D1D">'
        "(measurement units were not verified)</text>"
    )

    # Stage 4 – Signal Quality Assessment and Preprocessing
    b4 = _stage_card(
        parts, s4, 4, ["Signal Quality Assessment", "and Preprocessing"], "#EBF3FA", "#93B4D4", "#1E3A5F"
    )
    qc_items = [
        "Recording-level quality control",
        "Channel-level quality control",
        "Artifact identification and masking",
        "Modality-specific filtering",
        "Signal eligibility assessment",
    ]
    for i, label in enumerate(qc_items):
        cy = b4 + 16.0 + i * 53.0
        _sub_block(parts, s4.x + 14.0, cy, s4.w - 28.0, 42.0, "#2B5B84", label)

    # Stage 5 – Multimodal Feature Extraction
    b5 = _stage_card(parts, s5, 5, ["Multimodal Feature Extraction"], "#EBF3FA", "#93B4D4", "#1E3A5F")
    feat_specs = [
        ("#1D4ED8", "EEG", "Spectral and complexity features"),
        ("#B91C1C", "ECG", "Heart-rate and eligible HRV features"),
        ("#047857", "EMG", "Muscle activity and frequency-related features"),
        ("#6D28D9", "ACC", "Movement and dynamic-variance features"),
    ]
    for i, (col, mod_name, feat_desc) in enumerate(feat_specs):
        fy = b5 + 18.0 + i * 69.0
        _sub_block(parts, s5.x + 14.0, fy, s5.w - 28.0, 56.0, col, mod_name, feat_desc)

    # Row 1 horizontal arrows
    r1_arrow_y = 266.0
    _arrow_h(parts, s1.right + 3.0, s2.x - 4.0, r1_arrow_y)
    _arrow_h(parts, s2.right + 3.0, s3.x - 4.0, r1_arrow_y)
    _arrow_h(parts, s3.right + 3.0, s4.x - 4.0, 246.0)
    _arrow_h(parts, s4.right + 3.0, s5.x - 4.0, r1_arrow_y)

    # Row 2 geometry (y=538..818, h=280)
    r2_y, r2_h = 538.0, 280.0
    s6 = Box(46.0, r2_y, 366.0, r2_h)
    s7 = Box(458.0, r2_y, 398.0, r2_h)
    s8 = Box(902.0, r2_y, 404.0, r2_h)
    s9 = Box(1352.0, r2_y, 402.0, r2_h)

    # Orthogonal connector from Stage 5 bottom center to Stage 6 left-top (x=120) so it never touches Row 2 caption
    row_gap_y = 486.0
    s5_out_x = s5.cx
    s6_in_x = s6.x + 74.0  # x=120.0
    parts.append(
        f'<path d="M {s5_out_x:.1f} {s5.bottom + 2:.1f} '
        f'L {s5_out_x:.1f} {row_gap_y - 8:.1f} '
        f'Q {s5_out_x:.1f} {row_gap_y:.1f} {s5_out_x - 8:.1f} {row_gap_y:.1f} '
        f'L {s6_in_x + 8:.1f} {row_gap_y:.1f} '
        f'Q {s6_in_x:.1f} {row_gap_y:.1f} {s6_in_x:.1f} {row_gap_y + 8:.1f} '
        f'L {s6_in_x:.1f} {s6.y - 4:.1f}" '
        f'fill="none" stroke="#1E3A5F" stroke-width="2.1" marker-end="url(#arrowhead-accent)"/>'
    )
    # Row 2 section label starts clearly to the right of the vertical arrow drop (x=148 > s6_in_x=120)
    parts.append(
        '<text x="148" y="527" font-size="11.2" font-weight="700" fill="#1F4E5F" letter-spacing="0.8">'
        "BASELINE ESTIMATION, TRAJECTORY CHARACTERISATION, CLUSTER STATISTICS &amp; SENSITIVITY INTERPRETATION</text>"
    )

    # Stage 6 – Event-Specific Preictal Baseline Estimation
    b6 = _stage_card(
        parts, s6, 6, ["Event-Specific Preictal", "Baseline Estimation"], "#E8F4F6", "#88B4BE", "#1F4E5F"
    )
    _bullet_card_list(
        parts,
        s6,
        b6,
        [
            ["Preictal reference estimation"],
            ["Four 15-second preictal subepochs"],
            ["Baseline stability and eligibility", "assessment"],
            ["Event-specific feature reference"],
        ],
        bullet_color="#1F4E5F",
    )

    # Stage 7 – Postictal Trajectory Characterisation
    b7 = _stage_card(
        parts, s7, 7, ["Postictal Trajectory", "Characterisation"], "#E8F4F6", "#88B4BE", "#1F4E5F"
    )
    traj_cards = [
        ("#1F4E5F", "Baseline-relative trajectory deviation"),
        ("#2B5B84", "Theil–Sen robust slope estimation"),
        ("#1E3A5F", "Censored time-to-baseline analysis"),
    ]
    for i, (col, label) in enumerate(traj_cards):
        ty = b7 + 22.0 + i * 64.0
        _sub_block(parts, s7.x + 14.0, ty, s7.w - 28.0, 48.0, col, label)

    # Stage 8 – Participant-Aware Statistical Analysis
    b8 = _stage_card(
        parts, s8, 8, ["Participant-Aware", "Statistical Analysis"], "#E8F4F6", "#88B4BE", "#1F4E5F"
    )
    _bullet_card_list(
        parts,
        s8,
        b8,
        [
            ["Participant-level equal-weight aggregation"],
            ["2,000-replicate participant-cluster bootstrap"],
            ["Confidence interval estimation"],
            ["Hypothesis testing"],
            ["Benjamini–Hochberg FDR correction"],
        ],
        bullet_color="#1F4E5F",
        font_size=12.8,
    )

    # Stage 9 – Sensitivity Analysis and Interpretation
    b9 = _stage_card(
        parts, s9, 9, ["Sensitivity Analysis", "and Interpretation"], "#E8F4F6", "#88B4BE", "#1F4E5F"
    )
    _bullet_card_list(
        parts,
        s9,
        b9,
        [
            ["Eight registered sensitivity analyses"],
            ["Modality-specific postictal findings"],
            ["Missingness-aware interpretation"],
            ["Research limitations and future validation"],
        ],
        bullet_color="#1F4E5F",
    )

    # Row 2 horizontal arrows
    r2_arrow_y = s6.cy
    _arrow_h(parts, s6.right + 3.0, s7.x - 4.0, r2_arrow_y)
    _arrow_h(parts, s7.right + 3.0, s8.x - 4.0, r2_arrow_y)
    _arrow_h(parts, s8.right + 3.0, s9.x - 4.0, r2_arrow_y)

    # Bottom Methodological Constraints & Guardrails Panel (y=842..992, h=150)
    cb = Box(46.0, 842.0, 1708.0, 150.0)
    parts.append(
        f'<rect x="{cb.x:.1f}" y="{cb.y:.1f}" width="{cb.w:.1f}" height="{cb.h:.1f}" '
        f'rx="7" ry="7" fill="#FFFBEB" stroke="#D97706" stroke-width="1.5"/>'
    )
    parts.append(
        f'<rect x="{cb.x:.1f}" y="{cb.y:.1f}" width="6" height="{cb.h:.1f}" '
        f'rx="3" ry="3" fill="#B45309"/>'
    )
    parts.append(
        f'<rect x="{cb.x + 22:.1f}" y="{cb.y + 15:.1f}" width="376" height="30" '
        f'rx="5" ry="5" fill="#FEF3C7" stroke="#B45309" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{cb.x + 210:.1f}" y="{cb.y + 34.5:.1f}" text-anchor="middle" '
        f'font-size="13.2" font-weight="700" fill="#92400E">'
        "Cross-device synchronisation: UNVERIFIED</text>"
    )
    parts.append(
        f'<text x="{cb.x + 418:.1f}" y="{cb.y + 34.5:.1f}" font-size="12.6" font-weight="700" fill="#78350F">'
        "METHODOLOGICAL CONSTRAINTS &amp; INTERPRETATION SCOPE</text>"
    )

    constraints = [
        (cb.x + 26.0, cb.y + 76.0, "No cross-modal lead-lag analysis."),
        (cb.x + 610.0, cb.y + 76.0, "No interpolation or fabricated values for missing observations."),
        (cb.x + 1190.0, cb.y + 76.0, "GYR is not interpreted as calibrated angular velocity."),
        (cb.x + 26.0, cb.y + 114.0, "Incomplete postictal observations are treated as right-censored where applicable."),
        (cb.x + 610.0, cb.y + 114.0, "The analysis is exploratory, not a clinical prediction system."),
    ]
    for cx, cy, ctext in constraints:
        parts.append(f'<circle cx="{cx + 4:.1f}" cy="{cy - 4.2:.1f}" r="2.8" fill="#B45309"/>')
        parts.append(
            f'<text x="{cx + 15:.1f}" y="{cy:.1f}" font-size="12.8" font-weight="600" fill="#1E293B">'
            f'{_esc(ctext)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _find_browser() -> pathlib.Path:
    candidates = [
        pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return pathlib.Path(found)
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for SVG-to-PNG rendering.")


def _set_png_300_dpi(png_bytes: bytes) -> bytes:
    """Insert or replace PNG pHYs chunk to embed exact 300 DPI metadata (11811 px/m)."""
    sig = b"\x89PNG\r\n\x1a\n"
    if not png_bytes.startswith(sig):
        raise ValueError("Invalid PNG signature")

    phys_data = struct.pack("!IIB", PPM_300_DPI, PPM_300_DPI, 1)
    phys_crc = zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF
    phys_chunk = struct.pack("!I", len(phys_data)) + b"pHYs" + phys_data + struct.pack("!I", phys_crc)

    out = bytearray(sig)
    pos = len(sig)
    inserted = False
    while pos < len(png_bytes):
        length = struct.unpack("!I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        chunk = png_bytes[pos:chunk_end]
        pos = chunk_end
        if ctype == b"pHYs":
            continue
        out.extend(chunk)
        if ctype == b"IHDR" and not inserted:
            out.extend(phys_chunk)
            inserted = True
    return bytes(out)


def _read_png_info(png_path: pathlib.Path) -> tuple[int, int, int, int, int]:
    """Return (width, height, ppm_x, ppm_y, unit) directly from PNG IHDR and pHYs chunks."""
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = px = py = unit = 0
    while pos < len(data):
        length = struct.unpack("!I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h = struct.unpack("!II", cdata[:8])
        elif ctype == b"pHYs":
            px, py, unit = struct.unpack("!IIB", cdata)
    return w, h, px, py, unit


def render_png_from_svg(svg_path: pathlib.Path, png_path: pathlib.Path) -> tuple[int, int, int, int, int]:
    """Render SVG to 4500x2550 crisp PNG at 300 DPI using headless Chrome/Edge."""
    browser = _find_browser()
    svg_text = svg_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        html_path = tmp_dir / "render_fig1.html"
        raw_png = tmp_dir / "raw_fig1.png"
        html_doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<style>"
            "html, body { margin: 0; padding: 0; width: 1800px; height: 1020px; "
            "background: #ffffff; overflow: hidden; }"
            "svg { display: block; width: 1800px; height: 1020px; }"
            "</style></head><body>"
            f"{svg_text}"
            "</body></html>"
        )
        html_path.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_dir / 'profile'}",
            f"--window-size={VIEW_W},{VIEW_H}",
            f"--force-device-scale-factor={PNG_SCALE}",
            "--hide-scrollbars",
            f"--screenshot={raw_png}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        png_bytes = _set_png_300_dpi(raw_png.read_bytes())
        png_path.write_bytes(png_bytes)
    return _read_png_info(png_path)


def main() -> None:
    svg_path = ROOT / "Figure_1_NeuroPulse_AI_Research_Framework.svg"
    png_path = ROOT / "Figure_1_NeuroPulse_AI_Research_Framework.png"
    svg_path.write_text(build_svg(), encoding="utf-8")
    w, h, px, py, unit = render_png_from_svg(svg_path, png_path)
    dpi_x = px * 0.0254
    dpi_y = py * 0.0254
    print(
        f"FIGURE_1_GENERATED svg={svg_path.stat().st_size}B "
        f"png={png_path.stat().st_size}B dims={w}x{h} dpi={dpi_x:.1f}x{dpi_y:.1f} unit={unit}"
    )


if __name__ == "__main__":
    main()
