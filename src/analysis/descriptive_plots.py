"""Phase 27B — Publication-Quality Pure-Python SVG Descriptive Plots.

Generates 6 vector SVG figures under `data/analysis/phase27b/figures/` adhering strictly to:
- Explicit participant counts (N_p) and event counts (N_e) labeled separately.
- Separate modalities/devices (zero cross-device synchronized overlays).
- Unsmoothed piecewise bin midpoints [15, 45, 90, 150, 240] s; zero-gap bridging forbidden.
- Complete 300 s vs all-observed (incl. partial final bin) shown distinctly at 240 s.
- Zero excluded measurements displayed as zero; zero clinical recovery claims.
"""

from __future__ import annotations

import html
import math
import pathlib
from typing import Any

BIN_MIDPOINTS = (15.0, 45.0, 90.0, 150.0, 240.0)
BIN_LABELS = ("0-30", "30-60", "60-120", "120-180", "180-300")


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _svg_wrap(w: int, h: int, body: list[str], title: str, subtitle: str, footer: str) -> str:
    hdr = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">{_esc(title)}</text>',
        f'<text x="24" y="50" font-size="11.5" fill="#4b5563">{_esc(subtitle)}</text>',
    ]
    ftr = [
        f'<text x="24" y="{h - 14}" font-size="10.5" fill="#6b7280">{_esc(footer)}</text>',
        "</svg>",
    ]
    return "\n".join(hdr + body + ftr) + "\n"


def plot_5bin_trajectories_svg(
    traj_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 1: 6-panel participant-weighted 5-bin trajectories + complete-300s markers."""
    panels = [
        ("eeg", "EEG_REL_DELTA", "EEG Relative Delta (1-4 Hz)", "Delta_abs (0-1 ratio)", "#1d4ed8"),
        ("eeg", "EEG_SPECTRAL_ENTROPY", "EEG Spectral Entropy (0.5-30 Hz)", "Delta_abs (0-1 ratio)", "#0284c7"),
        ("ecg", "ECG_MEAN_MEDIAN_HR", "ECG Mean Heart Rate (MAR Early Caution)", "Delta_abs (bpm)", "#dc2626"),
        ("emg", "EMG_RMS_AMP_UV", "Surface EMG RMS Amplitude", "Delta_log10(uV)", "#059669"),
        ("acc_neck", "ACC_HP_DYN_VAR_G2", "Neck ACC HPF Dynamic Variance (K3+K2)", "Delta_log10(g^2)", "#7c3aed"),
        ("acc_chest", "ACC_HP_DYN_VAR_G2", "Chest ACC HPF Dynamic Variance (K3+K2)", "Delta_log10(g^2)", "#d97706"),
    ]
    W, H = 1240, 760
    pw, ph = 355, 255
    xs0 = [68, 468, 868]
    ys0 = [88, 415]
    body: list[str] = []

    for idx, (mod, fid, ptitle, ylabel, col) in enumerate(panels):
        c_idx = idx % 3
        r_idx = idx // 3
        ox, oy = xs0[c_idx], ys0[r_idx]
        sub = [r for r in traj_rows if r["modality_device_stratum"] == mod and r["source_feature"] == fid]
        sub_by_b = {r["bin_name"]: r for r in sub}
        bins_ord = ["post_000_030", "post_030_060", "post_060_120", "post_120_180", "post_180_300"]

        # Determine clean y-limits over all Q25/Q75 & complete_300s medians
        vals_y: list[float] = [0.0]
        for b in bins_ord:
            row = sub_by_b[b]
            for k in ("delta_q25", "delta_q75", "delta_median", "complete_300s_only_delta_median"):
                if row[k] != "NaN":
                    vals_y.append(float(row[k]))
        ymin, ymax = min(vals_y), max(vals_y)
        pad = max(0.05, 0.14 * (ymax - ymin))
        ymin -= pad
        ymax += pad

        def _tx(t_s: float) -> float:
            return ox + (t_s / 260.0) * pw

        def _ty(v: float) -> float:
            return oy + ph - ((v - ymin) / max(1e-9, ymax - ymin)) * ph

        body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>')
        body.append(f'<text x="{ox}" y="{oy - 12}" font-size="12.5" font-weight="700" fill="#111827">{_esc(ptitle)}</text>')
        body.append(f'<text x="{ox + pw}" y="{oy - 12}" font-size="10" text-anchor="end" fill="#4b5563">{_esc(ylabel)}</text>')

        # Zero baseline line
        y0 = _ty(0.0)
        body.append(f'<line x1="{ox}" y1="{y0:.1f}" x2="{ox + pw}" y2="{y0:.1f}" stroke="#6b7280" stroke-dasharray="4,3" stroke-width="1"/>')
        body.append(f'<text x="{ox - 4}" y="{y0 + 3:.1f}" font-size="9.5" text-anchor="end" fill="#374151">0</text>')

        # Min/max axis ticks
        for tick_v in (ymin + 0.08 * (ymax - ymin), ymax - 0.08 * (ymax - ymin)):
            yt = _ty(tick_v)
            body.append(f'<text x="{ox - 4}" y="{yt + 3:.1f}" font-size="9" text-anchor="end" fill="#6b7280">{tick_v:.2f}</text>')

        # Unsmoothed piecewise connecting line + IQR whiskers + bin N_p/N_e labels
        pts_xy: list[tuple[float, float]] = []
        for bi, b in enumerate(bins_ord):
            row = sub_by_b[b]
            px = _tx(BIN_MIDPOINTS[bi])
            # X tick
            body.append(f'<line x1="{px:.1f}" y1="{oy + ph}" x2="{px:.1f}" y2="{oy + ph + 4}" stroke="#9ca3af"/>')
            body.append(f'<text x="{px:.1f}" y="{oy + ph + 15}" font-size="9" text-anchor="middle" fill="#374151">{BIN_LABELS[bi]}s</text>')
            body.append(f'<text x="{px:.1f}" y="{oy + ph + 26}" font-size="8.2" text-anchor="middle" fill="#6b7280">Np={row["eligible_participants"]}/Ne={row["contributing_events"]}</text>')

            if row["delta_median"] != "NaN":
                med = float(row["delta_median"])
                q25 = float(row["delta_q25"])
                q75 = float(row["delta_q75"])
                ym = _ty(med)
                yq1, yq3 = _ty(q25), _ty(q75)
                pts_xy.append((px, ym))
                body.append(f'<line x1="{px:.1f}" y1="{yq3:.1f}" x2="{px:.1f}" y2="{yq1:.1f}" stroke="{col}" stroke-width="2" opacity="0.65"/>')
                body.append(f'<line x1="{px - 5:.1f}" y1="{yq3:.1f}" x2="{px + 5:.1f}" y2="{yq3:.1f}" stroke="{col}" stroke-width="1.5"/>')
                body.append(f'<line x1="{px - 5:.1f}" y1="{yq1:.1f}" x2="{px + 5:.1f}" y2="{yq1:.1f}" stroke="{col}" stroke-width="1.5"/>')

        if len(pts_xy) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_xy)
            body.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{poly}"/>')
        for px, py in pts_xy:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')

        # Distinct Complete-300s-only diamond marker at bin 5 (separating partial final bins!)
        row5 = sub_by_b["post_180_300"]
        if row5["complete_300s_only_delta_median"] != "NaN":
            px5 = _tx(240.0) + 9.0
            py5 = _ty(float(row5["complete_300s_only_delta_median"]))
            body.append(
                f'<polygon points="{px5:.1f},{py5 - 5:.1f} {px5 + 5:.1f},{py5:.1f} {px5:.1f},{py5 + 5:.1f} {px5 - 5:.1f},{py5:.1f}" '
                f'fill="#ffffff" stroke="{col}" stroke-width="2"/>'
            )

    # Legend box
    body.append('<circle cx="28" cy="705" r="4" fill="#1d4ed8"/><text x="38" y="709" font-size="10.5" fill="#111827">Participant-weighted median + IQR (all eligible bins, unsmoothed piecewise)</text>')
    body.append('<polygon points="485,700 490,705 485,710 480,705" fill="#ffffff" stroke="#1d4ed8" stroke-width="2"/><text x="498" y="709" font-size="10.5" fill="#111827">Complete 300s only (FULL_WINDOW_OBSERVED, <=49/55; excludes 277/297/299s partial bin-5)</text>')

    svg = _svg_wrap(
        W, H, body,
        title="Figure 1 — Participant-Weighted 5-Bin Postictal Trajectories Relative to Event Pre_60s Baseline",
        subtitle="Cohort N=37 participants (55 FBTCS events). Equal weight (1/Np) per participant; modalities analyzed independently (cross_device_sync_status=UNVERIFIED).",
        footer="Note: Exploratory physiological characterization only. Preictal 60s statistical reference != clinical baseline; zero smoothing/interpolation applied.",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_01", "filename": out_path.name, "title": "Participant-weighted 5-bin trajectories", "strata_plotted": 6}


def plot_slope_distributions_svg(
    slope_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 2: Participant-weighted slope quantiles + Phase 26 shape composition."""
    active = [r for r in slope_rows if r["status"] != "EXCLUDED_NO_ANALYSIS_PRESERVE_NAN" and int(r["eligible_participants"]) >= 5]
    W, H = 1220, 40 + 36 * len(active) + 95
    body: list[str] = []
    x_q0, qw = 315, 420
    x_b0, bw = 795, 360

    body.append(f'<text x="{x_q0}" y="76" font-size="12" font-weight="700" fill="#111827">Participant-Weighted Slope (Np, units/min): Median &amp; IQR</text>')
    body.append(f'<text x="{x_b0}" y="76" font-size="12" font-weight="700" fill="#111827">Observed Event-Channel-Feature Unit Shapes (u)</text>')

    # Legend for shape colors
    leg = [("#2563eb", "Monotonic Decr (rho<=-0.5)"), ("#059669", "Monotonic Incr (rho>=0.5)"), ("#d97706", "Non-monotonic Rebound"), ("#6b7280", "Flat Floor/Ceiling (NaN rho)")]
    lx = x_b0
    for lc, lt in leg:
        body.append(f'<rect x="{lx}" y="84" width="10" height="10" fill="{lc}"/><text x="{lx + 14}" y="93" font-size="9" fill="#374151">{_esc(lt)}</text>')
        lx += len(lt) * 5 + 24

    for idx, r in enumerate(active):
        y = 114 + idx * 34
        lbl = f"{r['modality_device_stratum']} | {r['source_feature']}"
        np_c = r["eligible_participants"]
        ne_c = r["contributing_events"]
        body.append(f'<text x="24" y="{y + 12}" font-size="10.2" font-weight="600" fill="#111827">{_esc(lbl)}</text>')
        body.append(f'<text x="305" y="{y + 12}" font-size="9.2" text-anchor="end" fill="#4b5563">Np={np_c}, Ne={ne_c}</text>')

        # Normalized quantile bar (min-max scaled within row's own scale so multi-unit features remain legible, numeric annotation exact!)
        med = float(r["slope_median_per_min"])
        q25 = float(r["slope_q25"])
        q75 = float(r["slope_q75"])
        smin = float(r["slope_min"])
        smax = float(r["slope_max"])
        span = max(1e-9, smax - smin)

        def _sx(v: float) -> float:
            return x_q0 + 18 + ((v - smin) / span) * (qw - 135)

        if smin <= 0.0 <= smax:
            xz = _sx(0.0)
            body.append(f'<line x1="{xz:.1f}" y1="{y}" x2="{xz:.1f}" y2="{y + 18}" stroke="#9ca3af" stroke-dasharray="2,2"/>')
        body.append(f'<line x1="{_sx(smin):.1f}" y1="{y + 9}" x2="{_sx(smax):.1f}" y2="{y + 9}" stroke="#9ca3af" stroke-width="1.2"/>')
        x1, x3 = _sx(q25), _sx(q75)
        body.append(f'<rect x="{x1:.1f}" y="{y + 3}" width="{max(2.0, x3 - x1):.1f}" height="12" fill="#93c5fd" stroke="#1d4ed8"/>')
        xm = _sx(med)
        body.append(f'<line x1="{xm:.1f}" y1="{y + 2}" x2="{xm:.1f}" y2="{y + 16}" stroke="#1e3a8a" stroke-width="2.2"/>')
        body.append(f'<text x="{x_q0 + qw - 2}" y="{y + 12}" font-size="9" text-anchor="end" fill="#111827">med={med:.4f} [{q25:.4f}, {q75:.4f}]</text>')

        # Shape stacked bar
        c_dec = int(r["shape_monotonic_decreasing_units"])
        c_inc = int(r["shape_monotonic_increasing_units"])
        c_reb = int(r["shape_non_monotonic_rebound_units"])
        c_flt = int(r["shape_flat_floor_or_ceiling_units"])
        tot_u = max(1, c_dec + c_inc + c_reb + c_flt)
        bx = float(x_b0)
        for cnt, sc in ((c_dec, "#2563eb"), (c_inc, "#059669"), (c_reb, "#d97706"), (c_flt, "#6b7280")):
            w_seg = (cnt / tot_u) * (bw - 45)
            if w_seg > 0.5:
                body.append(f'<rect x="{bx:.1f}" y="{y + 2}" width="{w_seg:.1f}" height="14" fill="{sc}"/>')
                bx += w_seg
        body.append(f'<text x="{x_b0 + bw}" y="{y + 12}" font-size="9" text-anchor="end" fill="#374151">u={tot_u}</text>')

    svg = _svg_wrap(
        W, H, body,
        title="Figure 2 — Participant-Weighted Theil-Sen Slope Distributions (Np) &amp; Unit Shape Decomposition (u)",
        subtitle="Left: Equal-weight participant medians (Np, Ne). Right: Event-channel-feature units (u; e.g. 2 EEG ch/event -> u=101 across Ne=52 events). Floor NaN rho isolated.",
        footer="Row-normalized whisker axes display exact participant-weighted medians and [Q25, Q75]. Sparse ACC_VM2 (Np<=4) omitted from panel and tabulated in CSV.",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_02", "filename": out_path.name, "title": "Slope distributions & shapes", "strata_plotted": len(active)}


def plot_modality_distributions_svg(
    cohort_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 3: Baseline vs w1 (0-30s) vs w5 (180-300s) modality-specific distributions."""
    items = [
        ("eeg", "EEG_REL_DELTA", "EEG Delta (1-4 Hz) [ratio]"),
        ("eeg", "EEG_SPECTRAL_ENTROPY", "EEG Spectral Entropy [0-1]"),
        ("ecg", "ECG_MEAN_MEDIAN_HR", "ECG Mean HR Delta [bpm]"),
        ("emg", "EMG_RMS_AMP_UV", "EMG RMS Delta_log10 [uV]"),
        ("emg", "EMG_ZCR_HZ", "EMG ZCR Delta [Hz]"),
        ("acc_neck", "ACC_HP_DYN_VAR_G2", "Neck ACC HPF Var [log10 g^2]"),
        ("acc_chest", "ACC_HP_DYN_VAR_G2", "Chest ACC HPF Var [log10 g^2]"),
    ]
    W, H = 1140, 440
    body: list[str] = []
    # Draw concise clean quantitative comparison table + early/late directional bars
    by_key = {
        (r["modality_device_stratum"], r["source_feature"], r["aggregation_scope"], r["window_or_descriptor"]): r
        for r in cohort_rows
    }
    body.append('<text x="24" y="84" font-size="11.5" font-weight="700" fill="#111827">Modality / Stratum Feature</text>')
    body.append('<text x="315" y="84" font-size="11.5" font-weight="700" fill="#111827">Pre_60s Baseline Median [IQR]</text>')
    body.append('<text x="585" y="84" font-size="11.5" font-weight="700" fill="#111827">w1 (0-30 s) Delta Median [IQR]</text>')
    body.append('<text x="865" y="84" font-size="11.5" font-weight="700" fill="#111827">w5 (180-300 s) Delta Median [IQR]</text>')
    body.append('<line x1="24" y1="92" x2="1115" y2="92" stroke="#111827" stroke-width="1.5"/>')

    for i, (mod, fid, label) in enumerate(items):
        y = 122 + i * 40
        rb = by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "pre60_baseline_f_loc")]
        r1 = by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "delta_post_000_030")]
        r5 = by_key[(mod, fid, "PARTICIPANT_EQUAL_WEIGHT", "delta_post_180_300")]
        bg = "#f9fafb" if i % 2 == 0 else "#ffffff"
        body.append(f'<rect x="24" y="{y - 18}" width="1091" height="34" fill="{bg}"/>')
        body.append(f'<text x="30" y="{y}" font-size="11" font-weight="600" fill="#111827">{_esc(label)}</text>')
        body.append(f'<text x="315" y="{y}" font-size="10.5" fill="#1f2937">Np={rb["eligible_participants"]} ({rb["contributing_events"]} ev): {float(rb["median"]):.4g} [{float(rb["q25"]):.3g}, {float(rb["q75"]):.3g}]</text>')
        body.append(f'<text x="585" y="{y}" font-size="10.5" fill="#1d4ed8">Np={r1["eligible_participants"]}: {float(r1["median"]):+.4g} [{float(r1["q25"]):+.3g}, {float(r1["q75"]):+.3g}]</text>')
        body.append(f'<text x="865" y="{y}" font-size="10.5" fill="#047857">Np={r5["eligible_participants"]}: {float(r5["median"]):+.4g} [{float(r5["q25"]):+.3g}, {float(r5["q75"]):+.3g}]</text>')

    body.append('<rect x="24" y="382" width="1091" height="24" fill="#fef3c7" stroke="#f59e0b"/>')
    body.append('<text x="34" y="398" font-size="10.5" font-weight="600" fill="#92400e">EXCLUSIONS PRESERVED: GYR physical units unverified (0/55); RMSSD, SDNN, LF/HF, EEG Hjorth/IQR &amp; PGES_PROXY excluded (NaN).</text>')

    svg = _svg_wrap(
        W, H, body,
        title="Figure 3 — Independent Modality Feature Distributions (Pre_60s Baseline vs Early w1 vs Late w5)",
        subtitle="Participant-equal-weight statistics. Never pooled across neck/chest ACC, VM2/VM3, or unsynchronized clocks.",
        footer="Values computed strictly over eligible participant summaries without zero-filling missing participants.",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_03", "filename": out_path.name, "title": "Modality feature distributions", "strata_plotted": len(items)}


def plot_return_and_censoring_svg(
    ret_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 4: Statistical return & censoring subcategory breakdown + discrete bin timing."""
    active = [r for r in ret_rows if int(r["baseline_eligible_units"]) > 0]
    W, H = 1220, 140 + 28 * len(active)
    body: list[str] = []
    x_bar, bw = 340, 520
    x_tim, tw = 910, 260

    cats = [
        ("confirmed_return_units", "#059669", "Confirmed (>=2 adj bins)"),
        ("rc_observed_no_return_300s_units", "#2563eb", "300s Observed No-Return"),
        ("rc_truncated_lt_300s_units", "#d97706", "Truncated (<300s)"),
        ("rc_incomplete_bins_300s_units", "#7c3aed", "300s Incomplete Bins"),
        ("rc_no_eligible_postictal_bins_units", "#dc2626", "0 Postictal Bins"),
    ]
    lx = x_bar
    for _, col, txt in cats:
        body.append(f'<rect x="{lx}" y="72" width="10" height="10" fill="{col}"/><text x="{lx + 14}" y="81" font-size="9.5" fill="#111827">{_esc(txt)}</text>')
        lx += len(txt) * 5.2 + 22
    body.append(f'<text x="{x_tim}" y="81" font-size="10.5" font-weight="700" fill="#111827">Confirmed Return Bins (15 / 45 / 90 / 150s)</text>')

    for idx, r in enumerate(active):
        y = 104 + idx * 27
        tot_u = max(1, int(r["baseline_eligible_units"]))
        body.append(f'<text x="24" y="{y + 12}" font-size="9.8" font-weight="600" fill="#111827">{_esc(r["modality_device_stratum"] + " | " + r["source_feature"])}</text>')
        body.append(f'<text x="{x_bar - 8}" y="{y + 12}" font-size="9" text-anchor="end" fill="#4b5563">u={tot_u} (Np={r["baseline_eligible_participants"]})</text>')
        bx = float(x_bar)
        for ck, col, _ in cats:
            cnt = int(r[ck])
            ws = (cnt / tot_u) * bw
            if ws > 0.4:
                body.append(f'<rect x="{bx:.1f}" y="{y + 2}" width="{ws:.1f}" height="14" fill="{col}"/>')
                bx += ws
        b1, b2, b3, b4 = int(r["return_bin_w1_15s_units"]), int(r["return_bin_w2_45s_units"]), int(r["return_bin_w3_90s_units"]), int(r["return_bin_w4_150s_units"])
        conf_u = int(r["confirmed_return_units"])
        body.append(f'<text x="{x_tim}" y="{y + 12}" font-size="9.2" fill="#1f2937">conf={conf_u}/{tot_u} | [w1={b1}, w2={b2}, w3={b3}, w4={b4}]</text>')

    svg = _svg_wrap(
        W, H, body,
        title="Figure 4 — Statistical Envelope Return & Right-Censoring Categories Across Active Strata",
        subtitle="Total baseline-eligible units = 1,289 (746 confirmed + 543 right-censored). Conventional Cox/KM declined per Phase 26 SAP.",
        footer="MANDATORY DISCLAIMER: Statistical envelope return (15/45/90/150s midpoints) is NOT clinical recovery or awakening.",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_04", "filename": out_path.name, "title": "Censoring & statistical return", "strata_plotted": len(active)}


def plot_participant_contributions_svg(
    ps_rows: list[dict[str, str]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 5: Participant clustering distribution & per-participant event counts."""
    W, H = 1180, 480
    body: list[str] = []
    # Panel A: Cluster size histogram
    sizes = [1, 2, 3, 5, 6]
    counts = [sum(1 for r in ps_rows if int(r["event_count"]) == k) for k in sizes]
    ox, oy, pw, ph = 64, 100, 320, 260
    body.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
    body.append(f'<text x="{ox}" y="{oy - 12}" font-size="12" font-weight="700" fill="#111827">A. Events per Participant (37 Clusters)</text>')
    for i, (k, c) in enumerate(zip(sizes, counts)):
        bx = ox + 26 + i * 56
        bh = (c / 30.0) * (ph - 35)
        by = oy + ph - bh
        body.append(f'<rect x="{bx}" y="{by:.1f}" width="38" height="{bh:.1f}" fill="#2563eb"/>')
        body.append(f'<text x="{bx + 19}" y="{by - 6:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="#111827">{c}</text>')
        body.append(f'<text x="{bx + 19}" y="{oy + ph + 16}" font-size="10" text-anchor="middle" fill="#374151">{k} ev</text>')

    # Panel B: Sorted per-participant bars (37 participants)
    ox2, pw2 = 435, 715
    body.append(f'<rect x="{ox2}" y="{oy}" width="{pw2}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
    body.append(f'<text x="{ox2}" y="{oy - 12}" font-size="12" font-weight="700" fill="#111827">B. Individual Event Counts (Equal 1/37 Cohort Weight Applied in Phase 27B)</text>')
    sorted_ps = sorted(ps_rows, key=lambda r: (-int(r["event_count"]), r["participant_id"]))
    bw2 = (pw2 - 24) / len(sorted_ps)
    for i, r in enumerate(sorted_ps):
        k = int(r["event_count"])
        bx = ox2 + 12 + i * bw2
        bh = (k / 6.5) * (ph - 30)
        by = oy + ph - bh
        col = "#dc2626" if k >= 3 else ("#d97706" if k == 2 else "#3b82f6")
        body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2 - 3:.1f}" height="{bh:.1f}" fill="{col}"/>')
        if k >= 2:
            body.append(f'<text x="{bx + bw2 / 2 - 1:.1f}" y="{by - 4:.1f}" font-size="9" font-weight="700" text-anchor="middle" fill="#111827">{k}</text>')
        body.append(f'<text x="{bx + bw2 / 2:.1f}" y="{oy + ph + 12}" font-size="7.5" text-anchor="end" transform="rotate(-60 {bx + bw2 / 2:.1f},{oy + ph + 12})" fill="#374151">{_esc(r["participant_id"])}</text>')

    body.append('<text x="435" y="430" font-size="10.5" fill="#374151">10 multi-event clusters (red/amber) contribute 28/55 (50.9%) of events; 27 singletons (blue) contribute 1 event each.</text>')
    svg = _svg_wrap(
        W, H, body,
        title="Figure 5 — Participant Clustering & Event Contribution Distribution (N=37 Participants / 55 Events)",
        subtitle="Demonstrates why event-level weighting would overweight sub-115 (6), sub-116 (5), and sub-121 (3); Phase 27B enforces 1/37 participant weighting.",
        footer="participant_id used strictly as clustering grouping factor (never a predictor).",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_05", "filename": out_path.name, "title": "Participant contribution distribution", "strata_plotted": len(sorted_ps)}


def plot_eligibility_and_missingness_svg(
    miss_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> dict[str, Any]:
    """Figure 6: Baseline eligibility & missingness across all 31 frozen candidate strata."""
    W, H = 1220, 120 + 25 * len(miss_rows)
    body: list[str] = []
    x0, bw = 345, 760
    cats = [
        ("baseline_stable_unfloored_units", "#059669", "Baseline Stable"),
        ("baseline_stable_low_var_floored_units", "#10b981", "Baseline Low-Var Floored"),
        ("insufficient_15s_subepoch_units", "#f59e0b", "15s Subepoch <3/4"),
        ("unstable_baseline_units", "#b45309", "Unstable IQR"),
        ("below_noise_floor_pre60_units", "#6366f1", "Pre60 <6uV Noise Floor"),
        ("missing_channel_pre60_units", "#64748b", "Device/Ch Absent"),
        ("invalid_signal_pre60_units", "#dc2626", "Pre60 Invalid"),
        ("mandatory_excluded_units", "#111827", "Tier-4 Excluded (NO ANALYSIS)"),
    ]
    lx = x0
    for _, col, txt in cats:
        body.append(f'<rect x="{lx}" y="68" width="9" height="9" fill="{col}"/><text x="{lx + 12}" y="76" font-size="8.6" fill="#111827">{_esc(txt)}</text>')
        lx += len(txt) * 4.6 + 18

    for idx, r in enumerate(miss_rows):
        y = 92 + idx * 24
        tot = max(1, int(r["evaluated_units"]))
        body.append(f'<text x="24" y="{y + 11}" font-size="9.4" font-weight="600" fill="#111827">{_esc(r["modality_device_stratum"] + " | " + r["source_feature"])}</text>')
        body.append(f'<text x="{x0 - 8}" y="{y + 11}" font-size="8.8" text-anchor="end" fill="#4b5563">u={tot}</text>')
        bx = float(x0)
        for ck, col, _ in cats:
            cnt = int(r[ck])
            ws = (cnt / tot) * bw
            if ws > 0.4:
                body.append(f'<rect x="{bx:.1f}" y="{y + 2}" width="{ws:.1f}" height="13" fill="{col}"/>')
                bx += ws
        el = int(r["baseline_eligible_units"])
        body.append(f'<text x="{x0 + bw + 8}" y="{y + 11}" font-size="8.8" fill="#111827">elig={el}/{tot}</text>')

    svg = _svg_wrap(
        W, H, body,
        title="Figure 6 — Feature Eligibility, Preictal Flooring & Missingness Reasons (31 Strata / 2,369 Units)",
        subtitle="Explicitly preserves missing/excluded units (never converted to zero). Low-var floored baselines remain eligible for Delta_abs & Delta_log10.",
        footer="Tier-4 exclusions (dark charcoal, 829 units) remain NO_ANALYSIS_PRESERVE_NAN across all Phase 27B summaries.",
    )
    out_path.write_text(svg, encoding="utf-8")
    return {"figure_id": "FIG_06", "filename": out_path.name, "title": "Feature eligibility & missingness", "strata_plotted": len(miss_rows)}
