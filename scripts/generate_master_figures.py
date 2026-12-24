"""Generate verified publication charts for the Forensic ML Master Paper.

Reads strictly from saved JSON metric exports under reports/ (no synthetic
numbers), renders crisp vector SVGs, and rasterizes PNGs via PyMuPDF (fitz) so
it runs cleanly with zero matplotlib dependency.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
LIP_METRICS = ROOT / "reports" / "lip_reading" / "metrics"
LIP_FIGS = ROOT / "reports" / "lip_reading" / "figures"
GEO_METRICS = ROOT / "reports" / "geolocation" / "metrics"
GEO_FIGS = ROOT / "reports" / "geolocation" / "figures"

FONT = "Segoe UI, DejaVu Sans, Arial, sans-serif"

COUNTRY_NAMES = {
    "AR": "Argentina (AR)",
    "BR": "Brazil (BR)",
    "CA": "Canada (CA)",
    "CD": "Congo-Kinshasa (CD)",
    "CN": "China (CN)",
    "FI": "Finland (FI)",
    "KZ": "Kazakhstan (KZ)",
    "MX": "Mexico (MX)",
    "RU": "Russia (RU)",
    "SE": "Sweden (SE)",
    "SL": "Sierra Leone (SL)",
    "US": "United States (US)",
}


def svg_to_png(svg_path: Path, png_path: Path, scale: float = 2.2) -> None:
    doc = pymupdf.open(str(svg_path))
    page = doc[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(png_path))
    doc.close()


def make_lip_loss_curves() -> tuple[Path, Path]:
    with (LIP_METRICS / "dev_3spk_450_greedy.json").open(encoding="utf-8") as f:
        d3 = json.load(f)
    with (LIP_METRICS / "dev_5spk_450_greedy.json").open(encoding="utf-8") as f:
        d5 = json.load(f)

    l3 = d3["train_loss_per_epoch"]
    l5 = d5["train_loss_per_epoch"]
    n_ep = len(l3)

    W, H = 840, 440
    pl, pr, pt, pb = 72, 42, 64, 62
    cw, ch = W - pl - pr, H - pt - pb
    y_min, y_max = 0.8, 3.1

    def sx(ep: int) -> float:
        return pl + (ep - 1) / (n_ep - 1) * cw

    def sy(val: float) -> float:
        return pt + (y_max - val) / (y_max - y_min) * ch

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect x="{pl}" y="{pt}" width="{cw}" height="{ch}" fill="#F8FAFC" rx="4"/>',
        f'<text x="{W/2}" y="30" text-anchor="middle" font-family="{FONT}" font-size="16" font-weight="700" fill="#0F172A">Project 1 (Lip Reading): CTC Training Loss over 25 Epochs (450 Clips)</text>',
        f'<text x="{W/2}" y="49" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">2,825 optimizer updates · batch size 4 · AdamW (lr=3e-4) · seed 42</text>',
    ]

    # Grid Y
    for tick in [1.0, 1.5, 2.0, 2.5, 3.0]:
        yy = sy(tick)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+cw}" y2="{yy:.1f}" stroke="#CBD5E1" stroke-dasharray="4,4" stroke-width="1"/>')
        parts.append(f'<text x="{pl-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#334155">{tick:.1f}</text>')

    # X ticks
    for ep in [1, 5, 10, 15, 20, 25]:
        xx = sx(ep)
        parts.append(f'<line x1="{xx:.1f}" y1="{pt+ch}" x2="{xx:.1f}" y2="{pt+ch+6}" stroke="#64748B" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pt+ch+22}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#334155">{ep}</text>')

    # Axes
    parts.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pl}" y1="{pt+ch}" x2="{pl+cw}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<text x="{W/2}" y="{H-14}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#1E293B">Epoch</text>')
    parts.append(f'<text x="20" y="{pt+ch/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 20 {pt+ch/2})">Mean CTC Training Loss</text>')

    # Polylines
    pts3 = " ".join(f"{sx(i+1):.1f},{sy(v):.1f}" for i, v in enumerate(l3))
    pts5 = " ".join(f"{sx(i+1):.1f},{sy(v):.1f}" for i, v in enumerate(l5))
    parts.append(f'<polyline fill="none" stroke="#1D4ED8" stroke-width="2.6" points="{pts3}"/>')
    parts.append(f'<polyline fill="none" stroke="#0F766E" stroke-width="2.6" stroke-dasharray="7,4" points="{pts5}"/>')

    for i, v in enumerate(l3):
        parts.append(f'<circle cx="{sx(i+1):.1f}" cy="{sy(v):.1f}" r="3.2" fill="#1D4ED8"/>')
    for i, v in enumerate(l5):
        parts.append(f'<rect x="{sx(i+1)-3:.1f}" y="{sy(v)-3:.1f}" width="6" height="6" fill="#0F766E"/>')

    # Final annotations
    parts.append(f'<text x="{sx(25)-6}" y="{sy(l3[-1])+20:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#1E3A8A">Ep 25 (3-spk): {l3[-1]:.4f}</text>')
    parts.append(f'<text x="{sx(25)-6}" y="{sy(l5[-1])-14:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#115E59">Ep 25 (5-spk): {l5[-1]:.4f}</text>')

    # Legend
    lx, ly = pl + cw - 295, pt + 14
    parts.append(f'<rect x="{lx}" y="{ly}" width="283" height="54" rx="5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    parts.append(f'<line x1="{lx+12}" y1="{ly+18}" x2="{lx+42}" y2="{ly+18}" stroke="#1D4ED8" stroke-width="2.6"/>')
    parts.append(f'<circle cx="{lx+27}" cy="{ly+18}" r="3.2" fill="#1D4ED8"/>')
    parts.append(f'<text x="{lx+50}" y="{ly+22}" font-family="{FONT}" font-size="11" fill="#0F172A">3 speakers × 150 clips (s1, s3, s4)</text>')
    parts.append(f'<line x1="{lx+12}" y1="{ly+38}" x2="{lx+42}" y2="{ly+38}" stroke="#0F766E" stroke-width="2.6" stroke-dasharray="6,3"/>')
    parts.append(f'<rect x="{lx+24}" y="{ly+35}" width="6" height="6" fill="#0F766E"/>')
    parts.append(f'<text x="{lx+50}" y="{ly+42}" font-family="{FONT}" font-size="11" fill="#0F172A">5 speakers × 90 clips (s1, s3, s4, s5, s6)</text>')

    parts.append("</svg>")
    svg_path = LIP_FIGS / "fig1_ctc_loss_curves.svg"
    png_path = LIP_FIGS / "fig1_ctc_loss_curves.png"
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path)
    return svg_path, png_path


def make_lip_cer_wer_chart() -> tuple[Path, Path]:
    with (LIP_METRICS / "dev_3spk_450_greedy.json").open(encoding="utf-8") as f:
        d3 = json.load(f)
    with (LIP_METRICS / "dev_3spk_450_beam10.json").open(encoding="utf-8") as f:
        d3b = json.load(f)
    with (LIP_METRICS / "dev_5spk_450_greedy.json").open(encoding="utf-8") as f:
        d5 = json.load(f)
    with (LIP_METRICS / "test_final_s7_s8.json").open(encoding="utf-8") as f:
        fin = json.load(f)

    groups = [
        ("Dev s2", "3-spk greedy", "(n=100)", d3["unseen"]["CER"], d3["unseen"]["WER"]),
        ("Dev s2", "3-spk beam w=10", "(selected)", d3b["beam"]["CER"], d3b["beam"]["WER"]),
        ("Dev s2", "5-spk greedy", "(n=100)", d5["unseen"]["CER"], d5["unseen"]["WER"]),
        ("Final s7", "beam w=10", "(n=100)", fin["per_speaker"]["s7"]["CER"], fin["per_speaker"]["s7"]["WER"]),
        ("Final s8", "beam w=10", "(n=100)", fin["per_speaker"]["s8"]["CER"], fin["per_speaker"]["s8"]["WER"]),
        ("Final Pooled", "s7+s8 beam", "(n=200)", fin["pooled"]["CER"], fin["pooled"]["WER"]),
    ]

    W, H = 900, 470
    pl, pr, pt, pb = 66, 32, 74, 82
    cw, ch = W - pl - pr, H - pt - pb
    y_max = 112.0

    def sy(val: float) -> float:
        return pt + (y_max - val) / y_max * ch

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect x="{pl}" y="{pt}" width="{cw}" height="{ch}" fill="#F8FAFC" rx="4"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" font-family="{FONT}" font-size="16" font-weight="700" fill="#0F172A">Project 1 (Lip Reading): CER vs. WER Across Dev &amp; Frozen Final Test</text>',
        f'<text x="{W/2}" y="47" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">Lower is better · Unconstrained CTC decoding (no language model)</text>',
    ]

    for tick in [0, 20, 40, 60, 80, 100]:
        yy = sy(tick)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+cw}" y2="{yy:.1f}" stroke="#CBD5E1" stroke-dasharray="4,4" stroke-width="1"/>')
        parts.append(f'<text x="{pl-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#334155">{tick}%</text>')

    slot = cw / len(groups)
    bw = slot * 0.31

    # Divider between Dev and Final
    div_x = pl + slot * 3
    parts.append(f'<line x1="{div_x:.1f}" y1="{pt}" x2="{div_x:.1f}" y2="{pt+ch}" stroke="#475569" stroke-dasharray="5,4" stroke-width="1.5"/>')
    parts.append(f'<text x="{pl + slot*1.5:.1f}" y="{pt-8}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#334155">Development Split (s2)</text>')
    parts.append(f'<text x="{pl + slot*4.5:.1f}" y="{pt-8}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#0F172A">Frozen Final Test (Unseen Speakers)</text>')

    for idx, (l1, l2, l3, cer, wer) in enumerate(groups):
        cx = pl + slot * (idx + 0.5)
        x_cer = cx - bw - 2
        x_wer = cx + 2
        y_cer, h_cer = sy(cer), pt + ch - sy(cer)
        y_wer, h_wer = sy(wer), pt + ch - sy(wer)

        parts.append(f'<rect x="{x_cer:.1f}" y="{y_cer:.1f}" width="{bw:.1f}" height="{h_cer:.1f}" fill="#0284C7" rx="2"/>')
        parts.append(f'<rect x="{x_wer:.1f}" y="{y_wer:.1f}" width="{bw:.1f}" height="{h_wer:.1f}" fill="#EA580C" rx="2"/>')
        parts.append(f'<text x="{x_cer+bw/2:.1f}" y="{y_cer-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="700" fill="#0369A1">{cer:.2f}</text>')
        parts.append(f'<text x="{x_wer+bw/2:.1f}" y="{y_wer-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="700" fill="#C2410C">{wer:.2f}</text>')

        parts.append(f'<text x="{cx:.1f}" y="{pt+ch+18}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#0F172A">{html.escape(l1)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pt+ch+33}" text-anchor="middle" font-family="{FONT}" font-size="9.8" fill="#334155">{html.escape(l2)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{pt+ch+47}" text-anchor="middle" font-family="{FONT}" font-size="9.2" fill="#64748B">{html.escape(l3)}</text>')

    parts.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pl}" y1="{pt+ch}" x2="{pl+cw}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{pt+ch/2}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 18 {pt+ch/2})">Error Rate (%)</text>')

    # Bottom centered legend
    ly = H - 22
    parts.append(f'<rect x="{W/2 - 115}" y="{ly-10}" width="14" height="12" fill="#0284C7" rx="2"/>')
    parts.append(f'<text x="{W/2 - 96}" y="{ly}" font-family="{FONT}" font-size="11" font-weight="600" fill="#0F172A">CER (%) ↓</text>')
    parts.append(f'<rect x="{W/2 + 15}" y="{ly-10}" width="14" height="12" fill="#EA580C" rx="2"/>')
    parts.append(f'<text x="{W/2 + 34}" y="{ly}" font-family="{FONT}" font-size="11" font-weight="600" fill="#0F172A">WER (%) ↓</text>')

    parts.append("</svg>")
    svg_path = LIP_FIGS / "fig2_cer_wer_comparison.svg"
    png_path = LIP_FIGS / "fig2_cer_wer_comparison.png"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path)
    return svg_path, png_path


def make_country_confusions_chart() -> tuple[Path, Path]:
    with (GEO_METRICS / "country-confusions.json").open(encoding="utf-8") as f:
        data = json.load(f)

    errors = [r for r in data["directional_cells_including_correct"] if r["actual"] != r["predicted"]]
    errors.sort(key=lambda r: (-r["count"], r["actual"], r["predicted"]))
    top10 = errors[:10]

    W, H = 900, 480
    pl, pr, pt, pb = 286, 130, 68, 56
    cw, ch = W - pl - pr, H - pt - pb
    max_val = 125.0

    def sx(val: float) -> float:
        return pl + (val / max_val) * cw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect x="{pl}" y="{pt}" width="{cw}" height="{ch}" fill="#F8FAFC" rx="4"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" font-family="{FONT}" font-size="16" font-weight="700" fill="#0F172A">Project 2 (Photo Geolocation): Top 10 Directional Country Confusions</text>',
        f'<text x="{W/2}" y="47" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#475569">Recovered checkpoint geo-1797994469 · {data["incorrect"]:,} errors / {data["benchmark_metrics_reproduced"]["test_samples"]:,} test photos (n=186 countries)</text>',
    ]

    for tick in [0, 25, 50, 75, 100, 125]:
        xx = sx(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ch}" stroke="#CBD5E1" stroke-dasharray="4,4" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pt+ch+20}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#334155">{tick}</text>')

    row_h = ch / len(top10)
    bh = row_h * 0.64
    for i, r in enumerate(top10):
        yc = pt + row_h * (i + 0.5)
        lbl = f"{COUNTRY_NAMES.get(r['actual'], r['actual'])} → {COUNTRY_NAMES.get(r['predicted'], r['predicted'])}"
        w_bar = (r["count"] / max_val) * cw
        color = "#1E3A8A" if i == 0 else "#3B82F6"
        parts.append(f'<rect x="{pl}" y="{yc - bh/2:.1f}" width="{w_bar:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{pl-10}" y="{yc+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#0F172A">{html.escape(lbl)}</text>')
        parts.append(f'<text x="{pl + w_bar + 8:.1f}" y="{yc+4:.1f}" font-family="{FONT}" font-size="10.3" font-weight="700" fill="#1E293B">{r["count"]} / {r["actual_support"]} ({r["within_country_pct"]:.2f}%)</text>')

    parts.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pl}" y1="{pt+ch}" x2="{pl+cw}" y2="{pt+ch}" stroke="#64748B" stroke-width="1.2"/>')
    parts.append(f'<text x="{pl + cw/2}" y="{H-14}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1E293B">Misclassified Photo Count  (label: count / actual support, within-country rate)</text>')

    parts.append("</svg>")
    svg_path = GEO_FIGS / "fig3_country_confusions_top10.svg"
    png_path = GEO_FIGS / "fig3_country_confusions_top10.png"
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    svg_to_png(svg_path, png_path)
    return svg_path, png_path


def main() -> None:
    for maker in (make_lip_loss_curves, make_lip_cer_wer_chart, make_country_confusions_chart):
        svg_p, png_p = maker()
        print(f"WROTE {svg_p} ({svg_p.stat().st_size:,} B) -> {png_p} ({png_p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
