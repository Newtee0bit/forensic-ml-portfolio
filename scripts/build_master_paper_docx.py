"""Build the formatted Forensic ML Master Paper DOCX (and export PDF via Word COM).

Includes Wave 1 (Tracks 1A & 1B) and Wave 2 (Tracks 2A & 2B) verified results,
paper citations, honest negative findings, troubleshooting logs, code walkthrough,
and SHA-256 artifact manifest.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
LIP_FIGS = ROOT / "reports" / "lip_reading" / "figures"
GEO_FIGS = ROOT / "reports" / "geolocation" / "figures"
OUT_DOCX = ROOT / "reports" / "forensic-ml-master-paper.docx"
OUT_PDF = ROOT / "reports" / "forensic-ml-master-paper.pdf"

BODY_FONT = "Segoe UI"
MONO_FONT = "Consolas"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_cell_shading(cell, fill_hex: str) -> None:
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=62, bottom=62, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1", sz="4") -> None:
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="none"/></w:tblBorders>'
    ))


def add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    run.font.name = BODY_FONT
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED
    run._r.extend([
        parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w")),
        parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w")),
        parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w")),
        parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w")),
    ])


def add_run(p, text: str, size=9.2, bold=False, italic=False, color=SLATE, font=BODY_FONT):
    r = p.add_run(text)
    r.font.name = font
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color
    return r


def add_p(doc: Document, text: str = "", space_before=0, space_after=3.8, size=9.0, color=SLATE,
          align=WD_ALIGN_PARAGRAPH.LEFT, bold=False, italic=False, line_spacing=1.14):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        add_run(p, text, size=size, bold=bold, italic=italic, color=color)
    return p


def add_h1(doc: Document, eyebrow: str, title: str, page_break=False) -> None:
    if page_break:
        doc.add_page_break()
    pe = add_p(doc, eyebrow.upper(), space_before=6, space_after=1, size=7.8, bold=True, color=BLUE)
    pe.paragraph_format.keep_with_next = True
    p = add_p(doc, title, space_before=0, space_after=4.5, size=14.0, bold=True, color=NAVY)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1D4ED8"/></w:pBdr>'
    ))


def add_h2(doc: Document, title: str) -> None:
    p = add_p(doc, title, space_before=6.5, space_after=2.5, size=11.0, bold=True, color=NAVY)
    p.paragraph_format.keep_with_next = True


def add_bullet(doc: Document, lead: str, body: str, size=8.8) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.19)
    pf.first_line_indent = Inches(-0.10)
    pf.space_before = Pt(0)
    pf.space_after = Pt(2.0)
    pf.line_spacing = 1.12
    add_run(p, "•  ", size=size, bold=True, color=BLUE)
    if lead:
        add_run(p, lead + " ", size=size, bold=True, color=NAVY)
    add_run(p, body, size=size, color=SLATE)


def add_code_block(doc: Document, lines: list[str], size=7.3) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.55)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.55)
    set_cell_shading(cell, "0F172A")
    set_cell_margins(cell, top=70, bottom=70, left=115, right=110)
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.14
        col = RGBColor(0x93, 0xC5, 0xFD) if line.startswith("#") else RGBColor(0xE2, 0xE8, 0xF0)
        add_run(p, line, size=size, color=col, font=MONO_FONT)
    add_p(doc, "", space_before=0, space_after=3, size=2.5)


def add_callout(doc: Document, title: str, lines: list[str], fill="EFF6FF", border_color="1D4ED8") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.55)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.55)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=75, bottom=75, left=130, right=115)
    cell._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="20" w:space="0" w:color="{border_color}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/></w:tcBorders>'
    ))
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2)
    add_run(p0, title, size=9.0, bold=True, color=NAVY)
    for idx, line in enumerate(lines):
        pl = cell.add_paragraph()
        pl.paragraph_format.space_before = Pt(0)
        pl.paragraph_format.space_after = Pt(0 if idx == len(lines) - 1 else 1.5)
        pl.paragraph_format.line_spacing = 1.12
        add_run(pl, line, size=8.3, color=SLATE)
    add_p(doc, "", space_before=0, space_after=3, size=2.5)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths: list[float],
              font_size=7.4, pad_v=40, highlight_row: int | None = None) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "0F172A")
        set_cell_margins(cell, top=55, bottom=55, left=55, right=55)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run(p, h, size=font_size, bold=True, color=WHITE)

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_hl = highlight_row is not None and i == highlight_row
        fill = "EFF6FF" if is_hl else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, fill)
            set_cell_margins(cell, top=pad_v, bottom=pad_v, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.11
            add_run(p, val, size=font_size, bold=(is_hl or (j == 0 and len(val) < 30)),
                    color=NAVY if (j == 0 or is_hl) else SLATE)

    add_p(doc, "", space_before=0, space_after=3, size=2.5)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 4.6) -> None:
    p_img = add_p(doc, "", space_before=2.5, space_after=1.2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    add_p(doc, caption, space_before=0, space_after=4.5, size=7.8, italic=True, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)


def build() -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(9.0)
    normal.font.color.rgb = SLATE

    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(0.86)
    sec.right_margin = Inches(0.86)
    sec.top_margin = Inches(0.64)
    sec.bottom_margin = Inches(0.62)
    sec.different_first_page_header_footer = True

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_run(hdr, "Forensic ML Portfolio — Master Paper (Tracks 1A/1B & 2A/2B)   |   Page ", size=8.0, color=MUTED)
    add_page_number_field(hdr)

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run(ftr, "Unpublished Portfolio Technical Manuscript  •  Investigative Leads Only, Not Evidentiary Proof", size=7.6, color=MUTED)

    # ---------------- HERO BANNER ----------------
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    banner.columns[0].width = Inches(6.55)
    bc = banner.cell(0, 0)
    set_cell_shading(bc, "0F172A")
    set_cell_margins(bc, top=105, bottom=105, left=185, right=185)
    bp0 = bc.paragraphs[0]
    bp0.paragraph_format.space_after = Pt(3)
    add_run(bp0, "FORENSIC MACHINE LEARNING PORTFOLIO  •  TRACKS 1A/1B & 2A/2B EDITION", size=8.2, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
    bp1 = bc.add_paragraph()
    bp1.paragraph_format.space_after = Pt(4)
    bp1.paragraph_format.line_spacing = 1.07
    add_run(bp1, "End-to-End Architecture, Research-Driven Upgrades, Troubleshooting & Code Walkthrough", size=16.5, bold=True, color=WHITE)
    bp2 = bc.add_paragraph()
    bp2.paragraph_format.space_after = Pt(0)
    bp2.paragraph_format.line_spacing = 1.14
    add_run(bp2, "Read Lips (GRID · 3D CNN + BiLSTM + MS-TCN 16-spk + 6-Slot Viterbi)  •  Photo Geolocation (OSV-5M · OpenCLIP + Calibration/Abstention + PIGEON Geodesic τ=75 km & GeoCLIP GPS-RFF)", size=8.6, color=RGBColor(0xE2, 0xE8, 0xF0))

    add_p(doc, "", space_before=4, space_after=2, size=2.5)
    add_callout(
        doc,
        "Evidentiary Disclaimer & Project Numbering Note",
        [
            "• All models documented here are research and portfolio prototypes. Outputs are investigative leads for qualified human review, never evidentiary proof. No public inference endpoint is exposed and no raw dataset archives are redistributed.",
            "• Numbering follows Forensic ML Project Guides: Project 1 = Read Lips (src/lip_reading/), Project 2 = Photo Geolocation (src/geolocation/), Projects 3–5 = Suite Roadmap.",
        ],
        fill="FEF3C7",
        border_color="D97706",
    )

    add_h2(doc, "Executive Summary & Verified Multi-Wave Progression")
    add_table(
        doc,
        ["#", "Project", "Status", "Best Verified Architecture", "Multi-Wave Verified Progression", "Key Caveat"],
        [
            ["1", "Read Lips (GRID)", "Built + 1A + 2B", "3D CNN (frozen) + BiLSTM + MS-TCN residual (16-spk) + GRID Viterbi", "3-spk greedy: 91.83% / 56.75%\n1A 10-spk+GRID: 63.00% / 43.51%\n2B MS-TCN 16-spk: 49.08% WER / 30.21% CER", "Single seed; closed 51-word grammar; 10/150 s8 exclusions + 1 short clip"],
            ["2", "Photo Geolocation", "Built + 1B + 2A", "ViT-B/32 default (cal./abstain) + ViT-L/14 Geodesic τ=75 km", "B/32 CE: 37.43% / 1,975.92 (ECE 2.61%)\nL/14 CE: 45.81% / 2,410.93 / 988.73 km\n2A Geodesic: 48.69% / 2,562.28 / 816.51 km", "Geodesic country ECE = 14.23%; L/14 CPU encode ~12.07× slower"],
            ["3", "Sketch → Photo", "Roadmap", "Dual InceptionResnetV1 + InfoNCE", "Planned: Rank-1/5/10 + distractors", "Small galleries inflate Rank-1"],
            ["4", "Steganalysis", "Roadmap", "EfficientNet-B0 4-class (Cover+3)", "Planned: AUC of 1−P(clean) per Q", "No resizing or JPEG re-saving"],
            ["5", "Bullet Casing", "Roadmap", "X3P + Siamese ResNet-18", "Planned: ROC AUC (unseen guns)", "Few real guns risk overfitting"],
        ],
        [0.24, 0.94, 0.66, 1.46, 2.02, 1.23],
        font_size=7.0,
        pad_v=36,
    )

    add_h1(doc, "Part I  •  Foundations", "1. Forensic ML Standards & Reliability Lens", page_break=False)
    add_bullet(doc, "Three Golden Rules:", "(1) Split by entity, never by sample (speaker, ≥1 km location + disjoint train/01.zip cal., person, image ID, gun ID). (2) Subset-first on ephemeral Colab T4 runtimes with immediate raw-archive deletion. (3) Respect licenses and present predictions as leads, never proof.")
    add_bullet(doc, "Reliability framing (summary brief, arXiv IDs pending independent check):", "Memorization (2505.24832) explains early 15k overfit; Harmful Overthinking (2606.02835) motivates locking tau on cal and masks/models on s2; Commit-Abstain (2609.32964) motivates Track 1B abstention and Track 2A's honest reporting of 14.23% country ECE.")

    # ---------------- PART II ----------------
    add_h1(doc, "Part II  •  Guide Project 1 (Tracks 1A & 2B)", "2. Read Lips: Time-Masking, MS-TCN 16-Speaker & Auto-AVSR Probe", page_break=False)
    add_p(doc, "Track 2B builds on the Track 1A checkpoint (10 speakers, 1,500 augmented clips, 6-slot GRID finite-state Viterbi decoder). Inspired by Ma et al. (2022, time masking) and Ma et al. (ICASSP 2020, MS-TCN), Track 2B freezes the pretrained 3D CNN, caches FP16 frame features, and evaluates (1) time masking (none / 1–4 f / 4–12 f), (2) a zero-initialized 3-block MS-TCN residual (parallel Conv1d kernels 3, 5, 7; dilations 1, 2, 4), and (3) scaling from 10 to 16 training speakers (adding s14–s19) at a fixed budget of 1,440 clips / 45 updates per epoch (18 epochs, batch 32, AdamW lr=3e-4).")
    add_figure(doc, LIP_FIGS / "mouth_crop_check.png", "Figure 1: Sample mouth-region crop verification from MediaPipe FaceLandmarker (100×50 grayscale).", width_in=4.0)

    add_table(
        doc,
        ["Stage / Model (Frozen s7+s8, n=200)", "Spk", "Greedy WER/CER", "Beam 10 WER/CER", "GRID Viterbi WER/CER", "s2 Dev WER (Ep)"],
        [
            ["Baseline (450 clips)", "3", "91.83% / 56.75%", "90.67% / 55.80%", "70.42% / 52.84%", "92.67% (greedy)"],
            ["Track 1A (1,500 aug)", "10", "80.83% / 43.73%", "79.67% / 43.65%", "63.00% / 43.51%", "85.17% (Ep 18)"],
            ["Track 2B lstm_none", "10", "62.92% / 34.51%", "62.58% / 34.43%", "53.67% / 34.71%", "75.00% (Ep 14)"],
            ["Track 2B lstm_short*", "10", "64.92% / 34.73%", "64.75% / 34.55%", "54.42% / 35.26%", "75.83% (Ep 11)"],
            ["Track 2B mstcn_10", "10", "59.75% / 33.20%", "59.75% / 33.12%", "53.25% / 33.99%", "68.33% (Ep 11)"],
            ["Track 2B mstcn_16 (released)", "16", "56.83% / 29.83%", "56.75% / 29.71%", "49.08% / 30.21%", "68.17% (Ep 15)"],
        ],
        [1.56, 0.34, 1.04, 1.04, 1.24, 1.33],
        font_size=7.0,
        highlight_row=5,
    )
    add_p(doc, "*Honest findings: Short time masking (54.42% GRID WER) slightly trailed no-mask BiLSTM (53.67%), while MS-TCN + 16 speakers recovered and reached 49.08% WER / 30.21% CER (−42.75 pp vs. 3-spk greedy). Auto-AVSR probe (Ma et al., ICASSP 2023): public LRS3 ranged request returned HTTP 200 text/html with no checkpoint attachment and lacked pytorch_lightning/av, so the branch stopped cleanly at the feasibility gate. s8 had 10/150 preprocessing exclusions and 1 short clip padded to 20 frames.", size=7.8, italic=True, color=MUTED)
    add_figure(doc, LIP_FIGS / "fig2_cer_wer_comparison.png", "Figure 2: Baseline development (s2) and frozen final test (s7, s8, pooled n=200) CER/WER prior to Tracks 1A & 2B.", width_in=4.6)

    # ---------------- PART III ----------------
    add_h1(doc, "Part III  •  Guide Project 2 (Tracks 1B & 2A)", "3. Photo Geolocation: PIGEON Geodesic Targets & GeoCLIP GPS-RFF", page_break=False)
    add_p(doc, "Track 2A evaluates two literature-driven objectives on identical frozen OpenCLIP ViT-L/14 (laion2b_s32b_b82k) features, 1,000 spherical cells, and 50k/5k/5k splits (0 pairwise overlap, OSV-5M rev cff33609): (1) PIGEON-inspired geodesic-smoothed cell targets proportional to exp(−d_km / τ) (Haas et al., CVPR 2024; τ=75 km locked via mean cal. Geoscore: 75→3,778.65, 150→3,731.77, 300→3,692.25); (2) GeoCLIP-inspired 3-bank GPS-RFF contrastive head (scales 1, 4, 16; temp 0.07; 10 m near-duplicate positives; Vivanco Cepeda et al., NeurIPS 2023).")

    add_table(
        doc,
        ["Model (3 Paired Seeds: 42, 43, 44)", "Country Acc ↑", "Geoscore ↑", "Median km ↓", "Mean km ↓", "Cal. ECE (Cell/Ctry)", "CPU Timing"],
        [
            ["ViT-B/32 Hard CE (1B default)", "37.43%", "1,975.92", "1,690.29", "4,085.29", "7.63% / 2.61%", "160.9 ms enc"],
            ["ViT-L/14 Hard CE (1B baseline)", "45.81%", "2,410.93", "988.73", "3,074.53", "9.65% / 2.40% (s42)", "1,942.3 ms / 0.517"],
            ["2A Geodesic τ=75 km (released)", "48.69%", "2,562.28", "816.51", "2,778.58", "9.91% / 14.23%", "0.509 ms head"],
            ["2A GPS-RFF Contrastive", "44.64%", "2,369.45", "1,030.11", "3,023.41", "8.88% / 3.49%", "0.300 ms head"],
        ],
        [1.56, 0.72, 0.70, 0.70, 0.70, 1.07, 1.10],
        font_size=7.0,
        highlight_row=2,
    )
    add_p(doc, "Why geodesic soft labels beat GPS-RFF on 50k: Smooth targets reward geographically near misses across cell boundaries (+2.89 pp acc, +151.35 Geoscore, −172.22 km median across every seed). Contrastive GPS-RFF with batch 512 on 50k images trailed Hard CE despite faster head inference (0.300 ms) and slightly lower mean error. Trade-off caveat: Geodesic calibrated country ECE rose to 14.23% because scalar temperature targeted cell NLL rather than country probability. Track 1B selective abstention on ViT-B/32 (norm_entropy_conf ≥ 0.410335) retained 47.76% coverage with 51.13% country accuracy (+13.73 pp).", size=7.8, italic=True, color=MUTED)
    add_figure(doc, GEO_FIGS / "fig3_country_confusions_top10.png", "Figure 3: Top 10 directional country confusions on recovered ViT-B/32 checkpoint (country-confusions.json, n=5,000).", width_in=4.7)

    # ---------------- PART IV ----------------
    add_h1(doc, "Part IV  •  Reproducibility & Troubleshooting", "4. Exact Commands & Real Engineering Troubleshooting Log", page_break=False)
    add_code_block(doc, [
        "# Track 2A (Colab T4 — rebuilds L/14-only cache inside /content, deletes raw zips immediately)",
        "GEO_WORK=/content GEO_L14_FEATURES_ONLY=1 python -m geolocation.backbone_ablation_colab",
        "python -m geolocation.research_upgrades_colab --work-dir /content",
        "# Track 2B (Colab T4 — restartable prepare + train phases)",
        "python -m pip install mediapipe==1.5.0 opencv-python-headless==5.1.0.95 jiwer==4.0.0",
        "python -m src.lip_reading.research_upgrades_colab prepare --work-dir /content",
        "python -m src.lip_reading.research_upgrades_colab train --work-dir /content",
        "# Local checks & launch",
        "pytest  &&  powershell -ExecutionPolicy Bypass -File scripts/start_web.ps1  &&  colab sessions",
    ])
    add_table(
        doc,
        ["Track", "Issue Encountered", "Root Cause & Fix"],
        [
            ["1A", "Windows path lost backslashes / s8 rejected", "Direct mounted Bash path + PowerShell redirect; filter CTC targets only in training + pad <20 frames."],
            ["1B", "Foreground stdout lost / worker guard hit", "Detached python -u + log file; filter launch guard strictly to parent Python PID."],
            ["2A", "Terminated VM lost Track 1B embeddings", "Added GEO_L14_FEATURES_ONLY=1 mode (647s train / 73s test / 68s cal) + SHA-256 & seed-42 replay check."],
            ["2B", "Local .venv lacked jiwer / pip", "Installed pinned jiwer==4.0.0 via uv pip install --python .venv/Scripts/python.exe."],
            ["2B", "T4 smoke test rejected cache slice", "inference_mode() created immutable tensors; switched cache_features() to @torch.no_grad()."],
            ["2B", "FFmpeg s11/s19 warnings; Auto-AVSR HTML", "Both speakers still yielded 200 crops; Auto-AVSR ranged request returned text/html → stopped at gate."],
        ],
        [0.45, 2.20, 3.90],
        font_size=7.2,
    )

    # ---------------- PART V ----------------
    add_h1(doc, "Part V  •  Code Walkthrough & Manifest", "5. Beginner-Friendly Code Walkthrough & SHA-256 Manifest", page_break=False)
    add_bullet(doc, "Geodesic-Smoothed Targets (src/geolocation/research_upgrades_colab.py):", "geodesic_targets(xyz, centers, tau) computes exact great-circle distance on the unit sphere via chord dot-product: 2 * 6371.0 * ((1 - dots) / 2).sqrt().asin(), then returns (-distance / tau).softmax(dim=1). With tau=75 km, neighboring cells share smooth gradient credit.")
    add_bullet(doc, "GPS-RFF Contrastive Head (GPSContrastive):", "Encodes (x,y,z) via 3 Gaussian frequency banks (scales 1, 4, 16; 64 freqs each), concatenates cos/sin (128-D), maps through 3 MLPs (128→256→128), sums & L2-normalizes. contrastive_loss() marks pairs within 10 m (0.01/6371 rad) as positives so near-duplicates do not compete.")
    add_bullet(doc, "MS-TCN Residual (src/lip_reading/research_upgrades_colab.py):", "MultiScaleBlock runs parallel Conv1d kernels (3, 5, 7) with dilations (1, 2, 4), LayerNorm, and Dropout 0.15 without shrinking T. TemporalReader zero-initializes the final Linear(192→512) weights/bias so training starts cleanly from the pretrained BiLSTM.")

    add_h2(doc, "Appendix A — Verified SHA-256 Artifact Manifest")
    add_table(
        doc,
        ["Artifact", "SHA-256 Digest", "Size / Role"],
        [
            ["lip_3spk_450.pt", "0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732", "25,889,845 B — Baseline"],
            ["lip_multispeaker_aug.pt", "2814121d8dfdc2facd417b9ff8c8da9555207cdb4117f97504fce37be18409c2", "25,890,075 B — Track 1A"],
            ["lip_track2b.pt", "9087a0b26fe767344f32da533d07c5b7f41d3a229cc166a77724b4b86afc648a", "28,908,045 B — Track 2B MS-TCN 16"],
            ["geo_mlp_50k.pt", "0d15fc4b3ff2538ce035c370fd03404e1fa07d2527ef9b9131f4d3bb1532b744", "6,221,637 B — B/32 default"],
            ["geo_cells_1000.npz", "6e1a04350515aa247524c9da0d6c8eb996d756b6afc0bcd5b03a66d86f5906d6", "49,008 B — Spherical centroids"],
            ["geo_mlp_vitl14.pt", "d08f7aafe4400a4d3cdba8bae5c64067730b947467da8bdf439281ba4bf0d271", "7,270,318 B — 1B L/14 Hard CE"],
            ["geo_vitl14_geodesic.pt", "7b6c1565b498017cde1d81def7f7fb462b5381986d26f21d2767022434efefd1", "7,270,269 B — 2A Geodesic τ=75"],
        ],
        [1.38, 3.55, 1.62],
        font_size=6.8,
        highlight_row=6,
    )

    add_h2(doc, "Master References")
    refs = [
        "[Verified] Haas, Alberti, & Skreta (2024). PIGEON: Predicting Image Geolocations. CVPR 2024, arXiv:2307.05845.",
        "[Verified] Vivanco Cepeda, Nayak, & Shah (2023). GeoCLIP. NeurIPS 2023, arXiv:2309.16020.",
        "[Verified] Astruc et al. (2024). OpenStreetView-5M. CVPR 2024, arXiv:2404.18873.",
        "[Verified] Ma et al. (2020). Lipreading Using Temporal Convolutional Networks (MS-TCN). ICASSP 2020, arXiv:2001.08702.",
        "[Verified] Ma et al. (2022). Training Strategies for Improved Lip-reading (Time Masking). arXiv:2209.01383.",
        "[Verified] Ma et al. (2023). Auto-AVSR. ICASSP 2023, arXiv:2303.14307.",
        "[Verified] Cooke et al. (2006a/b). GRID Corpus. JASA 120(5); Graves et al. (2006). CTC. ICML '06; Assael et al. (2016). LipNet.",
        "[Summary Brief] arXiv:2606.02835 (Harmful Overthinking) · arXiv:2505.24832 (Memorization) · arXiv:2609.32964 (Commit-Abstain).",
    ]
    for r in refs:
        p = add_p(doc, r, space_before=0, space_after=1.6, size=7.3, color=SLATE, line_spacing=1.10)
        p.paragraph_format.left_indent = Inches(0.15)
        p.paragraph_format.first_line_indent = Inches(-0.15)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"WROTE {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")

    ps_script = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "$word.DisplayAlerts = 0; "
        f"$doc = $word.Documents.Open('{OUT_DOCX}'); "
        f"$doc.ExportAsFixedFormat('{OUT_PDF}', 17); "
        "$doc.Close($false); "
        "$word.Quit()"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
    if res.returncode == 0 and OUT_PDF.exists():
        print(f"WROTE {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    else:
        print(f"PDF export warning (rc={res.returncode}): {res.stderr.strip()}")


if __name__ == "__main__":
    build()
