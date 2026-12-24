# Forensic ML Portfolio

Two end-to-end computer vision and multimodal deep learning pipelines—**silent-video lip reading** and **worldwide photo geolocation**—paired with a local **FastAPI + Interactive 3D Globe Command Center**. All model training runs on ephemeral cloud GPUs via a zero-local-dataset Colab workflow so raw datasets never sit on local disk.

> **Disclaimer:** These models are research and portfolio prototypes, not evidentiary proof. No public inference endpoint is exposed; the web app binds to `127.0.0.1` only.

---

## Headline Results

| Project | Best Verified Model | Split | Primary Metric | Key Progression |
| :--- | :--- | :--- | :--- | :--- |
| **Read Lips** (`src/lip_reading/`) | **MS-TCN 16-spk + GRID Viterbi** (`lip_track2b.pt`) | GRID unseen `s7`+`s8` (200 clips) | **49.08% WER / 30.21% CER** | `91.83%` baseline greedy → `63.00%` (10-spk + Aug + GRID) → **`49.08%`** (`-42.75 pts`) |
| **Photo Geolocation** (`src/geolocation/`) | **ViT-L/14 PIGEON Geodesic `τ=75 km`** (`geo_vitl14_geodesic.pt`) | OSV-5M (50k/5k/5k, 3 paired seeds) | **48.69% Country Acc · 2,562.28 Geoscore · 816.51 km median** | `ViT-B/32` (`37.43%` acc, ECE `10.45% → 2.61%`, p50 `160.9 ms` CPU) → `ViT-L/14` (`45.81%`) → **Geodesic `48.69%`** |

Full write-up and figures: [`docs/forensic-ml-master-paper.md`](docs/forensic-ml-master-paper.md) · [`reports/forensic-ml-master-paper.pdf`](reports/forensic-ml-master-paper.pdf) · [`reports/forensic-ml-master-paper.docx`](reports/forensic-ml-master-paper.docx).

---

## Repository Structure

```text
forensic-ml-portfolio/
├── pyproject.toml                  # Package metadata, pytest & ruff config
├── requirements.txt                # Pip / Colab dependency list
├── LICENSE                         # MIT license
├── src/
│   ├── geolocation/                # OpenCLIP + spherical GeoMLP, calibration & geodesic smoothing
│   │   ├── train_eval.py
│   │   ├── calibration.py
│   │   ├── backbone_ablation_colab.py
│   │   ├── research_upgrades_colab.py
│   │   ├── finalize_ablation.py
│   │   ├── predict_cpu.py
│   │   └── demo_gradio.py
│   ├── lip_reading/                # MediaPipe mouth ROI, 3D CNN + BiLSTM / MS-TCN + GRID Viterbi
│   │   ├── train_eval.py
│   │   ├── grid_decoder.py
│   │   ├── upgrade_1a.py
│   │   └── research_upgrades_colab.py
│   └── web_api/                    # FastAPI inference backend (dual-model, lazy-load ViT-L/14)
│       ├── app.py
│       ├── schemas.py
│       └── services/
├── web/                            # 3-view matte-carbon Command Center + 3D orthographic globe
├── scripts/                        # Web launcher, loopback demo server, figures & DOCX builder
├── notebooks/                      # Interactive Colab notebooks
├── tests/                          # Unit tests (spherical math, calibration, FastAPI contract)
├── docs/                           # Master paper, project papers, confusion analysis & setup guides
└── reports/                        # Verified metrics JSON, figures, PDF/DOCX papers & checksums
```

*(Large binary checkpoints under `artifacts/` and raw datasets under `data/` are excluded via `.gitignore`.)*

---

## 1. Photo Geolocation (`src/geolocation/`)

Predicts `(latitude, longitude)` and country from a single street-level photo by framing geolocation as **classification over 1,000 spherical geo-cells** rather than direct coordinate regression (which averages ambiguous hypotheses into oceans).

### Pipeline
1. **Frozen Backbone:** L2-normalized embeddings from OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`, 512-D, default fast CPU path) or `ViT-L-14` (`laion2b_s32b_b82k`, 768-D, optional lazy-load).
2. **Spherical Geo-Cells:** Convert `(lat, lon)` to unit-sphere `(x, y, z)` and partition training points into 1,000 cells via `MiniBatchKMeans`.
3. **Geodesic Target Smoothing (`τ = 75 km`):** Replace uniform label smoothing with a spherical distance kernel over cell centroids so near-miss cells receive proportional supervision.
4. **Calibration & Selective Prediction:** Temperature scaling fitted on a held-out 5,000-image calibration split (`T = 1.191` for shipped `ViT-B/32`), plus entropy-based abstention flagging low-confidence predictions in the UI.
5. **Spherical Decoding:** Probability-weighted spherical average over top-5 predicted cells within 500 km of the top-1 cell.

### Verified Results (OSV-5M, 50k train / 5k cal / 5k test)

| Run / Experiment | Model & Training | Mean (km) ↓ | Median (km) ↓ | Geoscore ↑ | Country Acc ↑ | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Majority-Cell Baseline | Most frequent cell (5k split) | 9,129.38 | — | 331.70 | — | [`exp2_50k.json`](reports/geolocation/metrics/exp2_50k.json) |
| Exp 1 (15k/3k, 500 cells) | `ViT-B/32` GeoMLP | 4,418.16 | 2,104.50 | 1,729.44 | 32.03% | [`exp1_15k.json`](reports/geolocation/metrics/exp1_15k.json) |
| Exp 2 (50k/5k, 1,000 cells) | `ViT-B/32` GeoMLP | 4,101.91 | 1,717.84 | 1,965.91 | 36.86% | [`exp2_50k.json`](reports/geolocation/metrics/exp2_50k.json) |
| Demo Retrain (`seed=42`, shipped fast default) | `ViT-B/32` calibrated (`T=1.191`, ECE `10.45% → 2.61%`, p50 `160.9 ms` CPU) | 4,104.23 | 1,714.14 | 1,969.65 | 37.40% | [`upgrade_1b_ablation.json`](reports/geolocation/metrics/upgrade_1b_ablation.json) |
| Track 1B `ViT-B/32` (3-seed mean) | Uniform label smoothing | 4,085.29 | 1,690.29 | 1,975.92 | 37.43% | [`upgrade_1b_ablation.json`](reports/geolocation/metrics/upgrade_1b_ablation.json) |
| Track 1B `ViT-L/14` (3-seed mean) | Uniform label smoothing (p50 `1,942.3 ms` CPU) | 3,074.53 | 988.73 | 2,410.93 | 45.81% | [`upgrade_1b_ablation.json`](reports/geolocation/metrics/upgrade_1b_ablation.json) |
| **Track 2A `ViT-L/14` Geodesic (3-seed mean)** | **PIGEON geodesic smoothing `τ=75 km`** | **2,778.58** | **816.51** | **2,562.28** | **48.69%** | [`upgrade_2a_geolocation_ablation.json`](reports/geolocation/metrics/upgrade_2a_geolocation_ablation.json) |
| Track 2A `ViT-L/14` GPS-RFF (3-seed mean) | Contrastive RFF (evaluated, not released) | 3,023.41 | 1,030.11 | 2,369.45 | 44.64% | [`upgrade_2a_geolocation_ablation.json`](reports/geolocation/metrics/upgrade_2a_geolocation_ablation.json) |

Country-level error analysis: [`docs/photo-country-confusions.md`](docs/photo-country-confusions.md) (Canada → US accounts for 109/276 errors, 39.49%).

---

## 2. Silent-Video Lip Reading (`src/lip_reading/`)

Visual-only sentence-level lip reading from silent GRID Corpus mouth crops with **speaker-disjoint evaluation** on unseen speakers `s7` and `s8` (200 pooled clips) and SHA-256 checkpoint verification.

### Pipeline
1. **Mouth ROI Extraction:** Detect mouth corners (landmarks `61` and `291`) via MediaPipe `FaceLandmarker` and extract grayscale `100×50` mouth crops on Colab; delete raw videos immediately.
2. **Acoustic-Free Sequence Model:** Frozen/trained 3D CNN spatiotemporal front-end feeding either a 2-layer BiLSTM (baseline & Track 1A) or a **Multi-Scale Temporal Convolutional Network (MS-TCN)** across 16 training speakers (Track 2B winner).
3. **Decoding:** Supports unconstrained CTC `greedy`, prefix `beam10`, and a **GRID finite-state grammar Viterbi decoder** (`src/lip_reading/grid_decoder.py`).

### Frozen Test Results (Unseen `s7` + `s8`, 200 Pooled Clips)

| Model | Decoder | CER (%) ↓ | WER (%) ↓ | Empty | Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Baseline 3-spk (`s1,s3,s4`, 450 clips) | Greedy | 56.75 | 91.83 | 0 | [`upgrade_1a_ablation.json`](reports/lip_reading/metrics/upgrade_1a_ablation.json) |
| Baseline 3-spk (`s1,s3,s4`, 450 clips) | Beam (w=10) | 55.80 | 90.67 | 0 | [`test_final_s7_s8.json`](reports/lip_reading/metrics/test_final_s7_s8.json) |
| Baseline 3-spk (`s1,s3,s4`, 450 clips) | GRID Viterbi | 52.84 | 70.42 | 0 | [`upgrade_1a_ablation.json`](reports/lip_reading/metrics/upgrade_1a_ablation.json) |
| Track 1A 10-spk + Aug | Greedy | 43.73 | 80.83 | 0 | [`upgrade_1a_ablation.json`](reports/lip_reading/metrics/upgrade_1a_ablation.json) |
| Track 1A 10-spk + Aug | Beam (w=10) | 43.65 | 79.67 | 0 | [`upgrade_1a_ablation.json`](reports/lip_reading/metrics/upgrade_1a_ablation.json) |
| Track 1A 10-spk + Aug | GRID Viterbi | 43.51 | 63.00 | 0 | [`upgrade_1a_ablation.json`](reports/lip_reading/metrics/upgrade_1a_ablation.json) |
| Track 2B BiLSTM (no mask) | GRID Viterbi | 34.71 | 53.67 | 0 | [`upgrade_2b_lip_reading_ablation.json`](reports/lip_reading/metrics/upgrade_2b_lip_reading_ablation.json) |
| Track 2B MS-TCN (10-spk) | GRID Viterbi | 33.99 | 53.25 | 0 | [`upgrade_2b_lip_reading_ablation.json`](reports/lip_reading/metrics/upgrade_2b_lip_reading_ablation.json) |
| **Track 2B MS-TCN (16-spk)** *(default)* | **Beam (w=10)** | **29.71** | **56.75** | 0 | [`upgrade_2b_lip_reading_ablation.json`](reports/lip_reading/metrics/upgrade_2b_lip_reading_ablation.json) |
| **Track 2B MS-TCN (16-spk)** *(default)* | **GRID Viterbi** | **30.21** | **49.08** | 0 | [`upgrade_2b_lip_reading_ablation.json`](reports/lip_reading/metrics/upgrade_2b_lip_reading_ablation.json) |

Demo clip: [`reports/lip_reading/figures/walkthrough.mp4`](reports/lip_reading/figures/walkthrough.mp4) (`s2_srbiza`).

---

## Web Command Center (FastAPI + 3D Globe)

A streamlined 3-view local web app (`Overview`, `01 Read Lips`, `02 Photo Geolocation`) with zero external CDN dependencies:

- **Overview (`#/`):** Live KPIs and health status for both projects.
- **01 Read Lips (`#/lip-reading`):** Switch between Track 2B `MS-TCN 16-spk` (default), Track 1A `10-spk + Aug`, and baseline `3-spk` / `5-spk`, with selectable `grid_grammar`, `beam10`, or `greedy` decoding.
- **02 Photo Geolocation (`#/geolocation`):** Interactive offline **HTML5 Canvas 3D orthographic globe** (drag to rotate, smooth fly-to pin animation, optional 500 km spherical cap, top-5 candidate markers). Uses calibrated `ViT-B/32` by default with entropy abstention badges, and strictly lazy-loads `ViT-L/14` geodesic (`~1.71 GB` backbone) only when selected.

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Run test suite (math, calibration, FastAPI contract, lazy-load checks)
pytest

# Launch the 3-view FastAPI + 3D Globe Command Center (binds to 127.0.0.1)
uvicorn web_api.app:app --app-dir src --host 127.0.0.1 --port 8000
```

On Windows PowerShell, you can also run:

```powershell
.\scripts\start_web.ps1
```

Then open `http://127.0.0.1:8000/`. Checkpoints live under `artifacts/geolocation/` and `artifacts/lip_reading/` (not committed to git).

### Ephemeral Colab Workflow

Raw datasets (OSV-5M ~259 GB full; GRID ~16 GB) never touch local disk. See [`docs/colab-workflow.md`](docs/colab-workflow.md) for the preflight → smoke test → stream/extract → train → teardown workflow.
