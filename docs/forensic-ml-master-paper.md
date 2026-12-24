# Forensic Machine Learning Portfolio: End-to-End Architecture, Mathematical Foundations, Research Upgrades (Tracks 1A/1B & 2A/2B), and Code Walkthrough

*Unified Technical Paper & Educational Guide — Portfolio Edition (Unpublished; Not Submitted for Peer Review)*

> **Evidentiary Disclaimer:** All models and prototypes documented in this paper are research and portfolio systems. Outputs are **investigative leads** for qualified human review, never evidentiary proof. No public inference endpoint is exposed, and no raw dataset archives are redistributed.

> **Project Numbering Note:** This master paper follows the numbering in the *Forensic ML Project Guides* (**Project 1 = Read Lips From Silent Video**, **Project 2 = Photo Geolocation**, **Projects 3–5 = Suite Roadmap**). Earlier standalone repository notes labeled Photo Geolocation as Project 1 and Lip Reading as Project 2; file paths under `src/`, `docs/`, and `reports/` retain their original names for link stability.

---

## Executive Summary & At-a-Glance Results

Modern forensic machine learning spans multiple modalities—video, street-level imagery, facial sketches, compressed image residuals, and 3D ballistic surface scans. Across all modalities, reliable forensic systems share the same engineering discipline: **entity-disjoint splits** to prevent identity leakage, **subset-first prototyping** under compute and storage constraints, **cryptographic provenance** for checkpoints and splits, and **honest uncertainty reporting** (including calibrated abstention and negative results) when evidence is weak.

This unified paper documents two implemented, end-to-end pipelines executed with an ephemeral Google Colab T4 workflow (keeping large raw datasets off local disk), progressing through **two complete research upgrade waves**:
- **Wave 1 (Tracks 1A & 1B):** Multi-speaker Read Lips + 6-slot GRID Viterbi grammar, and Photo Geolocation calibration, selective abstention, and paired `ViT-B/32` vs. `ViT-L/14` backbone ablation.
- **Wave 2 (Tracks 2A & 2B):** Literature-driven upgrades implementing **PIGEON-style geodesic-smoothed targets** and **GeoCLIP-style GPS-RFF contrastive alignment** for Photo Geolocation, plus **time-masking ablations**, **MS-TCN 16-speaker temporal modeling**, and an **Auto-AVSR transfer feasibility gate** for Read Lips.

| Guide # | Project | Status | Best Verified Architecture | Dataset Subset | Primary Verified Progression | Key Caveat |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **1** | **Read Lips From Silent Video** (`src/lip_reading/`) | **Built + 1A + 2B** | MediaPipe `100×50` → Frozen 3D CNN → BiLSTM + **MS-TCN Residual** (16-spk) → CTC + **6-slot GRID Viterbi** | GRID Corpus (Baseline 3-spk 450; 1A 10-spk 1,500; 2B 16-spk pool; `s2` dev 100; `s7,s8` frozen test 200) | **3-spk greedy:** `91.83%` WER / `56.75%` CER<br/>**1A 10-spk+GRID:** `63.00%` / `43.51%`<br/>**2B MS-TCN 16-spk:** **`49.08%` WER / `30.21%` CER** (GRID); `56.75%` / `29.71%` (Beam 10) | Single seed; closed 51-word GRID grammar; 10/150 `s8` exclusions + 1 short clip; Auto-AVSR blocked at HTTP `text/html` gate |
| **2** | **Photo Geolocation** (`src/geolocation/`) | **Built + 1B + 2A** | Frozen OpenCLIP (`ViT-B/32` fast default; `ViT-L/14` + **Geodesic `tau=75 km` GeoMLP** high-acc) → 1,000 spherical cells → Top-5 spherical avg | OSV-5M (50k train / 5k disjoint cal / 5k test, ~1% of full corpus) | **`B/32` Hard CE:** `37.43%` / `1,975.92` / `1,690.29 km` *(Cal. ECE `2.61%`)*<br/>**`L/14` Hard CE:** `45.81%` / `2,410.93` / `988.73 km`<br/>**2A Geodesic `tau=75`:** **`48.69%` / `2,562.28` / `816.51 km`**<br/>*2A GPS-RFF:* `44.64%` / `2,369.45` / `1,030.11 km` | Geodesic country ECE rises to **`14.23%`** (needs separate country calibration); `L/14` CPU encode is ~12.07× slower (`1,942.3 ms` vs `160.9 ms` p50) |
| **3** | **Police Sketch to Suspect Photo** | Roadmap | Dual `InceptionResnetV1` (VGGFace2) + InfoNCE loss | CUFS (188 CUHK + AR/XM2VTS) | Planned (`Rank-1/5/10` with distractor gallery) | Small galleries inflate Rank-1 without distractors |
| **4** | **Hidden Data Detection (Steganalysis)** | Roadmap | 4-class CNN: `EfficientNet-B0` (`Cover`, `J-MiPOD`, `J-UNIWARD`, `UERD`) | ALASKA2 (75k clean × 3 stego JPEGs) | Planned (`1 - P(clean)` AUC overall & per JPEG quality) | No resizing or JPEG re-saving allowed |
| **5** | **Bullet Casing Matching** | Roadmap | 3D X3P scan cleaning + rotation-correlation baseline + Siamese `ResNet-18` contrastive | NIST NRBTD (3D cartridge scans) | Planned (ROC AUC on unseen guns) | Few real firearms risk overfitting |

---

## Part I — Foundations of Forensic Machine Learning

### 1. Why Forensic ML Requires Stricter Standards

Standard benchmark ML rewards maximizing a single score on a random split. In forensic settings, a model that memorizes background cues, camera sensors, or a person's face can score impressively in development while failing on new subjects. Every project in this suite follows three Golden Rules:

1. **Split by entity, never by sample.** Keep all recordings of one speaker, near-duplicate street views (`≥ 1 km` separation in OSV-5M, plus disjoint `train/01.zip` calibration), all crops of one person, cover/stego variants of one photo, and all scans from one firearm strictly on one side of the split.
2. **Start with a small subset first.** Raw forensic datasets span tens to hundreds of GB (GRID ≈ 16 GB; OSV-5M ≈ 259 GB). Validate ingestion, hashing, training, and evaluation on compact subsets before scaling compute.
3. **Respect licenses and present matches as leads.** Share code, architectures, and aggregate metrics rather than redistributed raw archives. Outputs are reasons for expert review—**never standalone proof**.

#### 1.1 Data Leakage Taxonomy Across the Five-Project Suite

| Project | Entity Unit | Random-Split Failure Mode | Required Leakage-Free Split |
| :--- | :--- | :--- | :--- |
| **1. Lip Reading** | Speaker (`s1`–`s34`) | Model memorizes face/mouth shape instead of lip motion | Speaker-disjoint (3/10/16-spk train, `s2` dev, `s7/s8` frozen test) |
| **2. Photo Geolocation** | Location (`≥ 1 km`) | Same intersection appears in train & test | Geographic separation + disjoint calibration shard (`train/01.zip`) |
| **3. Sketch → Photo** | Person identity | Same face leaks across train & gallery | Person-disjoint split + large distractor gallery |
| **4. Steganalysis** | Base image ID | Cover and stego versions split across folds | Image-ID-disjoint (all 4 variants stay together) |
| **5. Bullet Casing** | Firearm / gun ID | Multiple fires from same gun leak | Gun-disjoint pairs; report consecutive manufacture separately |

```mermaid
flowchart TD
    R["Three Golden Rules of Forensic ML<br/>1. Entity-disjoint splits · 2. Subset-first · 3. Leads, not proof"]
    R --> P1["Project 1 (Built + 1A + 2B): Lip Reading<br/>GRID · CTC · MS-TCN 16-spk · GRID Viterbi"]
    R --> P2["Project 2 (Built + 1B + 2A): Photo Geolocation<br/>OSV-5M · Cal./Abstain · ViT-L/14 Geodesic τ=75"]
    R --> P3["Project 3 (Roadmap): Sketch → Photo<br/>CUFS · Person-disjoint · InfoNCE"]
    R --> P4["Project 4 (Roadmap): Steganalysis<br/>ALASKA2 · Image-ID split · EfficientNet"]
    R --> P5["Project 5 (Roadmap): Bullet Casing<br/>NIST NRBTD · Gun-disjoint · Siamese"]
```

#### 1.2 Conceptual Reliability Lens (Summary-Based Context)

> **Source Caveat:** Summarized from an attached 1-page reading brief (arXiv IDs pending independent verification); conceptual framing only, not benchmark evidence:
- **Memorization vs. Generalization (`arXiv:2505.24832`):** Models memorize training examples up to finite capacity before generalizing — visible in Project 2 Exp 1 (`Train Loss` dropping to `0.2955` on 15k) and Project 1's 8-clip overfit test.
- **Harmful Overthinking (`arXiv:2606.02835`):** Extra tuning/reasoning after reaching a solid answer degrades reliability — hence locking `tau` on `cal`, locking masks/models on `s2`, and never tuning on `test/00.zip` or `s7/s8`.
- **Commit vs. Abstain (`arXiv:2609.32964`):** Track 1B implements entropy-based abstention (`norm_entropy_conf >= 0.410335`) for `ViT-B/32`, while Track 2A highlights that **geodesic target smoothing improves accuracy but raises country ECE to `14.23%`**—proving calibration must be re-validated whenever the loss objective changes.

---

## Part II — Project 1: Visual-Only Lip Reading on GRID (Tracks 1A & 2B)

### 2. Problem Formulation & Architecture Evolution

Visual-only sentence-level lip reading maps grayscale mouth crops $\mathbf{X} \in \mathbb{R}^{T \times 50 \times 100}$ (~75 frames at 25 fps) to characters over 27 tokens (`" "` + `a`–`z`) plus CTC blank (`index 0`, 28 classes). Landmarks `61` and `291` from MediaPipe `FaceLandmarker` (`float16/1`) crop the mouth with a `1.6×` horizontal margin (min 40 px) and `2:1` aspect ratio, resized to `100×50` grayscale and scaled to `[-1, 1]`. Speaker `s21` has missing video and is never used.

```mermaid
flowchart LR
    A["GRID Speaker Archive<br/>(Colab temp storage)"] --> B["MediaPipe 100×50 Grayscale<br/>(Delete raw video immediately)"]
    B --> C["3D CNN Front-End<br/>(Track 2B: Frozen FP16 cache)"]
    C --> D["2-Layer BiLSTM (512-D)<br/>+ Time Masking (short: 1–4 f)"]
    D --> E["Track 2B: MS-TCN Residual<br/>(3 blocks: k=3,5,7; d=1,2,4)"]
    E --> F["Linear(512→28) + log_softmax<br/>CTC Loss (FP32)"]
    F --> G["Decoders:<br/>Greedy · Beam (w=10) · 6-Slot GRID Viterbi"]
```

![Project 1 Mouth-Crop Verification](../reports/lip_reading/figures/mouth_crop_check.png)
*Figure 1: Sample mouth-region crop verification from MediaPipe FaceLandmarker (`100×50` grayscale).*

- **Baseline & Track 1A:** Two `Conv3d` blocks (`1→32→64`, kernel `(3,5,5)`, `MaxPool3d((1,2,2))` preserving temporal length $T$) → `AdaptiveAvgPool3d((None, 4, 8))` → `(B, T, 2048)` → 2-layer BiLSTM (`256/dir → 512`) → `Linear(512→28)`. Track 1A scaled from 3 speakers (`450` clips) to 10 speakers (`1,500` clips with clip-level augmentation) and introduced the **6-slot GRID finite-state Viterbi decoder** (`grid_decoder.py`, 64,000 legal commands using the published GRID vocabulary).
- **Track 2B Research-Driven Temporal Upgrades:** Inspired by **Ma et al. (2022)** (*Training Strategies for Improved Lip-reading*, time masking) and **Ma et al. (ICASSP 2020)** (*Lipreading Using Temporal Convolutional Networks*, MS-TCN), Track 2B freezes the Track 1A 3D CNN, caches its `(T, 2048)` FP16 features, and adds:
  1. **Controlled Time-Masking Ablation:** `none` (0), `short` (1–4 contiguous frames, `p=0.5`), and `long` (4–12 frames, `p=0.5`, capped at half the clip).
  2. **Zero-Initialized MS-TCN Residual:** Projects `512 → 192`, passes through 3 parallel multi-scale `Conv1d` blocks (`kernels = 3, 5, 7`, `dilations = 1, 2, 4`, `LayerNorm`, `Dropout 0.15`), and projects `192 → 512` with **zero-initialized final weights/bias** so the model starts identical to the BiLSTM checkpoint.
  3. **Speaker-Diversity Scaling (Fixed Update Budget):** Expands from 10 training speakers (`144` clips/speaker/epoch) to **16 speakers** (adding `s14–s19`, `90` clips/speaker/epoch), holding **`1,440` clips and `45` optimizer updates per epoch** strictly equal (`18` epochs, `batch=32`, `AdamW lr=3e-4, wd=1e-4`).

### 3. Complete Read Lips Progression & Track 2B Ablation Results

#### 3.1 Track 2B `s2` Development Selection (Locked Before `s7/s8` Test)

| Development Variant | Speakers | Selected Epoch | `s2` Greedy WER ↓ | `s2` Greedy CER ↓ | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `lstm_none` | 10 | 14 | 75.00% | 43.22% | No-mask control |
| `lstm_short` | 10 | 11 | **75.83%** | 43.59% | Selected mask (`short`: 1–4 frames) |
| `lstm_long` | 10 | 12 | 76.67% | 43.50% | Excluded mask candidate |
| `mstcn_10` | 10 | 11 | 68.33% | 40.75% | MS-TCN at 10 speakers |
| **`mstcn_16`** *(finalist)* | **16** | **15** | **68.17%** | **38.77%** | **Selected on `s2` (WER → CER → epoch)** |

#### 3.2 Full Multi-Stage Frozen Test Ablation (`s7` + `s8`, `n = 200`, CPU)

All evaluations match the exact frozen SHA-256 fingerprint (`70960e22...453ed`). `s7` had `0/150` preprocessing exclusions; `s8` had `10/150` exclusions (`140` usable, first `100` selected), with `1` selected clip padded via frame repetition inside `grid_decode_short_clips` (`MIN_GRID_FRAMES = 20`).

| Stage / Model | Speakers | Greedy WER / CER | Beam 10 WER / CER | **GRID Viterbi WER / CER** | Δ Grammar WER vs. 3-spk Greedy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline (450 clips) | 3 | 91.83% / 56.75% | 90.67% / 55.80% | 70.42% / 52.84% | −21.41 pp |
| Track 1A (1,500 aug clips) | 10 | 80.83% / 43.73% | 79.67% / 43.65% | 63.00% / 43.51% | −28.83 pp |
| Track 2B `lstm_none` | 10 | 62.92% / 34.51% | 62.58% / 34.43% | 53.67% / 34.71% | −38.16 pp |
| Track 2B `lstm_short` | 10 | 64.92% / 34.73% | 64.75% / 34.55% | 54.42% / 35.26% | −37.41 pp *(+0.75 pp worse vs no-mask)* |
| Track 2B `mstcn_10` | 10 | 59.75% / 33.20% | 59.75% / 33.12% | 53.25% / 33.99% | −38.58 pp |
| **Track 2B `mstcn_16` *(released)*** | **16** | **56.83% / 29.83%** | **56.75% / 29.71%** | **49.08% / 30.21%** | **−42.75 pp** |

*Per-speaker `mstcn_16` final scores:* `s7` = **48.67% WER / 30.11% CER** (GRID), `56.50% / 29.91%` (Beam 10); `s8` = **49.50% WER / 30.31% CER** (GRID), `57.00% / 29.50%` (Beam 10).

- **Honest time-masking finding:** On frozen 3D-CNN features with the BiLSTM head, **`short` time masking (`54.42%` GRID WER) slightly underperformed the `no-mask` control (`53.67%`)** on held-out `s7/s8`. Adding the MS-TCN residual recovered that gap (`53.25%`), and expanding from 10 to 16 speakers at identical update count cut another **−4.17 pp** (`53.25% → 49.08%`).
- **Auto-AVSR Feasibility Probe (Blocked Access Gate):** Following **Ma et al. (ICASSP 2023)** (*Auto-AVSR*), Colab ran one public ranged request to the visual-only LRS3 checkpoint link listed in the official model zoo. The request returned **HTTP 200 with `Content-Type: text/html`** (no checkpoint attachment), and the runtime lacked `pytorch_lightning` and `av`. Per our stop-on-gate discipline, the transfer branch stopped cleanly without inventing VRAM or WER estimates.

![Project 1 CTC Training Loss Curves](../reports/lip_reading/figures/fig1_ctc_loss_curves.png)
*Figure 2: Baseline CTC training loss over 25 epochs (2,825 updates) from `dev_3spk_450_greedy.json` and `dev_5spk_450_greedy.json`.*

![Project 1 CER and WER Comparison](../reports/lip_reading/figures/fig2_cer_wer_comparison.png)
*Figure 3: Baseline development (`s2`) and frozen final test (`s7`, `s8`, pooled `n=200`) CER/WER before Tracks 1A and 2B.*

---

## Part III — Project 2: Photo Geolocation on OSV-5M (Tracks 1B & 2A)

### 4. Problem Formulation & Research-Driven Objectives

Direct `(lat, lon)` regression fails due to multimodal averaging (forests across continents average into the ocean) and longitude wrap-around at `±180°`. We classify images into **`K = 1,000` spherical geo-cells** on the unit sphere using frozen **OpenCLIP** features (`512-D` `ViT-B/32` or `768-D` `ViT-L/14`), a `GeoMLP` head, and **Top-5 spherical averaging within 500 km** of top-1.

Track 2A implements two paper-grounded training objectives on the exact same frozen `ViT-L/14` (`laion2b_s32b_b82k`) features, cells, and `50k / 5k cal / 5k test` splits (`0` pairwise ID overlap, dataset revision `cff33609b56b54d8743b7ee7a416eb8433e9a681`):
1. **PIGEON-Inspired Geodesic-Smoothed Cell Targets** (**Haas et al., CVPR 2024**): Replaces hard labels (uniform label smoothing `0.05`) with distance-aware soft targets proportional to $\exp(-d_{\text{sphere}} / \tau)$, rewarding geographically near misses near cell boundaries.
2. **GeoCLIP-Inspired GPS-RFF Contrastive Head** (**Vivanco Cepeda et al., NeurIPS 2023**): Encodes continuous unit-sphere `(x, y, z)` coordinates using **3 random Fourier feature (RFF) banks** (`scales = [1, 4, 16]`, `64` frequencies each, sine + cosine → `128→256→128` MLPs summed & L2-normalized), aligning them with projected image embeddings (`768→512→128`) via symmetric contrastive loss (`temperature = 0.07`, treating images within `10 m` as additional positives).

### 5. Complete Multi-Stage Photo Geolocation Ablation (3 Paired Seeds: 42, 43, 44)

#### 5.1 Track 2A Calibration `tau` Selection (Locked Before Test Evaluation)

| Smoothing Scale `tau` (km) | Mean Calibration Geoscore (seeds 42, 43, 44) | Selection |
| :---: | :---: | :--- |
| **`75 km`** | **`3,778.65`** | **Locked (`chosen_tau_km = 75`)** |
| `150 km` | `3,731.77` | Not evaluated on test |
| `300 km` | `3,692.25` | Not evaluated on test |

#### 5.2 Held-Out Test Progression (`OSV-5M`, `n = 5,000`, 3-Seed Mean)

| Stage / Model | Loss / Head | Country Acc (%) ↑ | Geoscore (/5000) ↑ | Median km ↓ | Mean km ↓ | Cal. ECE (Cell / Country) | CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ViT-B/32`** *(Track 1B fast default)* | Hard CE (LS 0.05) | 37.43% | 1,975.92 | 1,690.29 | 4,085.29 | `7.63%` / **`2.61%`** *(shipped)* | `160.9 ms` enc p50 |
| **`ViT-L/14`** *(Track 1B baseline)* | Hard CE (LS 0.05) | 45.81% | 2,410.93 | 988.73 | 3,074.53 | `9.65%` / `2.40%` *(s42 replay)* | `1,942.3 ms` enc / `0.517 ms` head |
| **Track 2A Geodesic (`tau=75 km`)** | **PIGEON Soft CE** | **48.69%** *(+2.89 pp)* | **2,562.28** *(+151.35)* | **816.51** *(−172.22)* | **2,778.58** *(−295.95)* | `9.91%` / **`14.23%`** | `0.509 ms` head |
| **Track 2A GPS-RFF** | **GeoCLIP Contrastive** | 44.64% *(−1.17 pp)* | 2,369.45 *(−41.47)* | 1,030.11 *(+41.38)* | 3,023.41 *(−51.12)* | `8.88%` / `3.49%` | **`0.300 ms`** head |

*Track 1B Selective Prediction (`ViT-B/32`, frozen `norm_entropy_conf >= 0.410335`, target 60% on cal):* Realized **47.76%** coverage on test → **`51.13%`** selective country accuracy (**+13.73 pp** vs `37.40%`), **`2,569.5`** Geoscore, **`795.4 km`** median error (abstained 52.24%: `24.85%` acc, `3,399.0 km`).

- **Why Geodesic Soft Labels Beat GPS-RFF Contrastive on the 50k Subset:**
  - `tau = 75 km` acts as a clean drop-in upgrade to the classification head: adjacent cells across boundaries share smooth gradient credit, boosting **all 3 release metrics on every single seed** (`s42/s43/s44`: Geoscore `+147.13 / +157.66 / +149.27`, Country Acc `+2.76 / +2.98 / +2.92 pp`).
  - Conversely, **GPS-RFF contrastive learning** with batch size `512` over only `50k` images (without a memory bank or massive negative queue) slightly trailed Hard CE on Geoscore and median distance—even though it achieved a faster scoring head (`0.300 ms`) and lower mean distance (`−51.12 km`).
- **Honest Calibration Trade-Off (Critical Caveat):** Soft geodesic targets improved accuracy dramatically but pushed **calibrated country ECE up to `14.23%`** (vs `2.40%` on baseline seed 42). Because scalar temperature (`T ≈ 0.957`) was fitted for *cell NLL* rather than aggregated *country probability*, cross-border target mass distorted country confidence. Re-calibrating country probabilities separately is required before trusting confidence badges on `geo_vitl14_geodesic.pt`.

![Project 2 Training Loss Curve](../reports/geolocation/figures/fig1_training_loss.png)
*Figure 4: Early `ViT-B/32` training loss comparison (Exp 1 overfitting on 15k vs. regularized 50k training).*

![Project 2 Top 10 Directional Country Confusions](../reports/geolocation/figures/fig3_country_confusions_top10.png)
*Figure 5: Top 10 directional country confusions on the recovered `ViT-B/32` checkpoint (`country-confusions.json`, `n=5,000`).*

---

## Part IV — Production Design, Commands & Real Troubleshooting Logs

### 6. Dual-Model / Upgraded Deployment Strategy

- **Fast Default (`ViT-B/32 + Temperature Calibration & Abstention`):** `605.1 MB` encoder, **`160.9 ms` p50** CPU latency, **`2.61%` country ECE**, honest `Low Confidence / Abstain` warnings.
- **High-Accuracy Option (`ViT-L/14` lazy-loaded + `geo_vitl14_geodesic.pt`):** On-demand loading only when selected (`1,710.6 MB` encoder, `1,942.3 ms` p50 CPU), lifting Geoscore from **`1,975.92 → 2,562.28`** and cutting median error by **`873.78 km`** vs `ViT-B/32` (flagging the `14.23%` country ECE caveat).
- **Read Lips Upgraded Checkpoint (`lip_track2b.pt`):** `28.91 MB`, 16-speaker `MS-TCN` residual, lowering GRID Viterbi WER from **`90.67%` (baseline beam) → `63.00%` (1A) → `49.08%` (2B)**.

### 7. Reproducible Commands (Local & Ephemeral Colab T4)

```powershell
# Local verification, tests & Command Center
Get-FileHash artifacts/geolocation/geo_vitl14_geodesic.pt -Algorithm SHA256
Get-FileHash artifacts/lip_reading/lip_track2b.pt -Algorithm SHA256
pytest
powershell -ExecutionPolicy Bypass -File scripts/start_web.ps1
colab sessions   # confirm zero lingering runtimes
```

```bash
# Track 2A on Colab T4 (reuses L/14-only cache inside /content; deletes raw zips immediately)
GEO_WORK=/content GEO_L14_FEATURES_ONLY=1 python -m geolocation.backbone_ablation_colab
python -m geolocation.research_upgrades_colab --work-dir /content

# Track 2B on Colab T4 (two restartable phases)
python -m pip install mediapipe==1.5.0 opencv-python-headless==5.1.0.95 jiwer==4.0.0
python -m src.lip_reading.research_upgrades_colab prepare --work-dir /content
python -m src.lip_reading.research_upgrades_colab train --work-dir /content
```

### 8. Engineering Troubleshooting Log (Tracks 1A, 1B, 2A & 2B)

| Track | Real Problem Encountered | Root Cause & Verified Fix |
| :---: | :--- | :--- |
| **1A** | Windows path lost backslashes via WSL | Pass absolute mounted paths directly to Bash; redirect logs from PowerShell. |
| **1A** | First T4 run rejected frozen `s8` clip | Applied training CTC-capacity check to test data; filtered training only + padded `< 20` frames in `grid_decode_short_clips`. |
| **1B** | Foreground Colab job lost stdout / guard saw workers | Relaunched detached (`python -u`) with log file; filtered PID guard strictly to parent Python process. |
| **2A** | Terminated Track 1B VM lost cached embeddings | Added `GEO_L14_FEATURES_ONLY=1` mode to rebuild only `ViT-L/14` cache (`647s` train / `73s` test / `68s` cal) and verified all ordered ID SHA-256 hashes + seed-42 replay. |
| **2B** | Local `.venv` lacked `jiwer` and `pip` | Installed pinned dependency via `uv pip install --python .venv/Scripts/python.exe jiwer==4.0.0`. |
| **2B** | T4 smoke test rejected direct slice of encoder cache | Cache was built under `torch.inference_mode()` (immutable tensors); switched `cache_features()` to `@torch.no_grad()` so head backward passes work cleanly. |
| **2B** | FFmpeg MPEG warnings on `s11` and `s19` | Logged motion-vector/AC texture warnings; both speakers still yielded `200` valid cropped candidates and met quota. |
| **2B** | Auto-AVSR transfer download failed | Ranged request returned HTTP 200 `text/html` (no checkpoint attachment) and lacked `pytorch_lightning`/`av`; halted branch cleanly at feasibility gate. |

---

## Part V — Beginner-Friendly Code Walkthrough

### 9. Reading the Actual Implementation Step by Step

#### 9.1 Geodesic-Smoothed Soft Labels (`src/geolocation/research_upgrades_colab.py`)
```python
def geodesic_targets(xyz, centers, tau):
    # Chord dot-product on a unit sphere gives exact great-circle distance (km)
    dots = (xyz @ centers.T).clamp(-1, 1)
    distance = 2 * 6371.0 * ((1 - dots) / 2).sqrt().asin()
    return (-distance / tau).softmax(dim=1)
```
- **Why this works:** Instead of a one-hot target `[0, 0, 1, 0, ...]`, every cell gets probability proportional to `exp(-km / tau)`. With **`tau = 75 km`**, neighboring cells near a border share meaningful gradient credit while distant continents still get ~0.

#### 9.2 GPS-RFF Location Encoder & Contrastive Loss (`src/geolocation/research_upgrades_colab.py`)
- **`GPSContrastive`:** Stores 3 fixed Gaussian frequency banks (`scales = [1.0, 4.0, 16.0]`, `64` frequencies each). `encode_location(xyz)` computes `2π * xyz @ freq`, concatenates `cos` and `sin` (`128-D`), passes each scale through its own MLP (`128→256→128`), sums them, and L2-normalizes. Low scales (`1`) capture continent-wide patterns; high scales (`16`) capture city-level detail.
- **`contrastive_loss(head, x, xyz)`:** Computes image-to-GPS similarity matrix `/ 0.07`. Pairs within **`10 meters`** (`0.01 / 6371.0` radians) are marked positive so near-duplicate street photos never fight each other as false negatives.

#### 9.3 MS-TCN Multi-Scale Dilated Temporal Convolutions (`src/lip_reading/research_upgrades_colab.py`)
```python
class MultiScaleBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(192, 64, kernel, dilation=dilation, padding=dilation * (kernel // 2))
            for kernel in (3, 5, 7)
        ])
        self.norm = nn.LayerNorm(192)
        self.dropout = nn.Dropout(0.15)
```
- **Why parallel kernels + dilation?** Kernel `3` sees quick consonant closures; kernel `7` with `dilation = 4` spans much wider sentence context across the 6-word GRID command. Concatenating `(64 + 64 + 64 = 192)` preserves time length `T` for CTC.
- **Zero-initialized residual trick:** `TemporalReader` initializes the final `Linear(192→512)` weights and bias to **0**, guaranteeing `hidden + temporal(hidden) == hidden` at epoch 0 so training never shocks the pretrained BiLSTM!

---

## Appendix A — Verified SHA-256 Artifact Manifest

| Artifact | SHA-256 Digest | Size / Role |
| :--- | :--- | :--- |
| `lip_3spk_450.pt` (baseline) | `0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732` | 25,889,845 B — Baseline Project 1 |
| `lip_multispeaker_aug.pt` (1A) | `2814121d8dfdc2facd417b9ff8c8da9555207cdb4117f97504fce37be18409c2` | 25,890,075 B — Track 1A 10-spk+aug |
| **`lip_track2b.pt` (2B released)** | **`9087a0b26fe767344f32da533d07c5b7f41d3a229cc166a77724b4b86afc648a`** | **28,908,045 B — MS-TCN 16-spk** |
| `geo_mlp_50k.pt` (`B/32` default) | `0d15fc4b3ff2538ce035c370fd03404e1fa07d2527ef9b9131f4d3bb1532b744` | 6,221,637 B — Fast default head |
| `geo_cells_1000.npz` | `6e1a04350515aa247524c9da0d6c8eb996d756b6afc0bcd5b03a66d86f5906d6` | 49,008 B — Paired spherical centroids |
| `geo_mlp_vitl14.pt` (1B) | `d08f7aafe4400a4d3cdba8bae5c64067730b947467da8bdf439281ba4bf0d271` | 7,270,318 B — Seed-42 Hard CE L/14 |
| **`geo_vitl14_geodesic.pt` (2A released)** | **`7b6c1565b498017cde1d81def7f7fb462b5381986d26f21d2767022434efefd1`** | **7,270,269 B — Seed-42 Geodesic `tau=75`** |

---

## Master References

*Verification tags: `[Verified]` = checked against publisher/arXiv/official repos; `[Summary Brief]` = attached 1-page reading brief; `[Guide]` = `Forensic_ML_Project_Guides.pdf`.*

1. **`[Verified]`** Haas, L., Alberti, S., & Skreta, M. (2024). *PIGEON: Predicting Image Geolocations*. **CVPR 2024**, pp. 12893–12902. https://arxiv.org/abs/2307.05845
2. **`[Verified]`** Vivanco Cepeda, V., Nayak, G. K., & Shah, M. (2023). *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization*. **NeurIPS 2023**. https://arxiv.org/abs/2309.16020
3. **`[Verified]`** Astruc, G., et al. (2024). *OpenStreetView-5M: The Many Roads to Global Visual Geolocation*. **CVPR 2024**. https://arxiv.org/abs/2404.18873
4. **`[Verified]`** Ma, P., Wang, Y., Shen, J., Petridis, S., & Pantic, M. (2020). *Lipreading Using Temporal Convolutional Networks* (MS-TCN). **ICASSP 2020**. https://arxiv.org/abs/2001.08702
5. **`[Verified]`** Ma, P., Wang, Y., Petridis, S., Shen, J., & Pantic, M. (2022). *Training Strategies for Improved Lip-reading* (Time Masking). https://arxiv.org/abs/2209.01383
6. **`[Verified]`** Ma, P., Haliassos, A., Fernandez-Lopez, A., Chen, H., Petridis, S., & Pantic, M. (2023). *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*. **ICASSP 2023**. https://arxiv.org/abs/2303.14307
7. **`[Verified]`** Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006a/b). *The GRID Audio-Visual Speech Corpus*. JASA 120(5), 2421–2424 & Zenodo. https://doi.org/10.5281/zenodo.3625687
8. **`[Verified]`** Graves, A., et al. (2006). *Connectionist Temporal Classification*. ICML ’06, 369–376; Le Cornu, T. (2017). GRID 6-slot vocabulary reference (p. 111).
9. **`[Verified]`** Assael, Y. M., et al. (2016). *LipNet*. arXiv:1611.01599; Radford, A., et al. (2021). *CLIP*. ICML; Cherti, M., et al. (2023). *OpenCLIP scaling laws*. CVPR.
10. **`[Guide]`** CUFS; ALASKA2 Image Steganalysis; NIST NRBTD.
11. **`[Summary Brief]`** *Thinking Past the Answer* (arXiv:2606.02835) · *How Much Do Language Models Memorize?* (arXiv:2505.24832) · *The Commit-Abstain Circuit* (arXiv:2609.32964).
