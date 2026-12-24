# Visual-Only Lip Reading on a Controlled GRID Subset: Frozen Evaluation, Decoder Selection, and Speaker-Budget Tradeoffs

*Portfolio Technical Manuscript — Draft for User Review (Unpublished; Not Submitted for Peer Review)*

- **Project**: Forensic ML Internship Portfolio — Project 2 (`src/lip_reading/`)
- **Author / Affiliation**: Unspecified (not sourced in project records)
- **Dataset**: The Grid Audio-Visual Speech Corpus (selected speakers accessed remotely on Google Colab; no raw archive stored locally)
- **Primary Evidence**: [`train_eval.py`](../src/lip_reading/train_eval.py), [`lip-reading-notes.md`](lip-reading-notes.md), [`references-lip-reading.md`](references-lip-reading.md), and saved metrics JSON under `reports/lip_reading/metrics/`

---

## Abstract

Visual-only sentence-level lip reading attempts to recover spoken text solely from lip movements without audio. This portfolio manuscript documents a compact, reproducible pilot built on selected speakers from the Grid Audio-Visual Speech Corpus (GRID) using a MediaPipe Face Landmarker mouth-cropping pipeline, a 3D convolutional and bidirectional LSTM sequence model, and Connectionist Temporal Classification (CTC) loss. Development splits used disjoint validation clips from training speaker `s1` and a training-excluded development speaker `s2` for model and decoder selection, while speakers `s7` and `s8` were reserved strictly as speaker-disjoint final test speakers for a single frozen evaluation. Under a 450-clip training budget (25 epochs, batch size 4, 2,825 optimizer updates, seed 42), expanding from 90 to 450 clips across three speakers (`s1`, `s3`, `s4`) reduced `s2` greedy word error rate (WER) from 100.00% (chat-derived record) to 92.67%, though this change confounded training-data volume with optimizer-update count (575 vs. 2,825 updates). Redistributing the fixed 450-clip budget from three speakers (150 clips each) to five speakers (`s1`, `s3`, `s4`, `s5`, `s6`; 90 clips each) lowered `s2` character error rate (CER) from 59.98% to 52.73% but increased WER from 92.67% to 95.00%. Applying unconstrained CTC prefix beam search (width 10, no language model) to the three-speaker checkpoint achieved the lowest `s2` development WER (92.17%, CER 59.21%) and was frozen before final testing. On 200 eligible clips from previously unseen GRID speakers `s7` and `s8` (100 clips per speaker), the frozen model achieved a **pooled WER of 90.67%** (primary metric), **pooled CER of 55.80%**, and **zero empty predictions** (per-speaker WER/CER: 89.67%/57.07% on `s7`, 91.67%/54.53% on `s8`), with 10 of 150 `s8` candidate clips excluded during preprocessing. Because all training runs used a single random seed and final inference covers eligible clips from only two controlled-setting GRID speakers, results are reported strictly as descriptive, project-specific evidence rather than a comparable benchmark or deployable forensic tool.

---

## 1. Introduction

Automated visual speech recognition (lip reading) aims to transcribe spoken utterances from silent video frames. Unlike acoustic speech recognition, visual-only systems must distinguish visually confusable phonemes (visemes) from low-resolution lip geometry alone, making both data diversity and evaluation hygiene critical. In small-scale academic and internship projects, uncontrolled random splits across clips from the same speaker can severely overstate generalization, and repeated tuning on test speakers invalidates final error estimates.

This manuscript documents Project 2 of the Forensic ML Internship Portfolio. Its goal is to construct an end-to-end, reproducible visual-only lip-reading pipeline executed on Google Colab under strict local storage constraints (zero raw dataset files stored locally), evaluate development design choices cleanly on a held-out development speaker (`s2`), freeze the selected checkpoint and decoder via cryptographic checksum verification, and report an unbiased single-pass evaluation on two previously untouched GRID speakers (`s7` and `s8`).

Rather than claiming competitive accuracy against full-scale lip-reading systems, this report emphasizes methodological transparency: separating development results from final evaluation, surfacing an optimizer-update confound in early scaling comparisons, documenting a CER-versus-WER tradeoff under a fixed 450-clip budget, recording preprocessing exclusions, and providing exact hashes and commands for reproduction.

---

## 2. Related Work

**GRID Corpus.** Cooke et al. (2006a, 2006b) introduced the Grid Audio-Visual Speech Corpus for speech perception and automatic speech recognition research, comprising audio and video recordings of 1,000 fixed-grammar sentences spoken by each of 34 talkers, accompanied by word-level transcriptions and alignment files. In this work, GRID serves purely as a controlled, remote source for selected speaker subsets processed inside temporary Colab storage; the full archive was neither downloaded locally nor redistributed.

**Connectionist Temporal Classification (CTC).** Graves et al. (2006) formulated CTC to train recurrent sequence-labeling networks without frame-level target alignments by marginalizing over all valid frame-to-label alignments containing an explicit blank symbol. Our training objective and framewise collapse rule follow this framework directly.

**End-to-End Sentence-Level Lip Reading.** Assael et al. (2016) introduced LipNet, combining spatiotemporal convolutions, recurrent sequence modeling, and CTC loss for end-to-end sentence-level lip reading on GRID. While our architecture shares the broad high-level family (3D CNN front-end, bidirectional recurrent layers, CTC output), our implementation is a substantially smaller portfolio pipeline trained on 450 clips from three speakers with different preprocessing, splits, decoder configuration, and evaluation metrics. Consequently, published LipNet results provide historical context only and are **not directly numerically comparable** to the metrics reported here.

**Facial Landmark Detection.** For mouth-region localization, our preprocessing uses Google MediaPipe's `FaceLandmarker` task (`mediapipe.tasks.python.vision.FaceLandmarker`) initialized with the versioned `float16/1` `face_landmarker.task` bundle, using landmarks 61 and 291 to bracket mouth corners. The MediaPipe Face Mesh V2 model card serves as technical background for facial surface landmarks. MediaPipe performs face and landmark detection only; it does not perform lip reading, and our script does not use the legacy `FaceMesh` API.

**CTC Prefix Beam Search.** Graves (2012, Chapter 7, §7.4) describes CTC prefix search, which aggregates probabilities over alignment paths sharing identical label prefixes using beam pruning. Graves (2014, Section 5, Algorithm 1) extends CTC beam search and discusses dictionary and language-model constraints. Following this algorithmic family, our script implements a compact, unconstrained prefix beam decoder tracking separate blank and nonblank ending probabilities in log space with beam width 10 and **no dictionary or language model**.

---

## 3. Methods

All preprocessing, training, decoding, and evaluation routines reside in a single script: [`src/lip_reading/train_eval.py`](../src/lip_reading/train_eval.py). Line references below correspond to the audited version of that script.

### 3.1 Video Ingestion and Mouth-Region Preprocessing

OpenCV (`cv2.VideoCapture`) reads video frames without audio. MediaPipe `FaceLandmarker` (`num_faces=1`, lines 98–104) downloads the official `face_landmarker.task` asset (`float16/1`) on Colab and detects facial landmarks every fifth input frame (`DETECT_EVERY = 5`, line 41), plus on every frame until an initial bounding box is acquired (lines 118–146). Between detections or after missed detections following initial acquisition, the previous bounding box is reused.

Given normalized corner landmarks 61 and 291 scaled to pixel coordinates `(x₁, y₁)` and `(x₂, y₂)`, the crop centers on their midpoint `(cx, cy)` with:

- Width: `bw = max(int(|x₂ − x₁| × 1.6), 40)` pixels
- Height: `bh = bw // 2` pixels
- Clipped to image boundaries `[0, w]` and `[0, h]`

Each valid crop is converted to grayscale and resized to **100 × 50 pixels** (`OUT_W = 100`, `OUT_H = 50`). A candidate clip is retained only if a matching `.align` transcription file exists and at least **10 usable mouth frames** are extracted (lines 157–166). Reference transcripts are parsed from GRID `.align` files by lowercasing words and removing silence markers (`sil` and `sp`, lines 107–115). Training targets encode characters from the 27-character vocabulary `" abcdefghijklmnopqrstuvwxyz"`, reserving **index 0 for the CTC blank token** (total 28 output classes, lines 43–44). Raw speaker videos and archives are deleted immediately after extraction inside Colab's temporary `/content/grid_raw` directory (lines 85–93, 165, 171–172).

Within the dataset loader (`LipDataset`, lines 215–224), grayscale pixel intensities `[0, 255]` are scaled to `[−1, 1]` via `(x / 255.0 − 0.5) / 0.5`. Variable-length sequences are zero-padded within each batch to the longest sequence (`collate_fn`, lines 227–238), while original frame lengths (`x_lens`) and target lengths (`y_lens`) are preserved for both CTC loss and decoding.

### 3.2 Model Architecture

The implemented network (`LipReader`, lines 242–255) takes tensor input `(B, 1, T, 50, 100)` and emits log-probabilities `(B, T, 28)`:

1. **Spatiotemporal Front-End (3D CNN):**
   - `Conv3d(1 → 32, kernel=(3, 5, 5), padding=(1, 2, 2))` → `BatchNorm3d(32)` → `ReLU` → `MaxPool3d((1, 2, 2))`
   - `Conv3d(32 → 64, kernel=(3, 5, 5), padding=(1, 2, 2))` → `BatchNorm3d(64)` → `ReLU` → `MaxPool3d((1, 2, 2))`
   - `AdaptiveAvgPool3d((None, 4, 8))` — preserves full temporal resolution `T` while producing `64 × 4 × 8 = 2,048` features per frame.
2. **Sequence Encoder:**
   - 2-layer bidirectional LSTM (`input_size=2,048`, `hidden_size=256` per direction, `dropout=0.3` between layers, `batch_first=True`), yielding 512 features per timestep.
3. **Output Projection:**
   - `Linear(512 → 28)` followed by `log_softmax(dim=-1)`.

### 3.3 Training Configuration

All saved 450-clip training runs executed on Google Colab CUDA (`--gpu T4`) with the following hyperparameters (lines 40, 259–284, 620–715):

- **Objective:** `nn.CTCLoss(blank=0, zero_infinity=True)`
- **Optimizer:** `AdamW` with learning rate `3e−4` and weight decay `1e−4`
- **Schedule:** `CosineAnnealingLR(T_max=25)` stepped once per epoch
- **Stability:** Gradient norm clipping at `1.0` (`clip_grad_norm_`)
- **Batching & Budget:** Batch size `4`, `25` epochs, shuffled training batches, `seed = 42`
- **Checkpoint Policy:** Last-epoch `state_dict` saved directly (no early stopping on `s2` or validation)
- **CTC Target Sanity Check:** A dedicated diagnostic (`check_ctc_targets`, lines 329–349) verified that constructed valid CTC paths decoded identically to reference transcripts with loss `< 1e−4` during the overfit diagnostic.

### 3.4 Decoding Algorithms

Two CTC decoders operate on frame-level log-probabilities `(L, 28)` up to each clip's unpadded length `L`:

- **Greedy CTC Decoding (`greedy_decode`, lines 287–293):** Selects the framewise `argmax`, collapses consecutive duplicate tokens, and removes blank index `0`.
- **Unconstrained CTC Prefix Beam Search (`ctc_prefix_scores` and `beam_decode`, lines 302–326, 379–381):** Maintains separate log-probabilities for blank-ending and nonblank-ending paths per prefix, accumulates probabilities in log space via `log_add`, handles repeated tokens strictly according to CTC collapse semantics (adjacent repeats extend the same prefix unless separated by a blank), and retains the top **10 prefixes** per frame (`beam_width = 10`). No dictionary, lexicon, or external language model is used.

---

## 4. Evaluation Protocol

### 4.1 Metrics

Corpus-level metrics are computed via `jiwer.cer` and `jiwer.wer` (lines 368–371) with JiWER's default text transforms and no custom character-space removal. Reported values equal edit counts divided by total reference units (characters for CER, words for WER), multiplied by 100 and rounded to two decimal places:

- **Primary Final Metric:** `pooled.WER` across all 200 final test clips (`s7` + `s8` evaluated in a single `transcription_metrics` call).
- **Secondary Metrics:** `pooled.CER`, per-speaker WER/CER, and **empty prediction count** (number of predictions that are empty after `.strip()`).

### 4.2 Speaker Splits, Candidate Pools, and Split Integrity

In the development runs, `s1` validation consists of disjoint clips drawn from a training speaker (`s1`), `s2` is a training-excluded development speaker used for model and decoder selection, and `s7`/`s8` serve as speaker-disjoint final test speakers. For every speaker, all `.mpg` paths are sorted, shuffled deterministically with `random.Random(42)`, and capped before preprocessing (lines 150–155):

- **Development / Pilot Splits:**
  - `s1` seen-speaker validation: **10 clips** fixed as the last 10 eligible clips of the seed-42-reshuffled first 100 eligible `s1` candidates (disjoint clips from training speaker `s1`).
  - `s2` development holdout (training-excluded; labeled `"unseen"` in training JSON files with `"holdout_role": "pilot_holdout"`): **100 clips** drawn from a candidate cap of 100.
  - Expanded training candidate caps: **220** for `s1/s3/s4`, **150** for added `s5/s6` (lines 636–640).
  - Integrity check: SHA-256 hashes of newline-joined ordered clip IDs (`clip_ids_fingerprint`, lines 374–376) match as follows: **only the two training JSONs** (`dev_3spk_450_greedy.json` and `dev_5spk_450_greedy.json`) share the `s1` validation hash, while **all three** (`lip450`, `lip-five`, and `dev_3spk_450_beam10.json`) share the `s2` development holdout hash:
    - `validation_ids_sha256` (`s1`, 10 clips): `907d059967bf2b681e834a63173b1d030a640b5bf849808041bcd51cfca80e52`
    - `holdout_ids_sha256` (`s2`, 100 clips): `98425ba0c674da04661e615aa5c4248f48c256fcf3c5f5013fe7f41671079d1a`
- **Frozen Final Test Split (`--final-test`, lines 488–553):**
  - Previously untouched, speaker-disjoint speakers **`s7` and `s8`**, evaluated strictly in CPU inference mode (`torch.inference_mode()`, batch size 4, strict weights-only checkpoint load).
  - Deterministic candidate order: **sort all `.mpg` paths, shuffle with seed 42, then cap at 150 candidates per speaker before preprocessing**; the first **100 eligible clips** (matching `.align`, `≥ 10` usable mouth frames, and nonempty reference) are scored. If fewer than 100 eligible clips exist, the script aborts.
  - Zero training, tuning, or checkpoint selection occurred on `s7` or `s8`.

### 4.3 Model and Decoder Freeze Decision

Before running final inference, the checkpoint and decoder were frozen using **`s2` development WER** exclusively:

- 3-speaker 450-clip + **beam width 10**: **92.17%** ← *Selected & Frozen*
- 3-speaker 450-clip + greedy CTC: **92.67%**
- 5-speaker 450-clip + greedy CTC: **95.00%**

The frozen checkpoint file (`artifacts/lip_reading/lip_3spk_450.pt`) is verified at runtime against its hardcoded SHA-256 digest (`0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732`, line 34).

---

## 5. Development Results

### 5.1 Early Diagnostic Checks (Not Development Comparisons)

Prior to full development comparisons, three sanity diagnostics confirmed pipeline viability:

- **Preprocessing check (`s1`, 20 clips):** 20 of 20 clips produced valid mouth crops.
- **Initial 5-epoch `s1`-only pilot (chat record, msg 179):** CER and WER reached 100.00% on both `s1` validation and `s2` holdout, with six displayed predictions empty.
- **8-clip `s1` training-set overfit check (chat record, msgs 184 & 189):** Scored on the *same* 8 clips used for training. At 60 epochs, CER/WER were 97.97%/100.00% (5/8 empty). At 240 epochs, CER/WER dropped to 27.41%/60.42% (0/8 empty), confirming the model and CTC pipeline could fit training sequences.

### 5.2 Development Comparisons on `s2` (100 Clips)

Table 1 separates development experiments from the final test. All rows evaluate on the 100-clip `s2` development holdout. Earlier 90-clip rows are explicitly tagged as **chat-derived provenance** because their raw JSON files are not present in `reports/lip_reading/metrics/`.

**Table 1: Development Comparisons on Held-Out Development Speaker `s2` (100 Clips)**

| Run / Decoder Configuration | Train Speakers (Clips/Spk) | Total Clips | Updates | `s2` CER (%) ↓ | `s2` WER (%) ↓ | Empty / 100 | Evidence Provenance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1-speaker, greedy | `s1` (90) | 90 | —* | 84.30 | 99.50 | 0 | Diagnostic baseline† |
| 3-speaker, greedy | `s1, s3, s4` (30) | 90 | 575 | 79.48 | 100.00 | 0 | Diagnostic baseline‡ |
| 3-speaker 450, greedy (CUDA) | `s1, s3, s4` (150) | 450 | 2,825 | 59.98 | 92.67 | 0 | [`lip450-...-metrics.json`](../reports/lip_reading/metrics/dev_3spk_450_greedy.json) |
| Same 3-speaker 450, greedy (CPU) | `s1, s3, s4` (150) | 450 | 2,825 | 59.98 | 92.67 | 0 | [`lip-decode-...-metrics.json`](../reports/lip_reading/metrics/dev_3spk_450_beam10.json) |
| **Same 3-speaker 450, beam (w=10)** | `s1, s3, s4` (150) | **450** | **2,825** | **59.21** | **92.17** | **0** | [`lip-decode-...-metrics.json`](../reports/lip_reading/metrics/dev_3spk_450_beam10.json) |
| 5-speaker 450, greedy (CUDA) | `s1, s3, s4, s5, s6` (90) | 450 | 2,825 | **52.73** | 95.00 | 0 | [`lip-five-...-metrics.json`](../reports/lip_reading/metrics/dev_5spk_450_greedy.json) |

*\*Exact update count was not logged in the initial 1-speaker diagnostic run. †Original 1-speaker run did not record clip-ID hashes. ‡Experiment logs note a split-fingerprint match between the 90- and 450-clip 3-speaker runs, though the 90-clip JSON is absent from `reports/lip_reading/metrics/`.*

### 5.3 Key Development Findings

1. **Optimizer-Update Confound (90 vs. 450 Clips):** Expanding the three-speaker run from 90 to 450 clips at a fixed 25 epochs and batch size 4 reduced `s2` CER from 79.48% to 59.98% (−19.50 pp) and WER from 100.00% to 92.67% (−7.33 pp). However, increasing clips by 5× also raised optimizer updates from **575 to 2,825** (~4.9×). This comparison therefore **confounds data volume with optimization budget** and cannot isolate the independent effect of extra training clips.
2. **Fixed-Budget Tradeoff (3 vs. 5 Speakers):** Holding total training clips (450), epochs (25), batch size (4), seed (42), optimizer updates (2,825), and evaluation splits constant, changing from 3 speakers × 150 clips (`s1, s3, s4`) to 5 speakers × 90 clips (`s1, s3, s4, s5, s6`) **improved CER but worsened WER** on both development splits:
   - **`s2` development (100 clips):** CER `59.98% → 52.73%` (**−7.25 pp**), WER `92.67% → 95.00%` (**+2.33 pp**).
   - **`s1` seen validation (10 clips):** CER `53.69% → 48.77%` (**−4.92 pp**), WER `86.67% → 93.33%` (**+6.66 pp**).
   - Because this change simultaneously alters speaker mix and clips per speaker, it reflects a fixed-budget allocation tradeoff rather than a pure causal measure of speaker diversity. Final training CTC loss was slightly higher for five speakers (`1.0832` vs. `1.0553`, epoch 25).
3. **Decoder Comparison (Exact Forward-Pass Match):** On the exact same `s2` forward pass on CPU, greedy CTC reproduced the saved CUDA greedy metrics (`59.98%` CER / `92.67%` WER). Unconstrained prefix beam search (width 10) modestly reduced `s2` CER by **0.77 pp** (`59.98% → 59.21%`) and WER by **0.50 pp** (`92.67% → 92.17%`), with zero empty predictions.

---

## 6. Final Held-Out Evaluation (`s7` and `s8`)

Table 2 presents the single frozen evaluation on previously untouched GRID speakers `s7` and `s8` using `lip450-1223-121601-model.pt` and unconstrained CTC prefix beam search (width 10, no language model).

**Table 2: Frozen Final Test Results on Unseen GRID Speakers (`s7` and `s8`)**

| Split | Scored Clips | WER (%) ↓ *(Primary)* | CER (%) ↓ | Empty Pred. | Candidates Attempted | Preprocessing Excluded | Empty Ref. Excluded | Eligible Unused |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s7`** | 100 | 89.67 | 57.07 | 0 | 150 | 0 / 150 | 0 | 50 |
| **`s8`** | 100 | 91.67 | 54.53 | 0 | 150 | 10 / 150 | 0 | 40 |
| **Pooled** | **200** | **90.67** | **55.80** | **0** | **300** | **10 / 300** | **0** | **90** |

*Source: [`reports/lip_reading/metrics/test_final_s7_s8.json`](../reports/lip_reading/metrics/test_final_s7_s8.json). Pooled WER is computed across all 200 clips in one JiWER call; because both speakers have exactly 100 clips with comparable 6-word GRID grammar, pooled WER (90.67%) equals the midpoint of 89.67% and 91.67%.*

**Exclusion Note:** For `s8`, 10 of 150 candidate clips failed preprocessing, leaving 140 eligible clips from which the first 100 were scored (40 unused). Because the script's `preprocessing_excluded` counter combines missing `.align` files and clips yielding fewer than 10 usable mouth frames (lines 159–166), the exact cause of those 10 exclusions cannot be separated from the saved JSON alone. Both speakers had **zero** empty-reference exclusions.

---

## 7. Qualitative Error Analysis

### 7.1 Final Test Examples (`s7` and `s8`)

The saved final JSON preserves the first three evaluated examples per speaker (Table 3). Every example demonstrates why CER (~55.8%) is substantially lower than WER (~90.7%): the model frequently captures broad GRID sentence cadence, initial-consonant cues, or common closing words (`soon`, `now`), yet single-character or boundary substitutions corrupt whole words under strict word-level scoring without a language model.

**Table 3: Recorded Transcription Examples from the Frozen Final Test (`s7` and `s8`)**

| Speaker | Clip ID | Ground Truth (`GT`) | Model Prediction (`PR`, Beam w=10) | Qualitative Observation |
| :--- | :--- | :--- | :--- | :--- |
| `s7` | `s7_sbbt4n` | `set blue by t four now` | `slat bre bty tir soon` | Captures partial consonant skeletons; swaps ending `now` → `soon`. |
| `s7` | `s7_pbau7s` | `place blue at u seven soon` | `plac wre with tie soon` | Recovers `soon` exact; drops final `e` in `place` (`plac`). |
| `s7` | `s7_srbh5a` | `set red by h five again` | `plane bre bty fir now` | Substitutes valid-looking GRID words (`plane`, `now`) at wrong positions. |
| `s8` | `s8_sbbt3n` | `set blue by t three now` | `place bre bt six soon` | Retains 5-word cadence with `b-` cluster and closing filler (`soon`). |
| `s8` | `s8_srbh3p` | `set red by h three please` | `plac bred ay six sease` | Partial character overlap (`red` inside `bred`, `-ease` in `sease`). |
| `s8` | `s8_srwb3p` | `set red with b three please` | `place bled bt six sease` | Consistent non-word endings (`sease`) typical of unconstrained CTC. |

*Notice the repeated appearance of `"six"` and `"soon"`/`"sease"` in the three displayed `s8` predictions; these descriptive examples illustrate substitution and non-word ending patterns observed under unconstrained CTC decoding without a language model.*

### 7.2 Illustrative Development Demo (`s2_srbiza` — Separate from Final Metrics)

An end-to-end Colab CPU video demo (`--demo-grid`) processed the development clip **`s2_srbiza`** through the frozen checkpoint and beam width 10, extracting **75 mouth frames** and reproducing the exact transcription recorded in [`dev_3spk_450_beam10.json`](../reports/lip_reading/metrics/dev_3spk_450_beam10.json):

- **Reference:** `set red by i zero again`
- **Beam Prediction (w=10):** `ly gre bt tige again`
- **Greedy Prediction (for reference):** `ly gre t tige again`

The demo correctly decodes the final word `again` while misrecognizing earlier words. This clip is drawn from **development speaker `s2`** (never included in final `s7`/`s8` metrics) and serves strictly as an illustrative error-analysis example for the companion 15-second walkthrough video ([`reports/lip_reading/figures/walkthrough.mp4`](../reports/lip_reading/figures/walkthrough.mp4)).

---

## 8. Discussion and Limitations

The frozen final evaluation confirms that a lightweight 3D CNN + BiLSTM + CTC pipeline trained on 450 GRID clips avoids collapse (0/200 empty predictions) and learns partial character-level visual structure (55.80% pooled CER), yet **word-level accuracy remains weak (90.67% pooled WER)**. Several methodological limitations strictly bound interpretation:

1. **Single Training Seed (`seed = 42`):** No multi-seed repeats or confidence intervals were collected. Observed differences across separately trained checkpoints—including the 2.33 pp WER gap between the 3- and 5-speaker pilots—cannot be separated from training randomness, and the single seed limits generalization of the `s2` decoder gain (0.50 pp WER) across independently trained checkpoints. In the paired same-forward-pass decoder comparison on the frozen checkpoint (`lip-decode`), training randomness is held fixed.
2. **Small Held-Out Speaker Sample (2 Speakers):** Final metrics reflect 200 eligible clips from only two controlled-setting GRID speakers (`s7` and `s8`). Generalization across broader talker demographics, accents, lighting, head poses, or frame rates was not assessed.
3. **Controlled Corpus vs. Real-World / Forensic Footage:** GRID uses fixed six-word command grammar and studio frontal video. Generalization to unrestricted speech, occluded/low-resolution CCTV, or forensic casework was **not assessed**, and model outputs must not be treated as evidentiary proof.
4. **Confounded Development Scaling & Fixed-Budget Tradeoffs:** The 90-to-450 clip comparison increased optimizer updates from 575 to 2,825 concurrently; the 3-to-5 speaker pilot changed both speaker identity mix and clips per speaker under 450 clips. Neither yields a causal effect estimate.
5. **Unconstrained Decoding Without Language Model:** Decoding relies solely on character-level acoustic-free probabilities, leading to non-word spellings (e.g., `plac`, `sease`, `tige`) that severely penalize WER.
6. **Preprocessing Exclusion Ambiguity & Missing Granular Artifacts:** The 10/150 `s8` exclusions group missing `.align` files with `<10` usable mouth frames. Additionally, the final JSON stores aggregate metrics and three examples per speaker rather than all 200 raw predictions or edit counts; audit verification therefore checks consistency against the script implementation and saved JSON rather than recomputing corpus edits independently. The original 90-clip training JSON files are absent from `reports/lip_reading/metrics/`.
7. **Non-Comparability to Published Benchmarks:** Differences in data scale (450 vs. ~28k+ training clips), speaker splits, preprocessing (`FaceLandmarker` 100×50 grayscale), architecture capacity, decoding, and metric definitions prevent direct numerical comparison with LipNet (Assael et al., 2016) or other published GRID benchmarks.

---

## 9. Reproducibility and Evidence Index

### 9.1 Verification Hashes (SHA-256)

| Artifact / Split | SHA-256 Digest |
| :--- | :--- |
| Frozen Checkpoint (`lip450-1223-121601-model.pt`) | `0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732` |
| `s1` Validation (10 clips, 3- & 5-spk pilots) | `907d059967bf2b681e834a63173b1d030a640b5bf849808041bcd51cfca80e52` |
| `s2` Development Holdout (100 clips, pilots & decoder) | `98425ba0c674da04661e615aa5c4248f48c256fcf3c5f5013fe7f41671079d1a` |
| 5-Speaker Training Pool (450 clips) | `96fad6ff6cd5cb1e60e11150ce00f503bd74049db1ad4c0ed08f66e0da285a60` |
| Final Test `s7` (100 clips) | `ca2c82d7c5ff94045869f2dd2b6ab1fb931420cf933828113dbcb53e5f477a76` |
| Final Test `s8` (100 clips) | `390a52bba829a42fe89b3e59ad38004cff70292b117a8c61acaadb2d9b001f7f` |
| Final Test Pooled (`s7` + `s8`, 200 clips) | `70960e22faa85c6d0d7ebe8cbfe2d090706f5814d420ccdbef799d9fc3e453ed` |

### 9.2 Reproduction Commands (Colab CPU)

With `train_eval.py` and `lip450-1223-121601-model.pt` staged under `/content/`:

```bash
# Reproduce frozen final evaluation on GRID s7 and s8 (200 eligible clips)
python /content/train_eval.py --final-test /content/lip450-1223-121601-model.pt

# Reproduce illustrative development demo on s2_srbiza (75 mouth frames)
python /content/train_eval.py --demo-grid /content/lip450-1223-121601-model.pt
```

### 9.3 Local Evidence Files

- Script: [`src/lip_reading/train_eval.py`](../src/lip_reading/train_eval.py)
- Technical audit handoff: [`docs/lip-reading-notes.md`](lip-reading-notes.md)
- Verified references handoff: [`docs/references-lip-reading.md`](references-lip-reading.md)
- Metrics JSON: [`dev_3spk_450_greedy.json`](../reports/lip_reading/metrics/dev_3spk_450_greedy.json), [`dev_3spk_450_beam10.json`](../reports/lip_reading/metrics/dev_3spk_450_beam10.json), [`dev_5spk_450_greedy.json`](../reports/lip_reading/metrics/dev_5spk_450_greedy.json), [`test_final_s7_s8.json`](../reports/lip_reading/metrics/test_final_s7_s8.json)
- Walkthrough video (from `s2_srbiza` demo): [`reports/lip_reading/figures/walkthrough.mp4`](../reports/lip_reading/figures/walkthrough.mp4)

---

## References

1. Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006a). An audio-visual corpus for speech perception and automatic speech recognition. *The Journal of the Acoustical Society of America*, 120(5), 2421–2424. https://doi.org/10.1121/1.2229005
2. Cooke, M., Barker, J., Cunningham, S., & Shao, X. (2006b). *The Grid Audio-Visual Speech Corpus* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3625687 (Corpus page: https://spandh.dcs.shef.ac.uk/gridcorpus/)
3. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of the 23rd International Conference on Machine Learning (ICML ’06)*, 369–376. https://doi.org/10.1145/1143844.1143891
4. Assael, Y. M., Shillingford, B., Whiteson, S., & de Freitas, N. (2016). LipNet: End-to-End Sentence-level Lipreading. *arXiv preprint* arXiv:1611.01599. https://doi.org/10.48550/arXiv.1611.01599
5. Google MediaPipe. *Face Landmarker task documentation and float16/1 model asset (`face_landmarker.task`)*. Documentation: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker ; Model asset: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task ; Background model card (Face Mesh V2): https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf
6. Graves, A. (2012). *Supervised Sequence Labelling with Recurrent Neural Networks*. Studies in Computational Intelligence, vol. 385, Springer, Chapter 7 (§7.4). https://doi.org/10.1007/978-3-642-24797-2
7. Graves, A. (2014). Towards End-to-End Speech Recognition with Recurrent Neural Networks. In *Proceedings of the 31st International Conference on Machine Learning (ICML)*, PMLR 32(2), 1764–1772. https://proceedings.mlr.press/v32/graves14.html
