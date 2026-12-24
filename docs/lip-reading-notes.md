# Read Lips technical notes for the manuscript

Audit scope: static inspection of the current [training and inference script](../src/lip_reading/train_eval.py), and saved reports, plus a local SHA-256 check of the checkpoint. No training or inference was rerun. Source line numbers below refer to the inspected script.

## Implemented method

- **Inputs and targets (lines 79–177, 213–238).** OpenCV reads video frames without audio. MediaPipe Face Landmarker tracks one face. The crop centers on landmarks 61 and 291, with width 1.6 times their horizontal separation (minimum 40 px) and half-width as height before image-boundary clipping. Detection runs every fifth input frame and on each frame until a box exists. The last box is reused between detections and across failed detections after acquisition. Valid crops are resized to 100 × 50 pixels in grayscale. Candidate clips need a matching `.align` file and at least 10 usable crops. References lowercase the words and remove `sil`/`sp`. Training targets retain space and a–z. Pixels are scaled to [−1, 1], and sequences are padded within batches with original lengths carried into loss and decoding. Archives and crops are processed on Colab. The script removes raw speaker files and keeps the cropped arrays in memory.
- **Network and training (lines 242–285, 620–715).** Two Conv3D blocks (32 then 64 channels, 3 × 5 × 5 kernels, BatchNorm, ReLU, spatial max pooling) preserve temporal length. Adaptive spatial pooling to 4 × 8 gives 2,048 features per frame. A two-layer bidirectional LSTM uses 256 hidden units per direction and 0.3 inter-layer dropout. A linear layer and log-softmax output 28 classes (space, 26 letters, CTC blank at index 0). The pilots used batch 4 on CUDA, seed 42, and, for the saved 450-clip runs, 25 epochs. The code uses CTC with `zero_infinity=True`, AdamW (learning rate 3e−4, weight decay 1e−4), cosine annealing stepped each epoch, and gradient norm clipping at 1.0. The checkpoint is the last epoch's state dict. Training batches are shuffled.
- **Scoring (lines 288–326, 353–381, 514–547).** Greedy CTC takes framewise argmax, collapses consecutive repeats, and drops blanks. Prefix beam search tracks blank and nonblank endings, sums path probabilities in log space, and keeps the highest-scoring 10 prefixes per frame. It uses only the model's probabilities. Scores are JiWER corpus-level edit counts divided by the total reference units (words for WER, characters for CER), with JiWER default text transforms. The script applies no custom character-space removal. It multiplies by 100 and rounds to two decimals. Empty predictions count strings that are empty after stripping whitespace. Pooled scores use all reference/prediction pairs in one call. The saved final report contains three example pairs per speaker and no complete prediction list or edit totals, so the audit verifies the reported aggregates against the implementation and record without recalculating all edits independently.

## Development comparisons

The pilots use 10 held-out clips from training speaker `s1` for seen-speaker validation and 100 clips from train-excluded `s2` for development. The JSON field `unseen` in training reports means development on `s2`. The selection code sorts video paths, shuffles each speaker pool with seed 42, and caps candidates before preprocessing. It reshuffles the first 100 eligible `s1` pilot candidates with seed 42 and fixes the last 10 for validation. Expanded runs cap candidates at 220 for `s1/s3/s4`, 150 for added `s5/s6`, and 100 for `s2` (lines 149–177, 556–617, 630–687).

| Training / decoder | s2 CER | s2 WER | Empty / 100 | Evidence |
|---|---:|---:|---:|---|
| 1 speaker, 90 clips, greedy | 84.30% | 99.50% | 0 | Chat-derived task record |
| 3 speakers, 30 each, greedy | 79.48% | 100.00% | 0 | Chat-derived task record |
| 3 speakers, 150 each, greedy | 59.98% | 92.67% | 0 | [450-clip metrics](../reports/lip_reading/metrics/dev_3spk_450_greedy.json) |
| Same checkpoint, prefix beam width 10 | 59.21% | 92.17% | 0 | [Decoder report](../reports/lip_reading/metrics/dev_3spk_450_beam10.json) |
| 5 speakers, 90 each, greedy | 52.73% | 95.00% | 0 | [Five-speaker metrics](../reports/lip_reading/metrics/dev_5spk_450_greedy.json) |

- The two saved training runs share the exact ordered validation and development clip-ID hashes (SHA-256 of newline-joined IDs, lines 374–376). The decoder report shares their development hash. Its CPU greedy and beam results use the same forward pass on each batch. CPU greedy matches the saved CUDA greedy aggregate. Beam reduced WER by 0.50 percentage points on this split.
- The 450-clip runs both used 2,825 updates and greedy evaluation. The five-speaker run used `s1/s3/s4/s5/s6`, and the three-speaker run used `s1/s3/s4`. The change combines speaker mix and clips per speaker. On the 10-clip seen validation set, the respective three- and five-speaker CER/WER were 53.69%/86.67% and 48.77%/93.33%. The 90-to-450 expansion also increased updates from 575 to 2,825 at fixed epochs, so data volume and optimization budget changed together.
- Early 90-clip diagnostic runs were logged prior to automated JSON export. The original one-speaker run did not record clip IDs. The task record reports a split-fingerprint match between the 90- and 450-clip three-speaker runs, but the 90-clip JSON is absent from the inspected outputs. The initial 5-epoch pilot reported 100% CER/WER on both splits (six displayed predictions were empty). The eight-clip `s1` checks scored the training clips themselves: at 60 epochs CER/WER were 97.97%/100.00% with 5/8 empty, and at 240 epochs 27.41%/60.42% with 0/8 empty. These are diagnostic observations.

## Frozen final test

The lowest measured `s2` development WER (92.17%) selected the three-speaker, 450-clip checkpoint and beam width 10 before final evaluation. Local checkpoint SHA-256 matches both source and report: `0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732`. Final inference uses strict weights-only loading, evaluation/inference mode, CPU batches of 4, and the first 100 eligible clips per speaker from a seed-42 shuffled pool of 150 sorted paths. Eligibility also requires a nonempty reference. The final test performs no updates or model selection (lines 434–443, 488–553).

| Final split | Scored | WER | CER | Empty predictions | Preprocessing excluded | Eligible left unused |
|---|---:|---:|---:|---:|---:|---:|
| s7 | 100 | 89.67% | 57.07% | 0 | 0/150 | 50 |
| s8 | 100 | 91.67% | 54.53% | 0 | 10/150 | 40 |
| Pooled | 200 | **90.67%** | **55.80%** | **0** | 10/300 | 90 |

The [final JSON](../reports/lip_reading/metrics/test_final_s7_s8.json) agrees with the rounded scores and counts in the task record. Both speakers had zero empty-reference exclusions. The preprocessing counter groups missing alignments and clips with insufficient usable crops, so the cause of the 10 `s8` exclusions cannot be assigned from this report. The report preserves ordered clip fingerprints for each speaker and the pooled list.

## Reproduction and scope

On Colab CPU, with the script and original weights staged under `/content`, use the following entry points. The second command fetches the fixed development clip `s2_srbiza` and prints `DEMO_PREDICTION_JSON` (lines 454–485, 730–754).

```bash
python /content/train_eval.py --final-test /content/lip450-1223-121601-model.pt
python /content/train_eval.py --demo-grid /content/lip450-1223-121601-model.pt
```

The recorded demo extracted 75 mouth frames. Reference: `set red by i zero again`. Beam prediction: `ly gre bt tige again`. The [decoder report](../reports/lip_reading/metrics/dev_3spk_450_beam10.json) confirms the pair, and experiment logs records the separate end-to-end run and frame count. The shared demo deliberately illustrates an error on development data.

Treat the findings as a limited visual-only GRID pilot. The final score covers eligible clips from two speakers in a controlled recording setting with fixed sentence structure. Preprocessing exclusions limit coverage. All recorded training comparisons use one seed, with no repeat-run variance reported. Limit manuscript claims to descriptive comparisons on these runs. Causal effects of speaker diversity, comparisons with state-of-the-art systems, and performance on unrestricted speech or forensic footage would require separate evidence.

