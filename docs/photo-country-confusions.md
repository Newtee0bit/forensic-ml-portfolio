# Photo Geolocation | Country confusions on the 5,000-image test split

Frozen replay of the recovered 50k checkpoint, `geo-1797994469`.

## Which run was analyzed

| Run | Test images | Country accuracy | Correct images | Checkpoint status |
|---|---:|---:|---:|---|
| Original Experiment 2 | 5,000 | 36.86% | 1,843 implied by published accuracy | Original weights and matching labels are unavailable in the project artifacts |
| Recovered demo checkpoint | 5,000 | 37.40% | 1,870 verified by frozen inference | Archived weights and cell labels match the SHA-256 manifest and the active copies |

The [original paper](photo-geolocation-paper.md) and [demo setup note](demo-setup.md) distinguish the runs. The [Experiment 2 metrics](../reports/geolocation/metrics/exp2_50k.json) apply to the original model. The replay used the recovered weights and cell labels, which retain the [recovery manifest hashes](../reports/geolocation/checksums.txt) at their current [artifact paths](../artifacts/geolocation/). The [recovered metrics](../reports/geolocation/metrics/demo_retrain_50k.json) also retain their manifest hash.

## Split and inference verification

1. Reconstructed the ordered test set from the pinned [OSV-5M test shard](https://huggingface.co/datasets/osv5m/osv5m/tree/cff33609b56b54d8743b7ee7a416eb8433e9a681/images/test) and [test metadata](https://huggingface.co/datasets/osv5m/osv5m/commits/main/test.csv). The [repository history](https://huggingface.co/datasets/osv5m/osv5m/commits/main) puts these file versions before the recovered run. Both downloaded SHA-256 hashes matched the pinned repository's file hashes. Sorted the `.jpg` paths within `images/test/00.zip`, selected the first 5,000, and joined stems one-to-one with `test.csv`, preserving the order. All 5,000 IDs were distinct and matched, with no missing true-country labels.
2. Replayed the [documented preprocessing and country rule](../src/geolocation/train_eval.py) on Colab CPU. Decoded to RGB, used the [pinned OpenCLIP ViT-B/32 weights](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf) and evaluation transform, and L2-normalized the embeddings. Ran the frozen GeoMLP in evaluation mode, then took the country label stored for the highest-scoring cell.
3. Reproduced all saved model-side metrics at reported precision and matched the first-record smoke result from the dated checkpoint note available at evaluation start. The current demo setup lists 135.87 km for this first record, while the earlier checkpoint note and the replay give 135.81 km. The saved full-test metrics match at reported precision. The previous run saved aggregate metrics and one smoke result, so the new ordered ID and label fingerprints document this reconstruction for future checks. The ranking describes the CPU replay of the recovered checkpoint.

| Verification metric | Archived recovery run | Frozen replay |
|---|---:|---:|
| Test image count | 5,000 | 5,000 |
| Country accuracy | 37.40% | 37.40% |
| Mean distance error | 4,104.23 km | 4,104.23 km |
| Median distance error | 1,714.14 km | 1,714.14 km |
| Geoscore | 1,969.37 | 1,969.37 |

The source images and metadata stayed inside the temporary CPU runtime. The evaluation used saved model weights and did no training. Cleanup terminated the runtime and verified the session list. The linked aggregate JSON records artifact and input hashes, country support, all nonzero actual-to-predicted cells, and combined pairs. It contains no image IDs, photos, coordinates, or per-image predictions.

## Top directional errors

The replay made 3,130 country errors across 5,000 photos with 186 distinct true-country labels. **Canada (CA) to United States (US)** was the most frequent direction, with **109 of 276** photos from Canada (CA) (39.49%). The rate divides each error count by all photos from the actual country. Rankings use counts and break ties by the actual and predicted codes.

| Actual country | Predicted country | Error count | Actual-country support | Within-country rate |
|---|---|---:|---:|---:|
| Canada (CA) | United States (US) | 109 | 276 | 39.49% |
| Russia (RU) | Sweden (SE) | 39 | 376 | 10.37% |
| Russia (RU) | United States (US) | 39 | 376 | 10.37% |
| Argentina (AR) | United States (US) | 29 | 99 | 29.29% |
| Mexico (MX) | United States (US) | 25 | 120 | 20.83% |
| Brazil (BR) | United States (US) | 24 | 285 | 8.42% |
| Canada (CA) | Finland (FI) | 23 | 276 | 8.33% |
| Kazakhstan (KZ) | United States (US) | 23 | 76 | 30.26% |
| China (CN) | United States (US) | 20 | 112 | 17.86% |
| Congo - Kinshasa (CD) | Sierra Leone (SL) | 19 | 88 | 21.59% |

## Top combined pairs

Each pair sums its two directions. The largest combined pair was **Canada (CA) and United States (US)**, with **122** errors. Each direction's rate still uses its own actual-country support.

| Country A | Country B | A to B count / support | B to A count / support | Combined error count |
|---|---|---:|---:|---:|
| Canada (CA) | United States (US) | 109 / 276 (39.49%) | 13 / 485 (2.68%) | 122 |
| Russia (RU) | United States (US) | 39 / 376 (10.37%) | 4 / 485 (0.82%) | 43 |
| Russia (RU) | Sweden (SE) | 39 / 376 (10.37%) | 0 / 41 (0.00%) | 39 |
| Argentina (AR) | United States (US) | 29 / 99 (29.29%) | 1 / 485 (0.21%) | 30 |
| Brazil (BR) | United States (US) | 24 / 285 (8.42%) | 6 / 485 (1.24%) | 30 |

These counts describe this benchmark's country mix and saved cell labeling. Countries with larger support have more opportunities to contribute errors.

[Download all country-level counts and verification metadata](../reports/geolocation/metrics/country-confusions.json).

## Original Experiment 2 recovery

The original run's country matrix remains unavailable. Its [metrics export](../reports/geolocation/metrics/exp2_50k.json) records 36.86% country accuracy (1,843 correct out of 5,000), a Geoscore of 1,965.91, a mean error of 4,101.91 km, and a median error of 1,717.84 km.

- **Archived export.** The historical photo-demo bundle contains two files named `metrics_50k.json`. The top-level export matches the original metrics file byte for byte (SHA-256 `c39180eb556939dada6e4c45d7adc57cbbd9ac940b65e67f825e02249137c6a8`). The nested export under `geo-1797994469` has the 37.40% results. Both `geo_mlp_50k.pt` and `geo_cells_1000.npz` in the bundle match that nested run's SHA-256 manifest and the active demo copies. The original metrics and recovered model pair therefore coexist in the same bundle. The bundle yielded no original prediction file, model pair, split manifest, or original run ID.
- **Notebook and Colab records.** The project [notebook](../notebooks/photo_geolocation_colab.ipynb) has eight code cells with zero saved executions and zero outputs. Its 15-epoch recipe uses `geo_mlp.pt` and `geo_cells.npz`, whereas the paper describes a 20-epoch experiment. The available history and the signed-in Colab notebook picker yielded no original run record or notebook revision. Targeted Drive lookups for `01-photo-geolocation`, `photo_geolocation_colab.ipynb`, both model filename pairs, `metrics_50k.json`, and the notebook's feature and metadata filenames yielded no matching files in the connected account, including trash queries for the test cache and model pair. The Colab CLI reported no active sessions.
- **Exact replay.** The archived 20-epoch script is byte-equivalent in content to the current [recovery trainer](../src/geolocation/train_eval.py). That trainer sorts the first OSV-5M shards, uses a Torch seed of 42 and a clustering seed of 0, resolves dataset and model versions at run time, and installs unpinned dependencies. Available records do not establish which script revision, ordered train/test IDs, input revisions, seeds, dependency versions, or device settings generated the original predictions. Reusing the recovery recipe could produce another run with the same aggregate scores and different mistakes. No replay was attempted and no runtime was provisioned.

The remaining retrieval route is the Google account or backup location used for the original session. Check that account's Colab notebook revision history and `My Drive/forensic-ml-portfolio/01-photo-geolocation` for the notebook's `test_clip_feats.npy` and `test_meta.csv`, and check the original export or terminal download records for a prediction file or an authenticated `geo_mlp_50k.pt` / `geo_cells_1000.npz` pair. The recovery script used `/content/geo_outputs/` for those export names, so that path is a search lead rather than proof of the original export location.

For saved predictions, verify the original run and the ordered 5,000-test-record fingerprint. For a saved model pair, verify both source hashes and use an aligned test cache or rebuild features from the original pinned inputs before frozen inference. Check the matrix totals against 5,000 records and 1,843 correct predictions, and compare Geoscore, mean, and median wherever distances are available. Keep the original country aggregates separate from the recovered-demo matrix.
