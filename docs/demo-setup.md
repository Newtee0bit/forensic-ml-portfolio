# Photo Geolocation Demo Setup

This demo uses a fresh `seed=42` retrain separate from Experiment 2 in the primary benchmark paper. **Do not mix checkpoint weights (`.pt`) and spherical cell files (`.npz`) across runs.**

## Training & Reload Verification
- Trained on Colab T4 using 50,000 OSV-5M training images and 5,000 test images (1,000 spherical cells, 20 epochs, `seed=42`). Raw archives were deleted inside Colab immediately after feature extraction.
- Checkpoint integrity hashes are recorded in [`reports/geolocation/checksums.txt`](../reports/geolocation/checksums.txt).
- **Held-out reload check:** Cell `741` (38.49% probability), predicted `GB` (actual `GB`), pin `59.77194, -2.24283`, great-circle error `135.87 km`.
- **Loopback transport check:** Verified end-to-end `POST /predict` on `127.0.0.1:8765` with EXIF-stripped JPEG upload, `HTTP 200` response, and automatic temporary CPU session teardown.
- **Qualitative spot check:** Non-OSV-5M Chatuchak street photo classified as Thailand, pin ~32.2 km from BTS Mo Chit (single qualitative sample, not a benchmark).

## Running Locally

### Option A: Gradio UI
```bash
python src/geolocation/demo_gradio.py \
  --weights artifacts/geolocation/geo_mlp_50k.pt \
  --cells artifacts/geolocation/geo_cells_1000.npz \
  --port 7860
```

### Option B: Loopback Portfolio Server + Temporary Colab CPU Runtime
```bash
python scripts/serve_demo.py
```
- Serves the static portfolio UI at `http://127.0.0.1:8765/` and accepts same-origin `POST /predict` JPEG uploads (`X-Use-Colab: yes`).
- Spins up a fresh temporary Colab CPU session, runs `src/geolocation/predict_cpu.py`, returns JSON predictions, and shuts down the session automatically.
- Avoid uploading sensitive images; strip EXIF metadata beforehand (the browser UI re-encodes uploads without EXIF).

### Retraining Helper (WSL / Linux)
`scripts/recover_geolocation.sh` refuses to overwrite existing checkpoints in `artifacts/geolocation/`, runs a T4 smoke test, executes `src/geolocation/train_eval.py`, verifies SHA-256 checksums, and stops the session on exit:
```bash
bash scripts/recover_geolocation.sh
```