# Zero-Local-Dataset Colab CLI Workflow

This project runs GPU training and evaluation on ephemeral Google Colab runtimes via `google-colab-cli`, keeping multi-gigabyte raw datasets (OSV-5M, GRID) off the local machine.

## Prerequisites
- Authenticated `google-colab-cli` (Linux/macOS or WSL Ubuntu on Windows).
- Optional environment variables for local helper scripts:
  - `WSL_DISTRO` (default: `Ubuntu`)
  - `COLAB_CLI` (default: `$HOME/.local/bin/colab`)

## Standard Run Lifecycle

### 1. Preflight Check (Credits & Active Runtimes)
```bash
colab usage
colab sessions
```
Confirm no stale sessions are consuming compute units before starting.

### 2. GPU Smoke Test
```bash
colab run --gpu T4 --timeout 300 scripts/gpu_smoke_test.py
```
On Windows via WSL:
```powershell
wsl -d Ubuntu -- bash -lc 'timeout 300 "$HOME/.local/bin/colab" run --gpu T4 --timeout 300 scripts/gpu_smoke_test.py'
```

### 3. Training & Artifact Recovery
`scripts/recover_geolocation.sh` automates smoke testing, uploading `src/geolocation/demo_gradio.py`, running `src/geolocation/train_eval.py`, downloading compact checkpoints/metrics, verifying SHA-256 checksums, and tearing down the runtime via an `EXIT` trap:
```bash
bash scripts/recover_geolocation.sh
```

### 4. Cleanup Verification
Always verify after any manual or interrupted session:
```bash
colab stop --all
colab sessions
```
Expected state: `Active assignments: 0` and no active sessions listed.