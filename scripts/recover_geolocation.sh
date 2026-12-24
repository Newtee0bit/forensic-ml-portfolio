#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cli="${COLAB_CLI:-$HOME/.local/bin/colab}"
session="geo-$(date +%s)"
out="$ROOT/artifacts/geolocation"
mkdir -p "$out"
for f in geo_mlp_50k.pt geo_cells_1000.npz; do test ! -e "$out/$f" || exit 2; done
"$cli" usage
"$cli" sessions
mkdir -p "$out/$session"
cleanup() {
  "$cli" stop -s "$session" || true
  "$cli" sessions
  "$cli" usage
}
trap cleanup EXIT
"$cli" run --keep --timeout 180 --gpu T4 -s "$session" "$ROOT/scripts/gpu_smoke_test.py" | tee "$out/$session/smoke.log"
grep -q 'cuda_available: True' "$out/$session/smoke.log"
grep -q 'Tesla T4' "$out/$session/smoke.log"
"$cli" upload -s "$session" "$ROOT/src/geolocation/demo_gradio.py" /content/demo_gradio.py
status=0
"$cli" exec -s "$session" --timeout 900 -f "$ROOT/src/geolocation/train_eval.py" || status=$?
cd "$out/$session"
for f in checksums.txt geo_mlp_50k.pt geo_cells_1000.npz metrics_50k.json; do
  "$cli" download -s "$session" "/content/geo_outputs/$f" "$f"
done
sha256sum -c checksums.txt
cp -n geo_mlp_50k.pt geo_cells_1000.npz ..
exit "$status"