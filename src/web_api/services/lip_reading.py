"""Local CPU inference service for Project 1: Silent-Video Lip Reading.

Replicates the exact LipReader architecture and CTC decoders from
src/lip_reading/train_eval.py WITHOUT any import-time pip installs or
hardcoded /content/ paths.
"""

from __future__ import annotations

import base64
import hashlib
import os
import threading
import time
import urllib.request
from math import exp, inf, log1p
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "lip_reading"
DEFAULT_MODELS: dict[str, Path] = {
    "lip_track2b": Path(os.environ.get("LIP_TRACK2B_WEIGHTS", ARTIFACTS_DIR / "lip_track2b.pt")),
    "multispeaker_aug": Path(
        os.environ.get("LIP_MULTISPEAKER_WEIGHTS", ARTIFACTS_DIR / "lip_multispeaker_aug.pt")
    ),
    "3spk": Path(os.environ.get("LIP_3SPK_WEIGHTS", ARTIFACTS_DIR / "lip_3spk_450.pt")),
    "5spk": Path(os.environ.get("LIP_5SPK_WEIGHTS", ARTIFACTS_DIR / "lip_5spk_450.pt")),
}
MODEL_META: dict[str, dict[str, str]] = {
    "lip_track2b": {
        "name": "LipReader MS-TCN 16-Spk (Track 2B)",
        "architecture": "Conv3D + 2-Layer BiLSTM + MS-TCN Residual (16-spk)",
        "warning": (
            "Educational demo only, not CCTV-ready. Track 2B MS-TCN trained on 16 GRID speakers "
            "(6-word fixed grammar, studio lighting). Pooled unseen s7/s8 WER: 49.08% (GRID Viterbi, CER 30.21%), "
            "56.75% (beam w=10, CER 29.71%), 56.83% (greedy, CER 29.83%)."
        ),
    },
    "multispeaker_aug": {
        "name": "LipReader 10-Spk + Aug (Track 1A)",
        "architecture": "Conv3D + 2-Layer BiLSTM (10-spk augmented)",
        "warning": (
            "Educational demo only, not CCTV-ready. Trained on 10 GRID speakers with augmentation "
            "(6-word fixed grammar, studio lighting). Pooled unseen s7/s8 WER: 63.00% (GRID Viterbi), "
            "79.67% (beam w=10), 80.83% (greedy)."
        ),
    },
    "3spk": {
        "name": "LipReader 3-Spk Baseline",
        "architecture": "Conv3D + 2-Layer BiLSTM (3-spk frozen)",
        "warning": (
            "Educational demo only, not CCTV-ready. Baseline 3-speaker GRID model. "
            "Pooled unseen s7/s8 WER: 70.42% (GRID Viterbi), 90.67% (beam w=10), 91.83% (greedy)."
        ),
    },
    "5spk": {
        "name": "LipReader 5-Spk Pilot",
        "architecture": "Conv3D + 2-Layer BiLSTM (5-spk pilot)",
        "warning": (
            "Educational demo only, not CCTV-ready. Pilot 5-speaker GRID model "
            "(fixed 6-word grammar, controlled studio lighting)."
        ),
    },
}
DEFAULT_LANDMARKER = Path(os.environ.get("FACE_LANDMARKER_PATH", ARTIFACTS_DIR / "face_landmarker.task"))
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

VOCAB = " abcdefghijklmnopqrstuvwxyz"  # index 0 is CTC blank
OUT_W, OUT_H = 100, 50
DETECT_EVERY = 5
BEAM_WIDTH = 10
MAX_PREVIEW_FRAMES = 8


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    """Pure-Python edit distance for CER/WER without requiring jiwer."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Return (CER%, WER%) rounded to 2 decimal places."""
    ref = " ".join(reference.strip().lower().split())
    hyp = " ".join(hypothesis.strip().lower().split())
    if not ref:
        return 0.0, 0.0
    cer_val = round(100.0 * levenshtein(ref, hyp) / len(ref), 2)
    ref_words = ref.split()
    hyp_words = hyp.split()
    wer_val = round(100.0 * levenshtein(ref_words, hyp_words) / len(ref_words), 2)
    return cer_val, wer_val


def _log_add(a: float, b: float) -> float:
    if a == -inf or b == -inf:
        return max(a, b)
    return max(a, b) + log1p(exp(-abs(a - b)))


def greedy_decode(logp_1d: np.ndarray) -> str:
    """Argmax per frame, collapse repeats, drop blank (index 0)."""
    out: list[str] = []
    prev = 0
    for idx in logp_1d.argmax(axis=-1).tolist():
        if idx != prev and idx != 0:
            out.append(VOCAB[idx - 1])
        prev = idx
    return "".join(out)


def beam_decode(logp_1d: np.ndarray, beam_width: int = BEAM_WIDTH) -> str:
    """Unconstrained CTC prefix beam search matching train_eval.py."""
    empty_scores = (-inf, -inf)
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -inf)}
    for frame in logp_1d.tolist():
        candidates: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefix, (blank, nonblank) in beam.items():
            total = _log_add(blank, nonblank)
            nb, nn_ = candidates.get(prefix, empty_scores)
            candidates[prefix] = (_log_add(nb, total + frame[0]), nn_)
            for token, token_score in enumerate(frame[1:], 1):
                source_score = total
                if prefix and token == prefix[-1]:
                    nb, nn_ = candidates[prefix]
                    candidates[prefix] = (nb, _log_add(nn_, nonblank + token_score))
                    source_score = blank
                ext = prefix + (token,)
                nb, nn_ = candidates.get(ext, empty_scores)
                candidates[ext] = (nb, _log_add(nn_, source_score + token_score))
        ranked = sorted(candidates, key=lambda p: _log_add(*candidates[p]), reverse=True)
        beam = {p: candidates[p] for p in ranked[:beam_width]}
    best = max(beam, key=lambda p: _log_add(*beam[p]))
    return "".join(VOCAB[token - 1] for token in best)


def _encode_png_b64(gray: np.ndarray) -> str:
    import cv2

    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Failed to encode mouth-crop preview PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def ensure_landmarker(path: Path) -> Path:
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LANDMARKER_URL, headers={"User-Agent": "Mozilla/5.0"})
    tmp = path.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(path)
    return path


class LipReadingService:
    """Lazy-loading, thread-safe local CPU inference for lip_3spk_450.pt / lip_5spk_450.pt."""

    def __init__(
        self,
        model_paths: dict[str, Path] | None = None,
        landmarker_path: Path | None = None,
    ) -> None:
        self.model_paths = dict(model_paths or DEFAULT_MODELS)
        self.landmarker_path = Path(landmarker_path or DEFAULT_LANDMARKER)
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._model_shas: dict[str, str] = {}

    @property
    def is_loaded(self) -> bool:
        return len(self._models) > 0

    def available_models(self) -> dict[str, bool]:
        return {key: path.is_file() for key, path in self.model_paths.items()}

    def missing_artifacts(self) -> list[str]:
        missing: list[str] = []
        for path in self.model_paths.values():
            if not path.is_file():
                missing.append(str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path))
        if not self.landmarker_path.is_file():
            missing.append(
                str(self.landmarker_path.relative_to(REPO_ROOT))
                if self.landmarker_path.is_relative_to(REPO_ROOT)
                else str(self.landmarker_path)
            )
        return missing

    def _build_model(self, multiscale: bool = False) -> Any:
        import torch
        import torch.nn as nn

        class MultiScaleBlock(nn.Module):
            def __init__(self, dilation: int) -> None:
                super().__init__()
                self.branches = nn.ModuleList([
                    nn.Conv1d(192, 64, kernel, dilation=dilation, padding=dilation * (kernel // 2))
                    for kernel in (3, 5, 7)
                ])
                self.norm = nn.LayerNorm(192)
                self.dropout = nn.Dropout(0.15)

            def forward(self, x: Any) -> Any:
                branches = torch.cat([layer(x.transpose(1, 2)) for layer in self.branches], dim=1)
                return self.norm(x + self.dropout(torch.nn.functional.gelu(branches.transpose(1, 2))))

        class LipReader(nn.Module):
            def __init__(self, use_multiscale: bool = False) -> None:
                super().__init__()
                self.multiscale = use_multiscale
                self.front = nn.Sequential(
                    nn.Conv3d(1, 32, (3, 5, 5), padding=(1, 2, 2)),
                    nn.BatchNorm3d(32),
                    nn.ReLU(),
                    nn.MaxPool3d((1, 2, 2)),
                    nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)),
                    nn.BatchNorm3d(64),
                    nn.ReLU(),
                    nn.MaxPool3d((1, 2, 2)),
                    nn.AdaptiveAvgPool3d((None, 4, 8)),
                )
                self.rnn = nn.LSTM(64 * 4 * 8, 256, 2, batch_first=True, bidirectional=True, dropout=0.3)
                if use_multiscale:
                    self.temporal = nn.Sequential(
                        nn.Linear(512, 192),
                        MultiScaleBlock(1),
                        MultiScaleBlock(2),
                        MultiScaleBlock(4),
                        nn.Linear(192, 512),
                    )
                self.out = nn.Linear(512, len(VOCAB) + 1)

            def forward(self, x: Any) -> Any:
                f = self.front(x).permute(0, 2, 1, 3, 4).flatten(2)
                hidden = self.rnn(f)[0]
                if self.multiscale:
                    hidden = hidden + self.temporal(hidden)
                return self.out(hidden).float().log_softmax(-1)

        return LipReader(use_multiscale=multiscale)

    def _ensure_model(self, model_key: str) -> Any:
        import torch

        if model_key not in self.model_paths:
            raise ValueError(f"Unknown lip-reading model: {model_key}")
        with self._lock:
            if model_key in self._models:
                return self._models[model_key]
            path = self.model_paths[model_key]
            if not path.is_file():
                raise FileNotFoundError(f"Missing lip-reading checkpoint: {path}")
            model = self._build_model(multiscale=(model_key == "lip_track2b"))
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            self._models[model_key] = model
            self._model_shas[model_key] = _sha256_prefix(path)
            return model

    def _extract_mouth_frames(self, video_path: Path, max_frames: int = 300) -> tuple[np.ndarray, int]:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        landmarker = ensure_landmarker(self.landmarker_path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(landmarker)),
            num_faces=1,
        )
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not decode the uploaded video file.")
        frames: list[np.ndarray] = []
        box: tuple[int, int, int, int] | None = None
        total = 0
        try:
            with vision.FaceLandmarker.create_from_options(opts) as detector:
                while total < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    if box is None or total % DETECT_EVERY == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        if res.face_landmarks:
                            lm = res.face_landmarks[0]
                            x1, y1 = lm[61].x * w, lm[61].y * h
                            x2, y2 = lm[291].x * w, lm[291].y * h
                            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                            bw = max(int(abs(x2 - x1) * 1.6), 40)
                            bh = bw // 2
                            box = (
                                max(0, cx - bw // 2),
                                max(0, cy - bh // 2),
                                min(w, cx + bw // 2),
                                min(h, cy + bh // 2),
                            )
                    total += 1
                    if box is None:
                        continue
                    crop = frame[box[1] : box[3], box[0] : box[2]]
                    if crop.size == 0:
                        continue
                    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (OUT_W, OUT_H))
                    frames.append(gray)
        finally:
            cap.release()
        if not frames:
            return np.empty((0, OUT_H, OUT_W), dtype=np.uint8), total
        return np.stack(frames).astype(np.uint8), total

    def predict(
        self,
        video_path: Path,
        model_key: Literal["lip_track2b", "multispeaker_aug", "3spk", "5spk"] = "lip_track2b",
        decoder: Literal["grid_grammar", "beam10", "greedy", "beam"] = "grid_grammar",
        reference: str | None = None,
    ) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        mouth_frames, total_frames = self._extract_mouth_frames(video_path)
        n_mouth = int(len(mouth_frames))
        if n_mouth < 10:
            raise ValueError(
                f"Only {n_mouth} usable mouth frame(s) detected out of {total_frames} frame(s). "
                "Upload a short, well-lit frontal video with a clearly visible face."
            )

        model = self._ensure_model(model_key)
        x = (torch.from_numpy(mouth_frames).float() / 255.0 - 0.5) / 0.5  # (T, 50, 100)
        x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, T, 50, 100)

        with self._lock, torch.inference_mode():
            logp = model(x)[0].cpu().numpy()

        norm_decoder = "beam10" if decoder == "beam" else decoder
        if norm_decoder == "grid_grammar":
            from lip_reading.grid_decoder import grid_decode_short_clips

            prediction = grid_decode_short_clips(logp)
        elif norm_decoder == "beam10":
            prediction = beam_decode(logp, BEAM_WIDTH)
        else:
            prediction = greedy_decode(logp)

        # Build filmstrip of up to MAX_PREVIEW_FRAMES evenly spaced mouth crops
        n_prev = min(MAX_PREVIEW_FRAMES, n_mouth)
        indices = np.linspace(0, n_mouth - 1, n_prev, dtype=int)
        previews = [_encode_png_b64(mouth_frames[int(i)]) for i in indices]

        ref_clean = (reference or "").strip() or None
        cer_val: float | None = None
        wer_val: float | None = None
        if ref_clean:
            cer_val, wer_val = compute_cer_wer(ref_clean, prediction)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        det_rate = round((n_mouth / total_frames) if total_frames > 0 else 0.0, 3)
        meta = MODEL_META[model_key]
        decoder_label = {
            "grid_grammar": "GRID Viterbi",
            "beam10": "CTC Beam (w=10)",
            "greedy": "CTC Greedy",
        }[norm_decoder]

        return {
            "prediction": prediction,
            "decoder": norm_decoder,
            "model": model_key,
            "model_name": meta["name"],
            "architecture": f"{meta['architecture']} + {decoder_label}",
            "model_file": self.model_paths[model_key].name,
            "mouth_frames": n_mouth,
            "total_frames": int(total_frames),
            "detection_rate": det_rate,
            "crop_previews": previews,
            "reference": ref_clean,
            "cer": cer_val,
            "wer": wer_val,
            "device": "cpu",
            "inference_ms": elapsed_ms,
            "warning": meta["warning"],
        }
