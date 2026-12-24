"""Local CPU inference service for Project 2: Photo Geolocation.

Supports dual models:
- Default: OpenCLIP ViT-B/32 (geo_mlp_50k.pt, p50 ~161 ms CPU) with
  temperature scaling and entropy-based selective prediction / abstention
  from artifacts/geolocation/geo_calibration.json.
- High-Accuracy (strict lazy-load): OpenCLIP ViT-L/14 (geo_mlp_vitl14.pt,
  laion2b_s32b_b82k, 768-d), loaded only when explicitly requested.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
GEO_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "geolocation"
DEFAULT_GEO_WEIGHTS = GEO_ARTIFACTS_DIR / "geo_mlp_50k.pt"
DEFAULT_GEO_VITL14_WEIGHTS = GEO_ARTIFACTS_DIR / "geo_vitl14_geodesic.pt"
DEFAULT_GEO_CELLS = GEO_ARTIFACTS_DIR / "geo_cells_1000.npz"
DEFAULT_GEO_CALIBRATION = GEO_ARTIFACTS_DIR / "geo_calibration.json"
DEFAULT_GEO_ABLATION = REPO_ROOT / "reports" / "geolocation" / "metrics" / "upgrade_2a_geolocation_ablation.json"

# Fallback calibration values from verified artifacts if JSON is absent.
FALLBACK_B32_CAL = {
    "temperature": 1.1910324328794826,
    "threshold": 0.4103348161075224,
    "label": "Low Confidence / Abstain",
}
FALLBACK_L14_CAL = {
    "temperature": 0.9590513952907697,
    "threshold": 0.48913802675814194,
    "label": "Low Confidence / Abstain",
}


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def aggregate_country_probs(
    probs: np.ndarray,
    cell_country: np.ndarray | None,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Sum softmax cell probabilities by ISO-2 country label (100% offline)."""
    if cell_country is None or len(cell_country) != len(probs):
        return []
    totals: dict[str, float] = defaultdict(float)
    for prob, raw_label in zip(probs.tolist(), cell_country.tolist()):
        label = raw_label.decode("utf-8") if isinstance(raw_label, bytes) else str(raw_label)
        label = label.strip() or "UNKNOWN"
        totals[label] += float(prob)
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [{"country": code, "probability": round(val, 6)} for code, val in ranked]


def compute_entropy_and_confidence(probs: np.ndarray) -> tuple[float, float]:
    """Return (Shannon entropy H(p), normalized entropy confidence 1 - H(p)/log(K))."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = float(np.log(max(len(p), 2)))
    norm_conf = float(np.clip(1.0 - (entropy / max_entropy), 0.0, 1.0))
    return entropy, norm_conf


GEO_MODEL_META: dict[str, dict[str, str]] = {
    "geomlp_spherical": {
        "name": "OpenCLIP ViT-B/32 + GeoMLP (Calibrated, Spherical Avg)",
        "architecture": "CLIP ViT-B/32 (512-d) -> MLP (1,000 cells) -> Calibrated Spherical Avg",
    },
    "geomlp_top1": {
        "name": "OpenCLIP ViT-B/32 + GeoMLP (Calibrated, Top-1 Cell)",
        "architecture": "CLIP ViT-B/32 (512-d) -> MLP (1,000 cells) -> Argmax Ablation",
    },
    "geomlp_vitl14": {
        "name": "OpenCLIP ViT-L/14 Geodesic (PIGEON tau=75 km)",
        "architecture": "CLIP ViT-L/14 (768-d) -> MLP (Geodesic tau=75 km) -> Spherical Avg",
    },
    "majority_baseline": {
        "name": "Majority-Cell Baseline",
        "architecture": "Non-learned Majority Proxy (geo_cells_1000.npz)",
    },
}


class _LazyClipHeadLocator:
    """Lazy-loading OpenCLIP + GeoMLP wrapper for arbitrary embedding dimension."""

    def __init__(
        self,
        arch: str,
        pretrained: str,
        embed_dim: int,
        weights_path: Path,
        cells_path: Path,
        device: str = "cpu",
    ) -> None:
        import open_clip
        import torch
        from geolocation.demo_gradio import GeoMLP

        self.device = device
        with np.load(cells_path, allow_pickle=False) as cells:
            self.C = cells["C"]
            self.cell_lat = cells["cell_lat"]
            self.cell_lon = cells["cell_lon"]
            self.cell_country = cells["cell_country"] if "cell_country" in cells.files else None

        n_cells = len(self.C)
        self.head = GeoMLP(in_dim=embed_dim, hidden=1024, n_classes=n_cells)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.head.load_state_dict(state, strict=True)
        self.head.to(self.device).eval()

        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained
        )
        self.clip_model = self.clip_model.to(self.device).eval()


class GeolocationService:
    """Lazy-loading, thread-safe dual-model wrapper around OpenCLIP + GeoMLP."""

    def __init__(
        self,
        weights_path: Path | None = None,
        vitl14_weights_path: Path | None = None,
        cells_path: Path | None = None,
        calibration_path: Path | None = None,
        ablation_path: Path | None = None,
    ) -> None:
        self.weights_path = Path(weights_path or os.environ.get("GEO_WEIGHTS", DEFAULT_GEO_WEIGHTS))
        self.vitl14_weights_path = Path(
            vitl14_weights_path or os.environ.get("GEO_VITL14_WEIGHTS", DEFAULT_GEO_VITL14_WEIGHTS)
        )
        self.cells_path = Path(cells_path or os.environ.get("GEO_CELLS", DEFAULT_GEO_CELLS))
        self.calibration_path = Path(
            calibration_path or os.environ.get("GEO_CALIBRATION", DEFAULT_GEO_CALIBRATION)
        )
        self.ablation_path = Path(ablation_path or DEFAULT_GEO_ABLATION)

        self._lock = threading.Lock()
        self._loaded = False
        self._locator: Any = None
        self._vitl14_loaded = False
        self._vitl14_locator: Any = None
        self._weights_sha: str = ""
        self._vitl14_weights_sha: str = ""
        self._cells_sha: str = ""

        self.b32_calibration = self._load_b32_calibration()
        self.l14_calibration = self._load_l14_calibration()

    def _load_b32_calibration(self) -> dict[str, Any]:
        if self.calibration_path.is_file():
            try:
                raw = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                abst = raw.get("abstention", {})
                return {
                    "temperature": float(raw.get("temperature", FALLBACK_B32_CAL["temperature"])),
                    "threshold": float(abst.get("threshold", FALLBACK_B32_CAL["threshold"])),
                    "label": str(abst.get("label", FALLBACK_B32_CAL["label"])),
                }
            except Exception:
                pass
        return dict(FALLBACK_B32_CAL)

    def _load_l14_calibration(self) -> dict[str, Any]:
        if self.ablation_path.is_file():
            try:
                raw = json.loads(self.ablation_path.read_text(encoding="utf-8"))
                # Track 2A upgrade_2a_geolocation_ablation.json stores geodesic seed runs.
                geo_runs = raw.get("metrics", {}).get("geodesic", [])
                if isinstance(geo_runs, list) and geo_runs and "temperature" in geo_runs[0]:
                    return {
                        "temperature": float(geo_runs[0]["temperature"]),
                        "threshold": FALLBACK_L14_CAL["threshold"],
                        "label": FALLBACK_L14_CAL["label"],
                    }
                cal = raw.get("calibration", {}).get("l14", {})
                rule = cal.get("chosen_rule", {})
                if "temperature" in cal and "threshold" in rule:
                    return {
                        "temperature": float(cal["temperature"]),
                        "threshold": float(rule["threshold"]),
                        "label": FALLBACK_L14_CAL["label"],
                    }
            except Exception:
                pass
        return dict(FALLBACK_L14_CAL)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_vitl14_loaded(self) -> bool:
        return self._vitl14_loaded

    def artifacts_exist(self) -> bool:
        return self.weights_path.is_file() and self.cells_path.is_file()

    def vitl14_available(self) -> bool:
        return self.vitl14_weights_path.is_file() and self.cells_path.is_file()

    def missing_artifacts(self) -> list[str]:
        missing = []
        if not self.weights_path.is_file():
            missing.append(
                str(self.weights_path.relative_to(REPO_ROOT))
                if self.weights_path.is_relative_to(REPO_ROOT)
                else str(self.weights_path)
            )
        if not self.cells_path.is_file():
            missing.append(
                str(self.cells_path.relative_to(REPO_ROOT))
                if self.cells_path.is_relative_to(REPO_ROOT)
                else str(self.cells_path)
            )
        return missing

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.artifacts_exist():
                raise FileNotFoundError(f"Missing geolocation artifacts: {self.missing_artifacts()}")
            from geolocation.demo_gradio import PhotoGeolocator

            self._locator = PhotoGeolocator(self.weights_path, self.cells_path, device="cpu")
            self._weights_sha = _sha256_prefix(self.weights_path)
            self._cells_sha = _sha256_prefix(self.cells_path)
            self._loaded = True

    def _ensure_vitl14_loaded(self) -> None:
        """Strictly lazy-load ViT-L/14 (1.71 GB backbone) only when requested."""
        if self._vitl14_loaded:
            return
        with self._lock:
            if self._vitl14_loaded:
                return
            if not self.vitl14_available():
                raise FileNotFoundError(
                    f"Missing ViT-L/14 geolocation weights or cells: {self.vitl14_weights_path}"
                )
            self._vitl14_locator = _LazyClipHeadLocator(
                arch="ViT-L-14",
                pretrained="laion2b_s32b_b82k",
                embed_dim=768,
                weights_path=self.vitl14_weights_path,
                cells_path=self.cells_path,
                device="cpu",
            )
            self._vitl14_weights_sha = _sha256_prefix(self.vitl14_weights_path)
            if not self._cells_sha:
                self._cells_sha = _sha256_prefix(self.cells_path)
            self._vitl14_loaded = True

    def _predict_majority_baseline(self, top_k: int, t0: float) -> dict[str, Any]:
        """Fast offline majority baseline using geo_cells_1000.npz without running OpenCLIP."""
        from collections import Counter

        if not self.cells_path.is_file():
            raise FileNotFoundError(f"Missing geo-cell file: {self.cells_path}")
        with np.load(self.cells_path, allow_pickle=False) as z:
            C = z["C"]
            cell_lat = z["cell_lat"]
            cell_lon = z["cell_lon"]
            cell_country = z["cell_country"] if "cell_country" in z.files else None

        labels = [
            (r.decode("utf-8") if isinstance(r, bytes) else str(r)).strip() or "UNKNOWN"
            for r in (cell_country.tolist() if cell_country is not None else ["UNKNOWN"] * len(C))
        ]
        counts = Counter(labels)
        top_country, top_count = counts.most_common(1)[0]
        matching_idx = np.array([i for i, lbl in enumerate(labels) if lbl == top_country], dtype=int)
        mean_xyz = C[matching_idx].mean(axis=0)
        mean_xyz = mean_xyz / np.linalg.norm(mean_xyz)
        sims = C[matching_idx] @ mean_xyz
        maj_cell = int(matching_idx[int(np.argmax(sims))])

        lat = float(cell_lat[maj_cell])
        lon = float(cell_lon[maj_cell])
        probs = np.zeros(len(C), dtype=np.float64)
        for country_code, cnt in counts.items():
            idxs = [i for i, lbl in enumerate(labels) if lbl == country_code]
            share = cnt / len(labels)
            probs[idxs] = share / len(idxs)
        probs = probs / probs.sum()

        entropy, norm_conf = compute_entropy_and_confidence(probs)
        n_show = max(1, min(int(top_k), 20))
        top_indices = np.argsort(probs)[::-1][:n_show]
        if maj_cell not in top_indices:
            top_indices[0] = maj_cell

        cells = [
            {
                "rank": rank,
                "cell_id": int(cid),
                "country": labels[int(cid)],
                "lat": round(float(cell_lat[cid]), 5),
                "lon": round(float(cell_lon[cid]), 5),
                "probability": round(float(probs[cid]), 6),
                "distance_from_top_km": 0.0
                if int(cid) == maj_cell
                else round(
                    float(
                        2.0
                        * 6371.0
                        * np.arcsin(
                            np.sqrt(
                                np.clip(
                                    np.sin(np.radians(cell_lat[cid] - lat) / 2.0) ** 2
                                    + np.cos(np.radians(lat))
                                    * np.cos(np.radians(cell_lat[cid]))
                                    * np.sin(np.radians(cell_lon[cid] - lon) / 2.0) ** 2,
                                    0.0,
                                    1.0,
                                )
                            )
                        )
                    ),
                    2,
                ),
                "included_in_average": int(cid) == maj_cell,
            }
            for rank, cid in enumerate(top_indices.tolist(), start=1)
        ]

        country_probs = [
            {"country": code, "probability": round(cnt / len(labels), 6)}
            for code, cnt in counts.most_common(5)
        ]
        meta = GEO_MODEL_META["majority_baseline"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model_id": "majority_baseline",
            "model_name": meta["name"],
            "architecture": meta["architecture"],
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "top_cell": maj_cell,
            "top_country": top_country,
            "top_probability": round(float(top_count / len(labels)), 6),
            "calibrated_top_probability": None,
            "calibrated_country_probability": None,
            "temperature": None,
            "entropy": round(entropy, 4),
            "norm_entropy_conf": round(norm_conf, 4),
            "abstention_threshold": None,
            "abstained": True,
            "abstention_label": "Non-Learned Baseline",
            "radius_km": 0.0,
            "country_probs": country_probs,
            "top_k": cells,
            "maps_url": f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}",
            "device": "cpu",
            "inference_ms": elapsed_ms,
            "checkpoint_info": {
                "cells": self.cells_path.name,
                "cells_sha256_prefix": self._cells_sha or _sha256_prefix(self.cells_path),
                "note": "Offline majority-country proxy (per-cell y_train counts not saved in npz)",
            },
            "warning": (
                "Baseline ignores the uploaded image completely! Used for educational contrast only. "
                "Saved majority-cell benchmark on 5,000 OSV-5M test photos: 9,129.38 km mean error, 331.70 Geoscore. "
                "Since per-cell y_train counts are not stored in geo_cells_1000.npz, this proxy uses the central cell "
                f"of the most frequent cell country ({top_country}, {top_count}/1000 cells)."
            ),
        }

    def _run_locator_prediction(
        self,
        locator: Any,
        image: Image.Image,
        top_k: int,
        radius_km: float,
        model_id: str,
        calibration: dict[str, Any],
        weights_name: str,
        weights_sha: str,
        run_note: str,
        warning: str,
        t0: float,
    ) -> dict[str, Any]:
        import torch
        from geolocation.demo_gradio import haversine_km, predict_point

        temperature = float(calibration["temperature"])
        threshold = float(calibration["threshold"])
        abstain_label = str(calibration["label"])

        with self._lock, torch.inference_mode():
            rgb = image.convert("RGB")
            tensor = locator.preprocess(rgb).unsqueeze(0).to(locator.device)
            feats = locator.clip_model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = locator.head(feats.float())
            probs = torch.softmax(logits / temperature, dim=-1).squeeze(0).cpu().numpy()

        if not np.isfinite(probs).all():
            raise ValueError("Model returned non-finite probabilities.")

        entropy, norm_conf = compute_entropy_and_confidence(probs)
        abstained = bool(norm_conf < threshold)

        top_k = max(1, min(int(top_k), 20))
        radius_km = max(50.0, min(float(radius_km), 5000.0))

        lat, lon, top_cell, top_indices = predict_point(
            probs,
            locator.C,
            locator.cell_lat,
            locator.cell_lon,
            k=top_k,
            radius_km=radius_km,
        )
        if model_id == "geomlp_top1":
            lat = float(locator.cell_lat[top_cell])
            lon = float(locator.cell_lon[top_cell])
            effective_radius = 0.0
        else:
            effective_radius = radius_km

        dists = haversine_km(
            locator.cell_lat[top_cell],
            locator.cell_lon[top_cell],
            locator.cell_lat[top_indices],
            locator.cell_lon[top_indices],
        )

        cells: list[dict[str, Any]] = []
        for rank, (cid, dist) in enumerate(zip(top_indices.tolist(), dists.tolist()), start=1):
            label = "UNKNOWN"
            if locator.cell_country is not None:
                raw = locator.cell_country[cid]
                label = (raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)).strip() or "UNKNOWN"
            included = (int(cid) == int(top_cell)) if model_id == "geomlp_top1" else bool(dist < radius_km)
            cells.append(
                {
                    "rank": rank,
                    "cell_id": int(cid),
                    "country": label,
                    "lat": round(float(locator.cell_lat[cid]), 5),
                    "lon": round(float(locator.cell_lon[cid]), 5),
                    "probability": round(float(probs[cid]), 6),
                    "distance_from_top_km": round(float(dist), 2),
                    "included_in_average": included,
                }
            )

        country_probs = aggregate_country_probs(probs, locator.cell_country, top_n=5)
        top_country = cells[0]["country"] if cells else "UNKNOWN"
        top_country_prob = country_probs[0]["probability"] if country_probs else float(probs[top_cell])
        maps_url = f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}"
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        meta = GEO_MODEL_META[model_id]

        return {
            "model_id": model_id,
            "model_name": meta["name"],
            "architecture": meta["architecture"],
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "top_cell": int(top_cell),
            "top_country": top_country,
            "top_probability": round(float(probs[top_cell]), 6),
            "calibrated_top_probability": round(float(probs[top_cell]), 6),
            "calibrated_country_probability": round(float(top_country_prob), 6),
            "temperature": round(temperature, 4),
            "entropy": round(entropy, 4),
            "norm_entropy_conf": round(norm_conf, 4),
            "abstention_threshold": round(threshold, 4),
            "abstained": abstained,
            "abstention_label": abstain_label if abstained else None,
            "radius_km": effective_radius,
            "country_probs": country_probs,
            "top_k": cells,
            "maps_url": maps_url,
            "device": str(locator.device),
            "inference_ms": elapsed_ms,
            "checkpoint_info": {
                "weights": weights_name,
                "weights_sha256_prefix": weights_sha,
                "cells": self.cells_path.name,
                "cells_sha256_prefix": self._cells_sha,
                "temperature": f"{temperature:.4f}",
                "run": run_note,
            },
            "warning": warning,
        }

    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        radius_km: float = 500.0,
        model_id: str = "geomlp_spherical",
    ) -> dict[str, Any]:
        if model_id not in GEO_MODEL_META:
            raise ValueError(f"Unsupported geolocation model_id '{model_id}'.")

        t0 = time.perf_counter()
        if model_id == "majority_baseline":
            return self._predict_majority_baseline(top_k=top_k, t0=t0)

        if model_id == "geomlp_vitl14":
            self._ensure_vitl14_loaded()
            return self._run_locator_prediction(
                locator=self._vitl14_locator,
                image=image,
                top_k=top_k,
                radius_km=radius_km,
                model_id=model_id,
                calibration=self.l14_calibration,
                weights_name=self.vitl14_weights_path.name,
                weights_sha=self._vitl14_weights_sha,
                run_note="upgrade_2a ViT-L/14 Geodesic tau=75 km (3-seed mean: 48.69% acc, 2562.28 Geoscore, 816.51 km median)",
                warning=(
                    "Track 2A winner: ViT-L/14 PIGEON Geodesic-Smoothed (tau=75 km, 3-seed mean: 48.69% country acc, "
                    "2,562.28 Geoscore, 816.51 km median error). Estimate only, not forensic proof."
                ),
                t0=t0,
            )

        self._ensure_loaded()
        warning = (
            "Top-1 ablation mode: returns the single highest-probability cell centroid without spherical averaging. "
            "Calibrated with T=1.191 (country ECE 2.61%). Estimate only, not forensic proof."
            if model_id == "geomlp_top1"
            else "Estimate only, not forensic proof. ViT-B/32 demo_retrain_50k with temperature calibration "
            "(T=1.191, country ECE 2.61%; selective acc 51.13% at 47.76% coverage)."
        )
        return self._run_locator_prediction(
            locator=self._locator,
            image=image,
            top_k=top_k,
            radius_km=radius_km,
            model_id=model_id,
            calibration=self.b32_calibration,
            weights_name=self.weights_path.name,
            weights_sha=self._weights_sha,
            run_note="demo_retrain_50k (calibrated T=1.191; country ECE 2.61%)",
            warning=warning,
            t0=t0,
        )
