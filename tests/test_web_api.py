"""Unit tests for the Forensic ML Suite FastAPI backend."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from web_api.app import app, geo_service
from web_api.services.geolocation import (
    GEO_MODEL_META,
    GeolocationService,
    aggregate_country_probs,
    compute_entropy_and_confidence,
)
from web_api.services.lip_reading import LipReadingService, compute_cer_wer

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] in ("local_cpu", "docs_only")
    assert "available_models" in body
    assert "geolocation_vitl14" in body["available_models"]
    assert "lip_reading_track2b" in body["available_models"]
    assert "lip_reading_multispeaker_aug" in body["available_models"]
    # Strict lazy-loading: ViT-L/14 must NOT be loaded at startup.
    assert body["loaded_models"]["geolocation_vitl14"] is False


def test_models_registry_pdf_numbering() -> None:
    res = client.get("/api/models")
    assert res.status_code == 200
    models = res.json()
    assert len(models) == 5
    assert models[0]["number"] == 1 and models[0]["id"] == "lip-reading"
    assert models[1]["number"] == 2 and models[1]["id"] == "geolocation"
    assert [m["status"] for m in models] == ["live", "live", "planned", "planned", "planned"]


def test_papers_path_traversal_blocked() -> None:
    res = client.get("/api/papers/..%2F..%2FREADME.md")
    assert res.status_code == 404


def test_aggregate_country_probs() -> None:
    probs = np.array([0.4, 0.25, 0.2, 0.15], dtype=np.float32)
    labels = np.array(["US", "JP", "US", "GB"])
    top = aggregate_country_probs(probs, labels, top_n=2)
    assert top[0]["country"] == "US"
    assert abs(top[0]["probability"] - 0.6) < 1e-5
    assert top[1]["country"] == "JP"


def test_compute_cer_wer() -> None:
    cer_val, wer_val = compute_cer_wer("set red by i zero again", "set red by i zero again")
    assert cer_val == 0.0
    assert wer_val == 0.0
    cer2, wer2 = compute_cer_wer("hello world", "hello there")
    assert cer2 > 0
    assert wer2 == 50.0


def test_geolocation_rejects_bad_header() -> None:
    res = client.post(
        "/api/geolocation/predict",
        files={"image": ("fake.jpg", b"not-a-real-jpeg", "image/jpeg")},
    )
    assert res.status_code == 400


def _make_test_jpeg() -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(110, 140, 120)).save(buf, format="JPEG")
    return buf.getvalue()


def test_geolocation_majority_baseline() -> None:
    res = client.post(
        "/api/geolocation/predict",
        files={"image": ("test.jpg", _make_test_jpeg(), "image/jpeg")},
        data={"model_id": "majority_baseline"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["model_id"] == "majority_baseline"
    assert "Baseline" in body["model_name"]
    assert body["architecture"]
    assert body["top_country"] == "US"
    assert len(body["top_k"]) == 5


def test_geolocation_invalid_model_id_rejected() -> None:
    res = client.post(
        "/api/geolocation/predict",
        files={"image": ("test.jpg", _make_test_jpeg(), "image/jpeg")},
        data={"model_id": "nonexistent_model"},
    )
    assert res.status_code == 422


def test_geolocation_spherical_and_top1_models() -> None:
    jpeg = _make_test_jpeg()
    res_sph = client.post(
        "/api/geolocation/predict",
        files={"image": ("test.jpg", jpeg, "image/jpeg")},
        data={"model_id": "geomlp_spherical"},
    )
    res_top1 = client.post(
        "/api/geolocation/predict",
        files={"image": ("test.jpg", jpeg, "image/jpeg")},
        data={"model_id": "geomlp_top1"},
    )
    assert res_sph.status_code == 200, res_sph.text
    assert res_top1.status_code == 200, res_top1.text
    b_sph = res_sph.json()
    b_top1 = res_top1.json()
    assert b_sph["model_id"] == "geomlp_spherical"
    assert b_top1["model_id"] == "geomlp_top1"
    assert b_sph["top_cell"] == b_top1["top_cell"]
    assert b_top1["radius_km"] == 0.0
    assert sum(1 for c in b_top1["top_k"] if c["included_in_average"]) == 1
    # Calibration and abstention fields present and consistent
    for body in (b_sph, b_top1):
        assert body["temperature"] is not None and body["temperature"] > 1.0
        assert body["entropy"] is not None and body["entropy"] >= 0.0
        assert body["norm_entropy_conf"] is not None
        assert 0.0 <= body["norm_entropy_conf"] <= 1.0
        assert body["abstention_threshold"] is not None
        assert isinstance(body["abstained"], bool)
        assert body["abstained"] == (body["norm_entropy_conf"] < body["abstention_threshold"])
        assert body["calibrated_top_probability"] == body["top_probability"]


def test_entropy_and_confidence_bounds() -> None:
    uniform = np.full(1000, 1.0 / 1000.0, dtype=np.float64)
    peaked = np.zeros(1000, dtype=np.float64)
    peaked[0] = 1.0
    _, conf_u = compute_entropy_and_confidence(uniform)
    _, conf_p = compute_entropy_and_confidence(peaked)
    assert conf_u < 1e-6
    assert conf_p > 0.999


def test_geolocation_vitl14_lazy_load_mocked(monkeypatch) -> None:
    """Verify ViT-L/14 route, calibration, and lazy-load without downloading 1.71 GB backbone."""
    import torch
    from PIL import Image

    assert "geomlp_vitl14" in GEO_MODEL_META
    assert geo_service.is_vitl14_loaded is False

    class _DummyClip:
        def encode_image(self, x):
            return torch.ones((1, 768), dtype=torch.float32)

    class _DummyHead:
        def __call__(self, feats):
            logits = torch.zeros((1, 1000), dtype=torch.float32)
            logits[0, 0] = 12.0  # confident prediction
            return logits

    class _DummyLocator:
        def __init__(self):
            self.device = "cpu"
            self.clip_model = _DummyClip()
            self.head = _DummyHead()
            self.preprocess = lambda img: torch.zeros((3, 224, 224), dtype=torch.float32)
            with np.load(geo_service.cells_path, allow_pickle=False) as z:
                self.C = z["C"]
                self.cell_lat = z["cell_lat"]
                self.cell_lon = z["cell_lon"]
                self.cell_country = z["cell_country"]

    svc = GeolocationService()
    assert svc.is_vitl14_loaded is False

    def _fake_load():
        svc._vitl14_locator = _DummyLocator()
        svc._vitl14_weights_sha = "mocked_sha"
        svc._cells_sha = "mocked_cells"
        svc._vitl14_loaded = True

    monkeypatch.setattr(svc, "_ensure_vitl14_loaded", _fake_load)
    assert svc.vitl14_weights_path.name == "geo_vitl14_geodesic.pt"
    out = svc.predict(Image.new("RGB", (32, 32)), model_id="geomlp_vitl14")
    assert svc.is_vitl14_loaded is True
    assert out["model_id"] == "geomlp_vitl14"
    assert "Geodesic" in out["model_name"]
    assert out["abstained"] is False
    assert abs(out["temperature"] - svc.l14_calibration["temperature"]) < 1e-3
    assert abs(out["abstention_threshold"] - svc.l14_calibration["threshold"]) < 1e-3


def test_lip_track2b_cpu_load_and_forward() -> None:
    import torch

    svc = LipReadingService()
    assert svc.available_models()["lip_track2b"] is True
    model = svc._ensure_model("lip_track2b")
    assert getattr(model, "multiscale", False) is True
    dummy = torch.zeros((1, 1, 24, 50, 100), dtype=torch.float32)
    with torch.inference_mode():
        out = model(dummy)
    assert out.shape == (1, 24, 28)
    assert torch.isfinite(out).all()


def test_grid_decoder_returns_valid_sentence() -> None:
    from lip_reading.grid_decoder import grid_decode_short_clips, is_grid_sentence

    rng = np.random.default_rng(0)
    log_probs = rng.normal(size=(40, 28))
    log_probs = log_probs - np.log(np.exp(log_probs).sum(axis=1, keepdims=True))
    decoded = grid_decode_short_clips(log_probs)
    assert is_grid_sentence(decoded), f"Unexpected decoded string: {decoded!r}"


def test_lip_reading_invalid_options_rejected() -> None:
    r1 = client.post(
        "/api/lip-reading/predict",
        files={"video": ("clip.mp4", b"dummy", "video/mp4")},
        data={"model": "bad_model", "decoder": "grid_grammar"},
    )
    r2 = client.post(
        "/api/lip-reading/predict",
        files={"video": ("clip.mp4", b"dummy", "video/mp4")},
        data={"model": "multispeaker_aug", "decoder": "bad_decoder"},
    )
    assert r1.status_code == 422
    assert r2.status_code == 422


def test_static_routes_and_assets_200() -> None:
    for url in [
        "/web/index.html",
        "/web/styles.css",
        "/web/js/app.js",
        "/web/js/api.js",
        "/web/js/components/globe_canvas.js",
        "/web/js/components/map_svg.js",
        "/web/js/views/overview.js",
        "/web/js/views/geolocation.js",
        "/web/js/views/lip_reading.js",
        "/web/js/views/roadmap.js",
        "/web/js/views/papers.js",
        "/web/data/suite_roadmap.json",
        "/web/data/research_digests.json",
        "/api/papers",
        "/api/models",
        "/api/health",
    ]:
        r = client.get(url)
        assert r.status_code == 200, f"{url} -> {r.status_code}"
