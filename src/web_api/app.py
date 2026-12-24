"""FastAPI application serving the Forensic ML Suite UI and local CPU inference."""

from __future__ import annotations

import importlib.util
import io
import os
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from web_api.schemas import (
    GeolocationResponse,
    HealthResponse,
    LipReadingResponse,
    ModelEntry,
    PaperCatalogItem,
)
from web_api.services.geolocation import GeolocationService
from web_api.services.lip_reading import LipReadingService

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"
REPORTS_DIR = REPO_ROOT / "reports"
DOCS_DIR = REPO_ROOT / "docs"

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 25 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mpg", ".mpeg", ".webm", ".mov", ".avi"}

PAPER_CATALOG: list[dict[str, str | None]] = [
    {
        "slug": "master-paper",
        "kind": "project_paper",
        "title": "Forensic ML Master Paper",
        "subtitle": "Unified technical report covering the Forensic ML Suite.",
        "path": "docs/forensic-ml-master-paper.md",
        "arxiv": None,
    },
    {
        "slug": "study-guide-th",
        "kind": "analysis",
        "title": "Thai Study Companion — Forensic ML Guide",
        "subtitle": "Thai-language study guide explaining concepts, math, and limitations.",
        "path": "docs/forensic-ml-study-guide-th.md",
        "arxiv": None,
    },
    {
        "slug": "lip-reading-paper",
        "kind": "project_paper",
        "title": "Project 1: Read Lips From Silent Video",
        "subtitle": "Speaker-disjoint GRID corpus study (3D CNN + BiLSTM + CTC).",
        "path": "docs/lip-reading-paper.md",
        "arxiv": None,
    },
    {
        "slug": "photo-geolocation-paper",
        "kind": "project_paper",
        "title": "Project 2: Photo Geolocation",
        "subtitle": "OSV-5M spherical cell classification with Frozen OpenCLIP ViT-B/32.",
        "path": "docs/photo-geolocation-paper.md",
        "arxiv": None,
    },
    {
        "slug": "country-confusions",
        "kind": "analysis",
        "title": "Photo Geolocation Country Confusion Analysis",
        "subtitle": "Aggregate error breakdown on demo_retrain_50k (5,000 OSV-5M test photos).",
        "path": "docs/photo-country-confusions.md",
        "arxiv": None,
    },
]

geo_service = GeolocationService()
lip_service = LipReadingService()

app = FastAPI(
    title="Forensic ML Suite",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url=None,
)


def _missing_deps() -> list[str]:
    checks = {
        "torch": "torch",
        "open_clip": "open-clip-torch",
        "mediapipe": "mediapipe",
        "cv2": "opencv-python-headless",
        "PIL": "Pillow",
        "numpy": "numpy",
    }
    return [pkg for mod, pkg in checks.items() if importlib.util.find_spec(mod) is None]


def _check_image_magic(data: bytes) -> bool:
    return (
        data.startswith(b"\xff\xd8\xff")  # JPEG
        or data.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")  # WebP
    )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/web/index.html", status_code=302)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    missing_deps = _missing_deps()
    missing_artifacts = geo_service.missing_artifacts() + lip_service.missing_artifacts()
    lip_avail = lip_service.available_models()
    geo_avail = geo_service.artifacts_exist()
    can_infer = (len(missing_deps) == 0) and (geo_avail or any(lip_avail.values()))
    status: Literal["ok", "degraded"] = "ok" if (geo_avail and any(lip_avail.values()) and not missing_deps) else "degraded"
    return HealthResponse(
        status=status,
        mode="local_cpu" if can_infer else "docs_only",
        loaded_models={
            "lip_reading": lip_service.is_loaded,
            "geolocation": geo_service.is_loaded,
            "geolocation_vitl14": geo_service.is_vitl14_loaded,
        },
        available_models={
            "lip_reading_track2b": lip_avail.get("lip_track2b", False),
            "lip_reading_multispeaker_aug": lip_avail.get("multispeaker_aug", False),
            "lip_reading_3spk": lip_avail.get("3spk", False),
            "lip_reading_5spk": lip_avail.get("5spk", False),
            "geolocation": geo_avail,
            "geolocation_vitl14": geo_service.vitl14_available(),
        },
        missing_deps=missing_deps,
        missing_artifacts=missing_artifacts,
    )


@app.get("/api/models", response_model=list[ModelEntry])
def list_models() -> list[ModelEntry]:
    missing_deps = _missing_deps()
    lip_avail = lip_service.available_models()
    geo_ready = geo_service.artifacts_exist() and ("torch" not in missing_deps and "open-clip-torch" not in missing_deps)
    lip_ready = any(lip_avail.values()) and ("torch" not in missing_deps and "mediapipe" not in missing_deps and "opencv-python-headless" not in missing_deps)

    return [
        ModelEntry(
            id="lip-reading",
            number=1,
            route="#/lip-reading",
            name="Read Lips From Silent Video",
            short_name="01 Read Lips",
            status="live",
            available=lip_ready,
            task="Sequence-to-text from silent mouth crops (no audio)",
            model_summary="MediaPipe FaceLandmarker -> Conv3D + BiLSTM + MS-TCN Residual + GRID Viterbi",
            dataset="GRID Audio-Visual Speech Corpus (16-spk train, s2 dev, s7/s8 test)",
            license="CC BY 4.0",
            metrics_summary="Track 2B s7/s8: 49.08% WER (-42.75 pts vs baseline), 30.21% CER (GRID Viterbi)",
            checkpoints=["lip_track2b.pt", "lip_multispeaker_aug.pt", "lip_3spk_450.pt"],
            endpoint="/api/lip-reading/predict",
            caveat="Fixed 6-word GRID grammar in studio lighting; educational demo, not CCTV-ready.",
        ),
        ModelEntry(
            id="geolocation",
            number=2,
            route="#/geolocation",
            name="Photo Geolocation",
            short_name="02 Geolocation",
            status="live",
            available=geo_ready,
            task="Calibrated spherical geo-cell classification with geodesic smoothing & abstention",
            model_summary="Default ViT-B/32 (T=1.191) + lazy ViT-L/14 Geodesic (tau=75 km, 1,000 cells)",
            dataset="OpenStreetView-5M subset (50k train / 5k cal / 5k test)",
            license="CC BY-SA 4.0",
            metrics_summary="B/32 ECE 2.61% (37.4% acc) | L/14 Geodesic 48.69% acc, 2,562.28 Geoscore, 816.51 km median",
            checkpoints=["geo_mlp_50k.pt", "geo_vitl14_geodesic.pt", "geo_cells_1000.npz", "geo_calibration.json"],
            endpoint="/api/geolocation/predict",
            caveat="Estimate only, not forensic proof; abstains automatically when entropy confidence is low.",
        ),
        ModelEntry(
            id="sketch-to-photo",
            number=3,
            route="#/suite",
            name="Sketch-to-Photo Face Matching",
            short_name="03 Sketch-to-Photo",
            status="planned",
            available=False,
            task="Cross-modal retrieval: witness sketch -> ranked suspect photo gallery",
            model_summary="Dual InceptionResnetV1 (VGGFace2) + InfoNCE contrastive loss (t=0.07)",
            dataset="CUHK Face Sketch Database (CUFS — start with 188 CUHK students)",
            license="Research / CUHK terms (AR & XM2VTS separate)",
            metrics_summary="Target: Rank-1 & Rank-10 accuracy + distractor gallery",
            checkpoints=[],
            endpoint="/api/sketch/match",
            caveat="Small test galleries inflate Rank-1; add distractor photos for honest evaluation.",
        ),
        ModelEntry(
            id="steganalysis",
            number=4,
            route="#/suite",
            name="Hidden Message Detection (Steganalysis)",
            short_name="04 Steganalysis",
            status="planned",
            available=False,
            task="4-class JPEG classification: Cover, J-MiPOD, J-UNIWARD, UERD",
            model_summary="EfficientNet-B0 (consider stride-1 first layer to keep pixel traces)",
            dataset="ALASKA2 Image Steganalysis (75k clean x 3 stego versions)",
            license="CC BY-NC-ND 4.0 (education & research only)",
            metrics_summary="Target: AUC using 1 - P(clean), overall & per JPEG quality (75/90/95)",
            checkpoints=[],
            endpoint="/api/stego/scan",
            caveat="Never resize or re-save JPEGs; split strictly by image ID.",
        ),
        ModelEntry(
            id="bullet-casing",
            number=5,
            route="#/suite",
            name="Bullet Casing Matching",
            short_name="05 Bullet Casing",
            status="planned",
            available=False,
            task="Verification: same gun or not from 3D X3P breech-face surface scans",
            model_summary="Rotation-correlation baseline + Siamese ResNet-18 (in_chans=1, contrastive)",
            dataset="NIST Ballistics Toolmark Research Database (NRBTD)",
            license="Public NIST research database",
            metrics_summary="Target: ROC AUC on unseen guns (separate consecutive slides/barrels)",
            checkpoints=[],
            endpoint="/api/ballistics/compare",
            caveat="Few guns per study can overfit Siamese nets; baseline comparison is essential.",
        ),
    ]


@app.post("/api/geolocation/predict", response_model=GeolocationResponse)
async def predict_geolocation(
    image: UploadFile = File(...),
    top_k: int = Form(5),
    radius_km: float = Form(500.0),
    model_id: Literal["geomlp_spherical", "geomlp_top1", "geomlp_vitl14", "majority_baseline"] = Form(
        "geomlp_spherical"
    ),
) -> GeolocationResponse:
    if image.content_type and image.content_type not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(status_code=400, detail="Unsupported image type. Use JPEG, PNG, or WebP.")
    data = await image.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
    if not _check_image_magic(data):
        raise HTTPException(status_code=400, detail="File header does not match a valid JPEG, PNG, or WebP image.")
    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            pil_img.load()
            result = geo_service.predict(pil_img, top_k=top_k, radius_km=radius_km, model_id=model_id)
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Geolocation inference failed: {exc}") from exc
    return GeolocationResponse(**result)


@app.post("/api/lip-reading/predict", response_model=LipReadingResponse)
async def predict_lip_reading(
    video: UploadFile = File(...),
    model: Literal["lip_track2b", "multispeaker_aug", "3spk", "5spk"] = Form("lip_track2b"),
    decoder: Literal["grid_grammar", "beam10", "greedy", "beam"] = Form("grid_grammar"),
    reference: str | None = Form(None),
) -> LipReadingResponse:
    suffix = Path(video.filename or "clip.mp4").suffix.lower() or ".mp4"
    if suffix not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported video extension '{suffix}'. Use MP4, MPG, WebM, MOV, or AVI.")
    data = await video.read(MAX_VIDEO_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds the 25 MB upload limit.")

    with tempfile.TemporaryDirectory(prefix="forensic_lip_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"input{suffix}"
        tmp_path.write_bytes(data)
        try:
            result = lip_service.predict(tmp_path, model_key=model, decoder=decoder, reference=reference)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lip-reading inference failed: {exc}") from exc
    return LipReadingResponse(**result)


@app.get("/api/papers", response_model=list[PaperCatalogItem])
def list_papers() -> list[PaperCatalogItem]:
    items: list[PaperCatalogItem] = []
    for entry in PAPER_CATALOG:
        rel_path = entry["path"]
        exists = bool(rel_path and (REPO_ROOT / rel_path).is_file())
        if entry["slug"] == "master-paper" and not exists:
            # Skip master paper entry only in UI fallback? No, expose available=False cleanly.
            pass
        items.append(
            PaperCatalogItem(
                slug=str(entry["slug"]),
                kind=entry["kind"],  # type: ignore[arg-type]
                title=str(entry["title"]),
                subtitle=str(entry["subtitle"]),
                source_path=rel_path,
                arxiv=entry["arxiv"],
                available=exists,
            )
        )
    return items


@app.get("/api/papers/{slug}")
def read_paper(slug: str) -> JSONResponse:
    match = next((entry for entry in PAPER_CATALOG if entry["slug"] == slug), None)
    if match is None or not match["path"]:
        raise HTTPException(status_code=404, detail="Paper not found.")
    full_path = (REPO_ROOT / match["path"]).resolve()
    if not full_path.is_relative_to(REPO_ROOT.resolve()) or not full_path.is_file():
        raise HTTPException(status_code=404, detail="Paper file is not available in this repository yet.")
    content = full_path.read_text(encoding="utf-8")
    return JSONResponse(
        {
            "slug": match["slug"],
            "title": match["title"],
            "subtitle": match["subtitle"],
            "source_path": match["path"],
            "content": content,
        }
    )


# Mount static directories
if WEB_DIR.is_dir():
    app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
if REPORTS_DIR.is_dir():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
if DOCS_DIR.is_dir():
    app.mount("/docs-files", StaticFiles(directory=str(DOCS_DIR)), name="docs-files")
