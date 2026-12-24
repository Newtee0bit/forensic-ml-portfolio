"""Pydantic response schemas for the Forensic ML Suite API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mode: Literal["local_cpu", "docs_only"]
    loaded_models: dict[str, bool]
    available_models: dict[str, bool]
    missing_deps: list[str]
    missing_artifacts: list[str]


class ModelEntry(BaseModel):
    id: str
    number: int
    route: str
    name: str
    short_name: str
    status: Literal["live", "planned"]
    available: bool
    task: str
    model_summary: str
    dataset: str
    license: str
    metrics_summary: str
    checkpoints: list[str]
    endpoint: str | None = None
    caveat: str


class CountryProb(BaseModel):
    country: str
    probability: float


class GeoCellPrediction(BaseModel):
    rank: int
    cell_id: int
    country: str
    lat: float
    lon: float
    probability: float
    distance_from_top_km: float
    included_in_average: bool


class GeolocationResponse(BaseModel):
    model_id: Literal["geomlp_spherical", "geomlp_top1", "geomlp_vitl14", "majority_baseline"]
    model_name: str
    architecture: str
    lat: float
    lon: float
    top_cell: int
    top_country: str
    top_probability: float
    calibrated_top_probability: float | None = None
    calibrated_country_probability: float | None = None
    temperature: float | None = None
    entropy: float | None = None
    norm_entropy_conf: float | None = None
    abstention_threshold: float | None = None
    abstained: bool = False
    abstention_label: str | None = None
    radius_km: float
    country_probs: list[CountryProb]
    top_k: list[GeoCellPrediction]
    maps_url: str
    device: str
    inference_ms: float
    checkpoint_info: dict[str, str]
    warning: str


class LipReadingResponse(BaseModel):
    prediction: str
    decoder: Literal["grid_grammar", "beam10", "greedy", "beam"]
    model: Literal["lip_track2b", "multispeaker_aug", "3spk", "5spk"]
    model_name: str
    architecture: str
    model_file: str
    mouth_frames: int
    total_frames: int
    detection_rate: float
    crop_previews: list[str]
    reference: str | None = None
    cer: float | None = None
    wer: float | None = None
    device: str
    inference_ms: float
    warning: str


class PaperCatalogItem(BaseModel):
    slug: str
    kind: Literal["project_paper", "analysis", "research_digest"]
    title: str
    subtitle: str
    source_path: str | None = None
    arxiv: str | None = None
    available: bool
