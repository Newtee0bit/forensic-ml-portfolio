"""Standalone Gradio demo for Project 1: Photo Geolocation.

Loads a trained GeoMLP checkpoint (geo_mlp_50k.pt), spherical geo-cell
centroids (geo_cells_1000.npz), and frozen OpenCLIP ViT-B/32 to predict
GPS coordinates, country, and a Google Maps link from a street photo.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

import torch
import torch.nn as nn

if TYPE_CHECKING:
    import gradio as gr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent if SCRIPT_DIR.parent.name == "src" else SCRIPT_DIR
DEFAULT_WEIGHTS = REPO_ROOT / "artifacts" / "geolocation" / "geo_mlp_50k.pt"
DEFAULT_CELLS = REPO_ROOT / "artifacts" / "geolocation" / "geo_cells_1000.npz"


class GeoMLP(nn.Module):
    """MLP classification head matching src/geolocation/train_eval.py."""

    def __init__(self, in_dim: int = 512, hidden: int = 1024, n_classes: int = 1000) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in kilometers on Earth (R = 6371 km)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def predict_point(
    probs: np.ndarray,
    C: np.ndarray,
    cell_lat: np.ndarray,
    cell_lon: np.ndarray,
    k: int = 5,
    radius_km: float = 500.0,
) -> tuple[float, float, int, np.ndarray]:
    """Probability-weighted spherical average of top-k cells within radius_km of top-1."""
    top = np.argsort(probs)[::-1][:k]
    dists = haversine_km(cell_lat[top[0]], cell_lon[top[0]], cell_lat[top], cell_lon[top])
    near = top[dists < radius_km]
    xyz = (C[near] * probs[near, None]).sum(axis=0)
    xyz = xyz / np.linalg.norm(xyz)
    lat = float(np.degrees(np.arcsin(np.clip(xyz[2], -1.0, 1.0))))
    lon = float(np.degrees(np.arctan2(xyz[1], xyz[0])))
    return lat, lon, int(top[0]), top


def resolve_country(lat: float, lon: float, top_cell: int, cell_country: np.ndarray | None) -> str:
    """Prefer the training cell's country label; otherwise estimate from the pin."""
    if cell_country is not None:
        label = cell_country[top_cell]
        if isinstance(label, bytes):
            label = label.decode("utf-8")
        label = str(label).strip()
        if label and label.upper() != "UNKNOWN":
            return f"{label} (training majority for top-1 cell)"

    try:
        import reverse_geocoder
    except ImportError:
        return "Unavailable (no cell label or offline geocoder)"

    hit = reverse_geocoder.search((lat, lon), mode=1, verbose=False)[0]
    return f"{hit['cc']} (nearest-city estimate: {hit['name']})"


class PhotoGeolocator:
    """Loads CLIP ViT-B/32 + GeoMLP + geo-cells once and serves predictions."""

    def __init__(self, weights_path: Path, cells_path: Path, device: str | None = None) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found at {weights_path}. "
                "Download geo_mlp_50k.pt from Colab (see geo_train_eval.py) or pass --weights."
            )
        if not cells_path.is_file():
            raise FileNotFoundError(
                f"Geo-cell centroids not found at {cells_path}. "
                "Download geo_cells_1000.npz from Colab (see geo_train_eval.py) or pass --cells."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        with np.load(cells_path, allow_pickle=False) as cells:
            required = {"C", "cell_lat", "cell_lon"}
            if not required.issubset(cells.files):
                raise ValueError(f"Missing geo-cell arrays: {', '.join(sorted(required.difference(cells.files)))}")
            self.C = cells["C"]
            self.cell_lat = cells["cell_lat"]
            self.cell_lon = cells["cell_lon"]
            self.cell_country = cells["cell_country"] if "cell_country" in cells.files else None

        if self.C.ndim != 2 or self.C.shape[1] != 3 or not len(self.C):
            raise ValueError("C must contain one Cartesian centroid (x, y, z) per geo-cell.")
        n_cells = len(self.C)
        if self.cell_lat.shape != (n_cells,) or self.cell_lon.shape != (n_cells,):
            raise ValueError("cell_lat and cell_lon must contain one value per geo-cell.")
        if self.cell_country is not None and self.cell_country.shape != (n_cells,):
            raise ValueError("cell_country must contain one label per geo-cell.")
        if not all(np.isfinite(values).all() for values in (self.C, self.cell_lat, self.cell_lon)):
            raise ValueError("Geo-cell coordinates must be finite.")

        self.head = GeoMLP(n_classes=n_cells)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        try:
            self.head.load_state_dict(state)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{weights_path} must be the GeoMLP state_dict for the {n_cells} cells in {cells_path}."
            ) from exc
        self.head.to(self.device).eval()

        import open_clip

        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self.clip_model = self.clip_model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image: Image.Image | None) -> tuple[str, str, list[list[Any]]]:
        if image is None:
            return "Upload a street-view photo to predict its location.", "", []

        img_tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        feats = self.clip_model.encode_image(img_tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        logits = self.head(feats.float())
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        if not np.isfinite(probs).all():
            raise ValueError("The model returned non-finite cell probabilities.")

        lat, lon, top_cell, top_k = predict_point(probs, self.C, self.cell_lat, self.cell_lon)
        country = resolve_country(lat, lon, top_cell, self.cell_country)
        maps_url = f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}"

        summary = (
            f"### Predicted Location\n"
            f"- **Country / Region:** `{country}`\n"
            f"- **Coordinates:** `{lat:.5f}, {lon:.5f}`\n"
            f"- **Top-1 Cell Probability:** `{probs[top_cell] * 100:.2f}%` (Cell #{top_cell})\n"
            f"- **Google Maps:** [Open predicted pin in Google Maps]({maps_url})"
        )

        rows = [
            [
                rank,
                int(cid),
                f"{float(self.cell_lat[cid]):.4f}",
                f"{float(self.cell_lon[cid]):.4f}",
                f"{float(probs[cid]) * 100:.2f}%",
            ]
            for rank, cid in enumerate(top_k, start=1)
        ]
        return summary, maps_url, rows


def build_interface(locator: PhotoGeolocator) -> gr.Blocks:
    import gradio as gr

    with gr.Blocks(title="Photo Geolocation Demo (CLIP ViT-B/32 + GeoMLP)") as demo:
        gr.Markdown(
            "# Photo Geolocation Demo\n"
            "Upload a street-level photo to predict its GPS coordinates, country, and Google Maps link "
            "using **Frozen OpenCLIP ViT-B/32** + **1,000 Spherical Geo-Cells** + **GeoMLP**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Upload Street Photo")
                run_btn = gr.Button("Predict Location", variant="primary")
            with gr.Column(scale=1):
                summary_out = gr.Markdown(label="Prediction")
                maps_out = gr.Textbox(label="Google Maps URL", interactive=False)
                topk_out = gr.Dataframe(
                    headers=["Rank", "Cell ID", "Lat", "Lon", "Probability"],
                    label="Top-5 Candidate Geo-Cells",
                    interactive=False,
                )

        run_btn.click(
            fn=locator.predict,
            inputs=[image_in],
            outputs=[summary_out, maps_out, topk_out],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Photo Geolocation Gradio Demo.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to geo_mlp_50k.pt")
    parser.add_argument("--cells", type=Path, default=DEFAULT_CELLS, help="Path to geo_cells_1000.npz")
    parser.add_argument("--image", type=Path, help="Run one prediction from a local image and exit")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image is not None:
        with Image.open(args.image) as image:
            locator = PhotoGeolocator(args.weights, args.cells)
            summary, _, rows = locator.predict(image)
        print(summary)
        for rank, cell_id, lat, lon, probability in rows:
            print(f"{rank}. Cell #{cell_id}: {lat}, {lon} ({probability})")
        return

    locator = PhotoGeolocator(args.weights, args.cells)
    demo = build_interface(locator)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
