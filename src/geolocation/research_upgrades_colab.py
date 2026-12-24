"""Train controlled geographic-target and GPS-contrastive heads on frozen features.

Run on Colab with the work directory set to /content. Prepare inputs with
GEO_L14_FEATURES_ONLY=1 in backbone_ablation_colab.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .calibration import confidence_scores, ece, evaluate_split, fit_temperature

SEEDS = (42, 43, 44)
TAUS_KM = (75, 150, 300)
COUNTS = {"train": 50000, "cal": 5000, "test": 5000}
EPOCHS = 20
BATCH = 512
DEVICE = "cuda"


class GeoMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 1024), nn.BatchNorm1d(1024), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(1024, 1000),
        )

    def forward(self, x):
        return self.net(x)


class GPSContrastive(nn.Module):
    """Separate RFF branches over unit-sphere XYZ, summed before normalization."""

    def __init__(self):
        super().__init__()
        scales = torch.tensor([1.0, 4.0, 16.0])[:, None, None]
        self.register_buffer("frequencies", torch.randn(3, 3, 64) * scales)
        self.location_branches = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
            for _ in range(3)
        )
        self.image_projection = nn.Sequential(
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 128)
        )

    def encode_location(self, xyz):
        phases = 2 * math.pi * torch.einsum("ni,sif->snf", xyz, self.frequencies)
        encoded = torch.cat((phases.cos(), phases.sin()), dim=-1)
        branches = [layer(features) for layer, features in zip(self.location_branches, encoded)]
        return F.normalize(torch.stack(branches).sum(0), dim=-1)

    def encode_image(self, x):
        return F.normalize(self.image_projection(x), dim=-1)

    def forward(self, x, gallery):
        return self.encode_image(x) @ gallery.T / 0.07


def geodesic_targets(xyz, centers, tau):
    # The chord on a unit sphere yields the same great-circle distance as Haversine.
    dots = (xyz @ centers.T).clamp(-1, 1)
    distance = 2 * 6371.0 * ((1 - dots) / 2).sqrt().asin()
    return (-distance / tau).softmax(dim=1)


def contrastive_loss(head, x, xyz):
    logits = head(x, head.encode_location(xyz))
    # Treat locations within ten meters as positives in both directions.
    positives = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist") <= (0.01 / 6371.0)
    positives.fill_diagonal_(True)
    matched = logits.masked_fill(~positives, -torch.inf)
    return sum(
        (logits.logsumexp(dim=axis) - matched.logsumexp(dim=axis)).mean()
        for axis in (0, 1)
    ) / 2


def train_head(x, xyz, centers, seed, tau=None, epochs=EPOCHS):
    torch.manual_seed(seed)
    contrastive = tau is None
    head = (GPSContrastive() if contrastive else GeoMLP()).to(DEVICE)
    loader = DataLoader(range(len(x)), batch_size=BATCH, shuffle=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for idx in loader:
            idx = idx.to(DEVICE)
            xb, gps = x[idx], xyz[idx]
            optimizer.zero_grad(set_to_none=True)
            if contrastive:
                loss = contrastive_loss(head, xb, gps)
            else:
                loss = F.cross_entropy(head(xb), geodesic_targets(gps, centers, tau))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        losses.append(total / len(x))
        if not math.isfinite(losses[-1]):
            raise RuntimeError("Nonfinite training loss")
    print(f"seed={seed} tau={tau} epochs={epochs} loss={losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
    return head.eval(), losses


def xyz_for(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


@torch.inference_mode()
def infer(head, x, centers):
    if isinstance(head, GPSContrastive):
        gallery = head.encode_location(centers)
        chunks = [head(batch, gallery).cpu().numpy() for batch in x.split(1024)]
    else:
        chunks = [head(batch).cpu().numpy() for batch in x.split(1024)]
    return np.concatenate(chunks)


def metrics(ev):
    return {
        "country_acc_pct": float(ev["country_correct"].mean() * 100),
        "geoscore": float(ev["geoscore"].mean()),
        "median_km": float(np.median(ev["km"])),
        "mean_km": float(ev["km"].mean()),
    }


def test_metrics(cal_logits, test_logits, meta, cells):
    temp = fit_temperature(cal_logits, meta["cal_cell"])
    raw = evaluate_split(test_logits, 1.0, meta, "test", cells)
    calibrated = evaluate_split(test_logits, temp, meta, "test", cells)
    scores = confidence_scores(calibrated["probs"], cells["cell_country"])
    return {
        **metrics(raw),
        "temperature": temp,
        "calibrated_cell_ece": ece(scores["max_prob"], calibrated["cell_correct"]),
        "calibrated_country_ece": ece(scores["country_mass"], calibrated["country_correct"]),
        "calibrated_geoscore": metrics(calibrated)["geoscore"],
    }


@torch.inference_mode()
def cpu_latency(head, feature, centers):
    head = head.cpu()
    x = feature[:1].cpu()
    gallery = head.encode_location(centers.cpu()) if isinstance(head, GPSContrastive) else None
    times = []
    for i in range(120):
        start = time.perf_counter()
        if gallery is not None:
            head(x, gallery)
        else:
            head(x)
        if i >= 20:
            times.append((time.perf_counter() - start) * 1e3)
    return float(np.median(times))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.work_dir.resolve()
    if not root.is_relative_to(Path("/content")) or not torch.cuda.is_available():
        raise RuntimeError("Run inside a Colab GPU runtime with work directory under /content.")
    torch.set_num_threads(1)
    feat, out = root / "feats", root / "out"
    out.mkdir(exist_ok=True)
    if (root / "raw").exists():
        raise RuntimeError("Raw workspace must be cleaned before head training.")
    reference = json.loads((root / "upgrade_1b_ablation.json").read_text())
    cell_path = root / "geo_cells_1000.npz"
    baseline_path = root / "geo_mlp_vitl14.pt"
    expected = reference["provenance"]
    assert digest(cell_path) == expected["input_sha256"][cell_path.name]
    assert digest(baseline_path) == expected["released_head"]["sha256"]
    cells = dict(np.load(cell_path))
    cells["cell_country"] = cells["cell_country"].astype(str)
    meta = dict(np.load(feat / "l14_split_meta.npz"))
    seen = set()
    for name, count in COUNTS.items():
        ids = np.load(feat / f"{name}_ids.npy")
        assert len(ids) == len(set(ids.tolist())) == count and set(ids).isdisjoint(seen)
        assert np.array_equal(ids, meta[f"{name}_ids"])
        assert hashlib.sha256("\n".join(ids.tolist()).encode()).hexdigest() == expected["ordered_id_sha256_newline_join"][name]
        seen.update(ids)
    coords = {name: xyz_for(meta[f"{name}_lat"], meta[f"{name}_lon"]) for name in COUNTS}
    for name in ("cal", "test"):
        meta[f"{name}_cell"] = (coords[name] @ cells["C"].T).argmax(1)
    x = {}
    for name, count in COUNTS.items():
        array = np.load(feat / f"{name}_l14.npy")
        assert array.shape == (count, 768) and np.isfinite(array).all()
        x[name] = torch.from_numpy(array).to(DEVICE)
    train_xyz = torch.tensor(coords["train"], device=DEVICE, dtype=torch.float32)
    centers = torch.tensor(cells["C"], device=DEVICE, dtype=torch.float32)
    free, total = torch.cuda.mem_get_info()
    preflight = {"gpu": torch.cuda.get_device_name(), "free_vram_bytes": free,
                 "total_vram_bytes": total, "free_disk_bytes": shutil.disk_usage(root).free}
    print("preflight", preflight, flush=True)
    if free < 2_000_000_000 or preflight["free_disk_bytes"] < 200_000_000:
        raise RuntimeError("Insufficient head-training resources.")
    for tau in (150, None):
        train_head(x["train"][:4096], train_xyz[:4096], centers, seed=42, tau=tau, epochs=1)
    print("Both one-epoch sanity checks passed.", flush=True)

    cal_only = {}
    for tau in TAUS_KM:
        cal_only[tau] = []
        for seed in SEEDS:
            head, losses = train_head(x["train"], train_xyz, centers, seed, tau)
            logits = infer(head, x["cal"], centers)
            cal_only[tau].append({"seed": seed, "train_loss": losses, **metrics(evaluate_split(logits, 1.0, meta, "cal", cells))})
            torch.save(head.state_dict(), out / f"candidate_tau{tau}_seed{seed}.pt")
    chosen = max(TAUS_KM, key=lambda tau: np.mean([run["geoscore"] for run in cal_only[tau]]))
    print("Locked tau (calibration Geoscore):", chosen, flush=True)
    for seed in SEEDS:
        head, losses = train_head(x["train"], train_xyz, centers, seed)
        torch.save({"state_dict": head.state_dict(), "losses": losses}, out / f"candidate_rff_seed{seed}.pt")

    baseline = GeoMLP().to(DEVICE).eval()
    baseline.load_state_dict(torch.load(baseline_path, weights_only=True, map_location=DEVICE))
    replay = test_metrics(infer(baseline, x["cal"], centers), infer(baseline, x["test"], centers), meta, cells)
    for metric in ("country_acc_pct", "geoscore", "median_km", "mean_km"):
        assert abs(replay[metric] - reference["runs"]["l14"][0][metric]) < 0.03, (metric, replay)
    replay["head_cpu_p50_ms"] = cpu_latency(baseline, x["test"], centers)
    results = {"baseline": reference["runs"]["l14"], "geodesic": [], "gps_rff": []}
    selected_heads = {}
    for scheme, model, pattern in (
        ("geodesic", GeoMLP, f"candidate_tau{chosen}_seed{{seed}}.pt"),
        ("gps_rff", GPSContrastive, "candidate_rff_seed{seed}.pt"),
    ):
        for seed in SEEDS:
            head = model().to(DEVICE).eval()
            saved = torch.load(out / pattern.format(seed=seed), map_location=DEVICE, weights_only=True)
            head.load_state_dict(saved["state_dict"] if scheme == "gps_rff" else saved)
            row = test_metrics(infer(head, x["cal"], centers), infer(head, x["test"], centers), meta, cells)
            row.update(seed=seed, head_cpu_p50_ms=cpu_latency(head, x["test"], centers))
            if scheme == "gps_rff":
                row["train_loss"] = saved["losses"]
            results[scheme].append(row)
            if seed == SEEDS[0]:
                selected_heads[scheme] = head
    summary = {}
    for name, runs in results.items():
        summary[name] = {
            key: float(np.mean([row[key] for row in runs]))
            for key in ("country_acc_pct", "geoscore", "mean_km", "median_km",
                        "calibrated_cell_ece", "calibrated_country_ece", "head_cpu_p50_ms")
            if key in runs[0]
        }
    exports = {}
    base = summary["baseline"]
    paired_deltas = {}
    for name, head in selected_heads.items():
        row = summary[name]
        paired_deltas[name] = [
            {"seed": candidate["seed"], **{
                metric: candidate[metric] - baseline_row[metric]
                for metric in ("country_acc_pct", "geoscore", "mean_km", "median_km")
            }}
            for baseline_row, candidate in zip(results["baseline"], results[name], strict=True)
        ]
        if row["geoscore"] > base["geoscore"] and row["country_acc_pct"] >= base["country_acc_pct"] and row["median_km"] <= base["median_km"]:
            path = out / f"geo_vitl14_{name}.pt"
            torch.save(head.state_dict(), path)
            exports[name] = {"file": path.name, "sha256": digest(path), "bytes": path.stat().st_size, "seed": SEEDS[0]}
    report = {
        "provenance": {"split_id_sha256": expected["ordered_id_sha256_newline_join"], "cells_sha256": digest(cell_path),
                       "baseline_head_sha256": digest(baseline_path), "dataset_revision": "cff33609b56b54d8743b7ee7a416eb8433e9a681"},
        "counts": COUNTS, "preflight": preflight, "baseline_seed42_replay": replay,
        "chosen_tau_km": chosen, "calibration_tau_trials": cal_only,
        "metrics": results, "paired_seed_means": summary, "paired_deltas_vs_baseline": paired_deltas,
        "released_heads": exports,
        "release_rule": "Higher mean Geoscore, no decrease in country accuracy, and no increase in median km relative to Track 1B.",
        "latency_scope": "CPU head batch 1, 1 thread, 20 warmups and 100 timed calls; RFF cell-gallery encodings cached; excludes OpenCLIP and geographic decoding.",
        "recipe": {"seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH, "optimizer": "AdamW",
                   "learning_rate": 0.001, "weight_decay": 0.001, "schedule": "cosine", "baseline_uniform_label_smoothing": 0.05,
                   "rff_scales": [1, 4, 16], "contrastive_temperature": 0.07, "near_duplicate_km": 0.01},
    }
    temp = out / "upgrade_2a_geolocation_ablation.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out / "upgrade_2a_geolocation_ablation.json")
    print("TRACK2A_DONE", flush=True)


if __name__ == "__main__":
    main()
