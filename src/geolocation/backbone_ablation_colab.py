"""Backbone ablation for Photo Geolocation (run on a Colab T4 VM, never locally).

Pipeline (raw images only ever live in /content/raw and are deleted right after features are cached):
  1. OSV-5M: train shard 00 (first 50,000 sorted paths), test shard 00 (first 5,000),
     and a 5,000-image calibration sample from train shard 01 (disjoint from shard 00).
  2. Frozen OpenCLIP ViT-B/32 (laion2b_s34b_b79k) and ViT-L/14 (laion2b_s32b_b82k) features.
  3. Verify the shipped GeoMLP head (geo_mlp_50k.pt) on the new B/32 features.
  4. Train GeoMLP heads with the exact original recipe for both backbones (3 seeds each).
  5. Report Geoscore, country accuracy, km errors, Canada->US rate, size and CPU latency.

Inputs expected in WORK (default /content): geo_mlp_50k.pt, geo_cells_1000.npz.
Outputs written to WORK/out/.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path(os.environ.get("GEO_WORK", "/content"))
RAW = WORK / "raw"
FEAT = WORK / "feats"
OUT = WORK / "out"
SEEDS = (42, 43, 44)
EPOCHS = 20


def sh(*cmd: str) -> None:
    subprocess.check_call(list(cmd))


def main() -> None:
    features_only = os.environ.get("GEO_L14_FEATURES_ONLY") == "1"
    # The Xet downloader can stall silently on Colab; plain HTTP download is reliable.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    sh(sys.executable, "-m", "pip", "install", "-q", "open-clip-torch", "huggingface_hub", "pandas")
    import numpy as np
    import open_clip
    import pandas as pd
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset, TensorDataset

    assert torch.cuda.is_available(), "GPU required"
    gpu = torch.cuda.get_device_name(0)
    print("GPU:", gpu, flush=True)
    for d in (RAW, FEAT, OUT):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- models
    BACKBONES = {
        "b32": ("ViT-B-32", "laion2b_s34b_b79k"),
        "l14": ("ViT-L-14", "laion2b_s32b_b82k"),
    }
    if features_only:
        BACKBONES.pop("b32")
    hub = Path.home() / ".cache" / "huggingface" / "hub"

    def hub_bytes() -> int:
        return sum(p.stat().st_size for p in hub.rglob("*") if p.is_file() and not p.is_symlink()) if hub.exists() else 0

    models, transforms, model_info = {}, {}, {}
    for key, (arch, tag) in BACKBONES.items():
        before = hub_bytes()
        m, _, pre = open_clip.create_model_and_transforms(arch, pretrained=tag)
        size_mb = (hub_bytes() - before) / 1e6
        m = m.eval()
        n_img = sum(p.numel() for p in m.visual.parameters())
        model_info[key] = {
            "arch": arch,
            "pretrained": tag,
            "download_mb": round(size_mb, 1),
            "image_encoder_params_m": round(n_img / 1e6, 1),
            "embed_dim": int(m.visual.output_dim),
            "preprocess": str(pre),
        }
        models[key], transforms[key] = m, pre
        print(key, model_info[key], flush=True)
    same_pre = not features_only and str(transforms["b32"]) == str(transforms["l14"])
    print("identical preprocessing:", same_pre, flush=True)

    # ------------------------------------------------------------- features
    class Imgs(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            with Image.open(self.paths[i]) as im:
                im = im.convert("RGB")
            if features_only:
                return Path(self.paths[i]).stem, transforms["l14"](im)
            xb = transforms["b32"](im)
            xl = xb if same_pre else transforms["l14"](im)
            return Path(self.paths[i]).stem, xb, xl

    for k in models:
        models[k] = models[k].cuda()

    @torch.no_grad()
    def extract(paths, name):
        f_ids = FEAT / f"{name}_ids.npy"
        if f_ids.exists():
            print(f"[{name}] cached", flush=True)
            return
        dl = DataLoader(Imgs(paths), batch_size=256, num_workers=2, pin_memory=True)
        ids, fb, fl = [], [], []
        t0 = time.time()
        for bi, batch in enumerate(dl, 1):
            if features_only:
                i, xl = batch
            else:
                i, xb, xl = batch
                f = models["b32"].encode_image(xb.cuda(non_blocking=True))
                fb.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32))
            xl = xl.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                f = models["l14"].encode_image(xl)
            f = f.float()
            fl.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32))
            ids.extend(i)
            if bi % 40 == 0 or bi == len(dl):
                print(f"  [{name}] {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        if not features_only:
            np.save(FEAT / f"{name}_b32.npy", np.concatenate(fb))
        np.save(FEAT / f"{name}_l14.npy", np.concatenate(fl))
        np.save(f_ids, np.array(ids))

    REPO = "osv5m/osv5m"
    revision = "cff33609b56b54d8743b7ee7a416eb8433e9a681" if features_only else None
    for csv in ("train.csv", "test.csv"):
        hf_hub_download(REPO, csv, repo_type="dataset", revision=revision, local_dir=str(RAW))

    def fetch(zip_name, sub, pick=None):
        d = RAW / sub
        d.mkdir(parents=True, exist_ok=True)
        z = hf_hub_download(REPO, zip_name, repo_type="dataset", revision=revision, local_dir=str(RAW))
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.endswith(".jpg")]
            if pick:
                names = pick(names)
            zf.extractall(d, members=names)
        os.remove(z)
        return d

    d = fetch("images/train/00.zip", "train")
    extract(sorted(glob.glob(str(d / "**" / "*.jpg"), recursive=True))[:50000], "train")
    shutil.rmtree(d)
    d = fetch("images/test/00.zip", "test")
    extract(sorted(glob.glob(str(d / "**" / "*.jpg"), recursive=True))[:5000], "test")
    shutil.rmtree(d)

    def pick_cal(names):
        rng = random.Random(0)
        names = sorted(names)
        return rng.sample(names, 5000)

    d = fetch("images/train/01.zip", "cal", pick_cal)
    extract(sorted(glob.glob(str(d / "**" / "*.jpg"), recursive=True)), "cal")
    shutil.rmtree(d)
    print("raw image folders deleted (CSVs kept)", flush=True)

    # -------------------------------------------------------------- metadata
    def load_meta(csv, name):
        ids = np.load(FEAT / f"{name}_ids.npy").astype(str)
        meta = pd.read_csv(RAW_CSV[csv], usecols=["id", "latitude", "longitude", "country"])
        meta["id"] = meta["id"].astype(str)
        meta = meta.set_index("id").loc[ids].reset_index()
        return meta

    RAW_CSV = {c: str(RAW / c) for c in ("train.csv", "test.csv")}
    train_meta = load_meta("train.csv", "train")
    cal_meta = load_meta("train.csv", "cal")
    test_meta = load_meta("test.csv", "test")
    assert len(train_meta) == 50000 and len(test_meta) == 5000 and len(cal_meta) == 5000
    overlap = set(train_meta["id"]) & set(cal_meta["id"])
    assert not overlap, f"calibration/train overlap: {len(overlap)}"
    shutil.rmtree(RAW, ignore_errors=True)
    if features_only:
        np.savez(
            FEAT / "l14_split_meta.npz",
            **{
                f"{name}_{field}": frame[column].values.astype(str) if field in ("ids", "country") else frame[column].values
                for name, frame in (("train", train_meta), ("cal", cal_meta), ("test", test_meta))
                for field, column in (("ids", "id"), ("lat", "latitude"), ("lon", "longitude"), ("country", "country"))
            },
        )
        print("L14_FEATURES_READY", flush=True)
        return

    cells = np.load(WORK / "geo_cells_1000.npz")
    C, cell_lat, cell_lon = cells["C"], cells["cell_lat"], cells["cell_lon"]
    cell_country = cells["cell_country"].astype(str)

    def to_xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    def cell_of(meta):
        return (to_xyz(meta["latitude"].values, meta["longitude"].values) @ C.T).argmax(1)

    y_train, y_cal, y_test = cell_of(train_meta), cell_of(cal_meta), cell_of(test_meta)

    def haversine(a1, o1, a2, o2):
        p1, p2, dl = np.radians(a1), np.radians(a2), np.radians(o2 - o1)
        a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    def geoscore(km):
        return 5000.0 * np.exp(-km / 1492.7)

    def predict_points(probs, k=5, radius_km=500.0):
        lats, lons, tops = [], [], []
        for p in probs:
            top = np.argsort(p)[::-1][:k]
            near = top[haversine(cell_lat[top[0]], cell_lon[top[0]], cell_lat[top], cell_lon[top]) < radius_km]
            xyz = (C[near] * p[near, None]).sum(0)
            xyz /= np.linalg.norm(xyz)
            lats.append(np.degrees(np.arcsin(np.clip(xyz[2], -1, 1))))
            lons.append(np.degrees(np.arctan2(xyz[1], xyz[0])))
            tops.append(top[0])
        return np.array(lats), np.array(lons), np.array(tops)

    def evaluate(logits):
        z = logits - logits.max(1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(1, keepdims=True)
        la, lo, top = predict_points(probs)
        km = haversine(test_meta["latitude"].values, test_meta["longitude"].values, la, lo)
        pc = cell_country[top]
        true_c = test_meta["country"].values
        ca = true_c == "CA"
        return {
            "geoscore": round(float(geoscore(km).mean()), 2),
            "country_acc_pct": round(float((pc == true_c).mean() * 100), 2),
            "country_correct": int((pc == true_c).sum()),
            "mean_km": round(float(km.mean()), 2),
            "median_km": round(float(np.median(km)), 2),
            "canada_support": int(ca.sum()),
            "canada_to_us": int((pc[ca] == "US").sum()),
            "canada_to_us_pct": round(float((pc[ca] == "US").mean() * 100), 2),
            "us_to_canada": int((pc[true_c == "US"] == "CA").sum()),
        }

    # ----------------------------------------------------------------- heads
    class GeoMLP(nn.Module):
        def __init__(self, in_dim, hidden=1024, n_classes=1000):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, n_classes)
            )

        def forward(self, x):
            return self.net(x)

    def train_head(X, y, seed):
        torch.manual_seed(seed)
        dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long()), batch_size=512, shuffle=True)
        head = GeoMLP(X.shape[1]).cuda()
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        for ep in range(1, EPOCHS + 1):
            head.train()
            tot = 0.0
            for xb, yb in dl:
                xb, yb = xb.cuda(), yb.cuda()
                opt.zero_grad()
                loss = crit(head(xb), yb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            sched.step()
            if ep in (1, 10, 20):
                print(f"   seed {seed} epoch {ep} loss {tot / len(X):.4f}", flush=True)
        return head.eval()

    @torch.no_grad()
    def logits_of(head, X):
        return head(torch.from_numpy(X).cuda()).cpu().numpy().astype(np.float32)

    Xte = {k: np.load(FEAT / f"test_{k}.npy") for k in BACKBONES}
    Xcal = {k: np.load(FEAT / f"cal_{k}.npy") for k in BACKBONES}
    Xtr = {k: np.load(FEAT / f"train_{k}.npy") for k in BACKBONES}

    results = {"gpu": gpu, "models": model_info, "identical_preprocessing": same_pre, "seeds": list(SEEDS), "epochs": EPOCHS}
    results["split_counts"] = {"train": 50000, "calibration": 5000, "test": 5000, "train_cal_id_overlap": 0}

    # shipped head on fresh B/32 features
    shipped = GeoMLP(512).cuda()
    shipped.load_state_dict(torch.load(WORK / "geo_mlp_50k.pt", map_location="cuda"))
    shipped.eval()
    lg_ship_test = logits_of(shipped, Xte["b32"])
    lg_ship_cal = logits_of(shipped, Xcal["b32"])
    results["shipped_b32_head_on_fresh_features"] = evaluate(lg_ship_test)
    print("shipped head:", results["shipped_b32_head_on_fresh_features"], flush=True)

    runs = {}
    for key in BACKBONES:
        runs[key] = []
        for seed in SEEDS:
            print(f"training {key} seed {seed}", flush=True)
            h = train_head(Xtr[key], y_train, seed)
            lt = logits_of(h, Xte[key])
            m = evaluate(lt)
            m["seed"] = seed
            runs[key].append(m)
            print("  ", m, flush=True)
            if seed == SEEDS[0]:
                torch.save(h.state_dict(), OUT / f"geo_mlp_{key}_seed{seed}.pt")
                np.save(OUT / f"test_logits_{key}.npy", lt)
                np.save(OUT / f"cal_logits_{key}.npy", logits_of(h, Xcal[key]))
    results["runs"] = runs
    np.save(OUT / "test_logits_shipped_b32.npy", lg_ship_test)
    np.save(OUT / "cal_logits_shipped_b32.npy", lg_ship_cal)
    np.savez(
        OUT / "split_meta.npz",
        test_lat=test_meta["latitude"].values, test_lon=test_meta["longitude"].values,
        test_country=test_meta["country"].values.astype(str), test_cell=y_test,
        cal_lat=cal_meta["latitude"].values, cal_lon=cal_meta["longitude"].values,
        cal_country=cal_meta["country"].values.astype(str), cal_cell=y_cal,
        test_ids=test_meta["id"].values.astype(str), cal_ids=cal_meta["id"].values.astype(str),
    )

    # ---------------------------------------------------------- CPU latency
    from PIL import Image as PILImage
    cpu_threads = torch.get_num_threads()
    img = PILImage.fromarray((np.random.RandomState(0).rand(480, 640, 3) * 255).astype("uint8"))
    lat = {}
    for key in BACKBONES:
        m = models[key].float().cpu().eval()
        pre = transforms[key]
        times = []
        with torch.no_grad():
            for i in range(25):
                t0 = time.perf_counter()
                x = pre(img).unsqueeze(0)
                f = m.encode_image(x)
                if i >= 5:
                    times.append((time.perf_counter() - t0) * 1000)
        lat[key] = {"p50_ms": round(float(np.percentile(times, 50)), 1), "p95_ms": round(float(np.percentile(times, 95)), 1)}
    results["cpu_latency_colab_vm"] = {"threads": cpu_threads, "cpu_count": os.cpu_count(), "note": "Colab VM CPU, fp32, batch 1, preprocess+encode", **lat}

    (OUT / "ablation_raw.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for f in OUT.glob("*.pt"):
        (OUT / (f.name + ".sha256")).write_text(hashlib.sha256(f.read_bytes()).hexdigest() + "  " + f.name + "\n")
    print("DONE", flush=True)
    print(json.dumps({k: v for k, v in results.items() if k != "models"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
