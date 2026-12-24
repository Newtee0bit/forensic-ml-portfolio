import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# 1. Install lightweight dependencies
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q",
     "open-clip-torch", "huggingface_hub", "scikit-learn", "pandas", "tqdm"]
)

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, Dataset, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "CPU", flush=True)

RAW_DIR = Path("/content/osv5m_raw")
OUT_DIR = Path("/content/geo_outputs")
assert device == "cuda" and "T4" in torch.cuda.get_device_name(0)
torch.manual_seed(42)
RAW_DIR.mkdir(parents=True, exist_ok=False)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Download OSV-5M subset (1 train zip ~50k imgs + 1 test zip) directly to /content/
REPO_ID = "osv5m/osv5m"
for csv_name in ["train.csv", "test.csv"]:
    hf_hub_download(repo_id=REPO_ID, filename=csv_name, repo_type="dataset", local_dir=str(RAW_DIR))

def download_and_extract(zip_name, split_name):
    out_dir = RAW_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = hf_hub_download(repo_id=REPO_ID, filename=zip_name, repo_type="dataset", local_dir=str(RAW_DIR))
    print("Extracting:", zpath, flush=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(out_dir)
    os.remove(zpath)

download_and_extract("images/train/00.zip", "train_imgs")
download_and_extract("images/test/00.zip", "test_imgs")

# 3. Extract CLIP ViT-B/32 features (50,000 train / 5,000 test)
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model = model.to(device).eval()

class ImageFolderById(Dataset):
    def __init__(self, img_paths, transform):
        self.img_paths = img_paths
        self.transform = transform
    def __len__(self):
        return len(self.img_paths)
    def __getitem__(self, idx):
        p = self.img_paths[idx]
        return Path(p).stem, self.transform(Image.open(p).convert("RGB"))

@torch.no_grad()
def extract_split(img_dir, csv_path, prefix, max_imgs, batch_size=256):
    paths = sorted(glob.glob(str(img_dir / "**" / "*.jpg"), recursive=True))[:max_imgs]
    print(f"[{prefix}] Extracting CLIP features for {len(paths)} images...", flush=True)
    dl = DataLoader(ImageFolderById(paths, preprocess), batch_size=batch_size, num_workers=2, pin_memory=True)
    all_ids, all_feats = [], []
    for b_idx, (ids, imgs) in enumerate(dl, 1):
        imgs = imgs.to(device, non_blocking=True)
        feats = model.encode_image(imgs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_ids.extend(ids)
        all_feats.append(feats.cpu().numpy().astype(np.float32))
        if b_idx % 40 == 0 or b_idx == len(dl):
            print(f"  [{prefix}] batch {b_idx}/{len(dl)}", flush=True)
    feats_np = np.concatenate(all_feats, axis=0)
    meta = pd.read_csv(csv_path, usecols=["id", "latitude", "longitude", "country"])
    meta["id"] = meta["id"].astype(str)
    merged = pd.DataFrame({"id": all_ids}).merge(meta, on="id", how="inner")
    id_to_idx = {img_id: i for i, img_id in enumerate(all_ids)}
    feats_np = feats_np[[id_to_idx[i] for i in merged["id"]]]
    print(f"[{prefix}] Matched {len(merged)} samples, feats={feats_np.shape}", flush=True)
    return feats_np, merged

X_train, train_meta = extract_split(RAW_DIR / "train_imgs", RAW_DIR / "train.csv", "train", max_imgs=50000)
X_test, test_meta = extract_split(RAW_DIR / "test_imgs", RAW_DIR / "test.csv", "test", max_imgs=5000)

assert len(train_meta)==50000 and len(test_meta)==5000
# Keep one image in RAM for the round-trip check, never download it.
sample_path = next((RAW_DIR / "test_imgs").rglob(str(test_meta.iloc[0]["id"]) + ".jpg"))
with Image.open(sample_path) as img:
    sample = img.convert("RGB")
# Immediately delete raw images
shutil.rmtree(RAW_DIR, ignore_errors=True)
print("Deleted /content/osv5m_raw.", flush=True)

# 4. Spherical k-means geo-cells (1,000 cells)
def to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

N_CELLS = 1000
km = MiniBatchKMeans(n_clusters=N_CELLS, batch_size=8192, random_state=0, n_init="auto")
y_train = km.fit_predict(to_xyz(train_meta["latitude"].values, train_meta["longitude"].values))
C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
cell_lat = np.degrees(np.arcsin(np.clip(C[:, 2], -1.0, 1.0)))
cell_lon = np.degrees(np.arctan2(C[:, 1], C[:, 0]))

train_meta["cell"] = y_train
cell_country = train_meta.groupby("cell")["country"].agg(lambda s: s.value_counts().index[0]).to_dict()

# 5. Train GeoMLP head with Dropout(0.3) + CosineAnnealingLR
class GeoMLP(nn.Module):
    def __init__(self, in_dim=512, hidden=1024, n_classes=1000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )
    def forward(self, x):
        return self.net(x)

train_dl = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long()), batch_size=512, shuffle=True)
head = GeoMLP(in_dim=X_train.shape[1], n_classes=N_CELLS).to(device)
EPOCHS = 20
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

for epoch in range(1, EPOCHS + 1):
    head.train()
    total_loss = 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = criterion(head(xb), yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(xb)
    sched.step()
    if epoch in (1, 5, 10, 15, 20):
        print(f"Epoch {epoch:02d} | Train Loss: {total_loss / len(X_train):.4f}", flush=True)

# 6. Evaluate
def haversine(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def geoscore(dist_km):
    return 5000.0 * np.exp(-dist_km / 1492.7)

def predict_point(probs, k=5, radius_km=500.0):
    top = np.argsort(probs)[::-1][:k]
    near = top[haversine(cell_lat[top[0]], cell_lon[top[0]], cell_lat[top], cell_lon[top]) < radius_km]
    xyz = (C[near] * probs[near, None]).sum(0)
    xyz /= np.linalg.norm(xyz)
    return float(np.degrees(np.arcsin(np.clip(xyz[2], -1.0, 1.0)))), float(np.degrees(np.arctan2(xyz[1], xyz[0]))), int(top[0])

head.eval()
with torch.no_grad():
    probs_all = torch.softmax(head(torch.from_numpy(X_test).to(device)), dim=-1).cpu().numpy()

pred_lats, pred_lons, pred_countries = [], [], []
for probs in probs_all:
    la, lo, top_cell = predict_point(probs)
    pred_lats.append(la)
    pred_lons.append(lo)
    pred_countries.append(cell_country.get(top_cell, "UNKNOWN"))

dist_km = haversine(test_meta["latitude"].values, test_meta["longitude"].values, np.array(pred_lats), np.array(pred_lons))
country_acc = float((np.array(pred_countries) == test_meta["country"].values).mean())

maj_cell = int(np.bincount(y_train).argmax())
base_dist = haversine(test_meta["latitude"].values, test_meta["longitude"].values, cell_lat[maj_cell], cell_lon[maj_cell])

metrics = {
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "n_cells": N_CELLS,
    "model_mean_error_km": round(float(dist_km.mean()), 2),
    "model_median_error_km": round(float(np.median(dist_km)), 2),
    "model_geoscore": round(float(geoscore(dist_km).mean()), 2),
    "model_country_acc_pct": round(country_acc * 100.0, 2),
    "baseline_mean_error_km": round(float(base_dist.mean()), 2),
    "baseline_geoscore": round(float(geoscore(base_dist).mean()), 2),
}

(OUT_DIR / "metrics_50k.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
torch.save(head.state_dict(), OUT_DIR / "geo_mlp_50k.pt")
np.savez(OUT_DIR / "geo_cells_1000.npz", C=C, cell_lat=cell_lat, cell_lon=cell_lon, cell_country=np.array([cell_country.get(i,"UNKNOWN") for i in range(N_CELLS)], dtype=str))

print("=== FINAL_METRICS_50K_JSON ===", flush=True)
print(json.dumps(metrics, indent=2), flush=True)

import hashlib
files = ["geo_mlp_50k.pt", "geo_cells_1000.npz", "metrics_50k.json"]
(OUT_DIR / "checksums.txt").write_text("".join(hashlib.sha256((OUT_DIR/f).read_bytes()).hexdigest()+"  "+f+chr(10) for f in files))
if Path("/content/demo_gradio.py").is_file():
    sys.path.insert(0, "/content")
    from demo_gradio import PhotoGeolocator, build_interface
    locator = PhotoGeolocator(OUT_DIR/files[0], OUT_DIR/files[1])
    summary, url, rows = locator.predict(sample)
    assert rows[0][1] == predict_point(probs_all[0])[2]
    print(summary, "Actual country:", test_meta.iloc[0]["country"], "Error km:", round(float(dist_km[0]),2), flush=True)
    print("IMAGE_PASS", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio"])
    import gradio as gr
    import requests
    app = build_interface(locator)
    try:
        _, local_url, _ = app.launch(share=False, prevent_thread_lock=True, server_name="127.0.0.1")
        requests.get(local_url, timeout=10).raise_for_status()
        print("GRADIO_PASS", gr.__version__, flush=True)
    finally:
        app.close()
