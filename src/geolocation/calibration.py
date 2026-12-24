"""Temperature scaling, ECE and abstention for the GeoMLP photo-geolocation head.

Pure numpy (no torch) so a CPU FastAPI process can import it. The calibration
logits come from a split that is disjoint from both the head's training data
and the test split used for reporting (see backbone_ablation_colab.py).

Usage (after the Colab run downloaded its outputs):
    python -m src.geolocation.calibration --data scratch/geo-1b/out --repo .
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COVERAGES = (1.0, 0.8, 0.6, 0.4, 0.2)
TARGET_COVERAGE = 0.6
N_BINS = 15
SCORES = ("max_prob", "norm_entropy_conf", "country_mass")
ABSTENTION_SCORES = ("max_prob", "norm_entropy_conf")


# ----------------------------------------------------------------- geometry
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geoscore(km):
    return 5000.0 * np.exp(-km / 1492.7)


def predict_points(probs, C, cell_lat, cell_lon, k=5, radius_km=500.0):
    """Same point rule as the benchmark: prob-weighted mean of top-k cells near top-1."""
    top = np.argsort(-probs, axis=1)[:, :k]
    lats, lons = np.empty(len(probs)), np.empty(len(probs))
    for i, t in enumerate(top):
        near = t[haversine_km(cell_lat[t[0]], cell_lon[t[0]], cell_lat[t], cell_lon[t]) < radius_km]
        xyz = (C[near] * probs[i, near, None]).sum(0)
        xyz /= np.linalg.norm(xyz)
        lats[i] = np.degrees(np.arcsin(np.clip(xyz[2], -1, 1)))
        lons[i] = np.degrees(np.arctan2(xyz[1], xyz[0]))
    return lats, lons, top[:, 0]


# -------------------------------------------------------------- calibration
def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits, labels, lo=0.2, hi=20.0, iters=60):
    """Golden-section search on log T (NLL is unimodal in T for fixed logits)."""
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(logits, labels, np.exp(c)), nll(logits, labels, np.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(logits, labels, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(logits, labels, np.exp(d))
    return float(np.exp((a + b) / 2))


def ece(conf, correct, n_bins=N_BINS):
    """Expected Calibration Error with equal-width bins on [0, 1]."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def ece_ci(conf, correct, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = rng.integers(0, len(conf), len(conf))
        vals.append(ece(conf[s], correct[s]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ---------------------------------------------------------------- confidence
def country_matrix(cell_country):
    names = sorted(set(cell_country))
    index = {c: i for i, c in enumerate(names)}
    M = np.zeros((len(cell_country), len(names)), dtype=np.float32)
    for cell, c in enumerate(cell_country):
        M[cell, index[c]] = 1.0
    return names, M


def confidence_scores(probs, cell_country):
    """Three confidence scores in [0, 1]; higher means more trustworthy."""
    n_cells = probs.shape[1]
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
    names, M = country_matrix(cell_country)
    mass = probs @ M
    top_cell = probs.argmax(axis=1)
    top_country = np.array([names.index(cell_country[c]) for c in top_cell])
    return {
        "max_prob": probs.max(axis=1),
        "norm_entropy_conf": 1.0 - ent / np.log(n_cells),
        "country_mass": mass[np.arange(len(probs)), top_country],
    }


def apply_calibration(logits, config, cell_country):
    """Inference helper for FastAPI: returns calibrated probs, score and abstain flags."""
    probs = softmax(np.atleast_2d(logits), config["temperature"])
    score = confidence_scores(probs, cell_country)[config["abstention"]["score"]]
    return probs, score, score < config["abstention"]["threshold"]


# ------------------------------------------------------------------- driver
def evaluate_split(logits, T, meta, prefix, cells):
    probs = softmax(logits, T)
    la, lo, top = predict_points(probs, cells["C"], cells["cell_lat"], cells["cell_lon"])
    km = haversine_km(meta[f"{prefix}_lat"], meta[f"{prefix}_lon"], la, lo)
    pred_country = cells["cell_country"][top]
    return {
        "probs": probs,
        "km": km,
        "geoscore": geoscore(km),
        "country_correct": pred_country == meta[f"{prefix}_country"],
        "cell_correct": top == meta[f"{prefix}_cell"],
    }


def selective_curve(score, ev, coverages=COVERAGES):
    order = np.argsort(-score)
    out = []
    for cov in coverages:
        k = max(1, int(round(cov * len(score))))
        keep = order[:k]
        out.append({
            "coverage": cov,
            "n": int(k),
            "threshold": float(score[keep[-1]]),
            "country_acc_pct": round(float(ev["country_correct"][keep].mean() * 100), 2),
            "geoscore": round(float(ev["geoscore"][keep].mean()), 1),
            "median_km": round(float(np.median(ev["km"][keep])), 1),
        })
    return out


def calibrate(cal_logits, test_logits, meta, cells, seed=0):
    cell_country = cells["cell_country"]
    T = fit_temperature(cal_logits, meta["cal_cell"])
    res = {"temperature": T, "n_calibration": int(len(cal_logits)), "n_eval": int(len(test_logits))}
    res["nll_cal_before"] = round(nll(cal_logits, meta["cal_cell"], 1.0), 4)
    res["nll_cal_after"] = round(nll(cal_logits, meta["cal_cell"], T), 4)
    res["nll_test_before"] = round(nll(test_logits, meta["test_cell"], 1.0), 4)
    res["nll_test_after"] = round(nll(test_logits, meta["test_cell"], T), 4)

    ev_before = evaluate_split(test_logits, 1.0, meta, "test", cells)
    ev_after = evaluate_split(test_logits, T, meta, "test", cells)
    sc_before = confidence_scores(ev_before["probs"], cell_country)
    sc_after = confidence_scores(ev_after["probs"], cell_country)
    res["ece"] = {}
    for name, key in (("cell_top1", "cell_correct"), ("country", "country_correct")):
        conf_b = sc_before["max_prob"] if name == "cell_top1" else sc_before["country_mass"]
        conf_a = sc_after["max_prob"] if name == "cell_top1" else sc_after["country_mass"]
        corr_b, corr_a = ev_before[key].astype(float), ev_after[key].astype(float)
        res["ece"][name] = {
            "before": round(ece(conf_b, corr_b), 4),
            "after": round(ece(conf_a, corr_a), 4),
            "before_ci95": [round(v, 4) for v in ece_ci(conf_b, corr_b)],
            "after_ci95": [round(v, 4) for v in ece_ci(conf_a, corr_a)],
            "mean_conf_before": round(float(conf_b.mean()), 4),
            "mean_conf_after": round(float(conf_a.mean()), 4),
            "accuracy": round(float(corr_a.mean()), 4),
        }
    res["benchmark_metrics_eval"] = {
        "geoscore_T1": round(float(ev_before["geoscore"].mean()), 2),
        "geoscore_calibrated": round(float(ev_after["geoscore"].mean()), 2),
        "country_acc_pct": round(float(ev_after["country_correct"].mean() * 100), 2),
        "country_acc_pct_T1": round(float(ev_before["country_correct"].mean() * 100), 2),
    }

    # Abstention rule chosen on the calibration split only.
    ev_cal = evaluate_split(cal_logits, T, meta, "cal", cells)
    sc_cal = confidence_scores(ev_cal["probs"], cell_country)
    cal_pick = {}
    for s in SCORES:
        thr = float(np.quantile(sc_cal[s], 1 - TARGET_COVERAGE))
        keep = sc_cal[s] >= thr
        cal_pick[s] = {
            "threshold": thr,
            "cal_selective_country_acc_pct": round(float(ev_cal["country_correct"][keep].mean() * 100), 2),
            "cal_coverage": round(float(keep.mean()), 4),
        }
    best = max(ABSTENTION_SCORES, key=lambda s: cal_pick[s]["cal_selective_country_acc_pct"])
    thr = cal_pick[best]["threshold"]
    res["rule_selection_on_calibration"] = cal_pick
    keep = sc_after[best] >= thr
    res["chosen_rule"] = {
        "score": best,
        "threshold": thr,
        "target_coverage": TARGET_COVERAGE,
        "eval_coverage": round(float(keep.mean()), 4),
        "eval_selective_country_acc_pct": round(float(ev_after["country_correct"][keep].mean() * 100), 2),
        "eval_abstained_country_acc_pct": round(float(ev_after["country_correct"][~keep].mean() * 100), 2),
        "eval_selective_geoscore": round(float(ev_after["geoscore"][keep].mean()), 1),
        "eval_abstained_geoscore": round(float(ev_after["geoscore"][~keep].mean()), 1),
        "eval_selective_median_km": round(float(np.median(ev_after["km"][keep])), 1),
        "eval_abstained_median_km": round(float(np.median(ev_after["km"][~keep])), 1),
    }
    # Each score's thresholds are fixed on calibration before held-out scoring.
    presets_by_score = {}
    for score in ABSTENTION_SCORES:
        presets = []
        for cov in COVERAGES:
            t = float(np.quantile(sc_cal[score], 1 - cov)) if cov < 1 else 0.0
            k = sc_after[score] >= t
            presets.append({
                "target_coverage": cov,
                "threshold": t,
                "eval_coverage": round(float(k.mean()), 4),
                "eval_country_acc_pct": round(float(ev_after["country_correct"][k].mean() * 100), 2) if k.any() else None,
                "eval_geoscore": round(float(ev_after["geoscore"][k].mean()), 1) if k.any() else None,
            })
        presets_by_score[score] = presets
    res["presets_fitted_on_calibration"] = presets_by_score[best]
    res["presets_by_score_fitted_on_calibration"] = presets_by_score
    # Exact-coverage rankings are descriptive and do not set deployed thresholds.
    res["curves_eval"] = {s: selective_curve(sc_after[s], ev_after) for s in SCORES}
    res["curves_eval_uncalibrated_max_prob"] = selective_curve(sc_before["max_prob"], ev_before)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with Colab outputs")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    data, repo = Path(a.data), Path(a.repo)
    cells = {k: v for k, v in np.load(repo / "artifacts/geolocation/geo_cells_1000.npz").items()}
    cells["cell_country"] = cells["cell_country"].astype(str)
    meta = dict(np.load(data / "split_meta.npz"))
    raw = json.loads((data / "ablation_raw.json").read_text())

    out = {}
    for tag in ("shipped_b32", "b32", "l14"):
        cal = np.load(data / f"cal_logits_{tag}.npy")
        tst = np.load(data / f"test_logits_{tag}.npy")
        out[tag] = calibrate(cal, tst, meta, cells)
        print(tag, json.dumps({k: out[tag][k] for k in ("temperature", "ece", "chosen_rule")}, indent=1))
    (data / "calibration_all.json").write_text(json.dumps(out, indent=1))

    prod = out["shipped_b32"]
    config = {
        "model": "geo_mlp_50k.pt (frozen OpenCLIP ViT-B/32 laion2b_s34b_b79k + GeoMLP, 1000 cells)",
        "temperature": prod["temperature"],
        "abstention": {
            "score": prod["chosen_rule"]["score"],
            "threshold": prod["chosen_rule"]["threshold"],
            "label": "Low Confidence / Abstain",
            "meaning": "abstain when score < threshold, where score is computed on softmax(logits / temperature)",
            "target_coverage": TARGET_COVERAGE,
        },
        "split_counts": {
            "head_train": 50000,
            "calibration": prod["n_calibration"],
            "calibration_source": "5,000 random images from OSV-5M images/train/01.zip (disjoint from head training shard 00)",
            "eval": prod["n_eval"],
            "eval_source": "OSV-5M images/test/00.zip, the 5,000-image benchmark test split",
        },
        "ece": prod["ece"],
        "chosen_rule_eval": prod["chosen_rule"],
        "presets": prod["presets_fitted_on_calibration"],
        "presets_by_score": prod["presets_by_score_fitted_on_calibration"],
        "curves_eval": prod["curves_eval"],
        "notes": "Temperature and threshold were fitted on the calibration split only; all reported ECE/coverage numbers are on the untouched test split.",
    }
    dst = repo / "artifacts/geolocation/geo_calibration.json"
    dst.write_text(json.dumps(config, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
