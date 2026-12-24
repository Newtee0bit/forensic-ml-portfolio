"""Verify benchmark splits and export aggregate geolocation results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .calibration import apply_calibration, calibrate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory used by the Colab ablation run")
    parser.add_argument("--expected-test-sha256", help="Ordered ID fingerprint from the frozen benchmark")
    args = parser.parse_args()
    root = args.work_dir
    expected = args.expected_test_sha256
    out = root / "out"
    raw = json.loads((out / "ablation_raw.json").read_text(encoding="utf-8"))
    evidence = out / "runtime_evidence.json"
    if evidence.is_file():
        raw["runtime_evidence"] = json.loads(evidence.read_text(encoding="utf-8"))
    cells = dict(np.load(root / "geo_cells_1000.npz"))
    cells["cell_country"] = cells["cell_country"].astype(str)
    meta = dict(np.load(out / "split_meta.npz"))

    counts = {"train": 50000, "cal": 5000, "test": 5000}
    ordered = {name: np.load(root / "feats" / f"{name}_ids.npy").astype(str).tolist() for name in counts}
    ids = {name: set(records) for name, records in ordered.items()}
    assert all(len(ids[name]) == len(ordered[name]) == n for name, n in counts.items())
    for name in ("cal", "test"):
        assert ordered[name] == meta[f"{name}_ids"].astype(str).tolist()
    overlap = {f"{a}_{b}": len(ids[a] & ids[b]) for a, b in (("train", "cal"), ("train", "test"), ("cal", "test"))}
    assert not any(overlap.values()), overlap

    def fingerprint(records):
        return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def alternate_fingerprints(records):
        return {
            "newline_join": fingerprint(records),
            "newline_terminated": hashlib.sha256(("\n".join(records) + "\n").encode()).hexdigest(),
            "json": hashlib.sha256(json.dumps(records).encode()).hexdigest(),
            "json_compact": hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest(),
        }

    test_fingerprints = alternate_fingerprints(ordered["test"])

    raw["provenance"] = {
        "ordered_id_sha256_newline_join": {name: fingerprint(records) for name, records in ordered.items()},
        "test_record_hash_matches_recovered_demo": expected in test_fingerprints.values() if expected else None,
        "matched_test_hash_format": next((k for k, v in test_fingerprints.items() if v == expected), None),
        "pairwise_id_overlap": overlap,
        "input_sha256": {name: digest(root / name) for name in ("geo_mlp_50k.pt", "geo_cells_1000.npz")},
        "split_selection": {
            "train": "images/train/00.zip: first 50,000 lexicographically sorted paths",
            "calibration": "images/train/01.zip: seeded random sample of 5,000 from sorted entries, seed 0",
            "evaluation": "images/test/00.zip: first 5,000 lexicographically sorted paths"
        },
    }
    raw["provenance"]["released_head"] = {
        "file": "geo_mlp_vitl14.pt",
        "sha256": digest(out / "geo_mlp_l14_seed42.pt"),
        "seed": 42,
        "selection": "First configured seed, independent of test rank"
    }

    calibration = {}
    for tag in ("shipped_b32", "b32", "l14"):
        cal = np.load(out / f"cal_logits_{tag}.npy")
        test = np.load(out / f"test_logits_{tag}.npy")
        assert cal.shape == test.shape == (5000, 1000)
        assert np.isfinite(cal).all() and np.isfinite(test).all()
        calibration[tag] = calibrate(cal, test, meta, cells)
    prod = calibration["shipped_b32"]
    rule = prod["chosen_rule"]
    config = {
        "schema_version": 1,
        "model": "geo_mlp_50k.pt",
        "backbone": {"arch": "ViT-B-32", "pretrained": "laion2b_s34b_b79k"},
        "input_sha256": raw["provenance"]["input_sha256"],
        "temperature": prod["temperature"],
        "abstention": {
            "score": rule["score"],
            "threshold": rule["threshold"],
            "label": "Low Confidence / Abstain",
            "target_coverage": rule["target_coverage"],
            "meaning": "Abstain when score is below threshold, using softmax(logits / temperature).",
        },
        "split_counts": {"head_train": counts["train"], "calibration": counts["cal"], "eval": counts["test"]},
        "provenance": raw["provenance"]["split_selection"],
        "ece": prod["ece"],
        "benchmark_metrics_eval": prod["benchmark_metrics_eval"],
        "chosen_rule_eval": rule,
        "presets": prod["presets_fitted_on_calibration"],
        "presets_by_score": prod["presets_by_score_fitted_on_calibration"],
        "curves_eval": prod["curves_eval"],
        "evaluation_scope": "In-distribution OSV-5M validation of selective country predictions; no OOD benchmark."
    }
    _, _, abstain = apply_calibration(np.load(out / "test_logits_shipped_b32.npy"), config, cells["cell_country"])
    assert round(float((~abstain).mean()), 4) == rule["eval_coverage"], "Exported config changed coverage"
    raw["calibration"] = calibration
    raw["comparison"] = {}
    for name in ("geoscore", "country_acc_pct", "mean_km", "median_km", "canada_to_us_pct"):
        b32 = np.array([run[name] for run in raw["runs"]["b32"]])
        l14 = np.array([run[name] for run in raw["runs"]["l14"]])
        raw["comparison"][name] = {
            "b32_mean": round(float(b32.mean()), 2),
            "l14_mean": round(float(l14.mean()), 2),
            "l14_minus_b32_mean": round(float((l14 - b32).mean()), 2),
            "paired_seed_deltas": [round(float(delta), 2) for delta in l14 - b32],
        }

    for path, body in ((out / "geo_calibration.json", config), (out / "upgrade_1b_ablation.json", raw)):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    print("Verified geolocation splits, calibration config and ablation report.", flush=True)

if __name__ == "__main__":
    main()
