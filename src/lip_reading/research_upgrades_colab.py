"""Controlled temporal-head lip-reading experiments; use only on a Colab T4."""
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.lip_reading import train_eval as lip
from src.lip_reading import upgrade_1a as prior

EXTRA = ("s14", "s15", "s16", "s17", "s18", "s19", "s20", "s22")
BASE = prior.TRAIN_SPEAKERS
QUOTA = 150


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(root):
    cache = root / "crops"
    cache.mkdir(exist_ok=True)
    stats_path = root / "sampling.json"
    stats = read_json(stats_path) if stats_path.is_file() else {}
    model_path = root / "face_landmarker.task"
    reference = read_json(root / "upgrade_1a_ablation.json")
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == reference["landmarker_sha256"]
    assert not (set(BASE) | set(EXTRA)) & {prior.DEV_SPEAKER, *prior.TEST_SPEAKERS, "s21"}
    with lip.make_detector(model_path) as detector:
        for speaker in (*prior.TEST_SPEAKERS, prior.DEV_SPEAKER, *BASE, *EXTRA):
            if speaker in EXTRA and len(set(EXTRA) & stats.keys()) == 6:
                break
            path = cache / f"{speaker}.pt"
            if path.is_file() and speaker in stats:
                continue
            training = speaker in BASE or speaker in EXTRA
            try:
                partition, evidence = prior.load_split(
                    root, detector, (speaker,), cap=200 if training else 150,
                    quota=QUOTA if training else 100, training=training,
                )
            except RuntimeError as exc:
                if speaker not in EXTRA:
                    raise
                print(f"Optional speaker {speaker} unavailable: {exc}", flush=True)
                continue
            stats.update(evidence)
            if speaker in (*BASE, prior.DEV_SPEAKER):
                key = "train" if training else "development"
                assert evidence[speaker]["clip_ids_sha256"] == reference["training"][key][speaker]["clip_ids_sha256"]
            torch.save([{**item, "frames": torch.from_numpy(item["frames"])} for item in partition[speaker]], path)
            prior.write_json(stats_path, stats)
            print(f"Cached {speaker}", flush=True)
    assert len(set(EXTRA) & stats.keys()) == 6
    print("TRACK2B_CROPS_READY", flush=True)


EPOCHS = 18
BATCH = 32
CLIPS_PER_EPOCH = 1440
MASKS = {"none": (0, 0), "short": (1, 4), "long": (4, 12)}


class MultiScaleBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(192, 64, kernel, dilation=dilation, padding=dilation * (kernel // 2))
            for kernel in (3, 5, 7)
        ])
        self.norm = nn.LayerNorm(192)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        branches = torch.cat([layer(x.transpose(1, 2)) for layer in self.branches], dim=1)
        return self.norm(x + self.dropout(torch.nn.functional.gelu(branches.transpose(1, 2))))


class TemporalReader(lip.LipReader):
    """Keep the 3D frontend and optionally augment BiLSTM with an MS-TCN residual."""

    def __init__(self, multiscale=False):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.temporal = nn.Sequential(
                nn.Linear(512, 192), MultiScaleBlock(1), MultiScaleBlock(2),
                MultiScaleBlock(4), nn.Linear(192, 512)
            )
            nn.init.zeros_(self.temporal[-1].weight)
            nn.init.zeros_(self.temporal[-1].bias)

    def classify(self, frames):
        hidden = self.rnn(frames)[0]
        if self.multiscale:
            hidden = hidden + self.temporal(hidden)
        return self.out(hidden).float().log_softmax(-1)

    def forward(self, x):
        features = self.front(x).permute(0, 2, 1, 3, 4).flatten(2)
        return self.classify(features)


def samples_for(root, speaker):
    data = torch.load(root / "crops" / f"{speaker}.pt", map_location="cpu", weights_only=True)
    return [{**item, "frames": item["frames"].numpy()} for item in data]


@torch.no_grad()
def cache_features(front, samples):
    loader = DataLoader(lip.LipDataset(samples), batch_size=8, collate_fn=lip.collate_fn)
    length = max(len(s["frames"]) for s in samples)
    features = torch.zeros((len(samples), length, 2048), device="cuda", dtype=torch.float16)
    offset = 0
    for x, lengths, _, _, _ in loader:
        y = front(x.cuda()).permute(0, 2, 1, 3, 4).flatten(2)
        for row, size in enumerate(lengths):
            features[offset + row, :size] = y[row, :size]
        offset += len(x)
    return features


def mask_time(features, lengths, bounds, rng):
    lo, hi = bounds
    if hi == 0:
        return
    for row, length in enumerate(lengths.tolist()):
        if rng.random() < 0.5:
            width = min(rng.randint(lo, hi), max(1, length // 2))
            start = rng.randrange(length - width + 1)
            features[row, start:start + width] = 0


@torch.inference_mode()
def dev_score(model, features, samples):
    model.eval()
    refs = [sample["text"] for sample in samples]
    pred = []
    for block, chunk in enumerate(features.split(BATCH)):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model.classify(chunk).cpu()
        for i, frames in enumerate(logits):
            size = len(samples[block * BATCH + i]["frames"])
            pred.append(lip.greedy_decode(frames[:size]))
    return lip.transcription_metrics(refs, pred)


def sanity_check(initial, features, samples):
    count = 8
    targets = [lip.encode_text(item["text"]) for item in samples[:count]]
    x_len = torch.tensor([len(item["frames"]) for item in samples[:count]])
    y_len = torch.tensor([len(target) for target in targets])
    target = torch.tensor([token for seq in targets for token in seq], device="cuda")
    for multiscale in (False, True):
        model = TemporalReader(multiscale).cuda()
        model.load_state_dict(initial, strict=not multiscale)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model.classify(features[:count])
        loss = nn.CTCLoss(blank=0)(logits.transpose(0, 1).contiguous(), target, x_len, y_len)
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError("Temporal head failed the training-only CTC smoke test.")
        print("T4 sanity", multiscale, float(loss.detach()), flush=True)


def fit(name, root, initial, features, samples, groups, dev_features, dev, mask, multiscale):
    torch.manual_seed(prior.SEED)
    model = TemporalReader(multiscale).cuda()
    missing, unexpected = model.load_state_dict(initial, strict=not multiscale)
    assert not unexpected and all(key.startswith("temporal.") for key in missing)
    model.front.requires_grad_(False)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CTCLoss(blank=0)
    epoch_rng = random.Random(prior.SEED)
    mask_rng = random.Random(prior.SEED + 1)
    lengths = torch.tensor([len(sample["frames"]) for sample in samples])
    targets = [torch.tensor(lip.encode_text(sample["text"]), device="cuda") for sample in samples]
    best = (float("inf"), float("inf"))
    history = []
    checkpoint = root / f"candidate_{name}.pt"
    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        model.train()
        model.front.eval()
        indices = [i for group in groups for i in epoch_rng.sample(group, CLIPS_PER_EPOCH // len(groups))]
        epoch_rng.shuffle(indices)
        total = 0.0
        for start in range(0, len(indices), BATCH):
            batch = indices[start:start + BATCH]
            x = features[batch]
            x_len = lengths[batch]
            y = [targets[i] for i in batch]
            y_len = torch.tensor([len(t) for t in y])
            mask_time(x, x_len, MASKS[mask], mask_rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model.classify(x)
            loss = criterion(logits.transpose(0, 1).contiguous(), torch.cat(y), x_len, y_len)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name}: invalid CTC loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(batch)
        score = dev_score(model, dev_features, dev)
        item = {"epoch": epoch, "train_loss": total / len(indices), "dev": score,
                "lr": optimizer.param_groups[0]["lr"], "seconds": time.monotonic() - started}
        history.append(item)
        key = (score["WER"], score["CER"])
        if key < best:
            best = key
            torch.save(model.state_dict(), checkpoint)
        print(f"{name} epoch {epoch}/{EPOCHS}, loss={item['train_loss']:.4f}, dev WER={score['WER']:.4f}", flush=True)
        scheduler.step()
    pick = min(history, key=lambda row: (row["dev"]["WER"], row["dev"]["CER"], row["epoch"]))
    return checkpoint, {"mask": mask, "multiscale": multiscale, "selected": pick, "history": history,
                        "train_samples_per_epoch": CLIPS_PER_EPOCH, "speakers": len(groups)}


def run(root):
    reference = read_json(root / "upgrade_1a_ablation.json")
    frozen = read_json(root / "test_final_s7_s8.json")
    stats = read_json(root / "sampling.json")
    baseline_path = root / "lip_multispeaker_aug.pt"
    digest = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    assert digest == reference["upgraded_checkpoint_sha256"]
    initial = torch.load(baseline_path, map_location="cpu", weights_only=True)
    test = {speaker: samples_for(root, speaker) for speaker in prior.TEST_SPEAKERS}
    for speaker, items in test.items():
        assert len(items) == 100
        assert lip.clip_ids_fingerprint(items) == frozen["per_speaker"][speaker]["clip_ids_sha256"]
    pooled_hash = lip.clip_ids_fingerprint([item for items in test.values() for item in items])
    assert pooled_hash == frozen["pooled"]["clip_ids_sha256"] == reference["test"]["pooled_clip_ids_sha256"]
    dev = samples_for(root, prior.DEV_SPEAKER)
    extra = tuple(name for name in EXTRA if name in stats)
    assert len(extra) == 6
    groups, samples = [], []
    for name in (*BASE, *extra):
        items = samples_for(root, name)
        assert len(items) == QUOTA
        assert lip.clip_ids_fingerprint(items) == stats[name]["clip_ids_sha256"]
        groups.append(list(range(len(samples), len(samples) + len(items))))
        samples.extend(items)

    free, total = torch.cuda.mem_get_info()
    preflight = {"gpu": torch.cuda.get_device_name(), "free_vram": free,
                 "total_vram": total, "free_disk": shutil.disk_usage(root).free}
    if free < 3_000_000_000 or preflight["free_disk"] < 200_000_000:
        raise RuntimeError("Insufficient resources for cached frontend experiment.")
    stem = TemporalReader()
    stem.load_state_dict(initial)
    stem.front.cuda().eval()
    features = cache_features(stem.front, samples)
    dev_features = cache_features(stem.front, dev)
    del stem
    print("TRACK2B_FEATURES_READY", features.shape, flush=True)
    sanity_check(initial, features, samples)
    candidates = {}
    for mask in MASKS:
        name = f"lstm_{mask}"
        candidates[name] = fit(name, root, initial, features, samples, groups[:len(BASE)], dev_features, dev, mask, False)
    masked_names = ("lstm_short", "lstm_long")
    def ranking(name):
        item = candidates[name][1]["selected"]
        return item["dev"]["WER"], item["dev"]["CER"], item["epoch"]
    best_masked = min(masked_names, key=ranking)
    selected_mask = candidates[best_masked][1]["mask"]
    print("Locked mask on s2:", selected_mask, flush=True)
    for name, subset in (("mstcn_10", groups[:len(BASE)]), ("mstcn_16", groups)):
        candidates[name] = fit(name, root, initial, features, samples, subset, dev_features, dev, selected_mask, True)
    finalist = min(("lstm_none", best_masked, "mstcn_10", "mstcn_16"), key=ranking)
    print("Locked deployable candidate on s2:", finalist, flush=True)
    del features, dev_features
    baseline = lip.LipReader().eval()
    baseline.load_state_dict(initial)
    replay = prior.evaluate(baseline, test, prior.DECODERS)
    for decoder in prior.DECODERS:
        for metric in ("WER", "CER", "n_clips"):
            assert replay[decoder]["pooled"][metric] == reference["upgraded"][decoder]["pooled"][metric]
    test_results = {}
    for name in ("lstm_none", best_masked, "mstcn_10", "mstcn_16"):
        checkpoint, evidence = candidates[name]
        model = TemporalReader(evidence["multiscale"]).eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        test_results[name] = prior.evaluate(model, test, prior.DECODERS)
    report = {
        "baseline_sha256": digest, "baseline": replay, "results": test_results,
        "test_pooled_sha256": pooled_hash, "sampling": stats,
        "selected_mask": selected_mask, "finalist_selected_on_dev": finalist, "preflight": preflight,
        "fit": {key: pair[1] for key, pair in candidates.items()},
        "recipe": {"epochs": EPOCHS, "batch": BATCH, "examples_per_epoch": CLIPS_PER_EPOCH,
                   "seed": prior.SEED, "probability": 0.5, "masks": MASKS, "lr": 3e-4, "weight_decay": 1e-4,
                   "test_decoders": list(prior.DECODERS), "frontend": "frozen Track 1A 3D CNN",
                   "selection": "s2 greedy WER, CER, and earliest epoch",
                   "release": "Only the s2-selected finalist can qualify. It must beat Track 1A grammar WER."},
        "auto_avsr": read_json(root / "auto_probe.json"),
        "released": None,
    }
    if test_results[finalist]["grid_viterbi"]["pooled"]["WER"] < replay["grid_viterbi"]["pooled"]["WER"]:
        checkpoint, evidence = candidates[finalist]
        destination = root / "lip_track2b.pt"
        shutil.copyfile(checkpoint, destination)
        report["released"] = {"file": destination.name, "multiscale": evidence["multiscale"],
                              "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    prior.write_json(root / "upgrade_2b_lip_reading_ablation.json", report)
    print("TRACK2B_DONE", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train"))
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.work_dir.resolve()
    if not root.is_relative_to(Path("/content")) or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Use a Colab T4 with a work directory under /content.")
    torch.set_num_threads(2)
    if args.phase == "prepare":
        prepare(root)
    else:
        run(root)


if __name__ == "__main__":
    main()
