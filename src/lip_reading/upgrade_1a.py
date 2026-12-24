"""Run the GRID upgrade on a GPU with a caller-supplied remote workspace."""

import importlib.metadata
import json
import os
import random
import shutil
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.lip_reading import train_eval as lip
from src.lip_reading.grid_decoder import MIN_GRID_FRAMES, grid_decode_short_clips, is_grid_sentence

TRAIN_SPEAKERS = ("s1", "s3", "s4", "s5", "s6", "s9", "s10", "s11", "s12", "s13")
DEV_SPEAKER = "s2"
TEST_SPEAKERS = ("s7", "s8")
SEED, EPOCHS, BATCH, CLIPS = 42, 25, 8, 150
LEARNING_RATE, WEIGHT_DECAY = 3e-4, 1e-4
DECODERS = {
    "greedy": lip.greedy_decode,
    "beam10": lambda frames: lip.beam_decode(frames, 10),
    "grid_viterbi": grid_decode_short_clips,
}


class AugmentedMouths(lip.LipDataset):
    def __getitem__(self, index):
        video, target, text = super().__getitem__(index)
        if random.random() < 0.5:
            video = video.flip(-1)
        scale = random.uniform(0.94, 1.06)
        dx, dy = (random.uniform(-0.08, 0.08) for _ in range(2))
        transform = video.new_tensor([[[scale, 0, dx], [0, scale, dy]]])
        grid = F.affine_grid(transform, video.shape, align_corners=False)
        video = F.grid_sample(video, grid, padding_mode="border", align_corners=False)
        video = (video * random.uniform(0.85, 1.15) + random.uniform(-0.12, 0.12)).clamp(-1, 1)
        if random.random() < 0.5:
            length = min(random.randint(1, 4), video.shape[1])
            start = random.randrange(video.shape[1] - length + 1)
            video[:, start:start + length] = 0
        return video, target, text


def valid_target(sample):
    text = sample["text"]
    required = len(text) + sum(a == b for a, b in zip(text, text[1:]))
    return is_grid_sentence(text) and len(sample["frames"]) >= required


def load_split(workspace, detector, speakers, cap, quota, *, training=False):
    splits, sampling = {}, {}
    for speaker in speakers:
        stats = {}
        try:
            samples = lip.build_speaker(
                speaker, detector, max_clips=cap, sample_seed=SEED,
                stats=stats, raw_dir=workspace / "raw",
            )
        finally:
            shutil.rmtree(workspace / "raw", ignore_errors=True)
        eligible = [sample for sample in samples if sample["text"].strip()]
        usable = [sample for sample in eligible if valid_target(sample)] if training else eligible
        if len(set(sample["id"] for sample in eligible)) != len(eligible):
            raise RuntimeError(f"{speaker}: duplicate clip IDs")
        if len(usable) < quota:
            raise RuntimeError(f"{speaker}: {len(usable)}/{quota} eligible clips")
        selected = usable[:quota]
        splits[speaker] = selected
        sampling[speaker] = {
            **stats, "eligible": len(eligible), "usable": len(usable), "selected": len(selected),
            "selected_non_grammar_references": sum(not is_grid_sentence(s["text"]) for s in selected),
            "selected_ctc_incompatible_targets": sum(not valid_target(s) for s in selected),
            "selected_short_grammar_inputs": sum(len(s["frames"]) < MIN_GRID_FRAMES for s in selected),
            "clip_ids_sha256": lip.clip_ids_fingerprint(selected),
        }
    return splits, sampling


@torch.inference_mode()
def evaluate(model, splits, decoders):
    model.eval()
    pooled_refs = []
    pooled_preds = {name: [] for name in decoders}
    results = {name: {"per_speaker": {}} for name in decoders}
    for speaker, samples in splits.items():
        refs = []
        predictions = {name: [] for name in decoders}
        loader = DataLoader(lip.LipDataset(samples), batch_size=4, collate_fn=lip.collate_fn)
        for x, lengths, _, _, texts in loader:
            log_probs = model(x.to(next(model.parameters()).device)).cpu()
            for index, length in enumerate(lengths.tolist()):
                frames = log_probs[index, :length]
                for name, decode in decoders.items():
                    predictions[name].append(decode(frames))
            refs.extend(texts)
        pooled_refs.extend(refs)
        for name, preds in predictions.items():
            pooled_preds[name].extend(preds)
            results[name]["per_speaker"][speaker] = lip.transcription_metrics(refs, preds)
        print(f"[evaluation] {speaker}: {len(refs)} clips, {', '.join(decoders)}", flush=True)
    for name, preds in pooled_preds.items():
        results[name]["pooled"] = lip.transcription_metrics(pooled_refs, preds)
    return results


def train(train_samples, dev, checkpoint):
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = lip.LipReader().cuda()
    loader = DataLoader(
        AugmentedMouths(train_samples), batch_size=BATCH, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        pin_memory=True, collate_fn=lip.collate_fn,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CTCLoss(blank=0)
    best, history = (float("inf"), float("inf")), []
    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        rate = optimizer.param_groups[0]["lr"]
        model.train()
        total_loss = 0.0
        for step, (video, x_len, targets, y_len, _) in enumerate(loader, 1):
            video = video.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                emissions = model(video)
            loss = criterion(emissions.float().transpose(0, 1), targets.cuda(), x_len, y_len)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite CTC loss at epoch {epoch}, batch {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(video)
            if step == 1 or step % 40 == 0:
                print(f"[training] {epoch}/{EPOCHS} batch {step}/{len(loader)} loss={loss.item():.4f}", flush=True)
        dev_metrics = evaluate(model, dev, {"greedy": lip.greedy_decode})["greedy"]["pooled"]
        history.append({
            "epoch": epoch, "train_loss": total_loss / len(train_samples), "lr": rate,
            "dev": dev_metrics, "elapsed_seconds": round(time.monotonic() - started, 1),
        })
        score = (dev_metrics["WER"], dev_metrics["CER"])
        if score < best:
            best = score
            pending = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), pending)
            pending.replace(checkpoint)
        print(f"[training] {json.dumps(history[-1])}", flush=True)
        scheduler.step()
        write_json(checkpoint.parent / "upgrade_1a_history.json", history)
    return history


def write_json(path, result):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def run(workspace):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Track 1A requires a Colab T4")
    if set(TRAIN_SPEAKERS) & {DEV_SPEAKER, *TEST_SPEAKERS, "s21"}:
        raise RuntimeError("Speaker leakage")
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name(0)
    print(f"[environment] {gpu}, torch {torch.__version__}", flush=True)
    reference = json.loads((workspace / "test_final_s7_s8.json").read_text(encoding="utf-8"))
    landmarker_path = workspace / "face_landmarker.task"
    with lip.make_detector(landmarker_path) as detector:
        test, test_stats = load_split(workspace, detector, TEST_SPEAKERS, cap=150, quota=100)
        for speaker, stats in test_stats.items():
            if stats["clip_ids_sha256"] != reference["per_speaker"][speaker]["clip_ids_sha256"]:
                raise RuntimeError(f"{speaker}: frozen test fingerprint mismatch")
        pooled_hash = lip.clip_ids_fingerprint(test["s7"] + test["s8"])
        if pooled_hash != reference["pooled"]["clip_ids_sha256"]:
            raise RuntimeError("Pooled frozen test fingerprint mismatch")
        lip.device = "cpu"
        baseline = lip.load_frozen_model(workspace / "lip_3spk_450.pt")
        baseline_results = evaluate(baseline, test, DECODERS)
        for metric in ("WER", "CER", "n_clips"):
            if baseline_results["beam10"]["pooled"][metric] != reference["pooled"][metric]:
                raise RuntimeError(f"Frozen baseline {metric} differs from the verified report")
        report = {
            "test": {"per_speaker": test_stats, "pooled_clip_ids_sha256": pooled_hash},
            "baseline_checkpoint_sha256": lip.FROZEN_CHECKPOINT_SHA256,
            "landmarker_sha256": sha256(landmarker_path.read_bytes()).hexdigest(),
            "baseline": baseline_results,
            "decoding": {
                "beam_width": 10, "grammar": "GRID finite-state Viterbi over CTC alignments",
                "short_input_rule": "Repeat frame scores to minimum grammar length when necessary",
                "minimum_grammar_frames": MIN_GRID_FRAMES,
            },
            "test_device": "CPU", "evaluation_batch_size": 4,
        }
        write_json(workspace / "upgrade_1a_baseline.json", report)
        print(f"[baseline] {json.dumps(baseline_results)}", flush=True)
        del baseline
        dev, dev_stats = load_split(workspace, detector, (DEV_SPEAKER,), cap=150, quota=100)
        train_splits, train_stats = load_split(
            workspace, detector, TRAIN_SPEAKERS, cap=200, quota=CLIPS, training=True,
        )

    checkpoint = workspace / "lip_multispeaker_aug.pt"
    history = train([sample for samples in train_splits.values() for sample in samples], dev, checkpoint)
    best = min(history, key=lambda result: (result["dev"]["WER"], result["dev"]["CER"]))
    model = lip.LipReader()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    report.update({
        "upgraded": evaluate(model, test, DECODERS),
        "upgraded_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "training": {
            "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH, "initialization": "random",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW", "scheduler": "cosine", "precision": "FP16 AMP, FP32 CTC loss",
            "gradient_clip_norm": 1.0, "selected_epoch": best["epoch"], "history": history,
            "selection": "s2 greedy WER, then CER, then earliest epoch",
            "train": train_stats, "development": dev_stats, "device": gpu,
            "augmentation": {
                "flip_probability": 0.5, "scale": [0.94, 1.06],
                "translation_normalized": [-0.08, 0.08], "contrast": [0.85, 1.15],
                "brightness_normalized": [-0.12, 0.12], "temporal_mask_probability": 0.5,
                "temporal_mask_frames": [1, 4],
            },
        },
        "runtime": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "mediapipe", "opencv-python-headless", "jiwer")
        },
    })
    write_json(workspace / "upgrade_1a_ablation.json", report)
    print("[ablation] all evaluations complete", flush=True)


if __name__ == "__main__":
    run(Path(os.environ["GRID_UPGRADE_WORKSPACE"]))
