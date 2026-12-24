"""Project 2: Read Lips From Silent Video (GRID -> 3D CNN + BiLSTM + CTC).

Zero-local-dataset workflow for `colab run --gpu T4 lip_train_eval.py`:
download one speaker at a time into /content/grid_raw, crop 100x50 grayscale
mouths with MediaPipe, delete raw videos immediately, train, evaluate CER/WER
on seen vs unseen speakers, print final JSON metrics.
"""
import argparse
from hashlib import sha256
from math import exp, inf, log1p
import glob, json, os, random, shutil, time, urllib.request, zipfile, tarfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from jiwer import cer, wer
from torch.utils.data import DataLoader, Dataset

# ---------------- Config ----------------
WORKSPACE = os.environ.get("GRID_WORKSPACE", os.getcwd())
RAW_DIR = os.path.join(WORKSPACE, "grid_raw")
OUT_DIR = os.path.join(WORKSPACE, "lip_out")
FROZEN_CHECKPOINT = "lip450-1223-121601-model.pt"
FROZEN_CHECKPOINT_SHA256 = "0eed2628ea291091f38737d64d3658f03c0baf0a7a7af70b5ce39b1d081eb732"
FROZEN_BEAM_WIDTH = 10
TRAIN_SPKS = ["s1", "s2", "s3", "s4", "s5", "s6"]  # seen speakers
TEST_SPKS = ["s7", "s8"]                           # unseen speakers (s21 is never used: no video)
MAX_CLIPS = 300          # clips per speaker (GRID has ~1000); None = all
EPOCHS, BATCH, LR, SEED = 25, 16, 3e-4, 42
DETECT_EVERY = 5         # run MediaPipe every N frames, reuse the box in between
OUT_W, OUT_H = 100, 50
VOCAB = " abcdefghijklmnopqrstuvwxyz"  # CTC blank = index 0
CHAR2IDX = {c: i + 1 for i, c in enumerate(VOCAB)}
SPANDH = "https://spandh.dcs.shef.ac.uk/gridcorpus"
ZENODO = "https://zenodo.org/records/3625687/files"
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- Download ----------------
def download(url, dst):
    """Stream url to dst, printing progress every ~50 MB so the CLI never sees silence."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    done, nxt = 0, 50 << 20
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            if done >= nxt:
                print(f"  ... {done >> 20} MB", flush=True)
                nxt += 50 << 20


def download_any(urls, dst):
    for u in urls:
        try:
            print(f"[download] {u}", flush=True)
            download(u, dst)
            return
        except Exception as e:
            print(f"  failed: {e}", flush=True)
    raise RuntimeError(f"all mirrors failed for {dst}")


def fetch_speaker(spk, raw_dir=None):
    """Download + extract one speaker's videos and alignments into RAW_DIR. Returns (video_dir, align_dir)."""
    raw_dir = RAW_DIR if raw_dir is None else raw_dir
    vdir, adir = f"{raw_dir}/video/{spk}", f"{raw_dir}/align/{spk}"
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(adir, exist_ok=True)
    vz = f"{raw_dir}/{spk}_video.zip"
    download_any([f"{SPANDH}/{spk}/video/{spk}.mpg_vcd.zip", f"{ZENODO}/{spk}.zip?download=1"], vz)
    with zipfile.ZipFile(vz) as z:
        z.extractall(vdir)
    os.remove(vz)
    az = f"{raw_dir}/{spk}_align.tar"
    download_any([f"{SPANDH}/{spk}/align/{spk}.tar"], az)
    with tarfile.open(az) as t:
        t.extractall(adir, filter="data")
    os.remove(az)
    return vdir, adir


# ---------------- Preprocess ----------------
def make_detector(path=None):
    path = os.path.join(WORKSPACE, "face_landmarker.task") if path is None else path
    if not os.path.exists(path):
        download(LANDMARKER_URL, path)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.fspath(path)), num_faces=1)
    return vision.FaceLandmarker.create_from_options(opts)


def read_align(path):
    """Parse a GRID .align file ('start end word' per line) into a lowercase sentence without sil/sp."""
    words = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[2] not in ("sil", "sp"):
                words.append(p[2])
    return " ".join(words).lower()


def extract_mouth_frames(video_path, detector):
    """Video -> uint8 array (T, 50, 100) of grayscale mouth crops, boxed from landmarks 61 and 291."""
    cap = cv2.VideoCapture(video_path)
    frames, box, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if box is None or i % DETECT_EVERY == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                x1, y1 = lm[61].x * w, lm[61].y * h
                x2, y2 = lm[291].x * w, lm[291].y * h
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                bw = max(int(abs(x2 - x1) * 1.6), 40)
                bh = bw // 2
                box = (max(0, cx - bw // 2), max(0, cy - bh // 2), min(w, cx + bw // 2), min(h, cy + bh // 2))
        i += 1
        if box is None:
            continue
        crop = frame[box[1]:box[3], box[0]:box[2]]
        if crop.size == 0:
            continue
        frames.append(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (OUT_W, OUT_H)))
    cap.release()
    return np.stack(frames).astype(np.uint8) if frames else None


def build_speaker(spk, detector, max_clips=MAX_CLIPS, sample_seed=None, stats=None, *, raw_dir=None):
    """Download one speaker, crop clips, delete raw files at once. Returns list of {'id','frames','text'}."""
    vdir, adir = fetch_speaker(spk, raw_dir)
    aligns = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(f"{adir}/**/*.align", recursive=True)}
    vids = sorted(glob.glob(f"{vdir}/**/*.mpg", recursive=True))
    if sample_seed is not None:
        random.Random(sample_seed).shuffle(vids)
    if max_clips:
        vids = vids[:max_clips]
    samples = []
    for n, vp in enumerate(vids, 1):
        stem = os.path.splitext(os.path.basename(vp))[0]
        if stem not in aligns:
            continue
        arr = extract_mouth_frames(vp, detector)
        os.remove(vp)  # delete raw video immediately
        if arr is None or len(arr) < 10:
            continue
        samples.append({"id": f"{spk}_{stem}", "frames": arr, "text": read_align(aligns[stem]),
                        "candidate_rank": n})
        if n % 50 == 0:
            print(f"  [{spk}] cropped {n}/{len(vids)}", flush=True)
    shutil.rmtree(vdir, ignore_errors=True)
    shutil.rmtree(adir, ignore_errors=True)
    if stats is not None:
        stats.update(candidates_attempted=len(vids), preprocessing_excluded=len(vids) - len(samples))
    print(f"[data] {spk}: {len(samples)} clips (raw deleted)", flush=True)
    return samples


def quick_check():
    """Check one speaker's preprocessing and save a small crop preview."""
    speaker, limit = "s1", 20
    print(f"[quick-check] {speaker}, up to {limit} clips", flush=True)
    try:
        with make_detector() as detector:
            samples = build_speaker(speaker, detector, max_clips=limit)
    finally:
        shutil.rmtree(RAW_DIR, ignore_errors=True)

    samples = [sample for sample in samples if sample["text"]]
    if not samples:
        raise RuntimeError("No usable clips with transcripts. Check the video and alignment archives.")

    rows = []
    for sample in samples[:4]:
        frames = sample["frames"]
        print(f"[sample] {sample['id']} {frames.shape} | {sample['text']}", flush=True)
        indices = np.linspace(0, len(frames) - 1, 5, dtype=int)
        strip = np.hstack(frames[indices])
        label = np.zeros((24, strip.shape[1]), dtype=np.uint8)
        caption = f"{sample['id']} | {sample['text']}"
        cv2.putText(label, caption, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA)
        rows.append(np.vstack((label, strip)))

    os.makedirs(OUT_DIR, exist_ok=True)
    preview_path = f"{OUT_DIR}/mouth_preview.png"
    if not cv2.imwrite(preview_path, np.vstack(rows)):
        raise RuntimeError(f"Could not save {preview_path}")
    print(f"QUICK_CHECK_OK {len(samples)}/{limit} clips with transcripts | {preview_path}", flush=True)


# ---------------- Dataset ----------------
def encode_text(text):
    return [CHAR2IDX[c] for c in text if c in CHAR2IDX]


class LipDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        x = (torch.from_numpy(it["frames"]).float() / 255.0 - 0.5) / 0.5  # (T, 50, 100)
        return x.unsqueeze(0), torch.tensor(encode_text(it["text"]), dtype=torch.long), it["text"]


def collate_fn(batch):
    xs, ys, texts = zip(*batch)
    max_t = max(x.shape[1] for x in xs)
    x_pad = torch.zeros(len(xs), 1, max_t, OUT_H, OUT_W)
    for i, x in enumerate(xs):
        x_pad[i, :, : x.shape[1]] = x
    x_lens = torch.tensor([x.shape[1] for x in xs], dtype=torch.long)
    y_lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return x_pad, x_lens, torch.cat(ys), y_lens, texts


# ---------------- Model ----------------
class LipReader(nn.Module):
    """3D CNN (spatio-temporal features) -> 2-layer BiLSTM -> Linear -> log-softmax over 28 classes."""

    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv3d(1, 32, (3, 5, 5), padding=(1, 2, 2)), nn.BatchNorm3d(32), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)), nn.BatchNorm3d(64), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.AdaptiveAvgPool3d((None, 4, 8)),
        )
        self.rnn = nn.LSTM(64 * 4 * 8, 256, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.out = nn.Linear(512, len(VOCAB) + 1)

    def forward(self, x):  # (B, 1, T, 50, 100) -> (B, T, 28)
        f = self.front(x).permute(0, 2, 1, 3, 4).flatten(2)
        return self.out(self.rnn(f)[0]).log_softmax(-1)


# ---------------- Train / Eval ----------------
def train(model, dl, epochs):
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tot, t0 = 0.0, time.time()
        for b, (x, x_lens, y_cat, y_lens, _) in enumerate(dl, 1):
            x, y_cat = x.to(device), y_cat.to(device)
            opt.zero_grad()
            logp = model(x)
            loss = ctc(logp.transpose(0, 1), y_cat, x_lens, y_lens)  # CTC wants (T, B, C)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            if b % 40 == 0:
                print(f"  ep {ep} batch {b}/{len(dl)} loss {loss.item():.4f}", flush=True)
        sched.step()
        history.append(tot / len(dl))
        print(f"[train] epoch {ep}/{epochs} | CTC loss {history[-1]:.4f} | {time.time() - t0:.0f}s", flush=True)
    return history


def greedy_decode(logp_1d):
    """Argmax per frame, collapse repeats, drop blanks -> string."""
    out, prev = [], 0
    for i in logp_1d.argmax(-1).tolist():
        if i != prev and i != 0:
            out.append(VOCAB[i - 1])
        prev = i
    return "".join(out)


def log_add(a, b):
    if a == -inf or b == -inf:
        return max(a, b)
    return max(a, b) + log1p(exp(-abs(a - b)))


def ctc_prefix_scores(log_probs, beam_width):
    """Aggregate CTC paths, retaining separate blank and nonblank endings."""
    empty_scores = (-inf, -inf)
    beam = {(): (0.0, -inf)}
    for frame in log_probs:
        candidates = {}
        for prefix, (blank, nonblank) in beam.items():
            total = log_add(blank, nonblank)
            next_blank, next_nonblank = candidates.get(prefix, empty_scores)
            candidates[prefix] = (log_add(next_blank, total + frame[0]), next_nonblank)
            for token, token_score in enumerate(frame[1:], 1):
                source_score = total
                if prefix and token == prefix[-1]:
                    # An adjacent repeat collapses unless it follows a blank.
                    next_blank, next_nonblank = candidates[prefix]
                    candidates[prefix] = (next_blank, log_add(next_nonblank, nonblank + token_score))
                    source_score = blank
                extension = prefix + (token,)
                next_blank, next_nonblank = candidates.get(extension, empty_scores)
                candidates[extension] = (next_blank, log_add(next_nonblank, source_score + token_score))
        ranked = sorted(candidates, key=lambda prefix: log_add(*candidates[prefix]), reverse=True)
        beam = {prefix: candidates[prefix] for prefix in ranked[:beam_width]}
    return {prefix: log_add(*scores) for prefix, scores in beam.items()}


def check_ctc_targets(samples):
    """Check that a known valid CTC path decodes to each reference."""
    ctc = nn.CTCLoss(blank=0)
    for sample in samples:
        reference = sample["text"]
        target = encode_text(reference)
        path = []
        for token in target:
            if path and path[-1] == token:
                path.append(0)  # A blank separates repeated target letters.
            path.append(token)
        frame_count = len(sample["frames"])
        if not target or len(path) > frame_count:
            raise RuntimeError(f"Invalid CTC target length for {sample['id']}")
        path.extend([0] * (frame_count - len(path)))
        logits = torch.full((frame_count, len(VOCAB) + 1), -20.0)
        logits[torch.arange(frame_count), torch.tensor(path)] = 20.0
        log_probs = logits.log_softmax(-1)
        loss = ctc(log_probs.unsqueeze(1), torch.tensor(target), (frame_count,), (len(target),)).item()
        if greedy_decode(log_probs) != reference or not abs(loss) < 1e-4:
            raise RuntimeError(f"Known CTC path failed for {sample['id']}: loss={loss}")
    print(f"CTC_TARGET_CHECK_OK {len(samples)} clips", flush=True)


@torch.no_grad()
def evaluate(model, dl, name):
    model.eval()
    preds, refs = [], []
    for x, x_lens, _, _, texts in dl:
        logp = model(x.to(device)).cpu()
        for i, L in enumerate(x_lens.tolist()):
            preds.append(greedy_decode(logp[i, :L]))
            refs.append(texts[i])
    res = transcription_metrics(refs, preds)
    print(f"[eval] {name}: {res}", flush=True)
    for r, p in list(zip(refs, preds))[:3]:
        print(f"   GT: {r}\n   PR: {p}", flush=True)
    return res


def transcription_metrics(refs, preds):
    return {"n_clips": len(refs), "empty_predictions": sum(not p.strip() for p in preds),
            "CER": round(cer(refs, preds) * 100, 2), "WER": round(wer(refs, preds) * 100, 2)}


def clip_ids_fingerprint(samples):
    ids = "\n".join(sample["id"] for sample in samples)
    return sha256(ids.encode("utf-8")).hexdigest()


def beam_decode(frames, beam_width):
    scores = ctc_prefix_scores(frames.tolist(), beam_width)
    return "".join(VOCAB[token - 1] for token in max(scores, key=scores.get))


@torch.inference_mode()
def compare_decoders(weights_path, metrics_path):
    with open(metrics_path, encoding="utf-8") as source:
        prior = json.load(source)
    expected_hash = prior.get("holdout_ids_sha256")
    if (prior.get("holdout_role") != "pilot_holdout" or prior.get("test_speakers") != ["s2"]
            or prior.get("seed") != SEED or prior.get("unseen", {}).get("n_clips") != 100
            or not isinstance(expected_hash, str) or len(expected_hash) != 64):
        raise ValueError("Use the pilot metrics JSON for the seed-42 s2 holdout of 100 clips.")

    model = LipReader()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    print(f"[decoder] checkpoint loaded | device={device}", flush=True)
    try:
        with make_detector() as detector:
            samples = build_speaker("s2", detector, max_clips=100, sample_seed=SEED)
    finally:
        shutil.rmtree(RAW_DIR, ignore_errors=True)
    actual_hash = clip_ids_fingerprint(samples)
    if len(samples) != 100 or len({sample["id"] for sample in samples}) != 100 or actual_hash != expected_hash:
        raise RuntimeError(f"s2 holdout mismatch: {len(samples)}/100 records, expected {expected_hash}, "
                           f"got {actual_hash}. Check the GRID archive and preprocessing before comparing.")
    print(f"[decoder] holdout verified: s2 | 100 clips | {actual_hash}", flush=True)

    loader = DataLoader(LipDataset(samples), batch_size=4, shuffle=False, collate_fn=collate_fn)
    beam_width = 10
    refs, greedy, beam = [], [], []
    for x, lengths, _, _, texts in loader:
        log_probs = model(x.to(device)).cpu()
        for index, length in enumerate(lengths.tolist()):
            frames = log_probs[index, :length]
            greedy.append(greedy_decode(frames))
            beam.append(beam_decode(frames, beam_width))
        refs.extend(texts)
        if len(refs) % 20 == 0:
            print(f"[decoder] {len(refs)}/100 clips", flush=True)

    examples = [{"id": sample["id"], "GT": ref, "greedy_PR": g, "beam_PR": b}
                for sample, ref, g, b in list(zip(samples, refs, greedy, beam))[:3]]
    report = {"speaker": "s2", "holdout_role": "pilot_holdout", "holdout_ids_sha256": actual_hash,
              "device": device, "beam_width": beam_width, "saved_greedy": prior["unseen"],
              "greedy": transcription_metrics(refs, greedy), "beam": transcription_metrics(refs, beam),
              "examples": examples}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/decoder_metrics.json", "w", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print("DECODER_METRICS_JSON " + json.dumps(report), flush=True)


def load_frozen_model(weights_path):
    with open(weights_path, "rb") as checkpoint:
        actual_hash = sha256(checkpoint.read()).hexdigest()
        if actual_hash != FROZEN_CHECKPOINT_SHA256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: got {actual_hash}. "
                             f"Upload the original outputs/{FROZEN_CHECKPOINT}.")
        checkpoint.seek(0)
        model = LipReader()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def find_demo_file(directory, filename):
    matches = glob.glob(f"{directory}/**/{filename}", recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {filename} in the GRID s2 archive, found {len(matches)}.")
    return matches[0]


@torch.inference_mode()
def demo_video(weights_path, video_path=None):
    """Transcribe a supplied video or a fixed, previously reported s2 development clip."""
    model = load_frozen_model(weights_path)
    grid_example = video_path is None
    clip_id, reference = None, None
    try:
        if grid_example:
            clip_id = "s2_srbiza"
            video_dir, align_dir = fetch_speaker("s2")
            video_path = find_demo_file(video_dir, "srbiza.mpg")
            reference = read_align(find_demo_file(align_dir, "srbiza.align"))
        elif not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}. Upload the clip before running inference.")

        with make_detector() as detector:
            frames = extract_mouth_frames(video_path, detector)
    finally:
        if grid_example:
            shutil.rmtree(RAW_DIR, ignore_errors=True)

    if frames is None or len(frames) < 10:
        raise RuntimeError("Fewer than 10 usable mouth frames. Try a short, well-lit frontal video with the mouth visible.")
    sample = {"frames": frames, "text": reference or ""}
    x, _, _, _, _ = collate_fn([LipDataset([sample])[0]])
    prediction = beam_decode(model(x.to(device))[0].cpu(), FROZEN_BEAM_WIDTH)
    report = {
        "checkpoint": FROZEN_CHECKPOINT, "checkpoint_sha256": FROZEN_CHECKPOINT_SHA256,
        "device": device, "beam_width": FROZEN_BEAM_WIDTH,
        "clip": clip_id or os.path.basename(video_path), "mouth_frames": len(frames),
        "reference": reference, "prediction": prediction,
    }
    print("DEMO_PREDICTION_JSON " + json.dumps(report), flush=True)


@torch.inference_mode()
def final_test(weights_path):
    """Evaluate the frozen three-speaker checkpoint on the reserved GRID speakers."""
    model = load_frozen_model(weights_path)
    speakers = ("s7", "s8")
    seed, quota, cap, beam_width, batch_size = 42, 100, 150, FROZEN_BEAM_WIDTH, 4
    splits, sampling = {}, {}
    try:
        with make_detector() as detector:
            for speaker in speakers:
                stats = sampling[speaker] = {}
                usable = build_speaker(speaker, detector, max_clips=cap, sample_seed=seed, stats=stats)
                eligible = [sample for sample in usable if sample["text"].strip()]
                stats.update(eligible_clips=len(eligible), empty_reference_excluded=len(usable) - len(eligible))
                if len({sample["id"] for sample in eligible}) != len(eligible):
                    raise RuntimeError(f"{speaker}: duplicate eligible clip IDs. Check the GRID archive.")
                if len(eligible) < quota:
                    raise RuntimeError(f"{speaker}: only {len(eligible)}/{quota} eligible clips from "
                                       f"{stats['candidates_attempted']} candidates (cap {cap}). Check the "
                                       "GRID archive, alignments and mouth crops before retrying the same protocol.")
                splits[speaker] = eligible[:quota]
                stats["eligible_not_selected"] = len(eligible) - quota
                print(f"[final-test] {speaker}: selected {quota} | {stats}", flush=True)
    finally:
        shutil.rmtree(RAW_DIR, ignore_errors=True)

    all_refs, all_preds, per_speaker = [], [], {}
    for speaker, samples in splits.items():
        refs, preds = [], []
        loader = DataLoader(LipDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        for x, lengths, _, _, texts in loader:
            log_probs = model(x.to(device)).cpu()
            for index, length in enumerate(lengths.tolist()):
                preds.append(beam_decode(log_probs[index, :length], beam_width))
            refs.extend(texts)
            if len(refs) % 20 == 0:
                print(f"[final-test] {speaker}: decoded {len(refs)}/{quota}", flush=True)

        per_speaker[speaker] = {
            **transcription_metrics(refs, preds), **sampling[speaker],
            "clip_ids_sha256": clip_ids_fingerprint(samples),
            "examples": [{"id": samples[i]["id"], "GT": refs[i], "PR": preds[i]} for i in range(3)],
        }
        all_refs.extend(refs)
        all_preds.extend(preds)

    report = {
        "split_role": "final_test", "dataset": "GRID", "test_speakers": list(speakers),
        "checkpoint": {"name": FROZEN_CHECKPOINT, "sha256": FROZEN_CHECKPOINT_SHA256,
                       "train_clips_per_speaker": {"s1": 150, "s3": 150, "s4": 150}},
        "decoder": {"name": "unconstrained_ctc_prefix_beam", "beam_width": beam_width,
                    "blank_index": 0, "language_model": None},
        "selection": {"development_speaker": "s2", "metric": "WER",
                      "three_speaker_beam_WER": 92.17, "three_speaker_greedy_WER": 92.67,
                      "five_speaker_greedy_WER": 95.0},
        "sampling": {"seed": seed, "candidate_cap_per_speaker": cap, "quota_per_speaker": quota,
                     "order": "sort video paths, shuffle per speaker, take first eligible clips in pool"},
        "device": device, "batch_size": batch_size, "primary_metric": "pooled.WER",
        "pooled": {**transcription_metrics(all_refs, all_preds),
                   "clip_ids_sha256": clip_ids_fingerprint(splits["s7"] + splits["s8"])},
        "per_speaker": per_speaker,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/final_test_metrics.json", "w", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print("FINAL_TEST_METRICS_JSON " + json.dumps(report), flush=True)


def diversity_pilot_split(speaker_samples, clips_per_speaker, extra_speakers=()):
    """Reconstruct the 90-clip split before adding any extra training clips."""
    baseline_samples = {spk: [sample for sample in samples if sample["candidate_rank"] <= 100]
                        for spk, samples in speaker_samples.items()}
    retained = {speaker: len(samples) for speaker, samples in speaker_samples.items()}
    print(f"[diversity] usable clips after preprocessing: {retained}", flush=True)
    for speaker, needed in (("s1", 100), ("s2", 100), ("s3", 30), ("s4", 30)):
        samples = baseline_samples[speaker]
        if len(samples) < needed:
            raise RuntimeError(f"{speaker}: found {len(samples)} usable clips among the first 100 candidates; "
                               f"need {needed} to replay the prior split. Check archive and preprocessing logs.")
    for speaker, samples in speaker_samples.items():
        ids = [sample["id"] for sample in samples]
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"{speaker}: duplicate clip IDs in the selected archive candidates. Check the archive.")

    s1 = baseline_samples["s1"]
    random.Random(SEED).shuffle(s1)
    train_pools = {
        "s1": s1[:90] + [sample for sample in speaker_samples["s1"] if sample["candidate_rank"] > 100],
        "s3": speaker_samples["s3"],
        "s4": speaker_samples["s4"],
    }
    train_pools.update((speaker, speaker_samples[speaker]) for speaker in extra_speakers)
    train_data = []
    for speaker, pool in train_pools.items():
        if len(pool) < clips_per_speaker:
            raise RuntimeError(f"{speaker}: found {len(pool)} usable training clips within the candidate cap; "
                               f"need {clips_per_speaker}. Check missed alignments and crop failures before retrying.")
        train_data.extend(pool[:clips_per_speaker])
    return train_data, s1[90:], baseline_samples["s2"]


def five_speaker_baseline(path):
    with open(path, encoding="utf-8") as source:
        baseline = json.load(source)
    expected = {
        "train_clips_per_speaker": {"s1": 150, "s3": 150, "s4": 150},
        "test_speakers": ["s2"], "holdout_role": "pilot_holdout",
        "seed": SEED, "epochs": 25, "batch_size": 4, "optimizer_updates": 2825,
    }
    for key, value in expected.items():
        if baseline.get(key) != value:
            raise RuntimeError(f"{path}: expected {key}={value!r}. Use the three-speaker 450-clip metrics JSON.")
    for name, metrics_key, count in (("validation", "seen", 10), ("holdout", "unseen", 100)):
        fingerprint = baseline.get(f"{name}_ids_sha256")
        if (baseline.get(metrics_key, {}).get("n_clips") != count
                or not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(char not in "0123456789abcdef" for char in fingerprint)):
            raise RuntimeError(f"{path}: expected {count} {name} clips and their SHA-256 fingerprint. "
                               "Use the three-speaker 450-clip metrics JSON.")
    return baseline


def verify_pilot_split(baseline, val_seen, test_unseen):
    for name, samples in (("validation", val_seen), ("holdout", test_unseen)):
        expected = baseline[f"{name}_ids_sha256"]
        actual = clip_ids_fingerprint(samples)
        if actual != expected:
            raise RuntimeError(f"{name} split drift: expected {expected}, got {actual}. "
                               "Check GRID archive, crop failures, and the baseline metrics file before retrying.")
        print(f"[split] {name} fingerprint verified: {actual}", flush=True)


def main(pilot=False, overfit_check=False, overfit_epochs=60, pilot_epochs=5,
         diversity_pilot=False, diversity_clips=30, five_speaker_metrics=None):
    baseline = None
    extra_speakers = ()
    if five_speaker_metrics is not None:
        baseline = five_speaker_baseline(five_speaker_metrics)
        extra_speakers = ("s5", "s6")
        diversity_pilot, diversity_clips = True, 90
    if (pilot or overfit_check or diversity_pilot) and device != "cuda":
        raise RuntimeError("This training check requires CUDA. Start the run with --gpu T4.")
    train_speakers, test_speakers = (["s1"], ["s2"]) if pilot else (TRAIN_SPKS, TEST_SPKS)
    max_clips, epochs, batch_size = (100, pilot_epochs, 4) if pilot else (MAX_CLIPS, EPOCHS, BATCH)
    if diversity_pilot:
        train_speakers, test_speakers = ["s1", "s3", "s4", *extra_speakers], ["s2"]
        max_clips, epochs, batch_size = 100, 25, 4
    if overfit_check:
        train_speakers, test_speakers = ["s1"], []
        max_clips, epochs, batch_size = 8, overfit_epochs, 4
    sample_seed = SEED if pilot or overfit_check or diversity_pilot else None
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    print(f"[start] device={device} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else 'none'}", flush=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    speaker_samples = {}
    speaker_order = ["s1", "s2", "s3", "s4", *extra_speakers] if diversity_pilot else train_speakers + test_speakers
    candidate_caps = dict.fromkeys(speaker_order, max_clips)
    expanded = diversity_pilot and (diversity_clips == 150 or baseline is not None)
    if expanded:
        candidate_caps.update(s1=220, s3=220, s4=220)
        candidate_caps.update(dict.fromkeys(extra_speakers, 150))
        print(f"[diversity] candidate caps: {candidate_caps}", flush=True)
    try:
        with make_detector() as detector:
            for spk in speaker_order:
                speaker_samples[spk] = build_speaker(spk, detector, candidate_caps[spk], sample_seed)
    finally:
        shutil.rmtree(RAW_DIR, ignore_errors=True)

    mk = lambda items, sh: DataLoader(LipDataset(items), batch_size=batch_size, shuffle=sh, collate_fn=collate_fn)
    train_raw = [sample for spk in train_speakers for sample in speaker_samples[spk]]
    if overfit_check:
        if len(train_raw) != max_clips:
            raise RuntimeError(f"Expected {max_clips} usable clips for the overfit check, got {len(train_raw)}.")
        check_ctc_targets(train_raw)
        model = LipReader().to(device)
        history = train(model, mk(train_raw, True), epochs)
        metrics = evaluate(model, mk(train_raw, False), "training clips (overfit diagnostic)")
        metrics.update(epochs=epochs, first_loss=round(history[0], 4), last_loss=round(history[-1], 4))
        print("OVERFIT_CHECK_JSON " + json.dumps(metrics), flush=True)
        return

    if diversity_pilot:
        train_data, val_seen, test_unseen = diversity_pilot_split(speaker_samples, diversity_clips, extra_speakers)
        print(f"[diversity] train clips per speaker: {dict.fromkeys(train_speakers, diversity_clips)}", flush=True)
    else:
        random.shuffle(train_raw)
        cut = int(len(train_raw) * 0.9)
        train_data, val_seen = train_raw[:cut], train_raw[cut:]
        test_unseen = [sample for spk in test_speakers for sample in speaker_samples[spk]]
    print(f"[split] train {len(train_data)} | val seen {len(val_seen)} | test unseen {len(test_unseen)}", flush=True)
    if not (train_data and val_seen and test_unseen):
        raise RuntimeError("Preprocessing left an empty train, validation, or unseen test split.")

    train_loader = mk(train_data, True)
    if baseline is not None:
        verify_pilot_split(baseline, val_seen, test_unseen)
        if len(train_data) != 450 or len(train_loader) * epochs != baseline["optimizer_updates"]:
            raise RuntimeError("Five-speaker pilot requires 450 training clips and 2,825 optimizer updates.")
    if expanded:
        print(f"[train] {len(train_loader)} batches per epoch | {len(train_loader) * epochs} optimizer updates",
              flush=True)
    model = LipReader().to(device)
    history = train(model, train_loader, epochs)
    torch.save(model.state_dict(), f"{OUT_DIR}/lip_reader.pt")

    seen = evaluate(model, mk(val_seen, False), "seen speakers (val)")
    holdout_label = "s2 (pilot holdout)" if pilot or diversity_pilot else "unseen speakers (test)"
    unseen = evaluate(model, mk(test_unseen, False), holdout_label)
    metrics = {"train_speakers": train_speakers, "test_speakers": test_speakers, "max_clips_per_speaker": max_clips,
               "epochs": epochs, "train_loss_per_epoch": [round(h, 4) for h in history],
               "seen": seen, "unseen": unseen}
    if pilot or diversity_pilot:
        metrics.update(seed=SEED, batch_size=batch_size, holdout_role="pilot_holdout")
        for name, samples in (("validation", val_seen), ("holdout", test_unseen)):
            metrics[f"{name}_ids_sha256"] = clip_ids_fingerprint(samples)
    if diversity_pilot:
        metrics["train_clips_per_speaker"] = dict.fromkeys(train_speakers, diversity_clips)
    if expanded:
        metrics.pop("max_clips_per_speaker")
        metrics.update(candidate_caps=candidate_caps, optimizer_updates=len(train_loader) * epochs)
    if baseline is not None:
        metrics.update(train_n_clips=len(train_data), train_ids_sha256=clip_ids_fingerprint(train_data),
                       baseline_metrics_file=os.path.basename(five_speaker_metrics))
    with open(f"{OUT_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("FINAL_METRICS_JSON " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick-check", action="store_true", help="Crop up to 20 clips from s1 and skip training")
    modes.add_argument("--pilot", action="store_true", help="Train for five epochs on a small s1/s2 split with CUDA")
    modes.add_argument("--diversity-pilot", action="store_true",
                       help="Train on 30 clips each from s1, s3, and s4 with matched pilot evaluation clips")
    modes.add_argument("--diversity-pilot-150", action="store_true",
                       help="Expand the diversity pilot to 150 training clips per speaker")
    modes.add_argument("--five-speaker-pilot", metavar="BASELINE_METRICS",
                       help="Train on 90 clips each from s1, s3, s4, s5, and s6 with verified pilot splits")
    modes.add_argument("--overfit-check", action="store_true", help="Train and evaluate on the same eight s1 clips")
    modes.add_argument("--compare-decoders", nargs=2, metavar=("WEIGHTS", "PILOT_METRICS"),
                       help="Evaluate the same s2 clips with greedy and prefix beam CTC decoders")
    modes.add_argument("--final-test", metavar="WEIGHTS",
                       help="Evaluate the frozen checkpoint on 100 clips each from GRID s7 and s8")
    modes.add_argument("--demo-video", nargs=2, metavar=("WEIGHTS", "VIDEO"),
                       help="Transcribe a short video with the frozen Read Lips checkpoint")
    modes.add_argument("--demo-grid", metavar="WEIGHTS",
                       help="Transcribe a fixed GRID s2 development clip on Colab")
    parser.add_argument("--pilot-epochs", type=int, help="Override the five epochs for --pilot")
    parser.add_argument("--overfit-epochs", type=int, help="Override the 60 epochs for --overfit-check")
    args = parser.parse_args()
    if args.pilot_epochs is not None and (not args.pilot or args.pilot_epochs < 1):
        parser.error("--pilot-epochs requires --pilot and a positive epoch count")
    if args.overfit_epochs is not None and (not args.overfit_check or args.overfit_epochs < 1):
        parser.error("--overfit-epochs requires --overfit-check and a positive epoch count")
    if args.quick_check:
        quick_check()
    elif args.compare_decoders:
        compare_decoders(*args.compare_decoders)
    elif args.final_test:
        final_test(args.final_test)
    elif args.demo_video:
        demo_video(*args.demo_video)
    elif args.demo_grid:
        demo_video(args.demo_grid)
    else:
        main(pilot=args.pilot, overfit_check=args.overfit_check,
             overfit_epochs=args.overfit_epochs or 60, pilot_epochs=args.pilot_epochs or 5,
             diversity_pilot=args.diversity_pilot or args.diversity_pilot_150,
             diversity_clips=150 if args.diversity_pilot_150 else 30,
             five_speaker_metrics=args.five_speaker_pilot)
