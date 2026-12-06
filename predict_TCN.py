import argparse
import glob
import os
import random
import sys
import re
import csv

import numpy as np
import pympi
import torch
from scipy.signal import find_peaks
from tqdm import tqdm

from get_features import FPS, POSE_DIR, NAME, VIDEO_DIR, load_pose_features
from train_TCN import (BoundaryTCN, DEVICE, SEED, reviewed_name, to_input)

# Models
MODELS_DIR = r"D:\horeco\LSE_tcn_models"

# Data
REVIEWED_DIRS = [r"D:\horeco\LSE_eaf\-final"]
OUT_DIR = r"D:\horeco\LSE_eaf\-predicted-tcn"
VIDEO_DIR = r"D:\horeco\LSE_mp4"
COUNTS_CSV = r"D:\horeco\LSE_sentence_counts.csv"

# Parameters
MIN_LEN = 1.0
LENGTH_WEIGHT = 1.0
MAX_SENTENCES = 100

# Read video csv transcripts
def read_csv(path):
    counts, texts = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        first_line = f.readline()
        f.seek(0)
        delimiter = ";" if ";" in first_line else ","
        rows = list(csv.reader(f, delimiter=delimiter))

    for i, row in enumerate(rows[1:], 1):
        if len(row) > 2 and row[2].strip():
            name = NAME.format(i)
            texts[name] = row[2]
            counts[name] = len(split_sentences(row[2]))
    return counts, texts

# Count the words in a sentece
def count_words(sentence):
    return max(len(re.findall(r"\w+", sentence)), 1)

# Split a transcript into sentences at . ! ?
def split_sentences(text):
    text = re.sub(r"\.{2,}|\u2026", ".", (text or "").strip())
    text = re.sub(r"(?<=\d)\.(?=\d)", "\x00", text)
    parts = re.split(r"(?<=[.!?])(?![.!?\"')\]])\s*", text)
    return [p.replace("\x00", ".") for p in parts if p.strip()]

# Return individual sentences of the transcripts
def transcript_sentences(name, counts, texts):
    n = counts.get(name)
    if n is None or n < 2:
        return None
    sentences = split_sentences(texts[name])
    if len(sentences) == n:
        return sentences
    else:
        return None

# Predict per frame probability of being a boundary
@torch.no_grad()
def predict_probs(models, X):
    out = []
    for model, mean, std in models:
        model.eval()
        logits = model(to_input(X, mean, std))
        out.append(torch.sigmoid(logits)[0].cpu().numpy())
    return np.mean(out, axis=0)

# Use sentence length to help find boundaries.
# Penalty is 0 when the sentence takes the expected amount of time based on the word rate
def length_penalty(a, b, words, rate):
    if b - a < MIN_LEN:
        return None
    ratio = (b - a) / words / rate
    return np.log(ratio) ** 2

# Choose where boundaries are most likely to be
def choose_cuts(scores, times_c, words, start, end, rate):
    n_cuts = len(words) - 1
    m = len(times_c)
    times = [start] + list(times_c) + [end]

    p = np.clip(scores, 1e-6, 1 - 1e-6)
    reward = np.log(p / (1 - p))

    NEG = -1e18
    best = np.full((n_cuts + 2, m + 2), NEG)
    came = np.zeros((n_cuts + 2, m + 2), dtype=int)
    best[0][0] = 0

    for k in range(1, n_cuts + 2):
        for j in range(1, m + 2):
            is_last_sentence = k == n_cuts + 1
            ends_at_video_end = j == m + 1
            if is_last_sentence != ends_at_video_end:
                continue

            for i in range(j):
                if best[k - 1][i] == NEG:
                    continue
                penalty = length_penalty(times[i], times[j], words[k - 1], rate)
                if penalty is None:
                    continue

                total = best[k - 1][i] - LENGTH_WEIGHT * penalty
                if j <= m:
                    total += reward[j - 1]
                if total > best[k][j]:
                    best[k][j] = total
                    came[k][j] = i

    if best[n_cuts + 1][m + 1] == NEG:
        return None

    cuts = []
    j = m + 1
    for k in range(n_cuts + 1, 1, -1):
        j = came[k][j]
        cuts.append(times[j])
    return sorted(cuts)

# Decode top_n cuts
def decode_topn(p, n_cuts):
    peaks, _ = find_peaks(p, distance=int(MIN_LEN * FPS))
    peaks = sorted(peaks, key=lambda i: -p[i])[:n_cuts]
    return sorted((np.array(peaks) / FPS).tolist())

# Use word counts per sentence to determine final cuts
def decode_dp(p, words):
    n_cuts = len(words) - 1
    video_seconds = len(p) / FPS

    # Calculate video seconds per word
    rate = video_seconds / sum(words)

    peaks, _ = find_peaks(p, height=0.03, distance=int(0.3 * FPS))
    if len(peaks) >= n_cuts:
        cuts = choose_cuts(p[peaks], peaks / FPS, words, 0.0, video_seconds, rate)
        if cuts is not None:
            return [float(c) for c in cuts]

    return decode_topn(p, n_cuts)

# Load the model
def load_models():
    paths = sorted(glob.glob(os.path.join(MODELS_DIR, "final*.pt")))
    models = []
    for path in paths:
        ck = torch.load(path, map_location="cpu")
        model = BoundaryTCN(ck["in_dim"]).to(DEVICE)
        model.load_state_dict(ck["state"])
        models.append((model, ck["mean"].numpy(), ck["std"].numpy()))
    return models


def predict_one(name, models, counts, texts):
    sentences = transcript_sentences(name, counts, texts)
    if sentences is None:
        raise ValueError("no usable transcript: sentence count missing, "
                         "or the text does not split into that many sentences")

    X = load_pose_features(name)
    p = predict_probs(models, X)
    words = [count_words(s) for s in sentences]
    cuts = decode_dp(p, words)

    # Write the sentences to ELAN files
    edges = [0.0] + cuts + [len(X) / FPS]
    eaf = pympi.Elan.Eaf(author="TCN")
    if "default" in eaf.get_tier_names():
        eaf.remove_tier("default")
    eaf.add_tier("SENTENCE_PREDICTED")
    for a, b, text in zip(edges[:-1], edges[1:], sentences):
        eaf.add_annotation("SENTENCE_PREDICTED", int(a * 1000), int(b * 1000), text)

    mp4 = os.path.join(VIDEO_DIR, name + ".mp4")
    if os.path.exists(mp4):
        eaf.add_linked_file(mp4, mimetype="video/mp4")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name + ".eaf")
    eaf.to_file(out)

    # TCN score at every cut
    items = []
    for c in cuts:
        frame = min(int(round(c * FPS)), len(p) - 1)
        items.append(f"{c:.1f}s ({p[frame]:.2f})")
    listing = ", ".join(items)
    tqdm.write(f"[{name}] {len(sentences)} sentences -> {out}\n   cuts (score): {listing}")


def predict(numbers, everything):
    models = load_models()
    counts, texts = read_csv(COUNTS_CSV)

    if numbers:
        names = [NAME.format(i) for i in numbers]
    else:
        # Videos that were already reviewed are skipped
        reviewed = set()
        for folder in REVIEWED_DIRS:
            for p in glob.glob(os.path.join(folder, "*.eaf")):
                reviewed.add(reviewed_name(p))

        def few_sentences(n):
            s = transcript_sentences(n, counts, texts)
            return s is not None and len(s) <= MAX_SENTENCES

        # New videos with a pose file and a usable transcript
        pool = []
        for p in glob.glob(os.path.join(POSE_DIR, "*.pose")):
            n = os.path.basename(p)[:-5]
            if n not in reviewed and few_sentences(n):
                pool.append(n)
        pool.sort()

        if not pool:
            sys.exit(f"No new video with a pose file, a usable transcript "
                     f"and at most {MAX_SENTENCES} sentences found.")
        names = pool if everything else [random.choice(pool)]

    for name in tqdm(names, desc="predicting", disable=len(names) == 1):
        try:
            predict_one(name, models, counts, texts)
        except Exception as e:
            tqdm.write(f"[{name}] FAILED: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", type=int)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    predict(args.videos, args.all)


if __name__ == "__main__":
    main()