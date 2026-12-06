import csv
import glob
import os
import random
import re

import numpy as np
import pympi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from tqdm import tqdm

from get_features import FPS, load_pose_features

# Data paths
REVIEWED_DIRS = [r"D:\horeco\LSE_eaf\-final"]
MODELS_DIR = r"D:\horeco\LSE_tcn_models"

# Parameters
SEED = 42
EPOCHS = 10    
K_FOLDS = 5
BATCH = 8
CROP_SEC = 20
POS_WEIGHT = 5.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Get annotations from the .eaf files. Annotations are returned as a list with a tuple (start_ms, end_ms, text) for each sentence
def read_sentences(path):
    eaf = pympi.Elan.Eaf(path)
    tier_names = eaf.get_tier_names()
    if "SENTENCE" in tier_names:
        tier = "SENTENCE"
    else:
        tier = "SENTENCE_PREDICTED"
    annotations = eaf.get_annotation_data_for_tier(tier)
    return annotations

# Get video name from the eaf path
def reviewed_name(path):
    name = os.path.basename(path)[:-4]
    return name

# Get the timestamp in seconds for a reviewed sentence boundary
def reviewed_boundaries(sentences):
    boundaries = []
    for i in range(len(sentences) - 1):
        current_end = sentences[i][1]
        next_start = sentences[i + 1][0]
        middle_ms = (current_end + next_start) / 2
        boundaries.append(middle_ms / 1000)
    return boundaries

# Load the videos
def load_videos():
    videos = []
    paths = []
    for folder in REVIEWED_DIRS:
        paths += glob.glob(os.path.join(folder, "*.eaf"))
    for path in tqdm(paths, desc="loading videos"):
        name = reviewed_name(path)
        sentences = read_sentences(path)
        if len(sentences) < 2:
            tqdm.write(f"{name} skipped: fewer than 2 sentences")
            continue
        X = load_pose_features(name)
        bounds = np.array(reviewed_boundaries(sentences), dtype=np.float32)
        videos.append({"name": name, "X": X, "bounds": bounds})
    print(f"{len(videos)} videos loaded")
    return videos

# TCN model from https://github.com/locuslab/TCN/blob/master/TCN/tcn.py
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.relu1, self.dropout1,
                                 self.conv2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size // 2 , dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# Model for predicting boundaries
class BoundaryTCN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.tcn = TemporalConvNet(in_dim, [64] * 6, kernel_size=3, dropout=0.3)
        self.head = nn.Conv1d(64, 1, 1)

    def forward(self, x):
        return self.head(self.tcn(x.transpose(1, 2))).squeeze(1)

# Make gaussian labels for training with σ=0.25
def make_labels(times, bounds):
    distance = times[:, None] - bounds[None, :]        
    bumps = np.exp(-0.5 * (distance / 0.25) ** 2)
    labels = bumps.max(axis=1) 
    return labels.astype(np.float32)

# Normalize features and build labels once per video
def prepare(videos, mean, std):
    for v in videos:
        v["Xn"] = ((v["X"] - mean) / std).astype(np.float32)
        v["y"] = make_labels(np.arange(len(v["X"])) / FPS, v["bounds"])

# Pick random 20s clips. Longer videos are picked more often
def sample_clips(videos):
    L = int(CROP_SEC * FPS)
    weights = []
    for v in videos:
        weights.append(max(len(v["Xn"]), L))

    chosen = random.choices(videos, weights=weights, k=BATCH)

    clips = []
    for v in chosen:
        last_start = max(len(v["Xn"]) - L, 0) 
        start = random.randint(0, last_start)
        clips.append((v, start))
    return clips

# Cut each clip into 20s tensors (features, labels, mask). Clips less than 20 seconds are zero padded
def make_batch(clips):
    L = int(CROP_SEC * FPS)
    dim = clips[0][0]["Xn"].shape[1]
    x = torch.zeros(len(clips), L, dim)
    y = torch.zeros(len(clips), L)
    m = torch.zeros(len(clips), L)
    for b, (v, start) in enumerate(clips):
        n = min(L, len(v["Xn"]) - start)
        x[b, :n] = torch.from_numpy(v["Xn"][start:start + n])
        y[b, :n] = torch.from_numpy(v["y"][start:start + n])
        m[b, :n] = 1
    return x.to(DEVICE), y.to(DEVICE), m.to(DEVICE)

# Normalize one video to use as input for the model
def to_input(X, mean, std):
    X = (X - mean) / std
    X = torch.from_numpy(X.astype(np.float32))
    return X[None].to(DEVICE)

# Calculate validation loss
@torch.no_grad()
def validation_loss(model, videos):
    model.eval()
    pos_weight = torch.tensor(POS_WEIGHT)
    total, frames = 0.0, 0

    for v in videos:
        x = torch.from_numpy(v["Xn"])[None].to(DEVICE)
        logits = model(x)[0].cpu()
        y = torch.from_numpy(v["y"])

        loss = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=pos_weight, reduction="sum")
        total += loss.item()
        frames += len(y)

    return total / frames

# Train the model
def train_model(train, val, label=""):
    X_all = np.concatenate([v["X"] for v in train])
    mean = X_all.mean(axis=0).astype(np.float32)
    std = (X_all.std(axis=0) + 1e-6).astype(np.float32)

    prepare(train, mean, std)
    prepare(val, mean, std)

    model = BoundaryTCN(X_all.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters())
    pos_weight = torch.tensor(POS_WEIGHT, device=DEVICE)

    L = int(CROP_SEC * FPS)
    total_frames = sum(max(len(v["Xn"]), L) for v in train)
    steps = max(total_frames // (BATCH * L), 1)

    best = float("inf")
    best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    bar = tqdm(range(EPOCHS), desc=label, unit="epoch")
    for epoch in bar:
        model.train()
        for step in range(steps):
            x, y, m = make_batch(sample_clips(train))

            per_frame = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_weight, reduction="none")
            loss = (per_frame * m).sum() / m.sum()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_loss = validation_loss(model, val)

        if val_loss < best - 1e-4:
            best = val_loss
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        bar.set_postfix(val=f"{val_loss:.3f}", best=f"{best:.3f}")

    bar.close()
    model.load_state_dict(best_state)
    return model, mean, std, best

# Split the videos into k folds to get train and val for each fold
def kfold(videos, k):
    rng = random.Random(SEED)
    idx = list(range(len(videos)))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]

    for i in range(k):
        val_idx = folds[i]
        train_idx = []
        for f, fold in enumerate(folds):
            if f != i:
                train_idx += fold

        val = [videos[j] for j in val_idx]
        train = [videos[j] for j in train_idx]
        yield train, val

# Train models with kfold validation
def train_final():
    videos = load_videos()
    os.makedirs(MODELS_DIR, exist_ok=True)
    losses = []
    for i, (train, val) in enumerate(kfold(videos, K_FOLDS), 1):
        model, mean, std, best = train_model(train, val, f"fold_{i}")
        losses.append(best)

        checkpoint = {
            "state": {key: t.cpu() for key, t in model.state_dict().items()},
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
            "in_dim": len(mean)}
        torch.save(checkpoint, os.path.join(MODELS_DIR, f"final_{i}.pt"))
        print(f"fold {i}: best val loss {best:.3f} ({len(train)} train / {len(val)} val)")

    print(f"val loss per fold: {np.round(losses, 3)} mean {np.mean(losses):.3f} std {np.std(losses):.3f}")
    print(f"saved {K_FOLDS} models in {MODELS_DIR}")


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_final()