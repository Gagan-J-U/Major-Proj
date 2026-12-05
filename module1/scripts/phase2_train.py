#!/usr/bin/env python3
"""Train a fixed Phase 2 BiLSTM using cached encoder features."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2_model import FrameBiLSTM, masked_weighted_bce


class FeatureDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str) -> None:
        manifest = pd.read_csv(ROOT / "data/processed/manifests/dataset_manifest.csv")
        ids = set(manifest.loc[
            manifest["assigned_split"] == split, "audio_id"
        ].astype(str))
        self.paths = sorted(
            path for path in cache_dir.glob("*.npz")
            if path.stem in ids
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with np.load(self.paths[index], allow_pickle=False) as archive:
            features = archive["embeddings"].astype(np.float32)
            labels = archive["frame_labels"].astype(np.int64)
            mask = archive["valid_label_mask"].astype(bool)
            times = archive["frame_timestamps"].astype(np.float32)
        return (
            torch.from_numpy(features),
            torch.from_numpy(labels),
            torch.from_numpy(mask),
            torch.from_numpy(times),
        )


def collate(batch):
    lengths = torch.tensor([item[0].shape[0] for item in batch])
    max_length = int(lengths.max())
    features = torch.zeros(len(batch), max_length, 768)
    labels = torch.full((len(batch), max_length), -1, dtype=torch.long)
    mask = torch.zeros(len(batch), max_length, dtype=torch.bool)
    timestamps = torch.zeros(len(batch), max_length)
    for row, (feature, label, valid, time) in enumerate(batch):
        length = feature.shape[0]
        features[row, :length] = feature
        labels[row, :length] = label
        mask[row, :length] = valid
        timestamps[row, :length] = time
    return features, labels, mask, timestamps, lengths


def positive_weight(cache_dir: Path) -> float:
    positive = negative = 0
    manifest = pd.read_csv(ROOT / "data/processed/manifests/dataset_manifest.csv")
    train_ids = set(manifest.loc[
        manifest["assigned_split"] == "train", "audio_id"
    ].astype(str))
    for path in cache_dir.glob("*.npz"):
        if path.stem not in train_ids:
            continue
        with np.load(path, allow_pickle=False) as archive:
            labels = archive["frame_labels"]
            mask = archive["valid_label_mask"]
            positive += int(np.sum((labels == 1) & mask))
            negative += int(np.sum((labels == 0) & mask))
    if positive == 0:
        raise ValueError("Training features contain no positive frames")
    return negative / positive


def evaluate(model, loader, weight, device):
    model.eval()
    total_loss = 0.0
    count = 0
    all_logits = []
    all_labels = []
    all_masks = []
    with torch.inference_mode():
        for features, labels, mask, _, lengths in loader:
            features, labels, mask = (
                features.to(device), labels.to(device), mask.to(device)
            )
            logits = model(features, lengths)
            total_loss += float(
                masked_weighted_bce(logits, labels, mask, weight)
            )
            count += 1
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_masks.append(mask.detach().cpu())
    logits = torch.cat([row.flatten() for row in all_logits])
    labels = torch.cat([row.flatten() for row in all_labels])
    masks = torch.cat([row.flatten() for row in all_masks])
    logits = logits[masks]
    labels = labels[masks]
    probabilities = torch.sigmoid(logits)
    predicted = probabilities >= 0.5
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = float((predicted == labels).float().mean())
    return {
        "loss": total_loss / count,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["wavlm", "wav2vec2", "whisper"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    cache_dir = ROOT / "data/processed/features" / args.encoder
    if not cache_dir.exists():
        raise FileNotFoundError(f"Missing feature cache: {cache_dir}")

    train_set = FeatureDataset(cache_dir, "train")
    validation_set = FeatureDataset(cache_dir, "validation")
    if args.smoke:
        train_set.paths = train_set.paths[:16]
        validation_set.paths = validation_set.paths[:8]
    if not train_set.paths or not validation_set.paths:
        raise RuntimeError("No cached feature records found for train/validation")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )
    weight = positive_weight(cache_dir)
    model = FrameBiLSTM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)

    output_dir = ROOT / "checkpoints" / args.encoder
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1 = -1.0
    patience = 5
    stale = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0
        for features, labels, mask, _, lengths in tqdm(
            train_loader, desc=f"{args.encoder} epoch {epoch + 1}"
        ):
            features, labels, mask = (
                features.to(device), labels.to(device), mask.to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, lengths)
            loss = masked_weighted_bce(logits, labels, mask, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss)
            train_batches += 1

        validation = evaluate(model, validation_loader, weight, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss / train_batches,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_precision": validation["precision"],
            "validation_recall": validation["recall"],
            "validation_frame_f1": validation["f1"],
        }
        history.append(row)
        print(json.dumps(row))
        if validation["f1"] > best_f1:
            best_f1 = validation["f1"]
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "encoder": args.encoder,
                "seed": args.seed,
                "epoch": epoch + 1,
                "history": history,
                "positive_weight": weight,
            }, output_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience:
                break

    training_report = {
        "encoder": args.encoder,
        "seed": args.seed,
        "device": args.device,
        "epochs_completed": len(history),
        "training_seconds": time.perf_counter() - started,
        "positive_weight": weight,
        "history": history,
        "checkpoint": str(output_dir / "best.pt"),
    }
    (output_dir / ("smoke_report.json" if args.smoke else "training_report.json")).write_text(
        json.dumps(training_report, indent=2)
    )
    print(json.dumps(training_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
