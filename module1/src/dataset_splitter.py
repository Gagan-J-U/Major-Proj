"""Speaker-independent deterministic dataset splitting."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Iterable


def split_speakers(speaker_ids: Iterable[str], ratios: dict[str, float], seed: int = 42) -> dict[str, str]:
    speakers = sorted(set(str(x) for x in speaker_ids))
    if not speakers:
        return {}
    if abs(sum(ratios[k] for k in ("train", "validation", "test")) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    # Stable hash ranking makes split assignment reproducible across processes.
    ranked = sorted(speakers, key=lambda s: (hashlib.sha256(f"{seed}:{s}".encode()).digest(), s))
    n = len(ranked)
    n_train = int(round(n * ratios["train"]))
    n_validation = int(round(n * ratios["validation"]))
    assignment: dict[str, str] = {}
    for i, speaker in enumerate(ranked):
        if i < n_train:
            assignment[speaker] = "train"
        elif i < n_train + n_validation:
            assignment[speaker] = "validation"
        else:
            assignment[speaker] = "test"
    return assignment


def detect_split_leakage(records: list[dict]) -> list[str]:
    by_speaker: dict[str, set[str]] = defaultdict(set)
    for record in records:
        by_speaker[str(record["speaker_id"])].add(str(record["assigned_split"]))
    return [speaker for speaker, splits in by_speaker.items() if len(splits) > 1]
