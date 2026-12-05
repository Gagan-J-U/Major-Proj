"""Align canonical intervals to actual encoder frame-center timestamps."""
from __future__ import annotations

import numpy as np


def align_intervals_to_frames(
    frame_timestamps: np.ndarray,
    events: list[dict],
    negative_intervals: list[dict],
    unknown_regions: list[dict],
    padding_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign labels by frame-center membership; unknown and padding take precedence."""
    times = np.asarray(frame_timestamps, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("frame_timestamps must be a finite 1-D array")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("frame_timestamps must be strictly increasing")

    labels = np.full(len(times), -1, dtype=np.int8)

    def contains(interval: dict) -> np.ndarray:
        start, end = float(interval["start_time"]), float(interval["end_time"])
        if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Invalid annotation interval: {interval}")
        return (times >= start) & (times < end)

    for interval in negative_intervals:
        labels[contains(interval)] = 0
    for interval in events:
        labels[contains(interval)] = 1
    for interval in unknown_regions:
        labels[contains(interval)] = -1

    if padding_mask is not None:
        padded = np.asarray(padding_mask, dtype=bool)
        if padded.shape != labels.shape:
            raise ValueError("padding_mask must match frame_timestamps")
        labels[padded] = -1

    return labels, labels >= 0
