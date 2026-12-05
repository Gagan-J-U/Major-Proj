"""Canonical timestamp event-to-frame and feature-sequence label mapping."""
from __future__ import annotations

import numpy as np


def generate_frame_labels(
    duration: float,
    events: list[dict],
    frame_interval: float = 0.02,
    policy: str = "minimum_overlap",
    minimum_overlap: float = 0.01,
    unknown_intervals: list[tuple[float, float] | dict] | None = None,
    pad_mask: np.ndarray | None = None,
    negative_intervals: list[tuple[float, float] | dict] | None = None,
) -> np.ndarray:
    """Map event timestamps onto fixed frame intervals.

    Frames are [start, end) in recording-relative seconds. The default minimum-overlap
    policy avoids assigning a frame merely because its center is near an event.
    """
    if duration < 0 or frame_interval <= 0:
        raise ValueError("duration and frame_interval must be non-negative and positive")
    n_frames = int(np.ceil(duration / frame_interval))
    labels = np.full(n_frames, -1 if negative_intervals is not None else 0, dtype=np.int8)

    for item in negative_intervals or []:
        if isinstance(item, dict):
            ns, ne = float(item["start_time"]), float(item["end_time"])
        else:
            ns, ne = map(float, item)
        for i in range(n_frames):
            fs = i * frame_interval
            fe = min(fs + frame_interval, duration)
            if min(fe, ne) - max(fs, ns) > 0:
                labels[i] = 0

    for i in range(n_frames):
        fs = i * frame_interval
        fe = min(fs + frame_interval, duration)
        if policy == "frame_center":
            fc = (fs + fe) / 2.0
            positive = any(float(e["start_time"]) <= fc < float(e["end_time"]) for e in events)
        elif policy == "minimum_overlap":
            positive = any(
                min(fe, float(e["end_time"])) - max(fs, float(e["start_time"])) >= minimum_overlap
                for e in events
            )
        else:
            raise ValueError(f"Unknown frame labeling policy: {policy}")
        if positive:
            labels[i] = 1

    unknown_intervals = unknown_intervals or []
    for item in unknown_intervals:
        if isinstance(item, dict):
            us, ue = float(item["start_time"]), float(item["end_time"])
        else:
            us, ue = map(float, item)
        for i in range(n_frames):
            fs = i * frame_interval
            fe = min(fs + frame_interval, duration)
            if min(fe, ue) - max(fs, us) > 0:
                labels[i] = -1

    if pad_mask is not None:
        if len(pad_mask) != n_frames:
            raise ValueError("pad_mask length must match frame-label length")
        labels[np.asarray(pad_mask, dtype=bool)] = -1
    return labels


def map_event_intervals_to_feature_frames(
    events: list[dict], frame_starts: np.ndarray, frame_ends: np.ndarray,
    policy: str = "minimum_overlap", minimum_overlap: float = 0.01,
    unknown_intervals: list[dict] | None = None,
    negative_intervals: list[dict] | None = None,
) -> np.ndarray:
    """Map canonical event intervals onto actual encoder frame timestamps."""
    frame_starts = np.asarray(frame_starts, dtype=float)
    frame_ends = np.asarray(frame_ends, dtype=float)
    if frame_starts.shape != frame_ends.shape:
        raise ValueError("frame_starts and frame_ends must have matching lengths")
    labels = np.full(len(frame_starts), -1 if negative_intervals is not None else 0, dtype=np.int8)
    for item in negative_intervals or []:
        ns, ne = float(item["start_time"]), float(item["end_time"])
        for i, (fs, fe) in enumerate(zip(frame_starts, frame_ends)):
            if min(fe, ne) - max(fs, ns) > 0:
                labels[i] = 0
    for i, (fs, fe) in enumerate(zip(frame_starts, frame_ends)):
        if policy == "frame_center":
            fc = (fs + fe) / 2.0
            positive = any(e["start_time"] <= fc < e["end_time"] for e in events)
        elif policy == "minimum_overlap":
            positive = any(min(fe, e["end_time"]) - max(fs, e["start_time"]) >= minimum_overlap for e in events)
        else:
            raise ValueError(f"Unknown frame labeling policy: {policy}")
        if positive:
            labels[i] = 1
    for item in unknown_intervals or []:
        us, ue = float(item["start_time"]), float(item["end_time"])
        for i, (fs, fe) in enumerate(zip(frame_starts, frame_ends)):
            if min(fe, ue) - max(fs, us) > 0:
                labels[i] = -1
    return labels
