"""Frame-to-event conversion and deterministic event matching."""
from __future__ import annotations

import numpy as np


def frames_to_events(
    probabilities: np.ndarray,
    timestamps: np.ndarray,
    threshold: float = 0.5,
    smoothing_window: int = 1,
    min_duration_seconds: float = 0.04,
    max_merge_gap_seconds: float = 0.04,
) -> list[dict]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if probabilities.shape != timestamps.shape:
        raise ValueError("Probabilities and timestamps must have the same shape")
    if smoothing_window > 1:
        kernel = np.ones(smoothing_window, dtype=np.float64) / smoothing_window
        probabilities = np.convolve(probabilities, kernel, mode="same")

    active = probabilities >= threshold
    events = []
    index = 0
    while index < len(active):
        if not active[index]:
            index += 1
            continue
        start_index = index
        while index + 1 < len(active) and active[index + 1]:
            index += 1
        end_index = index
        start = float(timestamps[start_index])
        if end_index + 1 < len(timestamps):
            end = float(timestamps[end_index + 1])
        else:
            resolution = (
                timestamps[1] - timestamps[0]
                if len(timestamps) > 1
                else 0.02
            )
            end = float(timestamps[end_index] + resolution)
        if end - start >= min_duration_seconds:
            events.append({
                "start_time": start,
                "end_time": end,
                "confidence": float(probabilities[start_index:end_index + 1].mean()),
            })
        index += 1

    merged = []
    for event in events:
        if merged and event["start_time"] - merged[-1]["end_time"] <= max_merge_gap_seconds:
            merged[-1]["end_time"] = event["end_time"]
            merged[-1]["confidence"] = float(
                max(merged[-1]["confidence"], event["confidence"])
            )
        else:
            merged.append(event)
    return [
        {
            "event_id": f"event_{number:04d}",
            "start_time": event["start_time"],
            "end_time": event["end_time"],
            "duration": event["end_time"] - event["start_time"],
            "confidence": event["confidence"],
        }
        for number, event in enumerate(merged, start=1)
    ]


def match_events(
    predicted: list[dict], reference: list[dict], iou_threshold: float = 0.5
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    candidates = []
    for predicted_index, prediction in enumerate(predicted):
        for reference_index, truth in enumerate(reference):
            start = max(prediction["start_time"], truth["start_time"])
            end = min(prediction["end_time"], truth["end_time"])
            intersection = max(0.0, end - start)
            union = (
                (prediction["end_time"] - prediction["start_time"])
                + (truth["end_time"] - truth["start_time"])
                - intersection
            )
            iou = intersection / union if union > 0 else 0.0
            candidates.append((-iou, predicted_index, reference_index))
    candidates.sort()
    matched = []
    used_predictions = set()
    used_reference = set()
    for negative_iou, predicted_index, reference_index in candidates:
        iou = -negative_iou
        if iou < iou_threshold:
            break
        if predicted_index not in used_predictions and reference_index not in used_reference:
            matched.append((predicted_index, reference_index))
            used_predictions.add(predicted_index)
            used_reference.add(reference_index)
    unmatched_predictions = [
        index for index in range(len(predicted)) if index not in used_predictions
    ]
    unmatched_reference = [
        index for index in range(len(reference)) if index not in used_reference
    ]
    return matched, unmatched_predictions, unmatched_reference
