"""Resumable, integrity-checked per-segment encoder feature cache."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import soundfile as sf
import torch

from src.phase2_encoders import FrozenSpeechEncoder
from src.phase2_labels import align_intervals_to_frames


def _digest_arrays(arrays: dict[str, np.ndarray], metadata_json: str) -> str:
    digest = hashlib.sha256(metadata_json.encode("utf-8"))
    for key in sorted(arrays):
        digest.update(key.encode("utf-8"))
        digest.update(np.ascontiguousarray(arrays[key]).tobytes())
    return digest.hexdigest()


def cache_fingerprint(
    encoder: FrozenSpeechEncoder, audio_path: str | Path, storage_dtype: str
) -> str:
    path = Path(audio_path)
    stat = path.stat()
    identity = {
        "encoder": encoder.name,
        "model_id": encoder.model_id,
        "checkpoint_revision": encoder.checkpoint_revision,
        "sample_rate": 16_000,
        "chunk_seconds": encoder.chunk_seconds,
        "chunk_overlap_seconds": encoder.chunk_overlap_seconds,
        "storage_dtype": storage_dtype,
        "audio_size": stat.st_size,
        "audio_mtime_ns": stat.st_mtime_ns,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_feature_record(path: str | Path, expected_fingerprint: str | None = None) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {
            "embeddings": archive["embeddings"],
            "frame_timestamps": archive["frame_timestamps"],
            "frame_labels": archive["frame_labels"],
            "valid_label_mask": archive["valid_label_mask"],
        }
        metadata_json = str(archive["metadata_json"].item())
        recorded_digest = str(archive["integrity_sha256"].item())
    metadata = json.loads(metadata_json)
    if expected_fingerprint and metadata.get("cache_fingerprint") != expected_fingerprint:
        raise ValueError(f"Feature cache fingerprint mismatch: {path}")
    if _digest_arrays(arrays, metadata_json) != recorded_digest:
        raise ValueError(f"Feature cache integrity check failed: {path}")
    features = arrays["embeddings"]
    times, labels, mask = (
        arrays["frame_timestamps"], arrays["frame_labels"], arrays["valid_label_mask"]
    )
    if features.ndim != 2 or features.shape[1] != 768:
        raise ValueError(f"Expected [frames, 768] embeddings in {path}, got {features.shape}")
    if times.shape != (len(features),) or labels.shape != (len(features),) or mask.shape != (len(features),):
        raise ValueError(f"Feature arrays have inconsistent frame counts in {path}")
    if not np.isfinite(features).all() or not np.isfinite(times).all():
        raise ValueError(f"Feature cache contains non-finite values: {path}")
    if not np.isin(labels, (-1, 0, 1)).all() or not np.array_equal(mask, labels >= 0):
        raise ValueError(f"Invalid frame labels/mask in {path}")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError(f"Frame timestamps are not increasing in {path}")
    return {"arrays": arrays, "metadata": metadata}


def _atomic_save(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    digest = _digest_arrays(arrays, metadata_json)
    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=".npz", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        np.savez(
            temporary,
            **arrays,
            metadata_json=np.asarray(metadata_json),
            integrity_sha256=np.asarray(digest),
        )
    os.replace(temporary_path, path)


def extract_feature_record(
    row: dict,
    annotation: dict,
    encoder: FrozenSpeechEncoder,
    output_path: str | Path,
    storage_dtype: str = "float16",
) -> tuple[dict, bool]:
    if storage_dtype not in {"float16", "float32"}:
        raise ValueError("storage_dtype must be float16 or float32")
    audio_path = Path(row["audio_file_path"])
    fingerprint = cache_fingerprint(encoder, audio_path, storage_dtype)
    output_path = Path(output_path)
    if output_path.is_file():
        try:
            cached = read_feature_record(output_path, fingerprint)
            return cached, True
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            output_path.unlink(missing_ok=True)

    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim != 1 or sample_rate != 16_000:
        raise ValueError(f"Expected mono 16-kHz audio in {audio_path}")
    encoded = encoder.encode(audio, sample_rate)
    if encoded.embeddings.shape[1] != 768:
        raise ValueError(f"{encoder.name} returned unexpected dimension {encoded.embeddings.shape[1]}")
    labels, valid_mask = align_intervals_to_frames(
        encoded.frame_timestamps.numpy(),
        annotation.get("events", []),
        annotation.get("negative_intervals", []),
        annotation.get("unknown_regions", []),
        encoded.padding_mask.numpy(),
    )
    dtype = np.float16 if storage_dtype == "float16" else np.float32
    arrays = {
        "embeddings": encoded.embeddings.numpy().astype(dtype),
        "frame_timestamps": encoded.frame_timestamps.numpy().astype(np.float32),
        "frame_labels": labels,
        "valid_label_mask": valid_mask,
    }
    metadata = {
        "audio_id": str(row["audio_id"]),
        "recording_id": str(row["recording_id"]),
        "speaker_id": str(row["speaker_id"]),
        "split": str(row["assigned_split"]),
        "encoder": encoder.name,
        "model_id": encoder.model_id,
        "checkpoint_revision": encoder.checkpoint_revision,
        "valid_sequence_length": encoded.valid_length,
        "audio_duration_seconds": float(row["duration"]),
        "recording_offset_seconds": float(row["recording_offset_seconds"]),
        "encoder_metadata": encoded.metadata,
        "cache_fingerprint": fingerprint,
        "feature_storage_dtype": storage_dtype,
        "label_rule": "frame-center membership; unknown intervals and padding override",
        "positive_frame_count": int(np.sum(labels == 1)),
        "negative_frame_count": int(np.sum(labels == 0)),
        "unknown_frame_count": int(np.sum(labels == -1)),
    }
    _atomic_save(output_path, arrays, metadata)
    return read_feature_record(output_path, fingerprint), False


def to_training_tensors(record: dict, device: str | torch.device = "cpu"):
    arrays = record["arrays"]
    metadata = record["metadata"]
    return (
        torch.from_numpy(arrays["embeddings"].astype(np.float32)).to(device),
        torch.from_numpy(arrays["frame_labels"].astype(np.int64)).to(device),
        torch.from_numpy(arrays["valid_label_mask"].astype(bool)).to(device),
        torch.from_numpy(arrays["frame_timestamps"].astype(np.float32)).to(device),
        metadata,
    )
