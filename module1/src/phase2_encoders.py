"""Frozen pretrained speech encoders with source-time-aligned frame features."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    WhisperFeatureExtractor,
    WhisperModel,
)


SAMPLE_RATE = 16_000
ENCODERS = {
    "wavlm": "microsoft/wavlm-base",
    "wav2vec2": "facebook/wav2vec2-base",
    "whisper": "openai/whisper-small",
}


@dataclass
class EncoderOutput:
    embeddings: torch.Tensor
    valid_length: int
    frame_timestamps: torch.Tensor
    temporal_resolution_seconds: float
    padding_mask: torch.Tensor
    metadata: dict[str, Any]


def _conv_geometry(config: Any) -> tuple[int, int]:
    kernels = [int(value) for value in config.conv_kernel]
    strides = [int(value) for value in config.conv_stride]
    jump = 1
    receptive_field = 1
    for kernel, stride in zip(kernels, strides, strict=True):
        receptive_field += (kernel - 1) * jump
        jump *= stride
    return receptive_field, jump


def _conv_output_length(sample_count: int, config: Any) -> int:
    length = sample_count
    for kernel, stride in zip(config.conv_kernel, config.conv_stride, strict=True):
        length = (length - int(kernel)) // int(stride) + 1
    return max(0, length)


def _chunk_spans(sample_count: int, chunk_samples: int, overlap_samples: int):
    stride = chunk_samples - overlap_samples
    if stride <= 0:
        raise ValueError("chunk overlap must be shorter than chunk duration")
    spans = []
    start = 0
    while start < sample_count:
        end = min(start + chunk_samples, sample_count)
        spans.append((start, end))
        if end == sample_count:
            break
        start += stride
    for index, (start, end) in enumerate(spans):
        keep_start = 0 if index == 0 else (spans[index - 1][1] + start) // 2
        keep_end = sample_count if index == len(spans) - 1 else (
            end + spans[index + 1][0]
        ) // 2
        yield start, end, keep_start, keep_end


class FrozenSpeechEncoder:
    """Common interface for one frozen encoder and its exact time mapping."""

    name: str
    model_id: str

    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        revision: str = "main",
        chunk_seconds: float = 30.0,
        chunk_overlap_seconds: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if chunk_seconds <= 0 or chunk_overlap_seconds < 0:
            raise ValueError("chunk duration must be positive and overlap non-negative")
        if chunk_overlap_seconds >= chunk_seconds:
            raise ValueError("chunk overlap must be shorter than chunk duration")
        self.revision = revision
        self.chunk_seconds = float(chunk_seconds)
        self.chunk_overlap_seconds = float(chunk_overlap_seconds)
        self.feature_extractor = None
        self.model = None
        self.encoder = None
        self._load()
        assert self.model is not None
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)
        self.checkpoint_revision = (
            getattr(self.model.config, "_commit_hash", None) or revision
        )

    def _load(self) -> None:
        raise NotImplementedError

    def _extract_chunk(self, samples: np.ndarray) -> tuple[torch.Tensor, np.ndarray, int, int]:
        raise NotImplementedError

    def parameter_count(self) -> int:
        assert self.model is not None
        return sum(parameter.numel() for parameter in self.model.parameters())

    def _input_samples(self, audio: np.ndarray | torch.Tensor, sample_rate: int) -> np.ndarray:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz mono audio, got {sample_rate} Hz")
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(f"Expected mono 1-D audio, got shape {samples.shape}")
        if samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError("Audio must be nonempty and contain only finite samples")
        return samples

    def encode(
        self, audio: np.ndarray | torch.Tensor, sample_rate: int = SAMPLE_RATE
    ) -> EncoderOutput:
        samples = self._input_samples(audio, sample_rate)
        chunk_samples = round(self.chunk_seconds * sample_rate)
        overlap_samples = round(self.chunk_overlap_seconds * sample_rate)
        feature_chunks = []
        time_chunks = []
        padded_frame_counts = []
        stride_seconds = self._frame_stride_seconds()

        with torch.inference_mode():
            for start, end, keep_start, keep_end in _chunk_spans(
                len(samples), chunk_samples, overlap_samples
            ):
                features, times, valid_length, padded_frames = self._extract_chunk(
                    samples[start:end]
                )
                times = times[:valid_length] + start / sample_rate
                features = features[:valid_length]
                keep = (times >= keep_start / sample_rate) & (
                    times < keep_end / sample_rate
                )
                if keep.any():
                    feature_chunks.append(features[keep].cpu())
                    time_chunks.append(times[keep].cpu())
                padded_frame_counts.append(int(padded_frames))

        if not feature_chunks:
            raise RuntimeError("Encoder produced no valid temporal frames")
        embeddings = torch.cat(feature_chunks, dim=0).contiguous()
        timestamps = torch.cat(time_chunks, dim=0).to(torch.float32).contiguous()
        order = torch.argsort(timestamps)
        timestamps, embeddings = timestamps[order], embeddings[order]
        if not torch.isfinite(embeddings).all():
            raise RuntimeError(f"{self.name} produced non-finite embeddings")
        return EncoderOutput(
            embeddings=embeddings,
            valid_length=int(embeddings.shape[0]),
            frame_timestamps=timestamps,
            temporal_resolution_seconds=stride_seconds,
            padding_mask=torch.zeros(embeddings.shape[0], dtype=torch.bool),
            metadata={
                "encoder": self.name,
                "model_id": self.model_id,
                "checkpoint_revision": self.checkpoint_revision,
                "hidden_size": self.hidden_size,
                "sample_rate": sample_rate,
                "audio_samples": len(samples),
                "duration_seconds": len(samples) / sample_rate,
                "chunk_seconds": self.chunk_seconds,
                "chunk_overlap_seconds": self.chunk_overlap_seconds,
                "chunk_count": len(padded_frame_counts),
                "model_padding_frames_per_chunk": padded_frame_counts,
                "temporal_resolution_seconds": stride_seconds,
            },
        )

    def _frame_stride_seconds(self) -> float:
        raise NotImplementedError


class _Wav2VecFamilyEncoder(FrozenSpeechEncoder):
    def _load(self) -> None:
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_id, revision=self.revision
        )
        self.model = AutoModel.from_pretrained(self.model_id, revision=self.revision)
        self.config = self.model.config
        self.receptive_field, self.frame_stride_samples = _conv_geometry(self.config)
        self.frame_center_samples = (self.receptive_field - 1) / 2

    def _extract_chunk(self, samples: np.ndarray):
        assert self.feature_extractor is not None and self.model is not None
        inputs = self.feature_extractor(
            samples, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        model_inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if key in {"input_values", "attention_mask"}
        }
        output = self.model(**model_inputs)
        hidden = output.last_hidden_state[0]
        valid_length = min(
            int(hidden.shape[0]), _conv_output_length(len(samples), self.config)
        )
        frame_indices = torch.arange(valid_length, dtype=torch.float64)
        times = (
            frame_indices * self.frame_stride_samples + self.frame_center_samples
        ) / SAMPLE_RATE
        return hidden[:valid_length], times.numpy(), valid_length, 0

    def _frame_stride_seconds(self) -> float:
        return self.frame_stride_samples / SAMPLE_RATE


class WavLMBaseEncoder(_Wav2VecFamilyEncoder):
    name = "wavlm"
    model_id = ENCODERS["wavlm"]


class Wav2Vec2BaseEncoder(_Wav2VecFamilyEncoder):
    name = "wav2vec2"
    model_id = ENCODERS["wav2vec2"]


class WhisperSmallEncoder(FrozenSpeechEncoder):
    name = "whisper"
    model_id = ENCODERS["whisper"]

    def _load(self) -> None:
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
            self.model_id, revision=self.revision
        )
        self.model = WhisperModel.from_pretrained(self.model_id, revision=self.revision)
        self.encoder = self.model.encoder
        self.config = self.model.config
        self.frame_stride_samples = SAMPLE_RATE // 50

    def _extract_chunk(self, samples: np.ndarray):
        assert self.feature_extractor is not None and self.encoder is not None
        features = self.feature_extractor(
            samples,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=3000,
            truncation=True,
        ).input_features.to(self.device)
        hidden = self.encoder(input_features=features).last_hidden_state[0]
        valid_length = min(
            int(hidden.shape[0]),
            int(math.ceil(len(samples) / self.frame_stride_samples)),
        )
        times = (
            torch.arange(valid_length, dtype=torch.float64)
            * self.frame_stride_samples / SAMPLE_RATE
        )
        return hidden[:valid_length], times.numpy(), valid_length, int(hidden.shape[0] - valid_length)

    def _frame_stride_seconds(self) -> float:
        return self.frame_stride_samples / SAMPLE_RATE


def create_encoder(name: str, **kwargs) -> FrozenSpeechEncoder:
    constructors = {
        "wavlm": WavLMBaseEncoder,
        "wav2vec2": Wav2Vec2BaseEncoder,
        "whisper": WhisperSmallEncoder,
    }
    try:
        constructor = constructors[name]
    except KeyError as exc:
        raise ValueError(f"Unknown encoder {name!r}; choose from {sorted(constructors)}") from exc
    return constructor(**kwargs)
