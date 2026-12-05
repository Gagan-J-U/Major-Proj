"""Fixed BiLSTM detection head for cached speech encoder features."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class DetectionModelConfig:
    input_dim: int = 768
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True


class FrameBiLSTM(nn.Module):
    def __init__(self, config: DetectionModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DetectionModelConfig()
        self.lstm = nn.LSTM(
            input_size=self.config.input_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0.0,
            bidirectional=self.config.bidirectional,
        )
        direction_count = 2 if self.config.bidirectional else 1
        self.dropout = nn.Dropout(self.config.dropout)
        self.output = nn.Linear(
            self.config.hidden_dim * direction_count, 1
        )

    def forward(
        self, features: torch.Tensor, valid_lengths: torch.Tensor
    ) -> torch.Tensor:
        lengths = valid_lengths.detach().to("cpu")
        packed = pack_padded_sequence(
            features, lengths, batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=features.shape[1]
        )
        logits = self.output(self.dropout(output)).squeeze(-1)
        return logits


def masked_weighted_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    positive_weight: float,
) -> torch.Tensor:
    valid = mask
    if not torch.any(valid):
        raise ValueError("Training batch contains no valid labeled frames")
    weights = torch.ones_like(labels, dtype=torch.float32)
    weights[labels == 1] = float(positive_weight)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[valid],
        labels[valid].to(logits.dtype),
        weight=weights[valid],
        reduction="mean",
    )
    return loss

