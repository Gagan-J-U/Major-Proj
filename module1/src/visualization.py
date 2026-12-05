"""Waveform and summary visualizations for Phase 1."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import numpy as np
from pathlib import Path


def plot_waveform(audio_path: str | Path, event_path: dict | None = None,
                  output_path: str | Path = "report.png", title: str = "") -> str:
    data, sr = sf.read(audio_path, always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    time = np.arange(len(data)) / sr
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(time, data, linewidth=0.6, color="#294c60")
    if event_path:
        for event in event_path.get("events", []):
            ax.axvspan(event["start_time"], event["end_time"], color="#d62728", alpha=0.30)
    ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Amplitude"); ax.set_title(title)
    ax.set_xlim(0, len(data) / sr)
    fig.tight_layout()
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150); plt.close(fig)
    return str(output_path)
