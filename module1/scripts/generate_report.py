#!/usr/bin/env python3
"""Generate measured dataset statistics and visualizations from prepared outputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization import plot_waveform


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def _event_durations(df: pd.DataFrame) -> tuple[list[float], int]:
    durations = []
    segments_with_events = 0
    for path_value in df["annotation_file_path"].dropna():
        path = Path(path_value)
        if not path.is_file():
            continue
        document = json.loads(path.read_text())
        events = document.get("events", [])
        segments_with_events += bool(events)
        durations.extend(float(event["duration"]) for event in events)
    return durations, int(segments_with_events)


def _save_plots(df: pd.DataFrame, report_dir: Path, durations: list[float]) -> list[str]:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    prepared = df[df["audio_status"] == "prepared"]

    if durations:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(durations, bins=40, color="#4472C4", edgecolor="white")
        ax.set(title="Annotated repetition-event durations", xlabel="Duration (seconds)",
               ylabel="Event count")
        fig.tight_layout()
        path = figure_dir / "event_duration_histogram.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        generated.append(str(path))

    if not prepared.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(prepared["duration"].dropna(), bins=40, color="#70AD47", edgecolor="white")
        ax.set(title="Prepared segment audio durations", xlabel="Duration (seconds)",
               ylabel="Segment count")
        fig.tight_layout()
        path = figure_dir / "audio_duration_distribution.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        generated.append(str(path))

    split_counts = df.groupby("assigned_split").size().reindex(
        ["train", "validation", "test"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    split_counts.plot(kind="bar", ax=ax, color="#5B9BD5")
    ax.set(title="Segments by speaker-independent split", xlabel="Split", ylabel="Segments")
    fig.tight_layout()
    path = figure_dir / "split_segment_counts.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    generated.append(str(path))

    duration_columns = [
        ("positive_duration_seconds", "Positive"),
        ("negative_duration_seconds", "Negative"),
        ("unknown_duration_seconds", "Unknown"),
    ]
    if all(column in df.columns for column, _ in duration_columns):
        totals = [float(df[column].fillna(0).sum()) for column, _ in duration_columns]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar([label for _, label in duration_columns], totals,
               color=["#C0504D", "#70AD47", "#A5A5A5"])
        ax.set(title="Annotated interval totals by label", ylabel="Seconds")
        fig.tight_layout()
        path = figure_dir / "labelled_duration_distribution.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        generated.append(str(path))

    speaker_events = df.groupby("speaker_id")["number_of_events"].sum().sort_values()
    if not speaker_events.empty:
        fig, ax = plt.subplots(figsize=(10, 7))
        speaker_events.plot(kind="barh", ax=ax, color="#ED7D31")
        ax.set(title="Annotated repetition events by speaker", xlabel="Event count", ylabel="Speaker")
        fig.tight_layout()
        path = figure_dir / "speaker_event_distribution.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        generated.append(str(path))

    event_row = prepared[prepared["number_of_events"] > 0]
    if not event_row.empty:
        sample = event_row.sort_values("audio_id").iloc[0]
        annotation_path = Path(sample["annotation_file_path"])
        if annotation_path.is_file():
            output = figure_dir / f"waveform_ground_truth_{sample['audio_id']}.png"
            plot_waveform(sample["audio_file_path"], json.loads(annotation_path.read_text()),
                          output, title=f"Ground-truth events: {sample['audio_id']}")
            generated.append(str(output))
    return generated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path.cwd() / config_path
        config_path = candidate.resolve() if candidate.exists() else (ROOT / config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    processed = resolve(config["processed_dataset_path"])
    manifest_path = processed / "manifests" / "dataset_manifest.csv"
    report_dir = resolve(config["report_output_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.is_file():
        summary = {"status": "manifest_missing", "note": "Run prepare_dataset.py first."}
        (report_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
        return 1

    df = pd.read_csv(manifest_path)
    excluded_manifest_path = processed / "manifests" / "excluded_segments.csv"
    excluded_df = (
        pd.read_csv(excluded_manifest_path) if excluded_manifest_path.is_file()
        else pd.DataFrame(columns=["recording_id", "transcript_match"])
    )
    prepared = df[df["audio_status"] == "prepared"]
    durations, segments_with_events = _event_durations(df)
    alignment = df["alignment_status"].fillna("")
    verified_alignment = alignment.astype(str).str.startswith("verified")
    valid_status_count = int((df["audio_status"] == "prepared").sum())
    transcript_results = pd.concat(
        [df["transcript_match"], excluded_df["transcript_match"]], ignore_index=True
    )
    transcript_matches = transcript_results.fillna(False).astype(str).str.lower().eq("true")
    missing_recording_ids = sorted(
        df.loc[df["audio_status"] == "missing_source_media", "recording_id"]
        .dropna().astype(str).unique()
    )
    excluded_recording_ids = sorted(
        excluded_df["recording_id"].dropna().astype(str).unique()
    )
    source_end_overruns = pd.to_numeric(
        df["source_end_overrun_seconds"], errors="coerce"
    ).fillna(0)
    event_summary = {
        "count": len(durations),
        "mean_seconds": float(np.mean(durations)) if durations else None,
        "median_seconds": float(np.median(durations)) if durations else None,
        "min_seconds": float(np.min(durations)) if durations else None,
        "max_seconds": float(np.max(durations)) if durations else None,
    }
    summary = {
        "status": "complete" if valid_status_count == len(df) and verified_alignment.all() else "incomplete",
        "segment_count": len(df),
        "input_annotation_segment_count": int(len(df) + len(excluded_df)),
        "excluded_annotation_segment_count": int(len(excluded_df)),
        "excluded_recording_ids": excluded_recording_ids,
        "speaker_count": int(df["speaker_id"].nunique()),
        "recording_count": int(df["recording_id"].nunique()),
        "missing_source_recording_ids": missing_recording_ids,
        "matched_source_recording_count": int(df.loc[
            df["source_media_path"].fillna("").astype(str).ne(""), "recording_id"
        ].nunique()),
        "prepared_audio_count": valid_status_count,
        "missing_or_failed_audio_count": int(len(df) - valid_status_count),
        "verified_alignment_count": int(verified_alignment.sum()),
        "transcript_match_count": int(transcript_matches.sum()),
        "transcript_unchecked_count": int(transcript_results.isna().sum()),
        "boundary_adjustment_count": int(
            pd.to_numeric(df["segment_end_adjustment_seconds"], errors="coerce").fillna(0).abs().gt(0.1).sum()
        ),
        "source_boundary_truncated_segment_count": int(source_end_overruns.gt(0).sum()),
        "source_boundary_truncated_word_count": int(
            pd.to_numeric(df["source_boundary_truncated_word_count"], errors="coerce").fillna(0).sum()
        ),
        "maximum_source_end_overrun_seconds": float(source_end_overruns.max()),
        "prepared_audio_duration_seconds": float(prepared["duration"].fillna(0).sum()),
        "segments_with_target_events": segments_with_events,
        "segments_without_target_events": int(len(df) - segments_with_events),
        "annotated_repetition_events": event_summary,
        "positive_duration_seconds": float(df["positive_duration_seconds"].fillna(0).sum()),
        "negative_duration_seconds": float(df["negative_duration_seconds"].fillna(0).sum()),
        "unknown_duration_seconds": float(df["unknown_duration_seconds"].fillna(0).sum()),
        "unknown_region_count": int(df["unknown_region_count"].sum()),
        "split_statistics": {
            split: {
                "segments": int((df["assigned_split"] == split).sum()),
                "speakers": int(df.loc[df["assigned_split"] == split, "speaker_id"].nunique()),
                "recordings": int(df.loc[df["assigned_split"] == split, "recording_id"].nunique()),
                "prepared_audio_duration_seconds": float(df.loc[
                    (df["assigned_split"] == split) & (df["audio_status"] == "prepared"),
                    "duration",
                ].fillna(0).sum()),
                "annotated_repetition_events": int(df.loc[
                    df["assigned_split"] == split, "number_of_events"
                ].sum()),
            }
            for split in ("train", "validation", "test")
        },
    }
    figures = _save_plots(df, report_dir, durations)
    summary["generated_figures"] = figures
    (report_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )

    lines = [
        "# FluencyBank Timestamped — Phase 1 Dataset Report",
        "",
        f"## Status: {summary['status'].upper()}",
        "",
        "Statistics below are calculated from the prepared manifest and event JSONs.",
        "Audio duration includes prepared segment WAVs only.",
        "",
        "## Summary",
    ]
    lines.extend(f"- {key}: `{value}`" for key, value in summary.items()
                 if key not in {"split_statistics", "generated_figures"})
    lines += ["", "## Split statistics"]
    for split, stats in summary["split_statistics"].items():
        lines.append(f"- **{split}**: {stats}")
    lines += [
        "",
        "## Annotation policy and limitations",
        "- Positive target events are derived only from `rp` repetition markers.",
        "- Valid timed non-`rp` words are negative for this repetition-only task.",
        "- `rv`, `pw`, invalid label values, and audio gaps outside timed words are masked as unknown.",
        "- `fp` is not a positive stuttering label; blocks and prolongations are not inferred.",
        "- Segment-relative times are preserved; absolute event times add the verified `segstart` offset.",
        "- Source-boundary corrections are recorded in the prepared manifest; configured exclusions are recorded separately.",
    ]
    if missing_recording_ids:
        lines.append(
            f"- Missing source recording(s): {', '.join(missing_recording_ids)}; their segments are not prepared."
        )
    if excluded_recording_ids:
        lines.append(
            f"- Excluded source recording(s): {', '.join(excluded_recording_ids)} "
            f"({len(excluded_df)} annotation segments), per the configured inclusion scope."
        )
    lines += ["", "## Figures"]
    lines.extend(f"- `{path}`" for path in figures)
    (report_dir / "dataset_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
