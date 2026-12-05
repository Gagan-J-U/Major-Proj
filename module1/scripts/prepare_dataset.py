#!/usr/bin/env python3
"""Prepare segment audio, canonical intervals, and speaker-independent manifests."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation_parser import parse_annotation_file, parse_metadata
from src.audio_preprocessor import extract_audio_track, slice_audio_segment
from src.dataset_splitter import split_speakers
from src.event_generator import (
    generate_events,
    generate_negative_regions,
    generate_unknown_regions,
)

MEDIA_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mov", ".mkv", ".avi"}


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", value))


def index_media(media_root: Path) -> dict[str, list[Path]]:
    media_by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in media_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS:
            media_by_stem[path.stem].append(path)
    return dict(media_by_stem)


def interval_duration(intervals: list[dict]) -> float:
    ordered = sorted((float(item["start_time"]), float(item["end_time"])) for item in intervals)
    total = 0.0
    cursor = None
    for start, end in ordered:
        if cursor is None or start > cursor:
            total += end - start
            cursor = end
        elif end > cursor:
            total += end - cursor
            cursor = end
    return total


def prepare_annotation_document(
    segment: dict,
    *,
    audio_path: str | None,
    audio_duration: float | None,
    source_duration: float | None,
    actual_segment_end: float | None,
    audio_status: str,
    alignment_status: str,
) -> tuple[dict, dict]:
    parsed = segment["parsed"]
    audio_id = segment["audio_id"]
    recording_id = segment["recording_id"]
    offset = segment["segment_start"]
    events = generate_events(parsed, segment["config"])
    negative = generate_negative_regions(parsed)
    unknown = generate_unknown_regions(parsed, duration=audio_duration)
    truncated_rows = []
    if audio_duration is not None:
        for row in parsed["records"]:
            if (row["annotation_status"] != "valid" or row["start_time"] is None
                    or row["end_time"] is None or row["end_time"] <= audio_duration):
                continue
            truncated_rows.append({
                "source_row": row["source_row"], "word": row["word"],
                "original_end_time": row["end_time"],
                "available_end_time": audio_duration,
                "overrun_seconds": round(row["end_time"] - audio_duration, 6),
            })
            labels = row["source_labels"]
            already_unknown = (
                labels.get("pw") == 1 or labels.get("rv") == 1
                or any(value == -1 for value in labels.values())
            )
            if row["start_time"] < audio_duration and not already_unknown:
                unknown.append({
                    "start_time": row["start_time"], "end_time": audio_duration,
                    "source_labels": ["source_boundary_truncation"],
                    "annotation_status": "unknown",
                })

        def clip_to_audio(intervals: list[dict]) -> list[dict]:
            clipped = []
            for interval in intervals:
                if interval["start_time"] >= audio_duration:
                    continue
                if interval["end_time"] > audio_duration:
                    interval["source_end_time"] = interval["end_time"]
                    interval["end_time"] = audio_duration
                    interval["annotation_status"] = "source_boundary_truncated"
                    if "duration" in interval:
                        interval["duration"] = round(
                            interval["end_time"] - interval["start_time"], 6
                        )
                clipped.append(interval)
            return clipped

        events = clip_to_audio(events)
        negative = clip_to_audio(negative)
        unknown = clip_to_audio(unknown)
    for event in events:
        event["event_id"] = f"{audio_id}_{event['event_id']}"
        event["segment_id"] = audio_id
        event["recording_id"] = recording_id
        event["absolute_start_time"] = round(offset + event["start_time"], 6)
        event["absolute_end_time"] = round(offset + event["end_time"], 6)

    for region in negative + unknown:
        region["absolute_start_time"] = round(offset + region["start_time"], 6)
        region["absolute_end_time"] = round(offset + region["end_time"], 6)

    document = {
        "audio_id": audio_id,
        "recording_id": recording_id,
        "speaker_id": parsed["speaker_id"],
        "audio_path": audio_path,
        "sample_rate": segment["target_sr"] if audio_path else None,
        "audio_duration": audio_duration,
        "source_recording_duration": source_duration,
        "recording_offset_seconds": offset,
        "metadata_segment_end_seconds": segment["segment_end"],
        "actual_segment_end_seconds": actual_segment_end,
        "source_end_overrun_seconds": segment.get("source_end_overrun_seconds"),
        "segment_end_adjustment_seconds": (
            round(actual_segment_end - segment["segment_end"], 6)
            if actual_segment_end is not None else None
        ),
        "events": events,
        "negative_intervals": negative,
        "unknown_regions": unknown,
        "annotation_source": segment["annotation_source"],
        "source_media_path": segment["source_media_path"],
        "transcript_match": segment["transcript_match"],
        "timestamp_reference": "segment-relative seconds; absolute times use recording_offset_seconds",
        "alignment_status": alignment_status,
        "audio_status": audio_status,
        "annotation_validation": {
            "invalid_timestamps": parsed["invalid_records"],
            "invalid_labels": parsed["invalid_labels"],
            "source_boundary_truncated_rows": truncated_rows,
        },
    }
    manifest_row = {
        "audio_id": audio_id,
        "recording_id": recording_id,
        "speaker_id": parsed["speaker_id"],
        "audio_file_path": audio_path or "",
        "annotation_file_path": "",
        "duration": audio_duration,
        "source_recording_duration": source_duration,
        "recording_offset_seconds": offset,
        "metadata_segment_end_seconds": segment["segment_end"],
        "actual_segment_end_seconds": actual_segment_end,
        "source_end_overrun_seconds": segment.get("source_end_overrun_seconds"),
        "segment_end_adjustment_seconds": document["segment_end_adjustment_seconds"],
        "number_of_events": len(events),
        "positive_duration_seconds": interval_duration(events),
        "negative_duration_seconds": interval_duration(negative),
        "unknown_duration_seconds": interval_duration(unknown),
        "unknown_region_count": len(unknown),
        "source_boundary_truncated_word_count": len(truncated_rows),
        "negative_interval_count": len(negative),
        "assigned_split": segment["assigned_split"],
        "source_annotation_path": segment["annotation_source"],
        "source_media_path": segment["source_media_path"] or "",
        "transcript_match": segment["transcript_match"],
        "alignment_status": alignment_status,
        "audio_status": audio_status,
    }
    return document, manifest_row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path.cwd() / config_path
        config_path = candidate.resolve() if candidate.exists() else (ROOT / config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    raw_root = resolve(config["raw_dataset_path"])
    media_root = resolve(config.get("media_dataset_path", config["raw_dataset_path"]))
    processed = resolve(config["processed_dataset_path"])
    audio_dir = processed / "audio"
    annotation_dir = processed / "annotations"
    manifest_dir = processed / "manifests"
    split_dir = processed / "splits"
    for directory in (audio_dir, annotation_dir, manifest_dir, split_dir):
        directory.mkdir(parents=True, exist_ok=True)

    csv_dir = raw_root / "annotations" / "csvs"
    csv_paths = sorted(p for p in csv_dir.glob("*.csv") if "Zone.Identifier" not in p.name)
    if not csv_paths:
        raise FileNotFoundError(f"No annotation CSV files found in {csv_dir}")
    metadata_path = raw_root / "annotations" / "metadata.csv"
    metadata = parse_metadata(metadata_path)
    if metadata["segid"].astype(str).duplicated().any():
        raise ValueError(f"Duplicate segment IDs in {metadata_path}")
    metadata_by_id = metadata.set_index(metadata["segid"].astype(str)).to_dict("index")
    media_by_stem = index_media(media_root)
    excluded_recording_ids = {
        str(recording_id) for recording_id in config.get("exclude_recording_ids", [])
    }
    assignments = split_speakers(
        {path.stem.rsplit("_", 1)[0] for path in csv_paths} - excluded_recording_ids,
        config["split_ratios"], config["random_seed"],
    )
    target_sr = int(config["target_sampling_rate"])
    normalization = config.get("normalization", {})
    peak = float(normalization.get("peak", 0.95)) if normalization.get("enabled", True) else 0.0
    segments_by_recording: dict[str, list[dict]] = defaultdict(list)
    excluded_segments = []
    errors = []

    for csv_path in tqdm(csv_paths, desc="Parsing segment annotations"):
        try:
            parsed = parse_annotation_file(csv_path)
            audio_id = parsed["audio_id"]
            recording_id, segment_number = audio_id.rsplit("_", 1)
            if not segment_number.isdigit():
                raise ValueError(f"Segment suffix is not numeric: {audio_id}")
            metadata_row = metadata_by_id.get(audio_id)
            if metadata_row is None:
                raise ValueError(f"No metadata row for segment {audio_id}")
            start = pd.to_numeric(metadata_row["segstart"], errors="coerce")
            end = pd.to_numeric(metadata_row["segend"], errors="coerce")
            if pd.isna(start) or pd.isna(end) or start < 0 or end <= start:
                raise ValueError(f"Invalid metadata bounds for segment {audio_id}")
            segment_text = " ".join(row["word"] for row in parsed["records"])
            transcript = metadata_row["verbatim"]
            transcript_match = (
                None if pd.isna(transcript)
                else normalize_text(str(transcript)) == normalize_text(segment_text)
            )
            if transcript_match is False:
                raise ValueError(f"Metadata/CSV transcript mismatch for segment {audio_id}")
            if recording_id in excluded_recording_ids:
                excluded_segments.append({
                    "audio_id": audio_id,
                    "recording_id": recording_id,
                    "speaker_id": parsed["speaker_id"],
                    "source_annotation_path": str(csv_path.relative_to(raw_root)),
                    "transcript_match": transcript_match,
                    "exclusion_reason": "recording_excluded_by_config",
                })
                continue
            segments_by_recording[recording_id].append({
                "audio_id": audio_id,
                "recording_id": recording_id,
                "parsed": parsed,
                "config": config,
                "segment_start": float(start),
                "segment_end": float(end),
                "annotation_source": str(csv_path.relative_to(raw_root)),
                "transcript_match": transcript_match,
                "assigned_split": assignments[parsed["speaker_id"]],
                "target_sr": target_sr,
                "source_media_path": None,
                "source_end_overrun_seconds": None,
            })
        except (ValueError, KeyError, OSError) as exc:
            errors.append({"file": str(csv_path), "error": str(exc)})

    for segment in excluded_segments:
        (annotation_dir / f"{segment['audio_id']}.json").unlink(missing_ok=True)
        (audio_dir / f"{segment['audio_id']}.wav").unlink(missing_ok=True)

    records = []
    prepared_audio = 0
    missing_recordings = []
    out_of_bounds_segments = []
    for recording_id, segments in tqdm(
        sorted(segments_by_recording.items()), desc="Preparing interview recordings"
    ):
        candidates = sorted(media_by_stem.get(recording_id, []))
        if len(candidates) != 1:
            status = "missing_source_media" if not candidates else "ambiguous_source_media"
            if not candidates:
                missing_recordings.append(recording_id)
            errors.append({"recording_id": recording_id, "error": status})
            for segment in segments:
                document, row = prepare_annotation_document(
                    segment, audio_path=None, audio_duration=None, source_duration=None,
                    actual_segment_end=None, audio_status=status, alignment_status=status,
                )
                output = annotation_dir / f"{segment['audio_id']}.json"
                output.write_text(json.dumps(document, indent=2))
                row["annotation_file_path"] = str(output)
                records.append(row)
            continue

        source_media = candidates[0]
        for segment in segments:
            segment["source_media_path"] = str(source_media.relative_to(REPOSITORY_ROOT))
        with tempfile.TemporaryDirectory(prefix=f"fluencybank-{recording_id}-") as temp_dir:
            source_audio = Path(temp_dir) / f"{recording_id}.wav"
            extraction = extract_audio_track(source_media, source_audio, target_sr)
            if extraction["status"] != "ok":
                errors.append({
                    "recording_id": recording_id, "source_media": str(source_media),
                    "error": extraction.get("error", extraction["status"]),
                })
                for segment in segments:
                    document, row = prepare_annotation_document(
                        segment, audio_path=None, audio_duration=None, source_duration=None,
                        actual_segment_end=None, audio_status=extraction["status"],
                        alignment_status="audio_extraction_failed",
                    )
                    output = annotation_dir / f"{segment['audio_id']}.json"
                    output.write_text(json.dumps(document, indent=2))
                    row["annotation_file_path"] = str(output)
                    records.append(row)
                continue

            source_duration = float(extraction["duration"])
            for segment in tqdm(segments, desc=recording_id, leave=False):
                valid_ends = [
                    row["end_time"] for row in segment["parsed"]["records"]
                    if row["annotation_status"] == "valid" and row["end_time"] is not None
                ]
                max_word_end = max(valid_ends, default=0.0)
                start = segment["segment_start"]
                word_end_absolute = start + max_word_end
                requested_end = max(segment["segment_end"], word_end_absolute)
                segment["source_end_overrun_seconds"] = round(
                    max(0.0, word_end_absolute - source_duration), 6
                )
                word_starts_outside_source = any(
                    row["annotation_status"] == "valid"
                    and row["start_time"] is not None
                    and start + row["start_time"] >= source_duration
                    for row in segment["parsed"]["records"]
                )
                boundary_tolerance = float(config.get("frame_interval", 0.02))
                if (start >= source_duration or word_starts_outside_source
                        or word_end_absolute > source_duration + boundary_tolerance):
                    audio_status = alignment_status = "out_of_bounds"
                    audio_path = None
                    audio_duration = actual_end = None
                    out_of_bounds_segments.append(segment["audio_id"])
                else:
                    actual_end = min(requested_end, source_duration)
                    alignment_status = "verified"
                    if actual_end < requested_end:
                        alignment_status = "verified_source_end_clamped"
                    audio_path_obj = audio_dir / f"{segment['audio_id']}.wav"
                    slice_result = slice_audio_segment(
                        source_audio, audio_path_obj, start, actual_end, target_sr, peak
                    )
                    if slice_result["status"] == "ok":
                        audio_status = "prepared"
                        audio_path = str(audio_path_obj)
                        audio_duration = float(slice_result["processed_duration"])
                        prepared_audio += 1
                    else:
                        audio_status = slice_result["status"]
                        audio_path = None
                        audio_duration = None
                        errors.append({
                            "segment_id": segment["audio_id"],
                            "error": slice_result.get("error", slice_result["status"]),
                        })
                document, row = prepare_annotation_document(
                    segment,
                    audio_path=audio_path,
                    audio_duration=audio_duration,
                    source_duration=source_duration,
                    actual_segment_end=actual_end,
                    audio_status=audio_status,
                    alignment_status=alignment_status,
                )
                output = annotation_dir / f"{segment['audio_id']}.json"
                output.write_text(json.dumps(document, indent=2))
                row["annotation_file_path"] = str(output)
                records.append(row)

    manifest = pd.DataFrame(records)
    manifest_output = manifest_dir / "dataset_manifest.csv"
    manifest.to_csv(manifest_output, index=False)
    excluded_output = manifest_dir / "excluded_segments.csv"
    pd.DataFrame(excluded_segments, columns=[
        "audio_id", "recording_id", "speaker_id", "source_annotation_path",
        "transcript_match", "exclusion_reason",
    ]).to_csv(excluded_output, index=False)
    for split in ("train", "validation", "test"):
        subset = manifest[manifest["assigned_split"] == split]
        subset.to_csv(split_dir / f"{split}.csv", index=False)
        subset.to_json(split_dir / f"{split}.jsonl", orient="records", lines=True)

    complete = prepared_audio == len(records) and not errors and not out_of_bounds_segments
    summary = {
        "status": "complete" if complete else "incomplete",
        "input_annotation_segments": len(csv_paths),
        "annotation_segments": len(records),
        "processed_audio_segments": prepared_audio,
        "excluded_annotation_segments": len(excluded_segments),
        "excluded_recording_ids": sorted({row["recording_id"] for row in excluded_segments}),
        "missing_source_recordings": sorted(missing_recordings),
        "out_of_bounds_segments": sorted(out_of_bounds_segments),
        "errors": errors,
        "manifest": str(manifest_output),
        "excluded_manifest": str(excluded_output),
    }
    print(json.dumps(summary, indent=2))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
