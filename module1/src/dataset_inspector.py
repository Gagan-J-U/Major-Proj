"""Local dataset inventory and machine-readable quality inspection."""
from __future__ import annotations

import glob
import json
from pathlib import Path
import pandas as pd
import soundfile as sf


def inspect_dataset(raw_root: str | Path, media_root: str | Path | None = None) -> dict:
    raw_root = Path(raw_root)
    media_root = Path(media_root) if media_root else raw_root
    annotation_dir = raw_root / "annotations" / "csvs"
    csvs = sorted(p for p in glob.glob(str(annotation_dir / "*.csv"))
                  if "Zone.Identifier" not in p)
    metadata_path = raw_root / "annotations" / "metadata.csv"
    metadata = pd.read_csv(metadata_path) if metadata_path.exists() else pd.DataFrame()

    audio_exts = ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg")
    video_exts_glob = ("*.mp4", "*.mov", "*.mkv", "*.avi")
    audio_files = sorted({p for ext in audio_exts for p in raw_root.rglob(ext)
                          if "Zone.Identifier" not in p.name})
    media_files = sorted({p for ext in video_exts_glob for p in media_root.rglob(ext)
                          if "Zone.Identifier" not in p.name})
    video_exts = {".mp4", ".mov", ".mkv", ".avi"}
    video_files = [p for p in media_files if p.suffix.lower() in video_exts]

    schemas = {}
    duplicate_annotations = []
    invalid_timestamps = []
    unrecognized_labels = []
    annotation_ids = set()
    annotation_sources = {}
    for path in map(Path, csvs):
        try:
            df = pd.read_csv(path)
            schemas[str(path)] = list(df.columns)
            ids = df["segid"].tolist() if "segid" in df else []
            for segid in ids:
                segid = str(segid)
                if segid in annotation_sources and annotation_sources[segid] != str(path):
                    duplicate_annotations.append(segid)
                annotation_sources.setdefault(segid, str(path))
                annotation_ids.add(segid)
            for c in ("wordstart", "wordend"):
                if c in df:
                    vals = pd.to_numeric(df[c], errors="coerce")
                    invalid_timestamps.extend([f"{path.name}:{i}" for i, v in vals.items() if pd.isna(v) or v < 0])
            if set(df.columns) >= {"fp", "rp", "rv", "pw"}:
                for c in ("fp", "rp", "rv", "pw"):
                    bad = pd.to_numeric(df[c], errors="coerce").dropna()
                    unrecognized_labels.extend([f"{path.name}:{c}:{int(v)}" for v in bad if v not in (0, 1)])
        except Exception as exc:
            schemas[str(path)] = {"parse_error": str(exc)}

    audio_stats = []
    corrupted = []
    unsupported_video = []
    sampling_rates = []
    for path in media_files:
        unsupported_video.append({"path": str(path),
                                  "status": "audio extraction required for inspection"})
    for path in audio_files:
        try:
            data, sr = sf.read(path, always_2d=True)
            sampling_rates.append(int(sr))
            audio_stats.append({"path": str(path), "duration": len(data) / sr,
                                "sampling_rate": sr, "channels": data.shape[1]})
        except Exception as exc:
            corrupted.append({"path": str(path), "error": str(exc)})

    recording_ids = {segment_id.rsplit("_", 1)[0] for segment_id in annotation_ids}
    media_ids = {p.stem for p in media_files}
    matched_recordings = recording_ids & media_ids
    unmatched_recordings = sorted(recording_ids - media_ids)
    speaker_ids = set()
    metadata_id_column = "segid" if "segid" in metadata else "id"
    if len(metadata) and metadata_id_column in metadata:
        speaker_ids = {str(x).split("_")[0] for x in metadata[metadata_id_column]}

    return {
        "raw_root": str(raw_root), "media_root": str(media_root),
        "media_file_count": len(audio_files) + len(media_files),
        "audio_file_count": len(audio_files),
        "video_file_count": len(video_files),
        "recording_count": len(recording_ids),
        "recording_media_match_count": len(matched_recordings),
        "unmatched_recording_ids": unmatched_recordings,
        "annotation_file_count": len(csvs), "unique_speaker_count": len(speaker_ids),
        "speaker_ids": sorted(speaker_ids), "audio_statistics": audio_stats,
        "unsupported_video_files": unsupported_video,
        "original_sampling_rates": sorted(set(sampling_rates)),
        "annotation_schemas": schemas,
        "annotation_categories": {"fp": "filled_pause", "rp": "part-word or whole-word repetition",
                                 "rv": "revision", "pw": "probably word/possibly partial word"},
        "corrupted_audio_files": corrupted, "duplicate_annotations": sorted(set(duplicate_annotations)),
        "invalid_timestamps": sorted(set(invalid_timestamps)),
        "unrecognized_annotation_labels": sorted(set(unrecognized_labels)),
        "total_annotation_segments": len(metadata),
        "verified_local_properties": {
            "metadata_columns": list(metadata.columns),
            "annotation_csv_columns": sorted(set(tuple(v) for v in schemas.values() if isinstance(v, list))),
        },
    }
