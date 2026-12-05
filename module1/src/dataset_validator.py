"""Critical and warning dataset validation checks."""
from __future__ import annotations

import math
import json
from pathlib import Path
import pandas as pd
import soundfile as sf


def validate_dataset(manifest_path: str | Path, audio_root: str | Path | None = None) -> dict:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return {"status": "failed", "passed": [], "warnings": [], "failures": ["manifest missing"]}
    records = pd.read_csv(manifest_path).to_dict("records")
    passed, warnings, failures = [], [], []
    alignment_unverified = False
    source_boundary_adjusted = False

    audio_ids = [r["audio_id"] for r in records]
    if len(audio_ids) == len(set(audio_ids)):
        passed.append("duplicate audio identifiers")
    else:
        failures.append("duplicate audio identifiers")

    split_by_speaker = {}
    split_by_recording = {}
    speaker_by_recording = {}
    for r in records:
        speaker, split = str(r["speaker_id"]), str(r["assigned_split"])
        if speaker in split_by_speaker and split_by_speaker[speaker] != split:
            failures.append(f"speaker leakage: {speaker}")
        split_by_speaker[speaker] = split
        recording_id = r.get("recording_id")
        if pd.notna(recording_id) and str(recording_id).strip():
            recording_id = str(recording_id)
            if recording_id in split_by_recording and split_by_recording[recording_id] != split:
                failures.append(f"recording leakage: {recording_id}")
            split_by_recording[recording_id] = split
            if recording_id in speaker_by_recording and speaker_by_recording[recording_id] != speaker:
                failures.append(f"recording has inconsistent speaker IDs: {recording_id}")
            speaker_by_recording[recording_id] = speaker
            if str(r["audio_id"]).rsplit("_", 1)[0] != recording_id:
                failures.append(f"sample/recording ID mismatch: {r['audio_id']}")
    if records and not split_by_recording:
        warnings.append("recording leakage cannot be verified: recording_id is unavailable")
    passed.append("speaker split consistency") if not failures else None

    for r in records:
        duration = pd.to_numeric(r.get("duration"), errors="coerce")
        if pd.notna(duration) and (not math.isfinite(float(duration)) or duration < 0):
            failures.append(f"negative duration: {r['audio_id']}")
        if r.get("audio_status") != "prepared" or pd.isna(duration):
            failures.append(f"audio is not prepared or duration is unknown: {r['audio_id']}")
        audio_path_value = r.get("audio_file_path")
        if audio_root is not None:
            if pd.isna(audio_path_value) or not str(audio_path_value).strip():
                failures.append(f"audio path missing: {r['audio_id']}")
            else:
                path = Path(str(audio_path_value))
                if not path.is_absolute():
                    path = Path(audio_root) / path
                if not path.is_file():
                    failures.append(f"processed audio not found: {r['audio_id']}")
                else:
                    try:
                        info = sf.info(path)
                        if info.samplerate != 16000:
                            failures.append(f"audio is not 16 kHz: {r['audio_id']}")
                        if info.channels != 1:
                            failures.append(f"audio is not mono: {r['audio_id']}")
                        if pd.notna(duration) and abs(info.duration - float(duration)) > 1 / 16000:
                            failures.append(f"audio duration differs from manifest: {r['audio_id']}")
                    except (RuntimeError, OSError) as exc:
                        failures.append(f"audio is unreadable: {r['audio_id']}: {exc}")
        if int(r["number_of_events"]) < 0:
            failures.append(f"invalid event count: {r['audio_id']}")
        annotation_path = r.get("annotation_file_path")
        if pd.notna(annotation_path) and str(annotation_path).strip():
            path = Path(str(annotation_path))
            if not path.is_file():
                failures.append(f"annotation file missing: {r['audio_id']}")
            else:
                try:
                    annotation = json.loads(path.read_text())
                    alignment_status = str(annotation.get("alignment_status", ""))
                    if not alignment_status.startswith("verified"):
                        alignment_unverified = True
                    offset = float(annotation.get("recording_offset_seconds", 0.0))
                    if not math.isfinite(offset) or offset < 0:
                        failures.append(f"invalid recording offset: {r['audio_id']}")
                    for field in ("events", "negative_intervals", "unknown_regions"):
                        for interval in annotation.get(field, []):
                            start, end = float(interval["start_time"]), float(interval["end_time"])
                            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                                failures.append(f"invalid {field} interval: {r['audio_id']}")
                            if pd.notna(duration) and end > float(duration) + 1 / 16000:
                                failures.append(f"{field} interval exceeds audio duration: {r['audio_id']}")
                            if field == "events":
                                absolute_start = interval.get("absolute_start_time")
                                absolute_end = interval.get("absolute_end_time")
                                if (absolute_start is None or absolute_end is None
                                        or abs(float(absolute_start) - (offset + start)) > 1e-6
                                        or abs(float(absolute_end) - (offset + end)) > 1e-6):
                                    failures.append(f"absolute event time mismatch: {r['audio_id']}")
                    if alignment_status == "verified_source_end_clamped":
                        source_boundary_adjusted = True
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failures.append(f"invalid annotation file: {r['audio_id']}: {exc}")
    if alignment_unverified:
        warnings.append("one or more annotation-to-recording alignments are unverified")
    if source_boundary_adjusted:
        warnings.append("one or more segment or annotation ends exceeded source duration and were clipped")
    status = "failed" if failures else ("blocked" if alignment_unverified else "passed")
    return {"status": status, "passed": passed, "warnings": warnings, "failures": failures}
