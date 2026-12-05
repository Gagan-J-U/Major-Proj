import sys
from pathlib import Path
import pandas as pd
import pytest
import soundfile as sf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio_preprocessor import preprocess_audio, slice_audio_segment
from src.annotation_parser import parse_annotation_file, parse_metadata
from src.event_generator import (
    generate_events,
    generate_negative_regions,
    generate_unknown_regions,
)
from src.frame_label_generator import generate_frame_labels, map_event_intervals_to_feature_frames
from src.dataset_splitter import split_speakers, detect_split_leakage
from src.dataset_validator import validate_dataset
from scripts.prepare_dataset import prepare_annotation_document


def test_audio_resampling(tmp_path):
    sr = 8000
    sf.write(tmp_path / "in.wav", np.ones((8000, 2), dtype=np.float32), sr)
    result = preprocess_audio(tmp_path / "in.wav", tmp_path / "out.wav", 16000)
    assert result["status"] == "ok"
    assert result["processed_channels"] == 1
    assert result["processed_sampling_rate"] == 16000
    assert abs(result["processed_duration"] - 1.0) < 0.001


def test_audio_segment_slicing_preserves_requested_time_range(tmp_path):
    sr = 16000
    data = np.linspace(-0.5, 0.5, sr * 2, dtype=np.float32)
    sf.write(tmp_path / "source.wav", data, sr)
    result = slice_audio_segment(tmp_path / "source.wav", tmp_path / "segment.wav",
                                 0.25, 0.75, sr, peak=0)
    assert result["status"] == "ok"
    assert result["processed_channels"] == 1
    assert abs(result["processed_duration"] - 0.5) <= 1 / sr


def test_metadata_parser_accepts_published_id_column(tmp_path):
    path = tmp_path / "metadata.csv"
    pd.DataFrame({"id": ["24fa_001"], "segstart": [20.25], "segend": [26.15],
                  "verbatim": ["up until last year"], "intended": ["up until last year"]}
                 ).to_csv(path, index=False)
    metadata = parse_metadata(path)
    assert metadata.iloc[0]["segid"] == "24fa_001"


def test_annotation_parsing_and_invalid_timestamp(tmp_path):
    p = tmp_path / "24fa_000.csv"
    pd.DataFrame({"segid": ["24fa_000", "24fa_000"], "wordstart": [0.1, -1],
                  "wordend": [0.3, 0.2], "word": ["a", "bad"],
                  "fp": [0, 0], "rp": [1, 0], "rv": [0, 0], "pw": [0, 0]}).to_csv(p, index=False)
    parsed = parse_annotation_file(p)
    assert len(parsed["records"]) == 2
    assert parsed["invalid_records"]


def test_annotation_parser_rejects_mixed_segment_ids_and_invalid_labels(tmp_path):
    p = tmp_path / "24fa_000.csv"
    pd.DataFrame({"segid": ["24fa_000", "24fa_001"], "wordstart": [0.1, 0.4],
                  "wordend": [0.3, 0.6], "word": ["a", "b"],
                  "fp": [0, 0], "rp": [1, 2], "rv": [0, 0], "pw": [0, 0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Multiple segment identifiers"):
        parse_annotation_file(p)

    pd.DataFrame({"segid": ["24fa_000"], "wordstart": [0.1], "wordend": [0.3],
                  "word": ["a"], "fp": [0], "rp": [2], "rv": [0], "pw": [0]}).to_csv(p, index=False)
    parsed = parse_annotation_file(p)
    assert parsed["records"][0]["source_labels"]["rp"] == -1
    assert parsed["invalid_labels"]
    assert generate_unknown_regions(parsed)[0]["source_labels"] == ["rp_invalid"]


def test_repetition_event_and_grouping(tmp_path):
    p = tmp_path / "24fa_000.csv"
    pd.DataFrame({"segid": ["24fa_000"] * 3, "wordstart": [1.0, 1.2, 2.0],
                  "wordend": [1.1, 1.3, 2.1], "word": ["co", "co", "good"],
                  "fp": [0, 0, 0], "rp": [1, 1, 0], "rv": [0, 0, 0], "pw": [0, 0, 0]}).to_csv(p, index=False)
    parsed = parse_annotation_file(p)
    events = generate_events(parsed, {"event_grouping": {"repetition": {"max_gap_seconds": 0.1}}})
    assert len(events) == 1
    assert events[0]["start_time"] == 1.0
    assert events[0]["source_label"] == "rp"


def test_repetition_group_does_not_bridge_a_non_rp_word(tmp_path):
    p = tmp_path / "24fa_000.csv"
    pd.DataFrame({"segid": ["24fa_000"] * 3, "wordstart": [1.0, 1.12, 1.15],
                  "wordend": [1.1, 1.14, 1.25], "word": ["co", "ordinary", "co"],
                  "fp": [0, 0, 0], "rp": [1, 0, 1], "rv": [0, 0, 0],
                  "pw": [0, 0, 0]}).to_csv(p, index=False)
    parsed = parse_annotation_file(p)
    events = generate_events(parsed, {"event_grouping": {"repetition": {"max_gap_seconds": 0.1}}})
    assert len(events) == 2


def test_frame_labels_empty_short_and_unknown():
    labels = generate_frame_labels(0.05, [{"start_time": 0.01, "end_time": 0.015}], 0.02,
                                   "minimum_overlap", 0.005)
    assert len(labels) == 3
    assert labels.sum() >= 0
    unknown = generate_frame_labels(0.05, [], 0.02, "minimum_overlap", 0.005,
                                    unknown_intervals=[{"start_time": 0.0, "end_time": 0.02}])
    assert unknown[0] == -1


def test_feature_frame_alignment_and_pad_mask():
    events = [{"start_time": 0.20, "end_time": 0.40}]
    starts = np.array([0.0, 0.2, 0.4])
    ends = np.array([0.2, 0.4, 0.6])
    labels = map_event_intervals_to_feature_frames(events, starts, ends, "minimum_overlap", 0.05)
    assert len(labels) == 3 and labels[1] == 1
    masked = generate_frame_labels(0.06, [], 0.02, pad_mask=np.array([False, True, False]))
    assert masked[1] == -1


def test_speaker_split_and_leakage():
    speakers = ["24fa", "24mb", "25m", "26f", "27ma", "28m", "29ma"]
    assignment = split_speakers(speakers, {"train": 0.7, "validation": 0.15, "test": 0.15}, 42)
    assert set(assignment.values()) <= {"train", "validation", "test"}
    records = [{"speaker_id": s, "assigned_split": split} for s, split in assignment.items()]
    assert detect_split_leakage(records) == []


def test_unknown_region_generation(tmp_path):
    p = tmp_path / "24fa_000.csv"
    pd.DataFrame({"segid": ["24fa_000", "24fa_000"], "wordstart": [0.1, 0.5],
                  "wordend": [0.3, 0.6], "word": ["um", "x"],
                  "fp": [0, 0], "rp": [0, 0], "rv": [0, 1], "pw": [1, 0]}).to_csv(p, index=False)
    unknown = generate_unknown_regions(parse_annotation_file(p))
    assert len(unknown) == 2


def test_frame_labels_use_only_explicit_negative_and_positive_coverage():
    labels = generate_frame_labels(
        0.06,
        [{"start_time": 0.02, "end_time": 0.04}],
        frame_interval=0.02,
        minimum_overlap=0.01,
        unknown_intervals=[(0.04, 0.06)],
        negative_intervals=[(0.0, 0.02)],
    )
    assert labels.tolist() == [0, 1, -1]


def test_negative_regions_exclude_ambiguous_and_positive_words(tmp_path):
    path = tmp_path / "24fa_000.csv"
    pd.DataFrame({
        "segid": ["24fa_000"] * 3, "wordstart": [0.0, 0.2, 0.4],
        "wordend": [0.1, 0.3, 0.5], "word": ["plain", "repeat", "uncertain"],
        "fp": [0, 0, 0], "rp": [0, 1, 0], "rv": [0, 0, 0], "pw": [0, 0, 1],
    }).to_csv(path, index=False)
    parsed = parse_annotation_file(path)
    negatives = generate_negative_regions(parsed)
    assert [region["source_word"] for region in negatives] == ["plain"]


def test_source_end_truncation_clips_event_and_masks_boundary_word(tmp_path):
    path = tmp_path / "24fa_000.csv"
    pd.DataFrame({
        "segid": ["24fa_000"], "wordstart": [0.9], "wordend": [1.01],
        "word": ["co"], "fp": [0], "rp": [1], "rv": [0], "pw": [0],
    }).to_csv(path, index=False)
    parsed = parse_annotation_file(path)
    document, manifest_row = prepare_annotation_document(
        {"parsed": parsed, "audio_id": "24fa_000", "recording_id": "24fa",
         "segment_start": 10.0, "segment_end": 11.0, "config": {},
         "target_sr": 16000, "annotation_source": str(path),
         "source_media_path": "source.mp4", "transcript_match": True,
         "assigned_split": "train", "source_end_overrun_seconds": 0.01},
        audio_path="segment.wav", audio_duration=1.0, source_duration=11.0,
        actual_segment_end=11.0, audio_status="prepared",
        alignment_status="verified_source_end_clamped",
    )
    assert document["events"][0]["end_time"] == 1.0
    assert document["events"][0]["source_end_time"] == 1.01
    assert any("source_boundary_truncation" in region["source_labels"]
               for region in document["unknown_regions"])
    assert manifest_row["source_boundary_truncated_word_count"] == 1


def test_validator_does_not_pass_when_audio_is_missing(tmp_path):
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([{"audio_id": "24fa_000", "speaker_id": "24fa", "recording_id": "",
                   "audio_file_path": "", "annotation_file_path": "", "duration": np.nan,
                   "number_of_events": 0, "assigned_split": "train", "audio_status": "missing_audio"}]
                 ).to_csv(manifest, index=False)
    result = validate_dataset(manifest, tmp_path / "audio")
    assert result["status"] == "failed"
    assert any("audio is not prepared" in failure for failure in result["failures"])


def test_validator_distinguishes_clipped_metadata_end_from_unverified_alignment(tmp_path):
    annotation = tmp_path / "24fa_000.json"
    annotation.write_text('{"alignment_status":"verified_source_end_clamped",'
                          '"recording_offset_seconds":0,"events":[],"negative_intervals":[],'
                          '"unknown_regions":[]}')
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([{"audio_id": "24fa_000", "speaker_id": "24fa", "recording_id": "24fa",
                   "audio_file_path": "", "annotation_file_path": str(annotation), "duration": 1.0,
                   "number_of_events": 0, "assigned_split": "train", "audio_status": "prepared"}]
                 ).to_csv(manifest, index=False)
    result = validate_dataset(manifest)
    assert result["status"] == "passed"
    assert any("segment or annotation ends exceeded" in warning for warning in result["warnings"])
    assert not any("alignments are unverified" in warning for warning in result["warnings"])
