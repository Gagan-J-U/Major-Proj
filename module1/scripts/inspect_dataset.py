#!/usr/bin/env python3
"""Inspect the local FluencyBank Timestamped dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_inspector import inspect_dataset


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path.cwd() / config_path
        config_path = candidate.resolve() if candidate.exists() else (ROOT / config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    report_dir = resolve(config.get("report_output_dir", "reports"))
    report_dir.mkdir(parents=True, exist_ok=True)
    result = inspect_dataset(resolve(config["raw_dataset_path"]),
                             resolve(config.get("media_dataset_path", config["raw_dataset_path"])))
    output = report_dir / "dataset_summary.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps({k: result[k] for k in ("audio_file_count", "video_file_count",
                                              "recording_count", "recording_media_match_count",
                                              "unmatched_recording_ids",
                                              "annotation_file_count", "unique_speaker_count",
                                              "corrupted_audio_files")}, indent=2))
    print(f"Inspection report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
