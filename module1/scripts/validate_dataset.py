#!/usr/bin/env python3
"""Validate prepared manifests and emit a machine-readable summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_validator import validate_dataset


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
    processed = resolve(config["processed_dataset_path"])
    manifest = processed / "manifests" / "dataset_manifest.csv"
    result = validate_dataset(manifest, processed / "audio")
    report_dir = resolve(config["report_output_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "validation_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Validation report: {report_dir / 'validation_summary.json'}")
    return 1 if result["status"] in {"failed", "blocked"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
