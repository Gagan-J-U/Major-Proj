#!/usr/bin/env python3
"""Extract and cache frozen pretrained encoder features for Module 1."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2_encoders import create_encoder
from src.phase2_features import extract_feature_record


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        candidate = Path.cwd() / path
        path = candidate.resolve() if candidate.exists() else (ROOT / path).resolve()
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--encoder", choices=["wavlm", "wav2vec2", "whisper"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--storage-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    module_root = config_path.parent
    manifest = pd.read_csv(module_root / "data/processed/manifests/dataset_manifest.csv")
    if args.smoke:
        manifest = manifest[manifest["assigned_split"] == "train"].head(args.limit)
    manifest = manifest.sort_values(["assigned_split", "speaker_id", "audio_id"])

    encoder = create_encoder(args.encoder, device=args.device, revision=args.revision)
    cache_root = module_root / "data/processed/features" / args.encoder
    cache_root.mkdir(parents=True, exist_ok=True)

    timings = []
    cached_count = 0
    failures = []
    for row in tqdm(manifest.to_dict("records"), desc=f"Extracting {args.encoder}"):
        annotation_path = Path(row["annotation_file_path"])
        if not annotation_path.is_absolute():
            annotation_path = module_root / "data/processed/annotations" / annotation_path.name
        output_path = cache_root / f"{row['audio_id']}.npz"
        started = time.perf_counter()
        try:
            annotation = json.loads(annotation_path.read_text())
            record, cached = extract_feature_record(
                row, annotation, encoder, output_path, args.storage_dtype
            )
            elapsed = time.perf_counter() - started
            timings.append(elapsed)
            cached_count += int(cached)
        except Exception as exc:
            failures.append({"audio_id": row["audio_id"], "error": str(exc)})

    report = {
        "encoder": args.encoder,
        "checkpoint": encoder.model_id,
        "revision": encoder.revision,
        "checkpoint_revision": encoder.checkpoint_revision,
        "device": args.device,
        "storage_dtype": args.storage_dtype,
        "mode": "smoke" if args.smoke else "full",
        "sample_count": len(manifest),
        "processed_count": len(manifest) - len(failures),
        "cache_hits": cached_count,
        "failures": failures,
        "feature_storage_bytes": sum(
            path.stat().st_size for path in cache_root.glob("*.npz")
        ),
        "timings_seconds": timings,
        "parameter_count": encoder.parameter_count(),
    }
    report_path = cache_root / ("smoke_report.json" if args.smoke else "extraction_report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
