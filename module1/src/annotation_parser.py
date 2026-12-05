"""FluencyBank Timestamped word-level CSV parsing and validation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = {"segid", "wordstart", "wordend", "word", "fp", "rp", "rv", "pw"}


def parse_annotation_file(path: str | Path) -> dict:
    path = Path(path)
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing required annotation columns in {path}: {sorted(missing)}")
    if df["segid"].isna().any():
        raise ValueError(f"Missing segment identifier in {path}")
    segment_ids = df["segid"].dropna().astype(str).unique()
    if len(segment_ids) > 1:
        raise ValueError(f"Multiple segment identifiers in {path}: {segment_ids.tolist()}")
    audio_id = segment_ids[0] if len(segment_ids) else path.stem
    if audio_id != path.stem:
        raise ValueError(f"Segment identifier {audio_id!r} does not match filename {path.stem!r}")

    records = []
    invalid = []
    invalid_labels = []
    for row_idx, row in df.iterrows():
        start = pd.to_numeric(row.get("wordstart"), errors="coerce")
        end = pd.to_numeric(row.get("wordend"), errors="coerce")
        status = "valid"
        if pd.isna(start) or pd.isna(end) or start < 0 or end <= start:
            status = "invalid_timestamp"
            invalid.append({"row": int(row_idx), "start": None if pd.isna(start) else float(start),
                            "end": None if pd.isna(end) else float(end), "word": str(row.get("word", ""))})
        labels = {}
        for name in ("fp", "rp", "rv", "pw"):
            value = pd.to_numeric(row[name], errors="coerce")
            if pd.isna(value) or value not in (0, 1):
                labels[name] = -1
                invalid_labels.append({"row": int(row_idx), "label": name, "value": str(row[name])})
            else:
                labels[name] = int(value)
        records.append({
            "audio_id": str(row["segid"]), "speaker_id": str(row["segid"]).split("_")[0],
            "word": str(row["word"]), "start_time": float(start) if pd.notna(start) else None,
            "end_time": float(end) if pd.notna(end) else None,
            "source_labels": labels, "annotation_status": status,
            "source_file": str(path), "source_row": int(row_idx),
        })
    return {"audio_id": audio_id, "speaker_id": audio_id.split("_")[0],
            "records": records, "invalid_records": invalid, "invalid_labels": invalid_labels,
            "columns": list(df.columns)}


def parse_metadata(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "segid" not in df and "id" in df:
        df = df.rename(columns={"id": "segid"})
    required = {"segid", "segstart", "segend", "verbatim", "intended"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    return df
