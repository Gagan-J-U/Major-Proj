"""Convert word-level disfluency markers into canonical event intervals."""
from __future__ import annotations


def generate_events(parsed: dict, config: dict | None = None) -> list[dict]:
    """Generate repetitions-only events from rp markers.

    fp, rv and pw are explicitly excluded from positive target events. Adjacent rp
    tokens are grouped only when separated by no more than max_gap_seconds. No
    unmarked completion words are inferred.
    """
    config = config or {}
    grouping = config.get("event_grouping", {}).get("repetition", {})
    max_gap = float(grouping.get("max_gap_seconds", 0.10))

    rows = [r for r in parsed["records"]
            if r["annotation_status"] == "valid" and r["start_time"] is not None]
    rows.sort(key=lambda r: r["start_time"])
    groups: list[list[dict]] = []
    intervening_non_rp = False
    for row in rows:
        if row["source_labels"].get("rp") != 1:
            intervening_non_rp = True
            continue
        if not groups:
            groups.append([row])
        else:
            previous = groups[-1][-1]
            previous_end = float(previous["end_time"] or previous["start_time"])
            if not intervening_non_rp and float(row["start_time"]) - previous_end <= max_gap:
                groups[-1].append(row)
            else:
                groups.append([row])
        intervening_non_rp = False

    events = []
    for index, group in enumerate(groups, 1):
        start = float(group[0]["start_time"])
        end = float(max(r["end_time"] or r["start_time"] for r in group))
        events.append({
            "event_id": f"event_{index:03d}", "start_time": round(start, 6),
            "end_time": round(end, 6), "duration": round(max(0.0, end - start), 6),
            "label": 1, "source_label": "rp", "annotation_status": "derived",
            "source_words": [r["word"] for r in group],
        })
    return events


def generate_negative_regions(parsed: dict) -> list[dict]:
    """Mark explicitly timed non-rp words as negatives for the rp-only target."""
    regions = []
    for row in parsed["records"]:
        if row["annotation_status"] != "valid" or row["start_time"] is None:
            continue
        labels = row["source_labels"]
        if labels.get("rp") != 0 or labels.get("pw") == 1 or labels.get("rv") == 1:
            continue
        if any(value == -1 for value in labels.values()):
            continue
        regions.append({
            "start_time": row["start_time"], "end_time": row["end_time"],
            "source_word": row["word"], "source_labels": labels,
            "annotation_status": "negative",
        })
    return regions


def generate_unknown_regions(parsed: dict, duration: float | None = None) -> list[dict]:
    """Mark ambiguous annotations and invalid label flags for loss masking."""
    regions = []
    covered = []
    for row in parsed["records"]:
        if row["annotation_status"] != "valid" or row["start_time"] is None:
            continue
        start, end = float(row["start_time"]), float(row["end_time"])
        covered.append((start, end))
        source = row["source_labels"]
        ambiguous = [name for name in ("pw", "rv") if source.get(name) == 1]
        ambiguous.extend(f"{name}_invalid" for name, value in source.items() if value == -1)
        if ambiguous:
            regions.append({"start_time": start, "end_time": end,
                            "source_labels": ambiguous, "annotation_status": "unknown"})
    if duration is not None:
        cursor = 0.0
        for start, end in sorted(covered):
            start = max(0.0, min(start, duration))
            end = max(0.0, min(end, duration))
            if start > cursor:
                regions.append({
                    "start_time": cursor, "end_time": start,
                    "source_labels": ["unannotated_gap"], "annotation_status": "unknown",
                })
            cursor = max(cursor, end)
        if cursor < duration:
            regions.append({
                "start_time": cursor, "end_time": duration,
                "source_labels": ["unannotated_gap"], "annotation_status": "unknown",
            })
    return regions
