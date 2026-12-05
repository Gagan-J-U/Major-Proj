# FluencyBank Timestamped — Phase 1 Dataset Report

## Status: COMPLETE

Statistics below are calculated from the prepared manifest and event JSONs.
Audio duration includes prepared segment WAVs only.

## Summary
- status: `complete`
- segment_count: `3337`
- input_annotation_segment_count: `3430`
- excluded_annotation_segment_count: `93`
- excluded_recording_ids: `['24fa']`
- speaker_count: `36`
- recording_count: `36`
- missing_source_recording_ids: `[]`
- matched_source_recording_count: `36`
- prepared_audio_count: `3337`
- missing_or_failed_audio_count: `0`
- verified_alignment_count: `3337`
- transcript_match_count: `3420`
- transcript_unchecked_count: `10`
- boundary_adjustment_count: `4`
- source_boundary_truncated_segment_count: `1`
- source_boundary_truncated_word_count: `1`
- maximum_source_end_overrun_seconds: `0.01`
- prepared_audio_duration_seconds: `18666.7599375`
- segments_with_target_events: `1309`
- segments_without_target_events: `2028`
- annotated_repetition_events: `{'count': 2706, 'mean_seconds': 0.4533702882483371, 'median_seconds': 0.33, 'min_seconds': 0.01, 'max_seconds': 5.88}`
- positive_duration_seconds: `1226.4299999999998`
- negative_duration_seconds: `11661.89`
- unknown_duration_seconds: `6471.4699375`
- unknown_region_count: `23062`

## Split statistics
- **train**: {'segments': 2269, 'speakers': 25, 'recordings': 25, 'prepared_audio_duration_seconds': 13262.880000000001, 'annotated_repetition_events': 1838}
- **validation**: {'segments': 477, 'speakers': 5, 'recordings': 5, 'prepared_audio_duration_seconds': 2815.1900000000005, 'annotated_repetition_events': 308}
- **test**: {'segments': 591, 'speakers': 6, 'recordings': 6, 'prepared_audio_duration_seconds': 2588.6899375000003, 'annotated_repetition_events': 560}

## Annotation policy and limitations
- Positive target events are derived only from `rp` repetition markers.
- Valid timed non-`rp` words are negative for this repetition-only task.
- `rv`, `pw`, invalid label values, and audio gaps outside timed words are masked as unknown.
- `fp` is not a positive stuttering label; blocks and prolongations are not inferred.
- Segment-relative times are preserved; absolute event times add the verified `segstart` offset.
- Source-boundary corrections are recorded in the prepared manifest; configured exclusions are recorded separately.
- Excluded source recording(s): 24fa (93 annotation segments), per the configured inclusion scope.

## Figures
- `/home/gagan/dev/major_proj/module1/reports/figures/event_duration_histogram.png`
- `/home/gagan/dev/major_proj/module1/reports/figures/audio_duration_distribution.png`
- `/home/gagan/dev/major_proj/module1/reports/figures/split_segment_counts.png`
- `/home/gagan/dev/major_proj/module1/reports/figures/labelled_duration_distribution.png`
- `/home/gagan/dev/major_proj/module1/reports/figures/speaker_event_distribution.png`
- `/home/gagan/dev/major_proj/module1/reports/figures/waveform_ground_truth_24fb_000.png`
