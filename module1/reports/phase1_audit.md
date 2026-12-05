# Module 1 Phase 1 Audit

## Scope and evidence

This audit covers FluencyBank Timestamped annotations, both local `Voices-AWS`
media folders, the preparation pipeline, processed audio, manifests, tests, and
generated reports. No media or metadata was uploaded or altered.

- There are 3,430 annotation CSVs and metadata rows, with 37 recording prefixes.
- Metadata uses `id` values in `recording-prefix_segment-index` form. The
  numeric suffix identifies a segment, not a repetition-event count.
- All 3,420 nonempty `verbatim` fields match their segment CSV text after
  case/spacing/punctuation normalization. Ten `verbatim` fields are missing and
  are counted as unchecked, not treated as matches.
- All metadata start/end bounds are numeric, nonnegative, and increasing.
- `Voices-AWS/interview` contains 57 video files; 36 of the 37 annotation
  prefixes match a video stem.
- `Voices-AWS/reading` contains 45 video files; 24 prefixes match there.
  `24fa` has no matching file in either folder. Reading videos are not
  substituted for interview recordings.

## Mapping and boundary findings

For the 36 included prefixes, matching recording names, transcript text where
available, and segment-bound comparisons support the metadata-to-interview
mapping and use of `segstart` as the recording offset. These checks do not
replace human listening review.

- `35ma_022` has a metadata `segend` beyond the interview duration, while its
  annotated words end within the source. Its clip is limited to the source end
  and the correction is recorded.
- `44m_185`, `54f_082`, and `64m_034` have annotated word ends beyond their
  metadata segment ends, but within their interview recordings. Their clips
  include the annotated words.
- `503_057` has a word end 0.01 seconds beyond source audio. The clip ends at
  available audio; that boundary word is masked unknown, with original end and
  overrun retained.
- No mismatch was found among the 3,420 available transcript comparisons.

## Phase 1 outputs

- The prepared manifest has 3,337 segments from 36 recordings. All have
  verified audio alignment and 16-kHz mono WAVs, totaling 18,666.76 seconds.
- The 93 `24fa` segments are explicitly recorded in
  `data/processed/manifests/excluded_segments.csv`; they do not occur in the
  prepared manifest, splits, annotation outputs, or audio outputs.
- Speaker/recording splits are disjoint: train 25, validation 5, and test 6
  speakers/recordings.
- The included annotations contain 2,706 `rp` events across 1,309 segments.
  Valid timed non-`rp` words are negative only for this repetition-only task;
  `rv`, `pw`, invalid flags, unannotated gaps, and boundary-truncated words are
  unknown. Blocks and prolongations are not inferred.
- Dataset statistics and six figures were generated, including an event
  duration histogram, audio duration distribution, split/speaker summaries,
  label-duration totals, and a ground-truth waveform example.
- All 16 Module 1 tests pass.

## Validation and limitations

The strict validator reports `passed` with no failures. It retains a warning
that one source/annotation end was clipped; the affected word is masked unknown.
All 3,337 included audio files passed sample-rate, channel, duration, path, and
annotation-bound checks. No split leakage was found.

This completion is for the configured 36-recording scope only. The raw
annotations remain intact; `24fa` is excluded because its media is missing in
both local folders. If a later phase requires all 3,430 annotation segments,
provide the `24fa` interview recording and rerun preparation.

No human listening or clinical annotation review was performed. Ten metadata
rows have no `verbatim` text and therefore could not receive the transcript
cross-check. `fp` is not treated as a stuttering target.
