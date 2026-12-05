# Module 1 Phase 1 Completion Gate

## Result

**PHASE 1 COMPLETE FOR THE CONFIGURED 36-RECORDING SCOPE.**

Per the user's instruction, recording `24fa` is excluded because its media is
absent from both `Voices-AWS/interview` and `Voices-AWS/reading`. Its 93
annotation segments are listed in `data/processed/manifests/excluded_segments.csv`
and do not appear in the training manifest or splits. The raw annotations are
preserved. The prepared dataset therefore contains 3,337 of the 3,430 source
annotation segments.

## Requirement checklist

| Requirement | Status | Evidence |
|---|---|---|
| FluencyBank-only scope | PASS | Preparation and reports use only FluencyBank Timestamped annotations and mapped interview media. |
| Both media folders checked | PASS | Interview: 57 files, 36 matching prefixes; reading: 45 files, 24 matching prefixes; `24fa` is in neither. |
| Segment-to-recording mapping | PASS | Prefixes, 3,420 nonempty transcript checks, and interview timelines support all 36 included recording mappings. Ten rows lack `verbatim` text and are explicitly counted as unchecked. |
| Missing source handling | PASS | `24fa` and its 93 annotation segments are deliberately excluded and recorded separately, not silently dropped or given fabricated audio. |
| Audio extraction and preparation | PASS | 3,337 aligned clips were extracted from interview videos as mono 16-kHz WAVs; total prepared duration is 18,666.76 seconds. |
| Canonical repetition events | PASS | 2,706 `rp` events across 1,309 included segments; event and absolute recording timestamps are in the canonical JSONs. |
| Negative and unknown supervision | PASS | Valid timed non-`rp` words are negative for this task; `rv`, `pw`, invalid flags, gaps, and boundary-truncated words are masked unknown. |
| Speaker-independent splits | PASS | No speaker or recording leakage; train 2,269 segments/25 speakers, validation 477/5, test 591/6. |
| Audio and annotation validation | PASS WITH WARNING | Validator status is `passed`, with no failures. A 0.01-second source-end overrun was clipped and masked unknown; other boundary adjustments are recorded. |
| Dataset statistics and plots | PASS | Summary/report generated with measured durations, event statistics, split breakdown, and six figures including a ground-truth waveform. |
| Unit tests | PASS | All 16 Module 1 tests pass. |

## Phase 2 gate

The prepared 36-recording scope is ready for downstream Phase 2 work. Any
results must state that `24fa` (93 annotation segments) was excluded. If Phase 2
requires all 3,430 source segments, the `24fa` interview media must first be
provided and preparation rerun.

No human listening or clinical re-annotation was performed. Ten metadata rows
have no transcript text for an independent text comparison. See
`phase1_audit.md` and `dataset_report.md` for detailed evidence and limitations.
