# Module 1 — Phase 1 Dataset Preparation

This package prepares FluencyBank Timestamped data for future encoder benchmarking. It does not train models or extract encoder embeddings.

## Dataset access

Use the FluencyBank portal: https://fluency.talkbank.org/. Access may require registration or a data-use agreement. Place the dataset locally without rewriting restricted or private files:

```text
data/raw/fluencybank_timestamped/
  annotations/csvs/*.csv
  annotations/metadata.csv
Voices-AWS/interview/<recording-prefix>.mp4
```

The current workspace contains segment annotations and `metadata.csv` under `data/raw/fluencybank_timestamped/annotations/`. The mapping was checked against local interview media: all 3,420 nonempty `verbatim` entries match their segment CSV words; 10 metadata entries have no `verbatim` text. Segment bounds generally track the interview video durations for matched recording prefixes. One recording (`24fa`) is missing in both media folders; its 93 annotation segments are excluded from the prepared dataset and listed in `excluded_segments.csv`.

The local media is under `Voices-AWS/interview/` and `Voices-AWS/reading/`. The `id` pattern is `recording-prefix_segment-index`; its numeric suffix identifies the segment, not a stuttering-event count. 36 of 37 prefixes match interview video filenames; 24 prefixes also occur in `reading`, but `24fa` is absent from both. Segment `segstart`/`segend` values generally fit the interview timelines except for documented boundary cases. Phase 1 uses interview recordings only; reading recordings are not substituted. The excluded prefix is set in `config.yaml`.

## Annotation semantics actually used

- `rp`: repetition marker; the only positive `1` target initially derived as an event.
- `fp`: filled pause; excluded from positive events.
- `rv`: revision; excluded and preserved as unknown.
- `pw`: partial/uncertain word; excluded and preserved as unknown.
- Invalid annotation flag values are masked as unknown rather than treated as fluent.
- Valid non-`rp` word intervals are negative only for the repetition-only target. Ambiguous words and gaps outside timed words are masked as unknown.
- Invalid timestamps are reported and excluded, never silently corrected.
- Adjacent `rp` rows are grouped only when gap ≤ configured threshold. Event end is the final marked token end; no unmarked completion word is inferred.
- If an annotation end extends through the recording end by no more than one 20-ms frame, the clip is limited to available audio and that boundary word is masked as unknown; the original end and overrun remain recorded.

This is supported-event repetition detection, not comprehensive clinical stuttering detection. Blocks and prolongations are not fabricated.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r module1/requirements.txt
```

Run from the repository root:

```bash
python module1/scripts/inspect_dataset.py --config module1/config.yaml
python module1/scripts/prepare_dataset.py --config module1/config.yaml
python module1/scripts/validate_dataset.py --config module1/config.yaml
python module1/scripts/generate_report.py --config module1/config.yaml
pytest module1/tests -v
```

Video audio is extracted once per included interview with FFmpeg (provided by `imageio-ffmpeg`) and segment WAVs are sliced using the metadata recording offset. Configured exclusions are omitted from training manifests and recorded separately. Validation fails if any included audio is absent or unreadable; small source-boundary corrections are surfaced as warnings and masked where needed.

The scripts resolve relative paths against `module1/`.

## Outputs

- `data/processed/annotations/*.json`: canonical event JSON
- `data/processed/audio/*.wav`: 16 kHz mono processed audio, if authorized audio is available
- `data/processed/manifests/dataset_manifest.csv`
- `data/processed/manifests/excluded_segments.csv`
- `data/processed/splits/{train,validation,test}.{csv,jsonl}`
- `reports/dataset_summary.json`
- `reports/dataset_report.md`
- `reports/validation_summary.json`

Raw audio and private participant metadata must not be committed to Git.

## Phase 2: pretrained encoder benchmark

Phase 2 uses only the prepared 36-recording FluencyBank scope and leaves the test
split untouched during encoder selection and tuning.

```bash
source .venv/bin/activate
python module1/scripts/phase2_environment.py

python module1/scripts/phase2_extract.py --encoder wavlm --smoke --limit 8
python module1/scripts/phase2_extract.py --encoder wav2vec2 --smoke --limit 8
python module1/scripts/phase2_extract.py --encoder whisper --smoke --limit 8

python module1/scripts/phase2_extract.py --encoder wavlm
python module1/scripts/phase2_extract.py --encoder wav2vec2
python module1/scripts/phase2_extract.py --encoder whisper

python module1/scripts/phase2_train.py --encoder wavlm --smoke --epochs 2
python module1/scripts/phase2_train.py --encoder wav2vec2 --smoke --epochs 2
python module1/scripts/phase2_train.py --encoder whisper --smoke --epochs 2

python module1/scripts/phase2_train.py --encoder wavlm
python module1/scripts/phase2_train.py --encoder wav2vec2
python module1/scripts/phase2_train.py --encoder whisper
pytest module1/tests -v
```

Cached features are written under `module1/data/processed/features/<encoder>/`.
Best model checkpoints are written under `module1/checkpoints/<encoder>/`.
Use `--device cuda` only when CUDA is available; CPU execution is supported.
