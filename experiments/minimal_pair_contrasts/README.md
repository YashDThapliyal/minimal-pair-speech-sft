# Minimal Pair Phoneme Contrast Experiment

This experiment creates controlled English minimal-pair examples where one phoneme contrast changes the word. It synthesizes each item with Piper and records the same phoneme metadata used in the Piper compatibility experiment.

It is intended as a small bridge between the Piper compatibility work and later accent or pronunciation perturbation experiments.

The main repository now focuses on the scalable batch data pipeline in `synthetic_phoneme_pipeline/`. This folder is an experiment that explores targeted phoneme contrasts, not the primary production endpoint.

## What It Does

- Defines English minimal-pair rules such as `/p/ vs /b/` with examples like `pear` / `bear`.
- Marks whether the expected contrast occurs in `initial` or `final` position.
- Generates two text conditions for each word:
  - `isolated_word`: the word alone
  - `carrier_phrase`: `I said {word} again.`
- Synthesizes each text with Piper using the existing `en_US-amy-low` model.
- Records:
  - external eSpeak IPA-style labels from `espeak-ng -q --ipa=3 -v en-us`
  - Piper internal phoneme symbols from `PiperVoice.phonemize(text)`
  - Piper internal phoneme IDs from `PiperVoice.phonemes_to_ids(...)`
  - ONNX input length derived from those Piper internal phoneme IDs
  - wav duration and validation metadata

## What It Proves

- Small word-level phoneme contrasts produce different external eSpeak IPA-style labels.
- The same text can be inspected through Piper's internal synthesis path.
- Piper internal phoneme IDs can be validated against the IDs returned during Piper synthesis.
- The generated dataset can group item-level audio/phoneme records by minimal-pair contrast.

## What It Does Not Prove Yet

- It does not simulate real accented speakers.
- It does not manually manipulate Piper internal phoneme IDs.
- It does not prove that external eSpeak IPA-style labels are identical to Piper internal phoneme symbols or IDs.
- It does not test a backend that accepts explicit IPA or phoneme input directly.

## Setup Assumptions

Run the Piper compatibility experiment first so the model exists at:

```text
../piper_compatibility/models/en_US-amy-low.onnx
../piper_compatibility/models/en_US-amy-low.onnx.json
```

The script uses the active Python environment if Piper is installed. If needed, it falls back to the virtual environment from:

```text
../piper_compatibility/.venv/
```

## Run

From the repo root:

```bash
cd experiments/minimal_pair_contrasts
python run_minimal_pair_experiment.py
```

Optional syntax check:

```bash
python -m py_compile run_minimal_pair_experiment.py
```

The main batch pipeline is run separately from the repository root:

```bash
python -m synthetic_phoneme_pipeline generate \
  --input experiments/piper_compatibility/samples.txt \
  --output-dir runs/smoke_test \
  --model experiments/piper_compatibility/models/en_US-amy-low.onnx \
  --config experiments/piper_compatibility/models/en_US-amy-low.onnx.json \
  --overwrite
```

## Outputs

- `audio/*.wav`
- `metadata/minimal_pairs.jsonl`
- `metadata/pair_groups.jsonl`
- `reports/minimal_pair_contrast_report.md`

Both item-level and pair-level metadata include `expected_contrast_location`.

## Representation Terms

- `external_espeak_ipa`: external eSpeak IPA-style label produced by the `espeak-ng` CLI.
- `piper_internal_phonemes`: eSpeak-derived Piper internal phoneme symbols returned by `PiperVoice.phonemize(text)`.
- `piper_internal_phoneme_ids`: IDs produced by `PiperVoice.phonemes_to_ids(...)`.
- ONNX input tensor: tensorized version of Piper internal phoneme IDs.

Do not interpret Piper internal phoneme symbols as raw IPA.

## Relationship To The Main Pipeline

Use this experiment when you want controlled word-level contrasts such as `/p/` vs `/b/` or `/s/` vs `/z/`.

Use the root batch pipeline when you want to generate a scalable dataset from an arbitrary line-based text file.
