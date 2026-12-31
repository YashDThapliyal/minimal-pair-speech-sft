# Piper Compatibility Experiment

This experiment checks whether Piper can serve as an English-first backend for a phoneme-supervised synthetic speech data pipeline.

The main repository now has a reusable batch CLI at `python -m synthetic_phoneme_pipeline generate`. This folder remains as the original compatibility experiment and meeting demo that proved the Piper path works.

The goal is to generate paired records containing:

- Original English text
- eSpeak IPA-style phoneme labels for that text
- Piper-generated audio
- Piper model/config metadata
- Basic wav validation metadata

This milestone records both readable eSpeak IPA-style labels and Piper's internal phoneme symbols/IDs.

## Setup on macOS

From the repo root:

```bash
cd experiments/piper_compatibility
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c constraints.txt
brew install espeak-ng
mkdir -p models
curl -L -o models/en_US-amy-low.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx
curl -L -o models/en_US-amy-low.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx.json
python inspect_piper_config.py
python run_piper_experiment.py
afplay audio/sample_0000.wav
```

From the repository root, the main batch pipeline can be run with:

```bash
python -m synthetic_phoneme_pipeline generate \
  --input experiments/piper_compatibility/samples.txt \
  --output-dir runs/smoke_test \
  --model experiments/piper_compatibility/models/en_US-amy-low.onnx \
  --config experiments/piper_compatibility/models/en_US-amy-low.onnx.json \
  --overwrite
```

## Files

- `samples.txt`: Input English sentences.
- `inspect_piper_config.py`: Prints useful metadata from the Piper voice config.
- `inspect_piper_internal_phonemes.py`: Prints Piper's internal phoneme symbols and IDs for one sentence.
- `run_piper_experiment.py`: Runs eSpeak phonemization, Piper synthesis, metadata generation, and report generation.
- `metadata/metadata.jsonl`: Generated sample metadata.
- `reports/piper_compatibility_report.md`: Generated experiment report.

## Default Model

This experiment defaults to the small English Piper voice:

- Model: `models/en_US-amy-low.onnx`
- Config: `models/en_US-amy-low.onnx.json`

Download URLs:

```bash
curl -L -o models/en_US-amy-low.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx
curl -L -o models/en_US-amy-low.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx.json
```

## Metadata Schema

Each JSONL record has this shape:

```json
{
  "uttid": "sample_0000",
  "text": "I want three apples.",
  "phonemes_espeak_ipa": "...",
  "piper_internal_phonemes": [["a", "ɪ", " ", "w"]],
  "piper_internal_phoneme_ids": [[1, 0, 14, 0, 74, 0]],
  "onnx_input_length": 49,
  "ids_from_phoneme_id_map": true,
  "synthesis_ids_accessible": true,
  "internal_ids_match_synthesis": true,
  "audio_path": "audio/sample_0000.wav",
  "piper_model_path": "models/en_US-amy-low.onnx",
  "piper_config_path": "models/en_US-amy-low.onnx.json",
  "phoneme_type": "espeak",
  "sample_rate": 16000,
  "num_symbols": 130,
  "duration_sec": 2.41,
  "phonemizer_command": "espeak-ng -q --ipa=3 -v en-us"
}
```

## Phoneme Representation Notes

This experiment records several related values:

- `phonemes_espeak_ipa`: external eSpeak IPA-style labels produced by the `espeak-ng` CLI.
- `piper_internal_phonemes`: eSpeak-derived Piper internal phoneme symbols returned by Piper's Python synthesis path.
- `piper_internal_phoneme_ids`: integer IDs from Piper's `phoneme_id_map`, including BOS/PAD/EOS structure.
- ONNX input tensor: Piper reshapes `piper_internal_phoneme_ids` as the model's `input` tensor and passes `onnx_input_length` as `input_lengths`.

The Piper internal symbols are not called raw IPA here; they are eSpeak-derived Piper internal phoneme symbols.

## What This Proves

- Piper can synthesize English audio from the same text used for phonemization.
- eSpeak-ng can extract IPA-style phoneme labels for each input sentence.
- Piper config metadata can be inspected to determine whether the model declares `phoneme_type` as `espeak`.
- The pipeline can package text, phoneme labels, audio paths, config metadata, and wav duration in JSONL form.

## What This Does Not Prove Yet

- It does not prove that the external `phonemes_espeak_ipa` exactly matches Piper's internal symbols or IDs.
- It does not prove alignment between generated audio frames and phoneme timing.
- It does not validate training quality for a downstream phone recognizer.
- It does not compare multiple Piper voices or non-English models.

## Expected Outputs

After running:

```bash
python run_piper_experiment.py
```

you should see progress logs such as:

```text
[check] found piper
[check] found espeak-ng
[sample_0000] phonemizing...
[sample_0000] synthesizing...
Wrote metadata to metadata/metadata.jsonl
Wrote report to reports/piper_compatibility_report.md
```

To inspect Piper's internal representation for one sentence:

```bash
python inspect_piper_internal_phonemes.py "I want three apples."
```

## Interactive Demo

For a meeting demo, run:

```bash
python demo.py
```

The demo prompts for one sentence, prints each stage, writes a demo wav under `audio/demo/`, writes a metadata JSON artifact under `metadata/demo/`, and finishes with an `afplay` command for the generated audio.

## Relationship To The Main Pipeline

Use this folder for:

- inspecting Piper config details
- demonstrating one-sentence generation interactively
- preserving the original compatibility report
- debugging Piper internal phoneme behavior

Use the root `synthetic_phoneme_pipeline` package for scalable dataset generation from larger text files.
