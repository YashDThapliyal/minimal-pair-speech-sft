#!/usr/bin/env python3
"""Interactive demo for the Piper/eSpeak compatibility experiment."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from run_piper_experiment import (
    AUDIO_DIR,
    CONFIG_PATH,
    MODEL_PATH,
    PHONEMIZER_COMMAND,
    config_metadata,
    extract_piper_internal_phonemes,
    find_piper_espeak_data_dir,
    load_config,
    load_piper_voice,
    phonemize,
    require_executable,
    require_file,
    synthesize,
    synthesize_with_internal_validation,
    validate_internal_ids_match,
    wav_duration_sec,
)


DEMO_AUDIO_DIR = AUDIO_DIR / "demo"
DEMO_METADATA_DIR = Path("metadata") / "demo"
DIVIDER = "=" * 72


def wait_for_enter() -> None:
    input("\nPress Enter to continue...")


def section(title: str) -> None:
    print()
    print(DIVIDER)
    print(title)
    print(DIVIDER)


def print_json(title: str, payload: dict) -> None:
    print(f"\n{title}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    section("Piper eSpeak Phoneme Compatibility Demo")
    print("This demo turns one sentence into:")
    print("  1. eSpeak IPA-style phoneme labels")
    print("  2. Piper internal phoneme symbols and IDs")
    print("  3. Piper-generated audio")
    print("  4. A JSON metadata artifact")
    print()

    text = input("Enter a sentence for the demo: ").strip()
    if not text:
        raise ValueError("Please enter a non-empty sentence.")

    section("Preflight Checks")
    print("Checking Piper, eSpeak-ng, the voice model, and the voice config.")
    print()
    piper_executable = require_executable("piper")
    espeak_executable = require_executable("espeak-ng")
    piper_espeak_data_dir = find_piper_espeak_data_dir()
    if piper_espeak_data_dir is not None:
        print(f"[check] found Piper espeak-ng-data: {piper_espeak_data_dir}")
    require_file(MODEL_PATH, "Piper model")
    require_file(CONFIG_PATH, "Piper config")

    config = load_config(CONFIG_PATH)
    config_info = config_metadata(config)
    voice = load_piper_voice(piper_espeak_data_dir)

    print("\nVoice config snapshot:")
    print(f"  model: {MODEL_PATH}")
    print(f"  config: {CONFIG_PATH}")
    print(f"  phoneme_type: {config_info.get('phoneme_type')}")
    print(f"  sample_rate: {config_info.get('sample_rate')}")
    if "num_symbols" in config_info:
        print(f"  phoneme_id_map entries: {config_info['num_symbols']}")
    wait_for_enter()

    section("Step 1: Extract eSpeak IPA-Style Phoneme Labels")
    print("Converting the input text into an eSpeak IPA-style phoneme string.")
    print()
    print(f"Command: {PHONEMIZER_COMMAND}")
    print(f"Input text: {text}")
    phonemes_espeak_ipa = phonemize(espeak_executable, text)
    print("\nDone. Extracted phoneme labels:")
    print(f"  {phonemes_espeak_ipa}")
    print()
    print("Intermediate artifact: phonemes_espeak_ipa")

    wait_for_enter()

    section("Step 2: Extract Piper Internal Phonemes And IDs")
    print("Using Piper's Python synthesis path to inspect the symbols and IDs")
    print("that are used immediately before ONNX inference.")
    print()
    internal = extract_piper_internal_phonemes(voice, text)
    synthesis_chunks, synthesis_ids_accessible = synthesize_with_internal_validation(
        voice,
        text,
    )
    validate_internal_ids_match(
        "demo",
        internal["piper_internal_phoneme_ids"],
        synthesis_chunks,
    )
    print("Done. Extracted Piper internal representation:")
    print(f"  piper_internal_phonemes: {internal['piper_internal_phonemes']}")
    print(f"  piper_internal_phoneme_ids: {internal['piper_internal_phoneme_ids']}")
    print(f"  onnx_input_length: {internal['onnx_input_length']}")
    print(f"  ids_from_phoneme_id_map: {internal['ids_from_phoneme_id_map']}")
    print(f"  internal_ids_match_synthesis: True")
    print()
    print("Intermediate artifacts: piper_internal_phonemes, piper_internal_phoneme_ids")

    wait_for_enter()

    section("Step 3: Synthesize Audio With Piper")
    print("Sending the same text to Piper and writing a wav file.")
    print()
    DEMO_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uttid = f"demo_{timestamp}"
    output_wav = DEMO_AUDIO_DIR / f"{uttid}.wav"
    print(f"Input text: {text}")
    print(f"Output wav path: {output_wav}")
    synthesize(piper_executable, text, output_wav, piper_espeak_data_dir)
    duration_sec = wav_duration_sec(output_wav)
    file_size = output_wav.stat().st_size
    print("\nDone. Audio file created and validated.")
    print(f"  duration_sec: {duration_sec}")
    print(f"  file_size_bytes: {file_size}")
    print()
    print("Validation: wav exists, is non-empty, and is readable.")

    wait_for_enter()

    section("Step 4: Package Metadata")
    print("Combining text, external labels, Piper internal fields, audio path,")
    print("model/config paths, and duration.")
    print()
    DEMO_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = DEMO_METADATA_DIR / f"{uttid}.json"
    record = {
        "uttid": uttid,
        "text": text,
        "phonemes_espeak_ipa": phonemes_espeak_ipa,
        "piper_internal_phonemes": internal["piper_internal_phonemes"],
        "piper_internal_phoneme_ids": internal["piper_internal_phoneme_ids"],
        "onnx_input_length": internal["onnx_input_length"],
        "ids_from_phoneme_id_map": internal["ids_from_phoneme_id_map"],
        "synthesis_ids_accessible": synthesis_ids_accessible,
        "internal_ids_match_synthesis": True,
        "audio_path": str(output_wav),
        "piper_model_path": str(MODEL_PATH),
        "piper_config_path": str(CONFIG_PATH),
        "phoneme_type": config_info.get("phoneme_type"),
        "sample_rate": config_info.get("sample_rate"),
        "duration_sec": duration_sec,
        "phonemizer_command": PHONEMIZER_COMMAND,
    }
    if "num_symbols" in config_info:
        record["num_symbols"] = config_info["num_symbols"]

    metadata_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print_json("Metadata record:", record)
    print(f"\nWrote metadata artifact to: {metadata_path}")

    section("Demo Complete")
    print("One input sentence became an audio/phoneme metadata record.")
    print()
    print("Note: phonemes_espeak_ipa is external eSpeak IPA-style output.")
    print("Piper internal symbols and IDs are recorded separately.")
    print()
    print(f"Audio file: {output_wav}")
    print(f"Play it with: afplay {output_wav}")


if __name__ == "__main__":
    main()
