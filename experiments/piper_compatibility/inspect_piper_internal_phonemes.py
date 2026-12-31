#!/usr/bin/env python3
"""Inspect Piper's internal phoneme symbols and IDs for one sentence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from run_piper_experiment import (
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
    synthesize_with_internal_validation,
    validate_internal_ids_match,
)


DEFAULT_TEXT = "I want three apples."


def main() -> None:
    text = " ".join(sys.argv[1:]).strip() or DEFAULT_TEXT

    espeak_executable = require_executable("espeak-ng")
    piper_espeak_data_dir = find_piper_espeak_data_dir()
    if piper_espeak_data_dir is not None:
        print(f"[check] found Piper espeak-ng-data: {piper_espeak_data_dir}")
    require_file(MODEL_PATH, "Piper model")
    require_file(CONFIG_PATH, "Piper config")

    config = load_config(CONFIG_PATH)
    config_info = config_metadata(config)
    voice = load_piper_voice(piper_espeak_data_dir)

    external_espeak_ipa = phonemize(espeak_executable, text)
    internal = extract_piper_internal_phonemes(voice, text)
    synthesis_chunks, synthesis_ids_accessible = synthesize_with_internal_validation(
        voice,
        text,
    )
    validate_internal_ids_match(
        "inspect",
        internal["piper_internal_phoneme_ids"],
        synthesis_chunks,
    )

    result = {
        "text": text,
        "external_espeak_ipa": external_espeak_ipa,
        "piper_internal_phonemes": internal["piper_internal_phonemes"],
        "piper_internal_phoneme_ids": internal["piper_internal_phoneme_ids"],
        "onnx_input_length": internal["onnx_input_length"],
        "ids_from_phoneme_id_map": internal["ids_from_phoneme_id_map"],
        "synthesis_ids_accessible": synthesis_ids_accessible,
        "synthesis_ids_match": True,
        "model_path": str(MODEL_PATH),
        "config_path": str(CONFIG_PATH),
        "phoneme_type": config_info.get("phoneme_type"),
        "sample_rate": config_info.get("sample_rate"),
        "num_symbols": config_info.get("num_symbols"),
        "phonemizer_command": PHONEMIZER_COMMAND,
        "notes": [
            "external_espeak_ipa is produced by the espeak-ng CLI.",
            "piper_internal_phonemes are eSpeak-derived Piper internal phoneme symbols.",
            "piper_internal_phoneme_ids are produced from Piper's phoneme_id_map and are used as the ONNX input sequence.",
        ],
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
