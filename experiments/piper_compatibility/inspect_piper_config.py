#!/usr/bin/env python3
"""Inspect the default Piper voice config for phoneme metadata."""

from __future__ import annotations

import json
from pathlib import Path


CONFIG_PATH = Path("models/en_US-amy-low.onnx.json")


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing Piper config JSON: {config_path}\n"
            "Download it into models/ before running this script."
        )

    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Piper config: {config_path}") from exc


def preview_symbols(phoneme_id_map: object, limit: int = 20) -> list[str]:
    if not isinstance(phoneme_id_map, dict):
        return []
    return [str(symbol) for symbol in list(phoneme_id_map.keys())[:limit]]


def infer_phoneme_type(config: dict) -> str | None:
    phoneme_type = config.get("phoneme_type")
    if phoneme_type:
        return str(phoneme_type)

    if isinstance(config.get("espeak"), dict):
        return "espeak"

    return None


def main() -> None:
    config = load_config(CONFIG_PATH)
    phoneme_type = infer_phoneme_type(config)
    phoneme_id_map = config.get("phoneme_id_map")
    symbols = preview_symbols(phoneme_id_map)

    print(f"config_path: {CONFIG_PATH}")
    print(f"phoneme_type: {phoneme_type}")
    print(f"phoneme_type_source: {'config.phoneme_type' if config.get('phoneme_type') else 'inferred from config.espeak'}")
    print(f"espeak_voice: {config.get('espeak', {}).get('voice')}")
    print(f"sample_rate: {config.get('audio', {}).get('sample_rate')}")
    print(f"phoneme_id_map_exists: {isinstance(phoneme_id_map, dict)}")
    print(f"phoneme_id_map_entries: {len(phoneme_id_map) if isinstance(phoneme_id_map, dict) else 0}")

    if symbols:
        print("phoneme_symbol_preview:")
        for symbol in symbols:
            print(f"  {symbol}")
    else:
        print("phoneme_symbol_preview: none")

    if phoneme_type == "espeak":
        print("interpretation: config declares an eSpeak-based phoneme frontend")
    else:
        print("interpretation: config does not declare phoneme_type=espeak")


if __name__ == "__main__":
    main()
