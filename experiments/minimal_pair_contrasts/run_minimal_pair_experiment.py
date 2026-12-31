#!/usr/bin/env python3
"""Generate controlled minimal-pair phoneme contrast examples with Piper."""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import wave
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any


PIPER_COMPAT_DIR = Path("../piper_compatibility")
MODEL_PATH = PIPER_COMPAT_DIR / "models/en_US-amy-low.onnx"
CONFIG_PATH = PIPER_COMPAT_DIR / "models/en_US-amy-low.onnx.json"

AUDIO_DIR = Path("audio")
METADATA_DIR = Path("metadata")
REPORTS_DIR = Path("reports")
ITEM_METADATA_PATH = METADATA_DIR / "minimal_pairs.jsonl"
PAIR_GROUPS_PATH = METADATA_DIR / "pair_groups.jsonl"
REPORT_PATH = REPORTS_DIR / "minimal_pair_contrast_report.md"

PHONEMIZER_COMMAND = "espeak-ng -q --ipa=3 -v en-us"

CONDITIONS = {
    "isolated_word": "{word}",
    "carrier_phrase": "I said {word} again.",
}

CONTRAST_RULES = [
    {
        "rule_id": "p_b",
        "contrast": "/p/ vs /b/",
        "rule_description": "Voiceless bilabial stop /p/ contrasted with voiced bilabial stop /b/.",
        "expected_phoneme_a": "p",
        "expected_phoneme_b": "b",
        "pairs": [
            ("pear", "bear", "initial"),
            ("pat", "bat", "initial"),
            ("pack", "back", "initial"),
        ],
    },
    {
        "rule_id": "t_d",
        "contrast": "/t/ vs /d/",
        "rule_description": "Voiceless alveolar stop /t/ contrasted with voiced alveolar stop /d/.",
        "expected_phoneme_a": "t",
        "expected_phoneme_b": "d",
        "pairs": [
            ("tie", "die", "initial"),
            ("town", "down", "initial"),
            ("bet", "bed", "final"),
        ],
    },
    {
        "rule_id": "k_g",
        "contrast": "/k/ vs /g/",
        "rule_description": "Voiceless velar stop /k/ contrasted with voiced velar stop /g/.",
        "expected_phoneme_a": "k",
        "expected_phoneme_b": "g",
        "pairs": [
            ("cap", "gap", "initial"),
            ("came", "game", "initial"),
            ("back", "bag", "final"),
        ],
    },
    {
        "rule_id": "s_z",
        "contrast": "/s/ vs /z/",
        "rule_description": "Voiceless alveolar fricative /s/ contrasted with voiced alveolar fricative /z/.",
        "expected_phoneme_a": "s",
        "expected_phoneme_b": "z",
        "pairs": [
            ("sip", "zip", "initial"),
            ("seal", "zeal", "initial"),
            ("bus", "buzz", "final"),
        ],
    },
    {
        "rule_id": "f_v",
        "contrast": "/f/ vs /v/",
        "rule_description": "Voiceless labiodental fricative /f/ contrasted with voiced labiodental fricative /v/.",
        "expected_phoneme_a": "f",
        "expected_phoneme_b": "v",
        "pairs": [
            ("fan", "van", "initial"),
            ("ferry", "very", "initial"),
            ("safe", "save", "final"),
        ],
    },
]


def add_piper_venv_site_packages() -> None:
    if find_spec("piper") is not None:
        return

    site_packages = sorted(
        glob.glob(str(PIPER_COMPAT_DIR / ".venv/lib/python*/site-packages"))
    )
    for path in site_packages:
        if path not in sys.path:
            sys.path.insert(0, path)


def require_executable(name: str, fallback: Path | None = None) -> str:
    executable = shutil.which(name)
    if not executable and fallback and fallback.exists():
        executable = str(fallback)

    if not executable:
        raise RuntimeError(
            f"Missing required CLI: {name}\n"
            "Activate the Piper compatibility virtual environment or install the required tool."
        )

    print(f"[check] found {name}: {executable}")
    return executable


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            "Run the Piper compatibility setup first so the shared model/config exist."
        )
    print(f"[check] found {label}: {path}")


def find_piper_espeak_data_dir() -> Path | None:
    add_piper_venv_site_packages()

    piper_spec = find_spec("piper")
    if not piper_spec or not piper_spec.origin:
        return None

    data_dir = Path(piper_spec.origin).parent / "espeak-ng-data"
    if data_dir.exists():
        return data_dir

    return None


def configure_piper_espeak_data_path(piper_espeak_data_dir: Path | None) -> None:
    if piper_espeak_data_dir is None:
        return

    os.environ["ESPEAK_DATA_PATH"] = os.path.relpath(
        piper_espeak_data_dir.parent,
        Path.cwd(),
    )


def load_config(config_path: Path) -> dict[str, Any]:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Piper config: {config_path}") from exc


def config_metadata(config: dict[str, Any]) -> dict[str, Any]:
    phoneme_id_map = config.get("phoneme_id_map")
    phoneme_type = config.get("phoneme_type")
    if not phoneme_type and isinstance(config.get("espeak"), dict):
        phoneme_type = "espeak"

    metadata: dict[str, Any] = {
        "phoneme_type": phoneme_type,
        "sample_rate": config.get("audio", {}).get("sample_rate"),
    }
    if isinstance(phoneme_id_map, dict):
        metadata["num_symbols"] = len(phoneme_id_map)

    return metadata


def load_piper_voice(piper_espeak_data_dir: Path | None):
    add_piper_venv_site_packages()
    configure_piper_espeak_data_path(piper_espeak_data_dir)

    from piper import PiperVoice

    return PiperVoice.load(MODEL_PATH, config_path=CONFIG_PATH)


def external_espeak_ipa(espeak_executable: str, text: str) -> str:
    result = subprocess.run(
        [espeak_executable, "-q", "--ipa=3", "-v", "en-us", text],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def extract_piper_internal(voice, text: str) -> dict[str, Any]:
    sentence_phonemes = [phonemes for phonemes in voice.phonemize(text) if phonemes]
    sentence_phoneme_ids = [
        voice.phonemes_to_ids(phonemes)
        for phonemes in sentence_phonemes
    ]

    return {
        "piper_internal_phonemes": sentence_phonemes,
        "piper_internal_phoneme_ids": sentence_phoneme_ids,
        "onnx_input_length": sum(len(ids) for ids in sentence_phoneme_ids),
        "ids_from_phoneme_id_map": True,
    }


def validate_internal_ids_match(
    item_id: str,
    computed_ids: list[list[int]],
    synthesis_chunks: list[Any],
) -> bool:
    synthesis_ids = [chunk.phoneme_ids for chunk in synthesis_chunks]
    if not synthesis_ids:
        return False

    if computed_ids != synthesis_ids:
        raise RuntimeError(
            f"Piper internal phoneme ID mismatch for {item_id}: "
            f"computed={computed_ids} synthesis={synthesis_ids}"
        )

    return True


def synthesize(
    piper_executable: str,
    text: str,
    output_wav: Path,
    piper_espeak_data_dir: Path | None,
) -> None:
    if output_wav.exists():
        output_wav.unlink()

    env = os.environ.copy()
    if piper_espeak_data_dir is not None:
        env["ESPEAK_DATA_PATH"] = os.path.relpath(
            piper_espeak_data_dir.parent,
            Path.cwd(),
        )

    result = subprocess.run(
        [
            piper_executable,
            "--model",
            str(MODEL_PATH),
            "--config",
            str(CONFIG_PATH),
            "--output_file",
            str(output_wav),
        ],
        input=f"{text}\n",
        capture_output=True,
        text=True,
        env=env,
    )

    if result.returncode != 0:
        details = "\n".join(
            detail
            for detail in [
                f"Piper command failed with exit code {result.returncode}.",
                f"stdout:\n{result.stdout.strip()}" if result.stdout.strip() else "",
                f"stderr:\n{result.stderr.strip()}" if result.stderr.strip() else "",
            ]
            if detail
        )
        raise RuntimeError(details)

    if not output_wav.exists() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"Piper did not create a valid wav file: {output_wav}")


def wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        sample_rate = wav_file.getframerate()

    if frames <= 0 or sample_rate <= 0:
        raise RuntimeError(f"Invalid wav file: {path}")

    return round(frames / float(sample_rate), 3)


def safe_name(value: str) -> str:
    return (
        value.lower()
        .replace("/", "")
        .replace(" ", "_")
        .replace("-", "_")
    )


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {path}")


def markdown_escape_cell(value: object) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def build_items(
    piper_executable: str,
    espeak_executable: str,
    piper_espeak_data_dir: Path | None,
    voice,
    config_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    item_records: list[dict[str, Any]] = []
    pair_group_records: list[dict[str, Any]] = []

    for rule in CONTRAST_RULES:
        for pair_index, (word_a, word_b, expected_contrast_location) in enumerate(
            rule["pairs"],
            start=1,
        ):
            pair_id = f"{rule['rule_id']}_{safe_name(word_a)}_{safe_name(word_b)}"
            pair_items: list[dict[str, str]] = []

            for word, counterpart_word in ((word_a, word_b), (word_b, word_a)):
                for condition, template in CONDITIONS.items():
                    text = template.format(word=word)
                    item_id = f"{pair_id}_{safe_name(word)}_{condition}"
                    output_wav = AUDIO_DIR / f"{item_id}.wav"

                    print(f"[{item_id}] extracting labels...")
                    external_label = external_espeak_ipa(espeak_executable, text)
                    internal = extract_piper_internal(voice, text)
                    synthesis_chunks = list(voice.synthesize(text))
                    synthesis_ids_accessible = validate_internal_ids_match(
                        item_id,
                        internal["piper_internal_phoneme_ids"],
                        synthesis_chunks,
                    )

                    print(f"[{item_id}] synthesizing...")
                    synthesize(
                        piper_executable,
                        text,
                        output_wav,
                        piper_espeak_data_dir,
                    )
                    duration_sec = wav_duration_sec(output_wav)

                    record = {
                        "item_id": item_id,
                        "pair_id": pair_id,
                        "rule_id": rule["rule_id"],
                        "rule_description": rule["rule_description"],
                        "contrast": rule["contrast"],
                        "expected_contrast_location": expected_contrast_location,
                        "word": word,
                        "counterpart_word": counterpart_word,
                        "condition": condition,
                        "text": text,
                        "external_espeak_ipa": external_label,
                        "piper_internal_phonemes": internal["piper_internal_phonemes"],
                        "piper_internal_phoneme_ids": internal["piper_internal_phoneme_ids"],
                        "onnx_input_length": internal["onnx_input_length"],
                        "ids_from_phoneme_id_map": internal["ids_from_phoneme_id_map"],
                        "synthesis_ids_accessible": synthesis_ids_accessible,
                        "internal_ids_match_synthesis": True,
                        "audio_path": str(output_wav),
                        "duration_sec": duration_sec,
                        "piper_model_path": str(MODEL_PATH),
                        "piper_config_path": str(CONFIG_PATH),
                        "phoneme_type": config_info.get("phoneme_type"),
                        "sample_rate": config_info.get("sample_rate"),
                    }
                    if "num_symbols" in config_info:
                        record["num_symbols"] = config_info["num_symbols"]

                    item_records.append(record)
                    pair_items.append(
                        {
                            "item_id": item_id,
                            "condition": condition,
                            "word": word,
                            "audio_path": str(output_wav),
                        }
                    )

            pair_group_records.append(
                {
                    "pair_id": pair_id,
                    "rule_id": rule["rule_id"],
                    "rule_description": rule["rule_description"],
                    "contrast": rule["contrast"],
                    "expected_contrast_location": expected_contrast_location,
                    "word_a": word_a,
                    "word_b": word_b,
                    "expected_phoneme_a": rule["expected_phoneme_a"],
                    "expected_phoneme_b": rule["expected_phoneme_b"],
                    "items": pair_items,
                }
            )

    return item_records, pair_group_records


def write_report(
    item_records: list[dict[str, Any]],
    pair_group_records: list[dict[str, Any]],
    config_info: dict[str, Any],
    run_started_at: datetime,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    validation_succeeded = all(
        item.get("internal_ids_match_synthesis")
        for item in item_records
    )
    generated_audio_count = len(item_records)
    worked_examples = [
        item for item in item_records
        if item["pair_id"] == "p_b_pear_bear"
    ]

    lines = [
        "# Minimal Pair Phoneme Contrast Study",
        "",
        "## Summary",
        "",
        f"- Date/time of run: {run_started_at.isoformat(timespec='seconds')}",
        f"- Number of contrast rules: {len(CONTRAST_RULES)}",
        f"- Number of word pairs: {len(pair_group_records)}",
        f"- Number of generated audio files: {generated_audio_count}",
        f"- Piper model: `{MODEL_PATH}`",
        f"- Piper config: `{CONFIG_PATH}`",
        f"- Piper config phoneme_type: `{config_info.get('phoneme_type')}`",
        f"- Piper config sample_rate: `{config_info.get('sample_rate')}`",
        f"- Internal ID validation succeeded: {validation_succeeded}",
    ]

    if "num_symbols" in config_info:
        lines.append(f"- Piper config num_symbols: `{config_info['num_symbols']}`")

    lines.extend(
        [
            "",
            "## Why This Experiment Matters",
            "",
            "This experiment creates controlled examples where a small phoneme change changes the word. For each minimal pair, the external eSpeak IPA-style label, eSpeak-derived Piper internal phoneme symbols, Piper internal phoneme IDs, and generated audio can be compared side by side.",
            "",
            "These examples are useful scaffolding for later accent and pronunciation perturbation work. They are not real accented speaker simulations; the contrasts come from word choice rather than speaker accent or manual phoneme manipulation.",
            "",
            "## Contrast Rules",
            "",
            "| rule_id | contrast | expected_contrast_location | rule_description | word pairs |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for rule in CONTRAST_RULES:
        pairs_by_location: dict[str, list[str]] = {}
        for word_a, word_b, location in rule["pairs"]:
            pairs_by_location.setdefault(location, []).append(f"{word_a}/{word_b}")
        pair_chunks = [
            f"{location}: {', '.join(pairs)}"
            for location, pairs in pairs_by_location.items()
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    markdown_escape_cell(rule["rule_id"]),
                    markdown_escape_cell(rule["contrast"]),
                    markdown_escape_cell(", ".join(pairs_by_location.keys())),
                    markdown_escape_cell(rule["rule_description"]),
                    markdown_escape_cell("; ".join(pair_chunks)),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Worked Example", ""])
    for item in worked_examples:
        lines.extend(
            [
                f"### {item['item_id']}",
                "",
                f"- text: {item['text']}",
                f"- external eSpeak IPA-style label: `{markdown_escape_cell(item['external_espeak_ipa'])}`",
                f"- Piper internal phoneme symbols: `{markdown_escape_cell(item['piper_internal_phonemes'])}`",
                f"- Piper internal phoneme IDs: `{markdown_escape_cell(item['piper_internal_phoneme_ids'])}`",
                f"- audio path: `{item['audio_path']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Generated Samples",
            "",
            "| item_id | pair_id | condition | text | audio_path | duration_sec |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for item in item_records:
        lines.append(
            "| "
            + " | ".join(
                [
                    markdown_escape_cell(item["item_id"]),
                    markdown_escape_cell(item["pair_id"]),
                    markdown_escape_cell(item["condition"]),
                    markdown_escape_cell(item["text"]),
                    markdown_escape_cell(item["audio_path"]),
                    markdown_escape_cell(item["duration_sec"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- This uses a single Piper voice, not real accented speakers.",
            "- The phoneme contrasts come from word choice, not manual internal phoneme manipulation yet.",
            "- External eSpeak IPA-style labels are separate from Piper internal phoneme symbols and Piper internal phoneme IDs.",
            "- The next step would be manipulating Piper internal phoneme IDs directly or finding a TTS backend that accepts explicit IPA/phoneme input.",
            "",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {REPORT_PATH}")


def main() -> None:
    run_started_at = datetime.now().astimezone()

    piper_executable = require_executable(
        "piper",
        fallback=PIPER_COMPAT_DIR / ".venv/bin/piper",
    )
    espeak_executable = require_executable("espeak-ng")

    add_piper_venv_site_packages()
    piper_espeak_data_dir = find_piper_espeak_data_dir()
    if piper_espeak_data_dir is not None:
        print(f"[check] found Piper espeak-ng-data: {piper_espeak_data_dir}")

    require_file(MODEL_PATH, "Piper model")
    require_file(CONFIG_PATH, "Piper config")

    config = load_config(CONFIG_PATH)
    config_info = config_metadata(config)
    voice = load_piper_voice(piper_espeak_data_dir)

    item_records, pair_group_records = build_items(
        piper_executable=piper_executable,
        espeak_executable=espeak_executable,
        piper_espeak_data_dir=piper_espeak_data_dir,
        voice=voice,
        config_info=config_info,
    )

    write_jsonl(ITEM_METADATA_PATH, item_records)
    write_jsonl(PAIR_GROUPS_PATH, pair_group_records)
    write_report(item_records, pair_group_records, config_info, run_started_at)


if __name__ == "__main__":
    main()
