#!/usr/bin/env python3
"""Run a Piper/eSpeak compatibility experiment and write metadata/report files."""

from __future__ import annotations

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


MODEL_PATH = Path("models/en_US-amy-low.onnx")
CONFIG_PATH = Path("models/en_US-amy-low.onnx.json")
SAMPLES_PATH = Path("samples.txt")
AUDIO_DIR = Path("audio")
METADATA_DIR = Path("metadata")
REPORTS_DIR = Path("reports")
METADATA_PATH = METADATA_DIR / "metadata.jsonl"
REPORT_PATH = REPORTS_DIR / "piper_compatibility_report.md"
PHONEMIZER_COMMAND = "espeak-ng -q --ipa=3 -v en-us"


def require_executable(name: str) -> str:
    executable = shutil.which(name)
    if not executable:
        venv_candidate = Path(sys.executable).parent / name
        if venv_candidate.exists():
            executable = str(venv_candidate)

    if not executable:
        raise RuntimeError(
            f"Missing required CLI: {name}\n"
            f"Install it and ensure it is available on PATH before running this experiment."
        )
    print(f"[check] found {name}: {executable}")
    return executable


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    print(f"[check] found {label}: {path}")


def find_piper_espeak_data_dir() -> Path | None:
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

    # On macOS, Piper's native espeak bridge may ignore its packaged data
    # unless ESPEAK_DATA_PATH points to the package directory containing
    # espeak-ng-data. A relative path works reliably with the piper wheel.
    os.environ["ESPEAK_DATA_PATH"] = os.path.relpath(
        piper_espeak_data_dir.parent,
        Path.cwd(),
    )


def load_config(config_path: Path) -> dict:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Piper config: {config_path}") from exc


def read_samples(samples_path: Path) -> list[str]:
    if not samples_path.exists():
        raise FileNotFoundError(f"Missing samples file: {samples_path}")

    samples = [
        line.strip()
        for line in samples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not samples:
        raise ValueError(f"No non-empty samples found in {samples_path}")
    return samples


def phonemize(espeak_executable: str, text: str) -> str:
    result = subprocess.run(
        [espeak_executable, "-q", "--ipa=3", "-v", "en-us", text],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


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
    if sample_rate <= 0:
        raise RuntimeError(f"Invalid sample rate in wav file: {path}")
    return round(frames / float(sample_rate), 3)


def config_metadata(config: dict) -> dict:
    phoneme_id_map = config.get("phoneme_id_map")
    phoneme_type = config.get("phoneme_type")
    if not phoneme_type and isinstance(config.get("espeak"), dict):
        phoneme_type = "espeak"

    metadata = {
        "phoneme_type": phoneme_type,
        "sample_rate": config.get("audio", {}).get("sample_rate"),
    }
    if isinstance(phoneme_id_map, dict):
        metadata["num_symbols"] = len(phoneme_id_map)
    return metadata


def load_piper_voice(piper_espeak_data_dir: Path | None):
    configure_piper_espeak_data_path(piper_espeak_data_dir)

    from piper import PiperVoice

    return PiperVoice.load(MODEL_PATH, config_path=CONFIG_PATH)


def flatten(nested: list[list[Any]]) -> list[Any]:
    return [item for group in nested for item in group]


def extract_piper_internal_phonemes(voice, text: str) -> dict:
    sentence_phonemes = voice.phonemize(text)
    sentence_phoneme_ids = [
        voice.phonemes_to_ids(phonemes)
        for phonemes in sentence_phonemes
        if phonemes
    ]
    sentence_phonemes = [phonemes for phonemes in sentence_phonemes if phonemes]

    return {
        "piper_internal_phonemes": sentence_phonemes,
        "piper_internal_phoneme_ids": sentence_phoneme_ids,
        "onnx_input_length": sum(len(ids) for ids in sentence_phoneme_ids),
        "ids_from_phoneme_id_map": True,
    }


def synthesize_with_internal_validation(voice, text: str) -> tuple[list, bool]:
    chunks = list(voice.synthesize(text))
    chunk_ids = [chunk.phoneme_ids for chunk in chunks]
    return chunks, bool(chunk_ids)


def validate_internal_ids_match(
    uttid: str,
    computed_ids: list[list[int]],
    synthesis_chunks: list,
) -> None:
    synthesis_ids = [chunk.phoneme_ids for chunk in synthesis_chunks]
    if computed_ids != synthesis_ids:
        raise RuntimeError(
            f"Piper internal phoneme ID mismatch for {uttid}: "
            f"computed={computed_ids} synthesis={synthesis_ids}"
        )


def markdown_escape_cell(value: object) -> str:
    text = str(value).replace("\n", " ")
    return text.replace("|", "\\|")


def write_metadata(records: list[dict]) -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with METADATA_PATH.open("w", encoding="utf-8") as metadata_file:
        for record in records:
            metadata_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote metadata to {METADATA_PATH}")


def write_report(records: list[dict], config_info: dict, run_started_at: datetime) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    synthesis_succeeded = all(Path(record["audio_path"]).exists() for record in records)
    phonemization_succeeded = all(record.get("phonemes_espeak_ipa") for record in records)

    lines = [
        "# Piper eSpeak Phoneme Compatibility Study",
        "",
        f"- Date/time of run: {run_started_at.isoformat(timespec='seconds')}",
        f"- Model used: `{MODEL_PATH}`",
        f"- Config used: `{CONFIG_PATH}`",
        f"- Number of samples generated: {len(records)}",
        f"- Piper synthesis succeeded: {synthesis_succeeded}",
        f"- eSpeak phonemization succeeded: {phonemization_succeeded}",
        f"- Piper config phoneme_type: `{config_info.get('phoneme_type')}`",
        f"- Piper config sample_rate: `{config_info.get('sample_rate')}`",
    ]

    if "num_symbols" in config_info:
        lines.append(f"- Piper config num_symbols: `{config_info['num_symbols']}`")

    lines.extend(
        [
            "",
            "## Internal Piper Phoneme Extraction",
            "",
            "This experiment now records three related but distinct phoneme representations:",
            "",
            "- `phonemes_espeak_ipa`: external eSpeak IPA-style labels from the `espeak-ng` CLI.",
            "- `piper_internal_phonemes`: eSpeak-derived Piper internal phoneme symbols returned by `PiperVoice.phonemize()`.",
            "- `piper_internal_phoneme_ids`: IDs produced from Piper's `phoneme_id_map`, including BOS/PAD/EOS tokens.",
            "- ONNX input tensor: the `piper_internal_phoneme_ids` sequence reshaped as Piper's `input` tensor.",
            "",
            f"- Internal ID validation succeeded: {all(record.get('internal_ids_match_synthesis') for record in records)}",
            f"- IDs come from `phoneme_id_map`: {all(record.get('ids_from_phoneme_id_map') for record in records)}",
            "",
        ]
    )

    if records:
        example = records[0]
        lines.extend(
            [
                "### Worked Example",
                "",
                f"- text: {markdown_escape_cell(example['text'])}",
                f"- external eSpeak IPA-style label: `{markdown_escape_cell(example['phonemes_espeak_ipa'])}`",
                f"- Piper internal phoneme symbols: `{markdown_escape_cell(example['piper_internal_phonemes'])}`",
                f"- Piper internal phoneme IDs: `{markdown_escape_cell(example['piper_internal_phoneme_ids'])}`",
                f"- ONNX input length: `{example['onnx_input_length']}`",
                f"- audio path: `{example['audio_path']}`",
                "",
            ]
        )

    lines.extend(
        [
            "",
            "## Samples",
            "",
            "| uttid | text | phonemes_espeak_ipa | audio_path | duration_sec |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for record in records:
        lines.append(
            "| "
            + " | ".join(
                [
                    markdown_escape_cell(record["uttid"]),
                    markdown_escape_cell(record["text"]),
                    markdown_escape_cell(record["phonemes_espeak_ipa"]),
                    markdown_escape_cell(record["audio_path"]),
                    markdown_escape_cell(record["duration_sec"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "This experiment verifies that Piper can synthesize English audio, that we can extract external eSpeak IPA-like phoneme labels for the same input text, and that the installed Piper Python package exposes the eSpeak-derived Piper internal phoneme symbols and phoneme IDs used immediately before ONNX inference. The external eSpeak labels remain separate from Piper's internal symbols and ONNX input IDs.",
            "",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {REPORT_PATH}")


def main() -> None:
    run_started_at = datetime.now().astimezone()

    piper_executable = require_executable("piper")
    espeak_executable = require_executable("espeak-ng")
    piper_espeak_data_dir = find_piper_espeak_data_dir()
    if piper_espeak_data_dir is not None:
        print(f"[check] found Piper espeak-ng-data: {piper_espeak_data_dir}")
    require_file(MODEL_PATH, "Piper model")
    require_file(CONFIG_PATH, "Piper config")
    require_file(SAMPLES_PATH, "samples file")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config(CONFIG_PATH)
    config_info = config_metadata(config)
    voice = load_piper_voice(piper_espeak_data_dir)
    samples = read_samples(SAMPLES_PATH)
    records = []

    for index, text in enumerate(samples):
        uttid = f"sample_{index:04d}"
        output_wav = AUDIO_DIR / f"{uttid}.wav"

        print(f"[{uttid}] phonemizing...")
        phonemes_espeak_ipa = phonemize(espeak_executable, text)
        internal = extract_piper_internal_phonemes(voice, text)
        synthesis_chunks, synthesis_ids_accessible = synthesize_with_internal_validation(
            voice,
            text,
        )
        validate_internal_ids_match(
            uttid,
            internal["piper_internal_phoneme_ids"],
            synthesis_chunks,
        )

        print(f"[{uttid}] synthesizing...")
        synthesize(piper_executable, text, output_wav, piper_espeak_data_dir)
        duration_sec = wav_duration_sec(output_wav)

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

        records.append(record)

    write_metadata(records)
    write_report(records, config_info, run_started_at)


if __name__ == "__main__":
    main()
