"""Piper/eSpeak backend used by the batch generation pipeline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from importlib.util import find_spec
from pathlib import Path
from typing import Any


PHONEMIZER_COMMAND_TEMPLATE = "espeak-ng -q --ipa=3 -v {voice}"


def require_executable(name: str) -> str:
    executable = shutil.which(name)
    if not executable:
        venv_candidate = Path(sys.executable).parent / name
        if venv_candidate.exists():
            executable = str(venv_candidate)

    if not executable:
        raise RuntimeError(
            f"Missing required CLI: {name}\n"
            "Install it or activate an environment where it is available."
        )

    return executable


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def find_piper_espeak_data_dir() -> Path | None:
    piper_spec = find_spec("piper")
    if not piper_spec or not piper_spec.origin:
        return None

    data_dir = Path(piper_spec.origin).parent / "espeak-ng-data"
    if data_dir.exists():
        return data_dir

    return None


def espeak_env(piper_espeak_data_dir: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    if piper_espeak_data_dir is not None:
        env["ESPEAK_DATA_PATH"] = os.path.relpath(
            piper_espeak_data_dir.parent,
            Path.cwd(),
        )
    return env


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


def load_piper_voice(model_path: Path, config_path: Path, piper_espeak_data_dir: Path | None):
    if piper_espeak_data_dir is not None:
        os.environ["ESPEAK_DATA_PATH"] = os.path.relpath(
            piper_espeak_data_dir.parent,
            Path.cwd(),
        )

    from piper import PiperVoice

    return PiperVoice.load(model_path, config_path=config_path)


def phonemize(espeak_executable: str, text: str, voice: str) -> str:
    result = subprocess.run(
        [espeak_executable, "-q", "--ipa=3", "-v", voice, text],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def extract_piper_internal_phonemes(voice: Any, text: str) -> dict[str, Any]:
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
    uttid: str,
    computed_ids: list[list[int]],
    synthesis_chunks: list[Any],
) -> bool:
    synthesis_ids = [chunk.phoneme_ids for chunk in synthesis_chunks]
    if not synthesis_ids:
        return False

    if computed_ids != synthesis_ids:
        raise RuntimeError(
            f"Piper internal phoneme ID mismatch for {uttid}: "
            f"computed={computed_ids} synthesis={synthesis_ids}"
        )

    return True


def synthesize_for_validation(voice: Any, text: str) -> list[Any]:
    return list(voice.synthesize(text))


def synthesize_wav(
    piper_executable: str,
    model_path: Path,
    config_path: Path,
    text: str,
    output_wav: Path,
    piper_espeak_data_dir: Path | None,
) -> None:
    if output_wav.exists():
        output_wav.unlink()

    result = subprocess.run(
        [
            piper_executable,
            "--model",
            str(model_path),
            "--config",
            str(config_path),
            "--output_file",
            str(output_wav),
        ],
        input=f"{text}\n",
        capture_output=True,
        text=True,
        env=espeak_env(piper_espeak_data_dir),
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
