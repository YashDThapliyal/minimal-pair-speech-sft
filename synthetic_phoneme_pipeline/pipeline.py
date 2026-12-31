"""Batch generation orchestration."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .io import make_uttid, prepare_output_dir, read_text_lines, write_json, write_jsonl
from .piper_backend import (
    PHONEMIZER_COMMAND_TEMPLATE,
    config_metadata,
    extract_piper_internal_phonemes,
    find_piper_espeak_data_dir,
    load_config,
    load_piper_voice,
    phonemize,
    require_executable,
    require_file,
    synthesize_for_validation,
    synthesize_wav,
    validate_internal_ids_match,
    wav_duration_sec,
)
from .reports import write_report


def generate_dataset(
    *,
    input_path: Path,
    output_dir: Path,
    model_path: Path,
    config_path: Path,
    overwrite: bool = False,
    espeak_voice: str = "en-us",
) -> list[dict]:
    run_started_at = datetime.now().astimezone()

    samples = read_text_lines(input_path)
    prepare_output_dir(output_dir, overwrite=overwrite)

    require_file(model_path, "Piper model")
    require_file(config_path, "Piper config")
    piper_executable = require_executable("piper")
    espeak_executable = require_executable("espeak-ng")
    piper_espeak_data_dir = find_piper_espeak_data_dir()

    config = load_config(config_path)
    config_info = config_metadata(config)
    voice = load_piper_voice(model_path, config_path, piper_espeak_data_dir)
    phonemizer_command = PHONEMIZER_COMMAND_TEMPLATE.format(voice=espeak_voice)

    run_config = {
        "run_started_at": run_started_at.isoformat(timespec="seconds"),
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "model_path": str(model_path),
        "config_path": str(config_path),
        "espeak_voice": espeak_voice,
        "phonemizer_command": phonemizer_command,
        "input_mode": "one_non_empty_line_per_sample",
        "num_input_samples": len(samples),
        **config_info,
    }
    write_json(output_dir / "run_config.json", run_config)

    records: list[dict] = []
    failures: list[dict] = []

    for index, (input_line_number, text) in enumerate(samples):
        uttid = make_uttid(index)
        output_wav = output_dir / "audio" / f"{uttid}.wav"
        print(f"[{uttid}] line {input_line_number}: generating")

        try:
            external_ipa = phonemize(espeak_executable, text, espeak_voice)
            internal = extract_piper_internal_phonemes(voice, text)
            synthesis_chunks = synthesize_for_validation(voice, text)
            internal_ids_match = validate_internal_ids_match(
                uttid,
                internal["piper_internal_phoneme_ids"],
                synthesis_chunks,
            )
            synthesize_wav(
                piper_executable,
                model_path,
                config_path,
                text,
                output_wav,
                piper_espeak_data_dir,
            )
            duration_sec = wav_duration_sec(output_wav)
        except Exception as exc:  # noqa: BLE001 - keep batch failures inspectable.
            failures.append(
                {
                    "uttid": uttid,
                    "input_line_number": input_line_number,
                    "text": text,
                    "error": str(exc),
                }
            )
            print(f"[{uttid}] failed: {exc}")
            continue

        record = {
            "uttid": uttid,
            "input_line_number": input_line_number,
            "text": text,
            "audio_path": str(Path("audio") / f"{uttid}.wav"),
            "phonemes_espeak_ipa": external_ipa,
            "piper_internal_phonemes": internal["piper_internal_phonemes"],
            "piper_internal_phoneme_ids": internal["piper_internal_phoneme_ids"],
            "onnx_input_length": internal["onnx_input_length"],
            "ids_from_phoneme_id_map": internal["ids_from_phoneme_id_map"],
            "synthesis_ids_accessible": bool(synthesis_chunks),
            "internal_ids_match_synthesis": internal_ids_match,
            "piper_model_path": str(model_path),
            "piper_config_path": str(config_path),
            "phoneme_type": config_info.get("phoneme_type"),
            "sample_rate": config_info.get("sample_rate"),
            "duration_sec": duration_sec,
            "phonemizer_command": phonemizer_command,
        }
        if "num_symbols" in config_info:
            record["num_symbols"] = config_info["num_symbols"]

        records.append(record)

    write_jsonl(output_dir / "metadata.jsonl", records)
    if failures:
        write_jsonl(output_dir / "failures.jsonl", failures)

    write_report(
        output_dir / "report.md",
        run_started_at=run_started_at,
        input_path=input_path,
        output_dir=output_dir,
        model_path=model_path,
        config_path=config_path,
        records=records,
        failures=failures,
        phonemizer_command=phonemizer_command,
    )

    print(f"Wrote metadata to {output_dir / 'metadata.jsonl'}")
    print(f"Wrote run config to {output_dir / 'run_config.json'}")
    print(f"Wrote report to {output_dir / 'report.md'}")

    if failures:
        raise RuntimeError(
            f"Generation finished with {len(failures)} failed sample(s). "
            f"See {output_dir / 'failures.jsonl'} and {output_dir / 'report.md'}."
        )

    return records
