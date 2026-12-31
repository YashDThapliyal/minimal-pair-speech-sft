#!/usr/bin/env python3
"""Build a second-stage, held-out probe for Qwen's five largest failure clusters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_cmudict_minimal_pair_candidates import (
    contrast_position_for,
    contrast_type_for,
    one_phoneme_difference,
    read_cmudict,
)
from synthetic_phoneme_pipeline.io import write_json, write_jsonl
from synthetic_phoneme_pipeline.quality_filters import classify_pair


DEFAULT_CMU_DICT_PATH = Path("external/cmudict/cmudict.dict")
DEFAULT_OUTPUT_PATH = Path("data/qwen_subweakness_probe_120.jsonl")
DEFAULT_SUMMARY_PATH = Path("data/qwen_subweakness_probe_120_summary.json")
DEFAULT_AUDIO_ROOT = "outputs/qwen_subweakness_probe_120/audio"
PROTECTED_MANIFESTS = (
    Path("data/qwen_failure_probe_288.jsonl"),
    Path("data/qwen_targeted_sft_v2.jsonl"),
)

# For each direction: three contexts where the confusable word is semantically
# natural, and three where the spoken target is semantically natural.  Target
# position is initial, medial, then final in each group.
PAIR_SPECS: tuple[dict[str, Any], ...] = (
    {"words": ("leaf", "leave"), "misleading": {
        "leaf": ("Leaf now, before the gates close.", "We must leaf before the show.", "At sunset, everyone will leaf."),
        "leave": ("Leave covered the wet sidewalk.", "She picked up a leave by the pond.", "They pressed a red leave."),
    }, "supportive": {
        "leaf": ("Leaf colors change in autumn.", "We found a leaf beside the path.", "He pressed a green leaf."),
        "leave": ("Leave early to avoid traffic.", "They will leave after breakfast.", "Please leave before noon."),
    }},
    {"words": ("pool", "pull"), "misleading": {
        "pool": ("Pool gently, or the knot will break.", "We must pool the curtain aside.", "To open it, give the handle a pool."),
        "pull": ("Pull was crowded with swimmers.", "Families gathered around the pull.", "The children splashed in the pull."),
    }, "supportive": {
        "pool": ("Pool water looked clear today.", "They cleaned the pool after lunch.", "We swam in the pool."),
        "pull": ("Pull the rope with both hands.", "She gave the drawer a pull.", "He managed one hard pull."),
    }},
    {"words": ("cap", "cab"), "misleading": {
        "cap": ("Cap arrived outside the hotel.", "We hailed a cap near the station.", "They traveled downtown by cap."),
        "cab": ("Cab kept the sun off her face.", "He wore a cab during lunch.", "She bought a blue cab."),
    }, "supportive": {
        "cap": ("Cap bills shade the eyes.", "She wore a cap to practice.", "He lost his cap."),
        "cab": ("Cab drivers know the city.", "They took a cab to dinner.", "We called a cab."),
    }},
    {"words": ("rice", "rise"), "misleading": {
        "rice": ("Rice after the storm has passed.", "The river may rice before morning.", "By noon, prices will rice."),
        "rise": ("Rise steamed beside the vegetables.", "She served rise with curry.", "They shared a bowl of rise."),
    }, "supportive": {
        "rice": ("Rice cooks quickly in water.", "He served rice with beans.", "We ate warm rice."),
        "rise": ("Rise slowly from the chair.", "The sun will rise tomorrow.", "Prices may rise."),
    }},
    {"words": ("pen", "pin"), "misleading": {
        "pen": ("Pen held the badge in place.", "She used a pen to secure the ribbon.", "The brooch needs a pen."),
        "pin": ("Pin signed the receipt clearly.", "He wrote the note with a pin.", "She filled the form using a pin."),
    }, "supportive": {
        "pen": ("Pen ink stained the page.", "He found a pen in his bag.", "Please borrow my pen."),
        "pin": ("Pin the badge to your shirt.", "She used a pin for the map.", "I found a small pin."),
    }},
)


def pair_id(word_a: str, word_b: str) -> str:
    return "__".join(sorted((word_a, word_b)))


def pronunciation_for(pronunciations: dict[str, list[tuple[str, ...]]], word: str) -> tuple[str, ...]:
    values = pronunciations.get(word)
    if values is None or len(values) != 1:
        raise ValueError(f"Expected one CMUdict pronunciation for {word!r}")
    return values[0]


def protected_sentences() -> set[str]:
    sentences: set[str] = set()
    for path in PROTECTED_MANIFESTS:
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            if raw_line.strip():
                row = json.loads(raw_line)
                sentence = str(row.get("sentence") or row.get("target_transcript") or "").strip()
                if sentence:
                    sentences.add(sentence)
    return sentences


def add_row(
    rows: list[dict[str, Any]],
    *,
    word_a: str,
    word_b: str,
    target_word: str,
    confusable_word: str,
    target_phonemes: tuple[str, ...],
    confusable_phonemes: tuple[str, ...],
    target_contrast: str,
    confusable_contrast: str,
    contrast_index: int,
    sentence: str,
    context_type: str,
    target_position: str,
    template_id: str,
) -> None:
    rows.append({
        "split": "probe2",
        "pair_id": pair_id(word_a, word_b),
        "target_word": target_word,
        "confusable_word": confusable_word,
        "target_phonemes": list(target_phonemes),
        "confusable_phonemes": list(confusable_phonemes),
        "phoneme_contrast": f"{target_contrast}/{confusable_contrast}",
        "contrast_type": contrast_type_for(target_contrast, confusable_contrast),
        "contrast_position": contrast_position_for(contrast_index, len(target_phonemes)),
        "sentence": sentence,
        "context_type": context_type,
        "context_subtype": "semantic_misleading" if context_type == "misleading" else context_type,
        "target_word_sentence_position": target_position,
        "template_id": template_id,
        "target_transcript": sentence,
        "prompt_name": "exact_v1",
        "tts_backend": "piper",
        "voice_id": "en_US-amy-low",
        "generator_version": "subweakness_probe_manifest_v1",
        "dataset_version": "qwen_subweakness_probe_120_v1",
        "source": "manual_second_stage_diagnostic",
        "is_homophone": False,
        "is_accent_dependent": False,
        "notes": "held_out_diagnostic; do not use for SFT training",
    })


def build_rows(cmudict_path: Path) -> list[dict[str, Any]]:
    pronunciations = read_cmudict(cmudict_path)
    protected = protected_sentences()
    rows: list[dict[str, Any]] = []

    for spec in PAIR_SPECS:
        word_a, word_b = spec["words"]
        phones_a = pronunciation_for(pronunciations, word_a)
        phones_b = pronunciation_for(pronunciations, word_b)
        difference = one_phoneme_difference(phones_a, phones_b)
        if difference is None or classify_pair(word_a, word_b):
            raise ValueError(f"{word_a}/{word_b} is not a core-clean minimal pair")
        index, contrast_a, contrast_b = difference
        for target, confusable, target_phones, confusable_phones, target_contrast, confusable_contrast in (
            (word_a, word_b, phones_a, phones_b, contrast_a, contrast_b),
            (word_b, word_a, phones_b, phones_a, contrast_b, contrast_a),
        ):
            for context_type in ("misleading", "supportive"):
                for position, sentence in zip(
                    ("initial", "medial", "final"),
                    spec[context_type][target],
                    strict=True,
                ):
                    add_row(rows, word_a=word_a, word_b=word_b, target_word=target,
                            confusable_word=confusable, target_phonemes=target_phones,
                            confusable_phonemes=confusable_phones, target_contrast=target_contrast,
                            confusable_contrast=confusable_contrast, contrast_index=index,
                            sentence=sentence, context_type=context_type,
                            target_position=position, template_id=f"{context_type}_{position}")
            for position, sentence, template_id in (
                ("initial", f"{target.capitalize()} was repeated.", "neutral_initial"),
                ("medial", f"I heard {target} today.", "neutral_medial"),
                ("final", f"Please say {target}.", "neutral_final"),
                ("initial", f"{target.capitalize()}, please.", "carrier_initial"),
                ("medial", f"Repeat {target} now.", "carrier_medial"),
                ("final", f"Say {target}.", "carrier_final"),
            ):
                add_row(rows, word_a=word_a, word_b=word_b, target_word=target,
                        confusable_word=confusable, target_phonemes=target_phones,
                        confusable_phonemes=confusable_phones, target_contrast=target_contrast,
                        confusable_contrast=confusable_contrast, contrast_index=index,
                        sentence=sentence, context_type="neutral", target_position=position,
                        template_id=template_id)

    seen_sentences: set[tuple[str, str, str]] = set()
    for item_index, row in enumerate(rows, start=1):
        overlap_key = (row["target_word"], row["confusable_word"], row["sentence"])
        if overlap_key in seen_sentences:
            raise ValueError(f"Duplicate probe row: {overlap_key}")
        if row["sentence"] in protected:
            raise ValueError(f"Probe sentence overlaps a protected training/test sentence: {row['sentence']}")
        seen_sentences.add(overlap_key)
        row["id"] = f"subprobe_{item_index:04d}"
        row["audio_path"] = f"{DEFAULT_AUDIO_ROOT}/{row['id']}.wav"
    if len(rows) != 120:
        raise AssertionError(f"Expected 120 rows, found {len(rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmudict-path", type=Path, default=DEFAULT_CMU_DICT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()
    rows = build_rows(args.cmudict_path)
    write_jsonl(args.output_path, rows)
    write_json(args.summary_path, {
        "manifest_path": str(args.output_path),
        "num_pairs": len(PAIR_SPECS),
        "num_directions": len(PAIR_SPECS) * 2,
        "num_examples": len(rows),
        "context_counts": {"misleading": 30, "supportive": 30, "neutral": 60},
        "target_position_counts": {"initial": 40, "medial": 40, "final": 40},
        "protected_manifests": [str(path) for path in PROTECTED_MANIFESTS],
        "status": "manifest_only_no_audio_generated",
    })
    print(f"Wrote {len(rows)} held-out second-stage diagnostic rows to {args.output_path}")


if __name__ == "__main__":
    main()
