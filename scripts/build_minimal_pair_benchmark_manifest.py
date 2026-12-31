#!/usr/bin/env python3
"""Build a sentence-level minimal-pair benchmark manifest from candidate pairs."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_jsonl


DEFAULT_CANDIDATES_PATH = Path("data/cmudict_minimal_pair_candidates.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/minimal_pairs_100.jsonl")
DEFAULT_DATASET_VERSION = "minimal_pairs_phase3_100_v1"
DEFAULT_GENERATOR_VERSION = "phase3c_manifest_v1"
DEFAULT_VOICE_ID = "en_US-amy-low"
CONTEXT_WEIGHTS = {
    "neutral": 0.30,
    "supportive": 0.30,
    "misleading": 0.30,
    "word_isolated": 0.10,
}
REQUIRED_CANDIDATE_FIELDS = {
    "pair_id",
    "word_a",
    "word_b",
    "phonemes_a",
    "phonemes_b",
    "phoneme_contrast",
    "contrast_type",
    "contrast_position",
}
REQUIRED_MANIFEST_FIELDS = {
    "id",
    "split",
    "pair_id",
    "target_word",
    "confusable_word",
    "target_phonemes",
    "confusable_phonemes",
    "phoneme_contrast",
    "contrast_type",
    "contrast_position",
    "sentence",
    "context_type",
    "context_subtype",
    "template_id",
    "target_transcript",
    "audio_path",
    "prompt_name",
    "tts_backend",
    "voice_id",
    "generator_version",
    "dataset_version",
    "source",
    "is_homophone",
    "is_accent_dependent",
    "notes",
}

NEUTRAL_TEMPLATES = [
    ("neutral_word_is", "The word is {target}.", ""),
    ("neutral_heard_word", "I heard the word {target}.", ""),
    ("neutral_please_write", "Please write {target}.", ""),
]
SUPPORTIVE_TEMPLATES = [
    ("supportive_word_heard", "{target} is the word I heard.", "generic_supportive_template"),
    ("supportive_repeat_word", "Please repeat {target} clearly.", "generic_supportive_template"),
    ("supportive_say_word", "Say {target} one more time.", "generic_supportive_template"),
]
WORD_ISOLATED_TEMPLATES = [
    ("word_isolated", "{target}", "word_isolated"),
]
MISLEADING_OVERRIDES = {
    ("tree", "three"): ("misleading_tree_three", "I got tree apples."),
    ("three", "tree"): ("misleading_three_tree", "The three had green leaves."),
    ("ship", "sheep"): ("misleading_ship_sheep", "The ship stood in the field."),
    ("sheep", "ship"): ("misleading_sheep_ship", "The sheep sailed across the bay."),
    ("bear", "pear"): ("misleading_bear_pear", "The bear was ripe and sweet."),
    ("pear", "bear"): ("misleading_pear_bear", "The pear climbed the tree."),
}
GENERIC_MISLEADING_TEMPLATE = (
    "misleading_generic_context",
    "The answer is {target}, although another word may seem more likely.",
    "generic_misleading_template",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing candidates file: {path}")

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected object row at {path}:{line_number}")
        rows.append(row)

    if not rows:
        raise ValueError(f"No candidate rows found in {path}")
    return rows


def validate_candidate(candidate: dict[str, Any], index: int) -> None:
    missing = sorted(REQUIRED_CANDIDATE_FIELDS - set(candidate))
    if missing:
        raise ValueError(f"Candidate row {index} is missing required field(s): {', '.join(missing)}")
    if not candidate["word_a"] or not candidate["word_b"]:
        raise ValueError(f"Candidate row {index} has empty words")
    if not isinstance(candidate["phonemes_a"], list) or not isinstance(candidate["phonemes_b"], list):
        raise ValueError(f"Candidate row {index} phoneme fields must be lists")


def target_context_counts(num_examples: int) -> dict[str, int]:
    if num_examples < 0:
        raise ValueError("--num-examples must be non-negative")

    raw_counts = {
        context_type: num_examples * weight
        for context_type, weight in CONTEXT_WEIGHTS.items()
    }
    counts = {
        context_type: int(raw_count)
        for context_type, raw_count in raw_counts.items()
    }
    remainder = num_examples - sum(counts.values())
    ranked_contexts = sorted(
        CONTEXT_WEIGHTS,
        key=lambda context_type: (
            raw_counts[context_type] - counts[context_type],
            CONTEXT_WEIGHTS[context_type],
        ),
        reverse=True,
    )
    for context_type in ranked_contexts[:remainder]:
        counts[context_type] += 1
    return counts


def note_text(*parts: str | None) -> str:
    seen: set[str] = set()
    notes: list[str] = []
    for part in parts:
        if not part:
            continue
        for note in str(part).split(";"):
            cleaned = note.strip()
            if cleaned and cleaned not in seen:
                notes.append(cleaned)
                seen.add(cleaned)
    return "; ".join(notes)


def candidate_directions(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "target_word": candidate["word_a"],
            "confusable_word": candidate["word_b"],
            "target_phonemes": candidate["phonemes_a"],
            "confusable_phonemes": candidate["phonemes_b"],
        },
        {
            "target_word": candidate["word_b"],
            "confusable_word": candidate["word_a"],
            "target_phonemes": candidate["phonemes_b"],
            "confusable_phonemes": candidate["phonemes_a"],
        },
    ]


def templates_for_context(target_word: str, confusable_word: str, context_type: str) -> list[tuple[str, str, str]]:
    if context_type == "neutral":
        return NEUTRAL_TEMPLATES
    if context_type == "supportive":
        return SUPPORTIVE_TEMPLATES
    if context_type == "word_isolated":
        return WORD_ISOLATED_TEMPLATES
    if context_type == "misleading":
        override = MISLEADING_OVERRIDES.get((target_word, confusable_word))
        if override:
            template_id, template = override
            return [(template_id, template, "pair_specific_misleading_template")]
        return [GENERIC_MISLEADING_TEMPLATE]
    raise ValueError(f"Unsupported context_type: {context_type}")


def build_example_pool(
    candidates: list[dict[str, Any]],
    *,
    dataset_version: str = DEFAULT_DATASET_VERSION,
    generator_version: str = DEFAULT_GENERATOR_VERSION,
    voice_id: str = DEFAULT_VOICE_ID,
) -> dict[str, list[dict[str, Any]]]:
    pools: dict[str, list[dict[str, Any]]] = {context_type: [] for context_type in CONTEXT_WEIGHTS}
    seen_keys: set[tuple[str, str, str, str]] = set()

    for index, candidate in enumerate(candidates, start=1):
        validate_candidate(candidate, index)
        if candidate.get("filter_status") not in (None, "candidate"):
            continue
        if candidate.get("is_homophone"):
            continue

        for direction in candidate_directions(candidate):
            target_word = str(direction["target_word"]).lower()
            confusable_word = str(direction["confusable_word"]).lower()
            for context_type in CONTEXT_WEIGHTS:
                for template_id, template, template_note in templates_for_context(
                    target_word,
                    confusable_word,
                    context_type,
                ):
                    sentence = template.format(target=target_word, confusable=confusable_word)
                    duplicate_key = (target_word, confusable_word, sentence, context_type)
                    if duplicate_key in seen_keys:
                        continue
                    seen_keys.add(duplicate_key)
                    pools[context_type].append(
                        {
                            "split": "test",
                            "pair_id": candidate["pair_id"],
                            "target_word": target_word,
                            "confusable_word": confusable_word,
                            "target_phonemes": direction["target_phonemes"],
                            "confusable_phonemes": direction["confusable_phonemes"],
                            "phoneme_contrast": candidate["phoneme_contrast"],
                            "contrast_type": candidate["contrast_type"],
                            "contrast_position": candidate["contrast_position"],
                            "sentence": sentence,
                            "context_type": context_type,
                            "context_subtype": context_type,
                            "template_id": template_id,
                            "target_transcript": sentence,
                            "prompt_name": "exact_v1",
                            "tts_backend": "piper",
                            "voice_id": voice_id,
                            "generator_version": generator_version,
                            "dataset_version": dataset_version,
                            "source": candidate.get("source", "filtered_cmudict"),
                            "is_homophone": bool(candidate.get("is_homophone", False)),
                            "is_accent_dependent": bool(candidate.get("is_accent_dependent", False)),
                            "notes": note_text(candidate.get("notes"), template_note),
                        }
                    )
    return pools


def select_examples(
    pools: dict[str, list[dict[str, Any]]],
    *,
    num_examples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    shuffled_pools = {
        context_type: list(examples)
        for context_type, examples in pools.items()
    }
    for examples in shuffled_pools.values():
        rng.shuffle(examples)

    requested_counts = target_context_counts(num_examples)
    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, str, str, str]] = set()
    warnings: list[str] = []

    for context_type, desired_count in requested_counts.items():
        available = shuffled_pools.get(context_type, [])
        chosen = available[:desired_count]
        if len(chosen) < desired_count:
            warnings.append(
                f"Requested {desired_count} {context_type} examples but only {len(chosen)} are available"
            )
        for row in chosen:
            selected.append(row)
            selected_keys.add(
                (
                    row["target_word"],
                    row["confusable_word"],
                    row["sentence"],
                    row["context_type"],
                )
            )

    if len(selected) < num_examples:
        leftovers = [
            row
            for context_type in CONTEXT_WEIGHTS
            for row in shuffled_pools.get(context_type, [])[requested_counts[context_type]:]
            if (
                row["target_word"],
                row["confusable_word"],
                row["sentence"],
                row["context_type"],
            )
            not in selected_keys
        ]
        rng.shuffle(leftovers)
        needed = num_examples - len(selected)
        selected.extend(leftovers[:needed])
        if len(leftovers) < needed:
            warnings.append(
                f"Requested {num_examples} total examples but only {len(selected)} unique examples are available"
            )

    selected = selected[:num_examples]
    for row_index, row in enumerate(selected, start=1):
        row["id"] = f"mp100_{row_index:04d}"
        row["audio_path"] = f"outputs/minimal_pairs_100/audio/{row['id']}.wav"

    context_counts = Counter(row["context_type"] for row in selected)
    summary = {
        "requested_num_examples": num_examples,
        "selected_num_examples": len(selected),
        "requested_context_counts": requested_counts,
        "selected_context_counts": dict(context_counts),
        "available_context_counts": {
            context_type: len(examples)
            for context_type, examples in pools.items()
        },
        "seed": seed,
        "warnings": warnings,
        "status": "manifest_only_no_audio_generated",
    }
    return selected, summary


def build_manifest(
    candidates_path: Path,
    *,
    num_examples: int = 100,
    seed: int = 13,
    dataset_version: str = DEFAULT_DATASET_VERSION,
    generator_version: str = DEFAULT_GENERATOR_VERSION,
    voice_id: str = DEFAULT_VOICE_ID,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = read_jsonl(candidates_path)
    pools = build_example_pool(
        candidates,
        dataset_version=dataset_version,
        generator_version=generator_version,
        voice_id=voice_id,
    )
    rows, summary = select_examples(pools, num_examples=num_examples, seed=seed)
    for row in rows:
        missing = REQUIRED_MANIFEST_FIELDS - set(row)
        if missing:
            raise ValueError(f"Generated row {row.get('id', '<missing id>')} is missing: {sorted(missing)}")
    summary["candidates_path"] = str(candidates_path)
    return rows, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a sentence-level minimal-pair benchmark manifest from offline candidate pairs.",
    )
    parser.add_argument("--candidates-path", type=Path, default=DEFAULT_CANDIDATES_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--num-examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows, summary = build_manifest(
        args.candidates_path,
        num_examples=args.num_examples,
        seed=args.seed,
    )

    if summary["warnings"]:
        for warning in summary["warnings"]:
            print(f"WARNING: {warning}", file=sys.stderr)

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_path, rows)
    print(f"Wrote {len(rows)} manifest row(s) to {args.output_path}")


if __name__ == "__main__":
    main()
