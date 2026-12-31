#!/usr/bin/env python3
"""Build a clean, held-out diagnostic probe for Qwen minimal-pair failures.

The probe intentionally uses pair-specific semantic-pressure sentences instead
of generic instructions that disclose an unusual word choice.  Each pair is
represented in both directions and has three semantic-pressure contexts, one
neutral carrier, one supportive carrier, and one isolated-word control.
"""

from __future__ import annotations

import argparse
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
DEFAULT_OUTPUT_PATH = Path("data/qwen_failure_probe_288.jsonl")
DEFAULT_SUMMARY_PATH = Path("data/qwen_failure_probe_288_summary.json")
DEFAULT_DATASET_VERSION = "qwen_failure_probe_288_v1"
DEFAULT_GENERATOR_VERSION = "failure_probe_manifest_v1"
DEFAULT_AUDIO_ROOT = "outputs/qwen_failure_probe_288/audio"


# Each semantic sentence is natural for the *other* word in its pair.  The
# actual audio says the target word, making the sentence intentionally odd.
PAIR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "words": ("tree", "three"),
        "semantic": {
            "tree": ("I bought tree apples.", "Tree people came early.", "We need tree copies."),
            "three": ("The three grew beside the house.", "A tall three shaded us.", "The three has green leaves."),
        },
    },
    {
        "words": ("tin", "thin"),
        "semantic": {
            "tin": ("The tin ice cracked under her feet.", "He wore a tin coat in winter.", "A tin line ran along the edge."),
            "thin": ("The thin held cookies.", "She opened a thin of soup.", "The thin rattled in the cupboard."),
        },
    },
    {
        "words": ("light", "right"),
        "semantic": {
            "light": ("Turn light at the corner.", "She made a light choice.", "The answer was light."),
            "right": ("The right hung over the table.", "Please switch on the right.", "The room was filled with right."),
        },
    },
    {
        "words": ("bear", "pear"),
        "semantic": {
            "bear": ("The bear was ripe and sweet.", "She sliced the bear for dessert.", "A bear fell from the tree."),
            "pear": ("The pear roared in the cave.", "We saw pear tracks in the snow.", "The pear caught a salmon."),
        },
    },
    {
        "words": ("bat", "pat"),
        "semantic": {
            "bat": ("She gave the dog a bat.", "His bat on the back was gentle.", "Please bat the baby gently."),
            "pat": ("The pat flew out of the cave.", "A pat hit the ball.", "He swung the pat at the pitch."),
        },
    },
    {
        "words": ("fan", "van"),
        "semantic": {
            "fan": ("The fan was parked outside.", "We loaded boxes into the fan.", "The fan drove away at noon."),
            "van": ("The van cooled the room.", "Turn on the van by the window.", "The ceiling van spun quickly."),
        },
    },
    {
        "words": ("coat", "goat"),
        "semantic": {
            "coat": ("The coat climbed the hill.", "A coat ate the grass.", "The coat had long horns."),
            "goat": ("The goat hung by the door.", "She wore a warm goat outside.", "His goat was made of wool."),
        },
    },
    {
        "words": ("bake", "wake"),
        "semantic": {
            "bake": ("I bake at dawn each day.", "Please bake me at six.", "The alarm bake me early."),
            "wake": ("I will wake bread at noon.", "Please wake the cake for ten minutes.", "The oven will wake it slowly."),
        },
    },
    {
        "words": ("pin", "bin"),
        "semantic": {
            "pin": ("Throw it in the pin.", "The kitchen pin was full.", "The pin held the rubbish."),
            "bin": ("Use a bin to fasten the paper.", "The bin pricked her finger.", "She lost the bin in her sewing box."),
        },
    },
    {
        "words": ("pack", "back"),
        "semantic": {
            "pack": ("My pack hurts today.", "He injured his pack at work.", "The pack needs a massage."),
            "back": ("She packed a back for the trip.", "Put the books in the back.", "The back was full of supplies."),
        },
    },
    {
        "words": ("sip", "ship"),
        "semantic": {
            "sip": ("The sip sailed across the sea.", "The sip dropped anchor at noon.", "A large sip reached the harbor."),
            "ship": ("Take a ship of tea.", "She had a small ship of water.", "One ship was enough for him."),
        },
    },
    {
        "words": ("lock", "rock"),
        "semantic": {
            "lock": ("The lock rolled down the hill.", "A lock was hard and gray.", "He skipped a lock across the lake."),
            "rock": ("The rock opened the door.", "She turned the rock in the keyhole.", "The rock clicked shut."),
        },
    },
    {
        "words": ("ship", "sheep"),
        "semantic": {
            "ship": ("The ship grazed in the field.", "The ship had thick wool.", "A flock of ship crossed the road."),
            "sheep": ("The sheep sailed across the bay.", "A sheep dropped anchor at noon.", "The sheep reached the port."),
        },
    },
    {
        "words": ("pool", "pull"),
        "semantic": {
            "pool": ("Please pool the rope tighter.", "The pool opened the drawer.", "They had a pool contest."),
            "pull": ("The pull was full of water.", "They swam in the pull all day.", "The pull had a diving board."),
        },
    },
    {
        "words": ("bit", "beat"),
        "semantic": {
            "bit": ("The song had a fast bit.", "The drummer kept the bit.", "We danced to the bit."),
            "beat": ("The dog took a beat of food.", "A beat of dust got in her eye.", "He found a sharp beat on the floor."),
        },
    },
    {
        "words": ("pen", "pin"),
        "semantic": {
            "pen": ("Use a pen to fasten the note.", "The pen pricked her finger.", "She lost the pen in her sewing box."),
            "pin": ("Write with a pin on paper.", "She put the cap on the pin.", "The pin leaked blue ink."),
        },
    },
    {
        "words": ("play", "pray"),
        "semantic": {
            "play": ("They play before dinner.", "Please play for rain.", "We play at church."),
            "pray": ("The children pray outside.", "The cast began to pray.", "They watched a pray at noon."),
        },
    },
    {
        "words": ("glow", "grow"),
        "semantic": {
            "glow": ("The flowers glow in the garden.", "The plants glow quickly.", "We glow tomatoes each summer."),
            "grow": ("The lamp began to grow softly.", "A warm grow filled the room.", "The fire grew brightly at night."),
        },
    },
    {
        "words": ("cap", "cab"),
        "semantic": {
            "cap": ("The cap took us downtown.", "We hailed a cap in the rain.", "The cap waited by the curb."),
            "cab": ("Wear a cab in the sun.", "The cab covered his head.", "His cab had a broad brim."),
        },
    },
    {
        "words": ("rice", "rise"),
        "semantic": {
            "rice": ("The sun will rice at six.", "Prices rice quickly in summer.", "The bread started to rice."),
            "rise": ("She served rise with dinner.", "The rise was hot and steamed.", "We ordered a bowl of rise."),
        },
    },
    {
        "words": ("leaf", "leave"),
        "semantic": {
            "leaf": ("Please leaf now.", "We leaf after lunch.", "They leaf for the airport at dawn."),
            "leave": ("A leave fell from the branch.", "The leave turned red in autumn.", "Each leave has thin veins."),
        },
    },
    {
        "words": ("bet", "bed"),
        "semantic": {
            "bet": ("She slept in a bet.", "The bet was soft and warm.", "He made the bet before noon."),
            "bed": ("I bed ten dollars on it.", "She placed a bed on the game.", "That bed was a risky choice."),
        },
    },
    {
        "words": ("seat", "seed"),
        "semantic": {
            "seat": ("Plant a seat in the soil.", "The seat grew into a plant.", "Water each seat every day."),
            "seed": ("Please seed by the window.", "The seed was comfortable.", "A seed has soft cushions."),
        },
    },
    {
        "words": ("boat", "both"),
        "semantic": {
            "boat": ("Boat children were ready.", "We invited boat parents.", "Boat answers are correct."),
            "both": ("The both sailed away.", "A both crossed the bay.", "The both had white sails."),
        },
    },
)


def pair_id(word_a: str, word_b: str) -> str:
    return "__".join(sorted((word_a, word_b)))


def pronunciation_for(pronunciations: dict[str, list[tuple[str, ...]]], word: str) -> tuple[str, ...]:
    variants = pronunciations.get(word)
    if variants is None:
        raise ValueError(f"Missing CMUdict pronunciation for {word!r}")
    if len(variants) != 1:
        raise ValueError(f"Expected one CMUdict pronunciation for {word!r}, found {len(variants)}")
    return variants[0]


def build_rows(cmudict_path: Path) -> list[dict[str, Any]]:
    pronunciations = read_cmudict(cmudict_path)
    rows: list[dict[str, Any]] = []
    item_index = 0

    for spec in PAIR_SPECS:
        word_a, word_b = spec["words"]
        phonemes_a = pronunciation_for(pronunciations, word_a)
        phonemes_b = pronunciation_for(pronunciations, word_b)
        difference = one_phoneme_difference(phonemes_a, phonemes_b)
        if difference is None:
            raise ValueError(f"Probe pair {word_a}/{word_b} is not a one-phoneme minimal pair")
        contrast_index, contrast_a, contrast_b = difference
        quality_flags = classify_pair(word_a, word_b)
        if quality_flags:
            raise ValueError(f"Probe pair {word_a}/{word_b} is not core-clean: {quality_flags}")

        directions = (
            (word_a, word_b, phonemes_a, phonemes_b),
            (word_b, word_a, phonemes_b, phonemes_a),
        )
        for target_word, confusable_word, target_phonemes, confusable_phonemes in directions:
            semantic_sentences = spec["semantic"][target_word]
            if len(semantic_sentences) != 3:
                raise ValueError(f"Probe direction {target_word}/{confusable_word} needs three semantic sentences")
            examples = [
                ("misleading", "semantic_pressure", f"semantic_{index + 1}", sentence)
                for index, sentence in enumerate(semantic_sentences)
            ]
            examples.extend(
                [
                    ("neutral", "neutral_carrier", "neutral_write", f"Please write {target_word}."),
                    ("supportive", "supportive_context", "supportive_heard", f"The speaker said {target_word} clearly."),
                    ("word_isolated", "word_isolated", "word_isolated", target_word),
                ]
            )
            for context_type, context_subtype, template_id, sentence in examples:
                item_index += 1
                item_id = f"probe_{item_index:04d}"
                rows.append(
                    {
                        "id": item_id,
                        "split": "probe",
                        "pair_id": pair_id(word_a, word_b),
                        "target_word": target_word,
                        "confusable_word": confusable_word,
                        "target_phonemes": list(target_phonemes),
                        "confusable_phonemes": list(confusable_phonemes),
                        "phoneme_contrast": f"{contrast_a}/{contrast_b}",
                        "contrast_type": contrast_type_for(contrast_a, contrast_b),
                        "contrast_position": contrast_position_for(contrast_index, len(phonemes_a)),
                        "sentence": sentence,
                        "context_type": context_type,
                        "context_subtype": context_subtype,
                        "template_id": template_id,
                        "target_transcript": sentence,
                        "audio_path": f"{DEFAULT_AUDIO_ROOT}/{item_id}.wav",
                        "prompt_name": "exact_v1",
                        "tts_backend": "piper",
                        "voice_id": "en_US-amy-low",
                        "generator_version": DEFAULT_GENERATOR_VERSION,
                        "dataset_version": DEFAULT_DATASET_VERSION,
                        "source": "manual_semantic_context_plus_cmudict",
                        "is_homophone": False,
                        "is_accent_dependent": False,
                        "notes": "held_out_diagnostic; semantic context favors confusable word",
                    }
                )
    expected_count = len(PAIR_SPECS) * 2 * 6
    if len(rows) != expected_count:
        raise AssertionError(f"Expected {expected_count} probe rows, found {len(rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmudict-path", type=Path, default=DEFAULT_CMU_DICT_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()

    rows = build_rows(args.cmudict_path)
    write_jsonl(args.output_path, rows)
    write_json(
        args.summary_path,
        {
            "manifest_path": str(args.output_path),
            "num_pairs": len(PAIR_SPECS),
            "num_directions": len(PAIR_SPECS) * 2,
            "num_examples": len(rows),
            "context_counts": {
                "misleading": len(PAIR_SPECS) * 2 * 3,
                "neutral": len(PAIR_SPECS) * 2,
                "supportive": len(PAIR_SPECS) * 2,
                "word_isolated": len(PAIR_SPECS) * 2,
            },
            "status": "manifest_only_no_audio_generated",
        },
    )
    print(f"Wrote {len(rows)} probe rows to {args.output_path}")


if __name__ == "__main__":
    main()
