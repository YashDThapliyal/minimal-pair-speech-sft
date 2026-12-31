#!/usr/bin/env python3
"""Create a plain-language PDF report for the targeted Qwen speech SFT study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = REPO_ROOT / "runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1"
OUTPUT_PATH = REPO_ROOT / "output/pdf/qwen_targeted_synthetic_speech_sft_report.pdf"


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def points(after: float, before: float) -> str:
    return f"{(after - before) * 100:+.2f} points"


def clean_cell(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


class PipelineStrip(Flowable):
    """A compact black-and-white pipeline diagram that fits a Letter page."""

    stages = (
        "Choose\nword pairs",
        "Write\nchallenging sentences",
        "Generate\nsynthetic audio",
        "Train\nQwen adapter",
        "Compare\nbase vs SFT",
    )

    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width
        self.height = 71

    def draw(self) -> None:
        canvas = self.canv
        margin = 2
        gap = 13
        box_width = (self.width - 2 * margin - gap * 4) / 5
        box_height = 49
        y = 10
        canvas.setStrokeColor(colors.black)
        canvas.setLineWidth(0.9)
        canvas.setFont("Helvetica", 8.2)
        for index, label in enumerate(self.stages):
            x = margin + index * (box_width + gap)
            canvas.rect(x, y, box_width, box_height, stroke=1, fill=0)
            lines = label.split("\n")
            for line_index, line in enumerate(lines):
                canvas.drawCentredString(
                    x + box_width / 2,
                    y + box_height / 2 + 4 - line_index * 12,
                    line,
                )
            if index < len(self.stages) - 1:
                line_start = x + box_width + 2
                line_end = x + box_width + gap - 2
                mid_y = y + box_height / 2
                canvas.line(line_start, mid_y, line_end, mid_y)
                canvas.line(line_end, mid_y, line_end - 4, mid_y + 3)
                canvas.line(line_end, mid_y, line_end - 4, mid_y - 3)


def footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#B0B0B0"))
    canvas.setLineWidth(0.45)
    canvas.line(document.leftMargin, 0.48 * inch, letter[0] - document.rightMargin, 0.48 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(document.leftMargin, 0.31 * inch, "Targeted synthetic speech SFT experiment")
    canvas.drawRightString(letter[0] - document.rightMargin, 0.31 * inch, f"Page {document.page}")
    canvas.restoreState()


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=28,
            alignment=TA_LEFT,
            spaceAfter=9,
            textColor=colors.black,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11.5,
            leading=16,
            spaceAfter=16,
            textColor=colors.HexColor("#333333"),
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            spaceBefore=15,
            spaceAfter=7,
            textColor=colors.black,
        ),
        "subheading": ParagraphStyle(
            "Subheading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=14,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.7,
            leading=13.5,
            spaceAfter=6.5,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.3,
            textColor=colors.HexColor("#333333"),
        ),
        "table": ParagraphStyle(
            "Table",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.45,
            leading=10.7,
        ),
        "table_head": ParagraphStyle(
            "TableHead",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8.25,
            leading=10.3,
            alignment=TA_CENTER,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15.5,
            textColor=colors.black,
            spaceAfter=0,
        ),
        "number": ParagraphStyle(
            "Number",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=24,
            alignment=TA_CENTER,
        ),
        "number_label": ParagraphStyle(
            "NumberLabel",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=10,
            alignment=TA_CENTER,
        ),
    }


def metric_cards(s: dict[str, ParagraphStyle], dev_base: dict[str, Any], dev_sft: dict[str, Any]) -> Table:
    cards = [
        ("Preserved the spoken word", dev_base["minimal_pair_preservation_accuracy"], dev_sft["minimal_pair_preservation_accuracy"]),
        ("Changed it to the paired word", dev_base["autocorrection_rate"], dev_sft["autocorrection_rate"]),
        ("Whole-transcript error", dev_base["average_wer"], dev_sft["average_wer"]),
    ]
    card_cells = []
    for label, before, after in cards:
        direction = points(after, before)
        if label != "Preserved the spoken word":
            direction = points(after, before).replace("+", "")
        card_cells.append([
            Paragraph(percent(before) + " <b>to</b> " + percent(after), s["number"]),
            Paragraph(label, s["number_label"]),
            Paragraph(direction, s["number_label"]),
        ])
    containers = []
    for cell in card_cells:
        inner = Table(
            [[item] for item in cell],
            colWidths=[1.72 * inch],
            rowHeights=[0.40 * inch, 0.32 * inch, 0.22 * inch],
        )
        inner.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        containers.append(inner)
    outer = Table([containers], colWidths=[1.82 * inch] * 3, hAlign="LEFT")
    outer.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return outer


def results_table(s: dict[str, ParagraphStyle], rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> Table:
    header = [
        "Evaluation set",
        "Base: preserved",
        "SFT: preserved",
        "Base: changed word",
        "SFT: changed word",
        "Base WER",
        "SFT WER",
    ]
    table_rows: list[list[Paragraph]] = [[clean_cell(text, s["table_head"]) for text in header]]
    for name, base, sft in rows:
        table_rows.append([
            clean_cell(name, s["table"]),
            clean_cell(f"{percent(base['minimal_pair_preservation_accuracy'])}<br/>{base['preserved_target_count']}/{base['total_examples']}", s["table"]),
            clean_cell(f"<b>{percent(sft['minimal_pair_preservation_accuracy'])}</b><br/>{sft['preserved_target_count']}/{sft['total_examples']}", s["table"]),
            clean_cell(f"{percent(base['autocorrection_rate'])}<br/>{base['autocorrected_count']}/{base['total_examples']}", s["table"]),
            clean_cell(f"<b>{percent(sft['autocorrection_rate'])}</b><br/>{sft['autocorrected_count']}/{sft['total_examples']}", s["table"]),
            clean_cell(percent(base["average_wer"]), s["table"]),
            clean_cell(f"<b>{percent(sft['average_wer'])}</b>", s["table"]),
        ])
    table = Table(
        table_rows,
        colWidths=[1.25 * inch, 0.78 * inch, 0.78 * inch, 0.88 * inch, 0.88 * inch, 0.55 * inch, 0.55 * inch],
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
    ]))
    return table


def bullet(text: str, s: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph("- " + text, s["body"])


def build_report() -> None:
    if not RUN_ROOT.is_dir():
        raise FileNotFoundError(f"Missing imported Colab run: {RUN_ROOT}")

    dev_base = load_summary(RUN_ROOT / "base_summary.json")
    dev_sft = load_summary(RUN_ROOT / "sft_summary.json")
    probe_rows = []
    for display_name, directory in (
        ("Held-out dev set (264)", None),
        ("Broad probe (288)", "broad_288"),
        ("Focused weakness probe (120)", "focused_120"),
        ("Multi-voice probe (144)", "multivoice_144"),
    ):
        if directory is None:
            probe_rows.append((display_name, dev_base, dev_sft))
        else:
            probe_root = RUN_ROOT / "untouched_probes" / directory
            probe_rows.append((display_name, load_summary(probe_root / "base_summary.json"), load_summary(probe_root / "sft_summary.json")))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=letter,
        rightMargin=0.70 * inch,
        leftMargin=0.70 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Targeted Synthetic Speech Fine-Tuning: A Plain-Language Report",
        author="Synthetic Speech Minimal-Pair Data Pipeline",
    )
    s = styles()
    story: list[Any] = []

    # Page 1: direct answer first.
    story.extend([
        Paragraph("Can targeted synthetic speech teach a model to transcribe what it hears?", s["title"]),
        Paragraph(
            "This project tested whether an audio-language model writes the word that was actually spoken, even when a different word would make more sense in the sentence. It did. After training on carefully generated synthetic speech, Qwen made far fewer of these 'helpful' but incorrect changes on new audio it had never seen.",
            s["subtitle"],
        ),
        HRFlowable(width="100%", thickness=1.1, color=colors.black, spaceAfter=13),
        Paragraph("The problem in one example", s["heading"]),
        Paragraph(
            "Imagine the audio says: <b>“Yesterday, we ordered tree coffees.”</b> The sentence is strange, so a model may write <b>“three coffees”</b> instead. That is a transcription mistake: the model changed the spoken word to a more likely one. The goal was to teach the model to preserve <i>tree</i> because that is what the audio said.",
            s["body"],
        ),
        Table([
            [Paragraph("<b>Audio actually says</b><br/>Yesterday, we ordered <b>tree</b> coffees.", s["body"]),
             Paragraph("<b>Incorrect semantic correction</b><br/>Yesterday, we ordered <b>three</b> coffees.", s["body"]),
             Paragraph("<b>Desired transcript</b><br/>Keep the word <b>tree</b>.", s["body"])],
        ], colWidths=[1.85 * inch] * 3, hAlign="LEFT", style=TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])),
        Spacer(1, 12),
        Paragraph("What we did", s["heading"]),
        PipelineStrip(5.86 * inch),
        Spacer(1, 3),
        Paragraph(
            "We created synthetic audio for deliberately confusing word pairs, trained a small add-on for Qwen using that audio, and compared Qwen before and after training on completely separate evaluation audio.",
            s["body"],
        ),
        Paragraph("Main held-out result", s["heading"]),
        metric_cards(s, dev_base, dev_sft),
        Spacer(1, 9),
        Paragraph(
            "On 264 held-out examples, the trained model preserved the word actually spoken in <b>242 cases</b>, compared with <b>190 cases</b> for the original model.",
            s["callout"],
        ),
        Spacer(1, 10),
        PageBreak(),
    ])

    # Page 2: data creation.
    story.extend([
        Paragraph("1. How the training data were made", s["title"]),
        Paragraph("The data were designed so each example has a known sound-level contrast and a clear correct answer.", s["subtitle"]),
        Paragraph("Step 1 - Choose confusable word pairs", s["heading"]),
        Paragraph(
            "We selected 11 pairs whose words differ by a small speech sound change. Examples include <b>tree/three</b>, <b>cab/cap</b>, <b>rice/rise</b>, <b>leaf/leave</b>, <b>pen/pin</b>, and <b>pool/pull</b>. We used both directions of each pair, because a model can fail differently in each direction.",
            s["body"],
        ),
        Paragraph("Step 2 - Write sentences that test the model", s["heading"]),
        Paragraph(
            "For each target word, we wrote ordinary and deliberately misleading contexts. For example, 'tree coffees' is intentionally unusual because it tempts a language model to replace <i>tree</i> with <i>three</i>. This creates a controlled test of semantic autocorrection.",
            s["body"],
        ),
        Paragraph("Step 3 - Turn text into controlled speech", s["heading"]),
        Paragraph(
            "The synthetic speech pipeline sends each sentence through Piper. It records an IPA-style form, Piper's internal phone sequence, and the numeric phone IDs Piper uses. It then creates a WAV file and checks that the saved IDs match synthesis.",
            s["body"],
        ),
        Table([
            [Paragraph("<b>Example source record</b>", s["table_head"]), Paragraph("<b>Why it is stored</b>", s["table_head"])],
            [Paragraph("Target word: <b>tree</b><br/>Paired word: <b>three</b>", s["table"]), Paragraph("Names the correct spoken word and the tempting alternative.", s["table"])],
            [Paragraph("Target phones: <b>T R IY</b><br/>Paired phones: <b>TH R IY</b>", s["table"]), Paragraph("Documents the sound contrast: /t/ versus /th/ at the start of the word.", s["table"])],
            [Paragraph("Sentence: 'Yesterday, we ordered tree coffees.'", s["table"]), Paragraph("Defines the exact transcript Qwen should return.", s["table"])],
            [Paragraph("Piper internal phones and phone IDs", s["table"]), Paragraph("Provides an auditable record of what the speech generator used to make the WAV.", s["table"])],
            [Paragraph("WAV path, voice, duration, validation status", s["table"]), Paragraph("Lets us confirm that the audio exists, is usable, and can be traced back to its source.", s["table"])],
        ], colWidths=[2.56 * inch, 3.30 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
        Spacer(1, 1),
        Paragraph("Step 4 - Add voice variety", s["heading"]),
        Paragraph(
            "Every sentence was synthesized in three voices: Amy, Lessac, and Ryan. This helps test whether the model learns the speech distinction rather than only one voice. The final dataset contains 1,452 training audio examples and 264 separate development examples.",
            s["body"],
        ),
        Paragraph("Important clarification about phonemes", s["heading"]),
        Paragraph(
            "Phonemes controlled and documented the synthetic speech but were not shown to Qwen. Qwen received the WAV and an exact-transcription instruction. Showing the target phone string, such as T R IY, would hint at the answer rather than test listening.",
            s["body"],
        ),
        PageBreak(),
    ])

    # Page 3: model procedure.
    story.extend([
        Paragraph("2. What Qwen was trained to do", s["title"]),
        Paragraph("The model's job was straightforward: listen to the generated audio and return the exact words spoken.", s["subtitle"]),
        Paragraph("What one training example looked like", s["heading"]),
        Table([
            [Paragraph("<b>Part</b>", s["table_head"]), Paragraph("<b>Content</b>", s["table_head"])],
            [Paragraph("System instruction", s["table"]), Paragraph("'Transcribe the audio exactly as spoken. Do not correct grammar, meaning, or likely word choice.'", s["table"])],
            [Paragraph("Model input", s["table"]), Paragraph("The synthetic WAV file, plus a short request to transcribe it.", s["table"])],
            [Paragraph("Correct output", s["table"]), Paragraph("'Yesterday, we ordered tree coffees.'", s["table"])],
        ], colWidths=[1.38 * inch, 4.48 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])),
        Spacer(1, 8),
        Paragraph("The training method", s["heading"]),
        Paragraph(
            "We started from Qwen2.5-Omni-3B, an open model that can process audio. Instead of changing every model weight, we trained a small adapter using a method called LoRA. In plain language, LoRA adds a small set of learnable adjustments to the original model while keeping the original model unchanged. The trained adapter is about 78 MB, much smaller than the base model.",
            s["body"],
        ),
        Table([
            [Paragraph("<b>Training choice</b>", s["table_head"]), Paragraph("<b>What was done</b>", s["table_head"]), Paragraph("<b>Why</b>", s["table_head"])],
            [Paragraph("Base model", s["table"]), Paragraph("Qwen2.5-Omni-3B", s["table"]), Paragraph("It can take audio as input and produce text.", s["table"])],
            [Paragraph("Trainable part", s["table"]), Paragraph("LoRA adapter attached to Qwen's Thinker component", s["table"]), Paragraph("Keeps the experiment practical while targeting the part that produces text reasoning/transcription output.", s["table"])],
            [Paragraph("Training data", s["table"]), Paragraph("1,452 synthetic audio/transcript pairs", s["table"]), Paragraph("Provides repeated examples of controlled word contrasts across voices.", s["table"])],
            [Paragraph("Training schedule", s["table"]), Paragraph("3 passes through the training data", s["table"]), Paragraph("Lets the adapter learn the targeted behavior without creating a large new model.", s["table"])],
            [Paragraph("Training hardware", s["table"]), Paragraph("NVIDIA A100 GPU", s["table"]), Paragraph("The full audio training run was too large for the local laptop; local MPS remains useful for later small tests.", s["table"])],
        ], colWidths=[1.25 * inch, 2.12 * inch, 2.49 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
        Spacer(1, 10),
        Paragraph("A quick safety check before the full run", s["heading"]),
        Paragraph(
            "Before the long training run, we used eight examples as an intentional memorization check. Base Qwen preserved the target in 4 of 8 and changed it to the paired word in 3 of 8. After small-test training, the adapter preserved all 8. This confirmed that the adapter was connected correctly; the real test used separate audio never used in training.",
            s["body"],
        ),
        PageBreak(),
    ])

    # Page 4: evaluation definitions and dev result.
    story.extend([
        Paragraph("3. How we measured success", s["title"]),
        Paragraph("We used measures that directly answer whether the model preserved the word it heard.", s["subtitle"]),
        Paragraph("Metric 1 - Spoken-word preservation", s["heading"]),
        Paragraph(
            "For each audio example, we know the intended spoken word. Preservation is the share of transcripts that contain that word. Higher is better. If the audio says <i>tree</i> and Qwen writes <i>tree</i>, that example is preserved.",
            s["body"],
        ),
        Paragraph("Metric 2 - Semantic autocorrection", s["heading"]),
        Paragraph(
            "Autocorrection is the share of transcripts that contain the paired alternative instead of the spoken target. Lower is better. If the audio says <i>tree</i> and Qwen writes <i>three</i>, that is an autocorrection. This is the failure the project was designed to reduce.",
            s["body"],
        ),
        Paragraph("Metric 3 - Whole-transcript error (WER)", s["heading"]),
        Paragraph(
            "WER stands for word error rate. It compares the model's full transcript with the known correct transcript and counts insertions, deletions, and replacements at the word level. A WER of 0% means the full transcript matched exactly. Lower is better.",
            s["body"],
        ),
        Paragraph("Why there are several evaluation sets", s["heading"]),
        Paragraph(
            "A result is meaningful only if it works on examples the model did not memorize. We therefore evaluated Base Qwen and the adapter on a held-out development set, a broad probe, a focused probe built around known weak cases, and a multi-voice probe. None were used in training.",
            s["body"],
        ),
        Paragraph("Held-out development result: 264 examples", s["heading"]),
        metric_cards(s, dev_base, dev_sft),
        Spacer(1, 10),
        Paragraph(
            "The trained adapter increased preservation from <b>71.97%</b> to <b>91.67%</b>. It reduced direct word substitutions from <b>44</b> to <b>15</b> cases. It also reduced full-transcript error from <b>22.84%</b> to <b>2.11%</b>.",
            s["callout"],
        ),
        Spacer(1, 8),
        Paragraph("What a real base-model error looked like", s["heading"]),
        Table([
            [Paragraph("<b>Audio target</b>", s["table_head"]), Paragraph("<b>Base Qwen output</b>", s["table_head"]), Paragraph("<b>What went wrong</b>", s["table_head"])],
            [Paragraph("'Put your <b>cab</b> on before noon.'", s["table"]), Paragraph("'Put your <b>cap</b> on before noon.'", s["table"]), Paragraph("The sentence makes <i>cap</i> more likely, so the model changed what it heard.", s["table"])],
            [Paragraph("'The water will <b>rice</b> by morning.'", s["table"]), Paragraph("'The water will <b>rise</b> by morning.'", s["table"]), Paragraph("The model replaced the unusual target with a more natural word.", s["table"])],
        ], colWidths=[1.90 * inch, 1.90 * inch, 2.06 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
        PageBreak(),
    ])

    # Page 5: full results.
    story.extend([
        Paragraph("4. Results on all held-out tests", s["title"]),
        Paragraph("The improvement appeared not only in the main development set, but also in every independent probe.", s["subtitle"]),
        results_table(s, probe_rows),
        Spacer(1, 11),
        Paragraph("How to read the table", s["heading"]),
        Paragraph(
            "'Preserved' is better when it is higher: it means the model kept the word actually spoken. 'Changed word' is better when it is lower: it means the model did not swap in the paired alternative. WER is better when it is lower: it measures errors across the whole sentence.",
            s["body"],
        ),
        Paragraph("What changed most", s["heading"]),
        Table([
            [Paragraph("<b>Evaluation</b>", s["table_head"]), Paragraph("<b>Preservation improvement</b>", s["table_head"]), Paragraph("<b>Autocorrection reduction</b>", s["table_head"]), Paragraph("<b>Meaning</b>", s["table_head"])],
            [Paragraph("Dev (264)", s["table"]), Paragraph("+19.70 points", s["table"]), Paragraph("10.98 points lower", s["table"]), Paragraph("Strong improvement on new sentences from the same controlled dataset.", s["table"])],
            [Paragraph("Broad (288)", s["table"]), Paragraph("+10.42 points", s["table"]), Paragraph("7.64 points lower", s["table"]), Paragraph("The gain extends beyond the immediate held-out development set.", s["table"])],
            [Paragraph("Focused (120)", s["table"]), Paragraph("+20.00 points", s["table"]), Paragraph("15.00 points lower", s["table"]), Paragraph("The biggest gain appears on cases selected because Base Qwen was weak on them.", s["table"])],
            [Paragraph("Multi-voice (144)", s["table"]), Paragraph("+14.58 points", s["table"]), Paragraph("11.81 points lower", s["table"]), Paragraph("The improvement remains when different synthetic voices are used.", s["table"])],
        ], colWidths=[0.90 * inch, 1.15 * inch, 1.28 * inch, 2.53 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
        Spacer(1, 12),
        Paragraph("What the remaining errors tell us", s["heading"]),
        Paragraph(
            "The trained model still makes some mistakes. They are concentrated in a small number of difficult pairs, especially <b>cab/cap</b>, with additional failures in <b>leaf/leave</b> and <b>pen/pin</b>. This is useful: the errors identify exactly which contrasts should receive extra attention if the dataset is expanded in a future experiment.",
            s["body"],
        ),
        PageBreak(),
    ])

    # Page 6: conclusion and reproducibility.
    story.extend([
        Paragraph("5. What this project shows", s["title"]),
        Paragraph("A short plain-language conclusion, followed by the materials needed to inspect or reproduce the work.", s["subtitle"]),
        Paragraph("The conclusion", s["heading"]),
        Paragraph(
            "We used phoneme-controlled synthetic speech to create a benchmark where the audio says one word but the sentence context makes a paired word seem more likely. Base Qwen often made the exact error this setup was designed to expose: it changed the spoken word to the more natural-looking one. After targeted audio fine-tuning, Qwen preserved the spoken word much more often and produced more accurate transcripts overall.",
            s["body"],
        ),
        Paragraph(
            "In other words: the synthetic data successfully taught the model to rely more on the sound in the audio and less on a semantic guess when the two disagree.",
            s["callout"],
        ),
        Spacer(1, 13),
        Paragraph("What this does not yet prove", s["heading"]),
        bullet("The results are from a controlled synthetic-speech setting. They do not yet establish equal performance on unrestricted recordings of natural human speech.", s),
        bullet("The project did not give phoneme strings directly to Qwen. It tested audio transcription using speech that was generated and documented with phonetic information.", s),
        bullet("The project did not solve every contrast. The remaining difficult pairs provide concrete targets for a next round of focused data.", s),
        Paragraph("Saved artifacts", s["heading"]),
        Table([
            [Paragraph("<b>Artifact</b>", s["table_head"]), Paragraph("<b>Purpose</b>", s["table_head"])],
            [Paragraph("Formatted training data", s["table"]), Paragraph("<font face='Courier'>outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/train.jsonl</font><br/>1,452 audio/transcript training examples.", s["table"])],
            [Paragraph("Held-out data", s["table"]), Paragraph("<font face='Courier'>.../formatted/dev.jsonl</font> plus the separate broad, focused, and multi-voice probe JSONL files.", s["table"])],
            [Paragraph("Trained adapter", s["table"]), Paragraph("<font face='Courier'>runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1/checkpoints/adapter/</font>", s["table"])],
            [Paragraph("Results and provenance", s["table"]), Paragraph("<font face='Courier'>runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1/</font> contains base/SFT predictions, scores, summaries, the training config, and the runtime record.", s["table"])],
        ], colWidths=[1.55 * inch, 4.31 * inch], hAlign="LEFT", style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8B8B8B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
        Spacer(1, 13),
        HRFlowable(width="100%", thickness=0.8, color=colors.black, spaceAfter=8),
        Paragraph("Report basis: the imported A100 full-run artifacts and the generated dataset metadata in this repository. All result counts in this report come directly from the saved Base and SFT summary JSON files.", s["small"]),
    ])

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    build_report()
