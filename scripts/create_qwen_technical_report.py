#!/usr/bin/env python3
"""Create a paper-style technical report for the completed Qwen SFT experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1"
OUT = ROOT / "output/pdf/qwen_targeted_synthetic_speech_sft_technical_report.pdf"
INK = colors.HexColor("#111111")
GRAY = colors.HexColor("#555555")
LIGHT = colors.HexColor("#F1F1F1")
LINE = colors.HexColor("#969696")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def point_change(after: float, before: float) -> str:
    return f"{(after - before) * 100:+.2f} pp"


def setup_fonts() -> None:
    pdfmetrics.registerFont(TTFont("TimesNewRoman", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"))
    pdfmetrics.registerFont(TTFont("TimesNewRomanBold", "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"))
    pdfmetrics.registerFont(TTFont("TimesNewRomanItalic", "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf"))
    pdfmetrics.registerFont(TTFont("Arial", "/System/Library/Fonts/Supplemental/Arial.ttf"))
    pdfmetrics.registerFont(TTFont("ArialBold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))


def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle("title", fontName="TimesNewRomanBold", fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=5),
        "author": ParagraphStyle("author", fontName="TimesNewRoman", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=2),
        "affil": ParagraphStyle("affil", fontName="TimesNewRoman", fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=GRAY),
        "abstract_label": ParagraphStyle("abstract_label", fontName="TimesNewRomanBold", fontSize=10, leading=13),
        "abstract": ParagraphStyle("abstract", fontName="TimesNewRoman", fontSize=10, leading=13.5, alignment=TA_JUSTIFY),
        "heading": ParagraphStyle("heading", fontName="TimesNewRomanBold", fontSize=13.5, leading=17, spaceBefore=15, spaceAfter=6),
        "subheading": ParagraphStyle("subheading", fontName="TimesNewRomanBold", fontSize=11, leading=14, spaceBefore=9, spaceAfter=3),
        "body": ParagraphStyle("body", fontName="TimesNewRoman", fontSize=10.4, leading=14.4, alignment=TA_JUSTIFY, spaceAfter=7),
        "body_left": ParagraphStyle("body_left", fontName="TimesNewRoman", fontSize=10.4, leading=14.4, alignment=TA_LEFT, spaceAfter=7),
        "caption": ParagraphStyle("caption", fontName="TimesNewRoman", fontSize=8.8, leading=11.4, alignment=TA_JUSTIFY, textColor=GRAY, spaceBefore=4, spaceAfter=8),
        "table": ParagraphStyle("table", fontName="TimesNewRoman", fontSize=8.7, leading=11),
        "table_head": ParagraphStyle("table_head", fontName="TimesNewRomanBold", fontSize=8.5, leading=10.5, alignment=TA_CENTER),
        "equation": ParagraphStyle("equation", fontName="TimesNewRomanItalic", fontSize=10.2, leading=14, alignment=TA_CENTER, spaceBefore=4, spaceAfter=4),
        "small": ParagraphStyle("small", fontName="TimesNewRoman", fontSize=8.4, leading=10.5, textColor=GRAY),
    }


def P(text: str, st: ParagraphStyle) -> Paragraph:
    return Paragraph(text, st)


class PipelineFigure(Flowable):
    """Figure 1: data construction, SFT, and evaluation pipeline."""

    def __init__(self, width: float = 6.35 * inch) -> None:
        self.width = width
        self.height = 145

    def draw(self) -> None:
        c = self.canv
        c.setStrokeColor(INK)
        c.setFillColor(colors.white)
        c.setLineWidth(0.7)
        gap, h = 10, 56
        widths = [76, 91, 94, 87, 90]
        x, y = 0, 53
        labels = [
            ("Minimal-pair\nmanifest", "tree/three"),
            ("Phoneme-aware\nspeech synthesis", "Piper + phones"),
            ("Validated\nWAV + metadata", "3 voices"),
            ("Audio-to-text\nLoRA SFT", "Qwen Thinker"),
            ("Held-out\nevaluation", "base vs SFT"),
        ]
        for i, (box_w, (a, b)) in enumerate(zip(widths, labels)):
            c.roundRect(x, y, box_w, h, 3, stroke=1, fill=0)
            c.setFont("ArialBold", 8)
            for line_i, line in enumerate(a.split("\n")):
                c.drawCentredString(x + box_w / 2, y + 35 - line_i * 10, line)
            c.setFont("Arial", 7.3)
            c.setFillColor(GRAY)
            c.drawCentredString(x + box_w / 2, y + 12, b)
            c.setFillColor(INK)
            if i < len(widths) - 1:
                x1, x2, ym = x + box_w + 2, x + box_w + gap - 2, y + h / 2
                c.line(x1, ym, x2, ym)
                c.line(x2, ym, x2 - 4, ym + 3)
                c.line(x2, ym, x2 - 4, ym - 3)
            x += box_w + gap
        c.setFillColor(LIGHT)
        c.roundRect(0, 0, self.width, 33, 3, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont("Arial", 8.2)
        c.drawCentredString(self.width / 2, 19, "Phonemes control and document the generated audio; Qwen receives the WAV and an exact-transcription prompt.")
        c.setFont("ArialBold", 8.2)
        c.drawCentredString(self.width / 2, 8, "No target phoneme string is given to Qwen as an input hint.")


class ResultFigure(Flowable):
    """Figure 2: preservation comparison over all evaluation suites."""

    def __init__(self, rows: list[tuple[str, dict[str, Any], dict[str, Any]]], width: float = 6.35 * inch) -> None:
        self.rows = rows
        self.width = width
        self.height = 185

    def draw(self) -> None:
        c = self.canv
        left, right = 128, 20
        plot_w = self.width - left - right
        top = 150
        c.setFont("Arial", 8)
        c.setFillColor(GRAY)
        for tick in (0, 25, 50, 75, 100):
            x = left + plot_w * tick / 100
            c.setStrokeColor(colors.HexColor("#D1D1D1"))
            c.setLineWidth(0.45)
            c.line(x, 14, x, top)
            c.drawCentredString(x, top + 9, str(tick))
        c.setFillColor(INK)
        c.setFont("ArialBold", 8)
        c.drawRightString(left - 5, top + 9, "Preservation (%)")
        for i, (name, base, tuned) in enumerate(self.rows):
            y = top - 28 - i * 33
            c.setFillColor(INK)
            c.setFont("Arial", 8.8)
            c.drawRightString(left - 8, y - 2, name)
            bx = left + plot_w * base["minimal_pair_preservation_accuracy"]
            tx = left + plot_w * tuned["minimal_pair_preservation_accuracy"]
            c.setStrokeColor(colors.HexColor("#757575"))
            c.setLineWidth(2.2)
            c.line(bx, y, tx, y)
            c.setFillColor(colors.HexColor("#969696"))
            c.circle(bx, y, 4.2, fill=1, stroke=0)
            c.setFillColor(INK)
            c.circle(tx, y, 4.7, fill=1, stroke=0)
            c.setFillColor(GRAY)
            c.setFont("Arial", 7.5)
            c.drawCentredString(bx, y + 8, f"{base['minimal_pair_preservation_accuracy'] * 100:.1f}")
            c.setFillColor(INK)
            c.setFont("ArialBold", 7.5)
            c.drawCentredString(tx, y - 11, f"{tuned['minimal_pair_preservation_accuracy'] * 100:.1f}")
        c.setFillColor(colors.HexColor("#969696"))
        c.circle(left, 1, 3.7, fill=1, stroke=0)
        c.setFillColor(GRAY)
        c.setFont("Arial", 8)
        c.drawString(left + 7, -2, "Base Qwen")
        c.setFillColor(INK)
        c.circle(left + 80, 1, 3.7, fill=1, stroke=0)
        c.drawString(left + 87, -2, "SFT Qwen")


def table(rows: list[list[Paragraph]], widths: list[float], *, header: bool = True) -> Table:
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1 if header else 0)
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    t.setStyle(TableStyle(commands))
    return t


def footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.4)
    canvas.line(document.leftMargin, 0.46 * inch, letter[0] - document.rightMargin, 0.46 * inch)
    canvas.setFillColor(GRAY)
    canvas.setFont("TimesNewRoman", 8)
    canvas.drawString(document.leftMargin, 0.29 * inch, "Phoneme-Controlled Synthetic Speech SFT for Exact Transcription")
    canvas.drawRightString(letter[0] - document.rightMargin, 0.29 * inch, f"Page {document.page}")
    canvas.restoreState()


def build() -> None:
    setup_fonts()
    styles = make_styles()
    dev_base = read_json(RUN / "base_summary.json")
    dev_sft = read_json(RUN / "sft_summary.json")
    broad_base = read_json(RUN / "untouched_probes/broad_288/base_summary.json")
    broad_sft = read_json(RUN / "untouched_probes/broad_288/sft_summary.json")
    focused_base = read_json(RUN / "untouched_probes/focused_120/base_summary.json")
    focused_sft = read_json(RUN / "untouched_probes/focused_120/sft_summary.json")
    voice_base = read_json(RUN / "untouched_probes/multivoice_144/base_summary.json")
    voice_sft = read_json(RUN / "untouched_probes/multivoice_144/sft_summary.json")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=letter, leftMargin=0.82 * inch, rightMargin=0.82 * inch,
        topMargin=0.70 * inch, bottomMargin=0.68 * inch,
        title="Phoneme-Controlled Synthetic Speech SFT for Exact Transcription",
    )
    story: list[Any] = []

    story.extend([
        Spacer(1, 5),
        P("Phoneme-Controlled Synthetic Speech SFT for Exact Transcription", styles["title"]),
        P("A Controlled Minimal-Pair Study with Qwen2.5-Omni-3B", styles["author"]),
        P("Technical Report | Synthetic Phoneme Data Pipeline", styles["affil"]),
        Spacer(1, 14),
        HRFlowable(width="100%", thickness=0.8, color=INK, spaceAfter=8),
        P("Abstract", styles["abstract_label"]),
        P(
            "Audio-language models can transcribe an acoustically spoken but semantically unusual word as a more likely alternative. We study this behavior using a controlled synthetic-speech benchmark built from word-level confusable pairs such as <i>tree/three</i>, <i>cab/cap</i>, and <i>rice/rise</i>. The data-generation pipeline records word-level phoneme contrasts and Piper's synthesis representations, produces validated WAV audio in three voices, and formats audio-to-exact-transcript examples for supervised fine-tuning (SFT). We train a LoRA adapter on the Thinker component of Qwen2.5-Omni-3B using 1,452 synthetic training examples. On 264 held-out development examples, SFT improves spoken-word preservation from 71.97% to 91.67%, reduces paired-word autocorrection from 16.67% to 5.68%, and reduces word error rate from 22.84% to 2.11%. Improvements also transfer to three untouched probes: a broad 288-example probe, a focused 120-example weakness probe, and a 144-example multi-voice probe. These results show that, in a controlled synthetic setting, targeted audio SFT can substantially reduce semantic autocorrection and improve exact transcription of phonetic minimal-pair contrasts.",
            styles["abstract"],
        ),
        Spacer(1, 7),
        P("<b>Keywords:</b> synthetic speech; phoneme-controlled data; minimal pairs; audio-language models; supervised fine-tuning; transcription; semantic autocorrection", styles["small"]),
        P("1. Introduction", styles["heading"]),
        P(
            "A transcription system should report what was spoken, not what would make the most sense in context. This distinction becomes difficult when a target word is acoustically close to a more semantically plausible alternative. For example, an audio clip containing “Yesterday, we ordered <i>tree</i> coffees” may be transcribed as “three coffees.” The substitution is linguistically plausible, but it is an error with respect to the audio.",
            styles["body"],
        ),
        P(
            "This report describes a controlled experiment designed to test and reduce that behavior. The central question is whether SFT on phoneme-controlled synthetic speech can improve preservation of the acoustically spoken target word when sentence context favors a confusable alternative. The work operationalizes the problem at the word level, uses auditable synthetic audio, and compares the original and SFT-adapted versions of the same open-weight audio-language model.",
            styles["body"],
        ),
        P("2. Data Construction", styles["heading"]),
        P("2.1 Minimal-pair design", styles["subheading"]),
        P(
            "We constructed a targeted dataset around 11 confusable word-pair families: <i>tree/three</i>, <i>tin/thin</i>, <i>bat/pat</i>, <i>fan/van</i>, <i>lock/rock</i>, <i>pen/pin</i>, <i>pool/pull</i>, <i>cab/cap</i>, <i>rice/rise</i>, <i>leaf/leave</i>, and <i>bet/bed</i>. Both directions of each contrast were represented. Each record specifies the intended target word, the confusable alternative, the target transcript, the contrast type and position, and a sentence context label.",
            styles["body"],
        ),
        PipelineFigure(),
        P("Figure 1. End-to-end experimental pipeline. The phone-level information is used to create and audit the speech data; the SFT model receives audio and a transcription prompt rather than a target phone sequence.", styles["caption"]),
        P("2.2 Context design", styles["subheading"]),
        P(
            "Examples include neutral, supportive, misleading, and isolated-word contexts. The misleading condition is especially important: it makes the confusable alternative look more natural in the sentence, creating a direct test of whether the model will normalize the audio. For example, “Yesterday, we ordered tree coffees” was designed so that <i>three</i> is contextually attractive but acoustically incorrect if the audio contains <i>tree</i>.",
            styles["body"],
        ),
    ])

    story.extend([
        P("2.3 Phoneme-aware speech synthesis", styles["subheading"]),
        P(
            "The pipeline starts from text and generates synthetic speech with Piper. For each sentence, it records an eSpeak IPA-style representation, Piper's internal phoneme sequence, Piper's internal phoneme IDs, and the exact audio path. The pipeline additionally checks that the stored internal IDs match the IDs exposed by Piper during synthesis. Thus, the phone-level metadata is not merely a label attached after generation: it is tied to the representation used by the speech generator.",
            styles["body"],
        ),
        P(
            "For example, the manifest documents <i>tree</i> as T R IY and <i>three</i> as TH R IY, with a T/TH initial-consonant contrast. These values identify the intended minimal-pair distinction and allow later error analysis. They are not included as textual input to Qwen, because doing so would reveal information about the answer and would no longer test audio transcription.",
            styles["body"],
        ),
        P("2.4 Multi-voice expansion and splits", styles["subheading"]),
        P(
            "The base targeted manifest contained 484 training texts and 88 development texts. Each was synthesized in three voices (Amy, Lessac, and Ryan), yielding 1,452 training audio examples and 264 held-out development audio examples. Sentence-level train/development separation was preserved before voice expansion: none of the 88 development texts appeared in training.",
            styles["body"],
        ),
        table([
            [P("Dataset component", styles["table_head"]), P("Texts", styles["table_head"]), P("Voices", styles["table_head"]), P("Audio examples", styles["table_head"]), P("Role", styles["table_head"])],
            [P("Targeted training set", styles["table"]), P("484", styles["table"]), P("3", styles["table"]), P("1,452", styles["table"]), P("SFT optimization", styles["table"])],
            [P("Targeted development set", styles["table"]), P("88", styles["table"]), P("3", styles["table"]), P("264", styles["table"]), P("Primary held-out comparison", styles["table"])],
            [P("Broad probe", styles["table"]), P("-", styles["table"]), P("-", styles["table"]), P("288", styles["table"]), P("Untouched broader control", styles["table"])],
            [P("Focused weakness probe", styles["table"]), P("-", styles["table"]), P("-", styles["table"]), P("120", styles["table"]), P("Untouched known-weakness control", styles["table"])],
            [P("Multi-voice probe", styles["table"]), P("-", styles["table"]), P("-", styles["table"]), P("144", styles["table"]), P("Untouched acoustic/speaker control", styles["table"])],
        ], [1.52 * inch, 0.64 * inch, 0.64 * inch, 0.90 * inch, 2.65 * inch]),
        P("Table 1. Data partitions used for training and evaluation. The three probes were not used for SFT training.", styles["caption"]),
        P("3. Supervised Fine-Tuning", styles["heading"]),
        P("3.1 Training formulation", styles["subheading"]),
        P(
            "Each SFT example is a three-message conversation. The system instruction asks for exact transcription and explicitly tells the model not to correct grammar, meaning, or likely word choice. The user message contains the generated WAV audio and a short transcription request. The assistant target is the literal target transcript. The loss is computed only on the assistant transcript tokens.",
            styles["body"],
        ),
        table([
            [P("Component", styles["table_head"]), P("Content", styles["table_head"])],
            [P("System", styles["table"]), P("“Transcribe the provided audio exactly as spoken. Do not correct grammar, meaning, or likely word choice.”", styles["table"])],
            [P("User", styles["table"]), P("Synthetic WAV audio + “Transcribe this audio exactly as spoken. Return only the transcript.”", styles["table"])],
            [P("Assistant target", styles["table"]), P("Literal spoken transcript, e.g., “Yesterday, we ordered tree coffees.”", styles["table"])],
        ], [1.22 * inch, 5.13 * inch]),
        P("Table 2. Structure of a Qwen SFT example.", styles["caption"]),
        KeepTogether([
            P("3.2 Model and optimization", styles["subheading"]),
            P(
                "We fine-tuned Qwen2.5-Omni-3B using a LoRA adapter on the model's Thinker component. The base model was kept frozen. Training used bfloat16 precision, batch size 1, gradient accumulation of 8, a learning rate of 1e-5, and three epochs. The completed run used an NVIDIA A100-SXM4-40GB GPU. The final adapter is approximately 78 MB and can be loaded on top of the original Qwen checkpoint.",
                styles["body"],
            ),
        ]),
    ])

    story.extend([
        P("4. Evaluation Protocol", styles["heading"]),
        P(
            "For every evaluation example, Base Qwen and SFT Qwen receive the same audio and exact-transcription prompt. The evaluator compares the generated transcript with the record's target word, confusable word, and full target transcript. The comparison is complete for every item in each set; no prediction subset is used.",
            styles["body"],
        ),
        P("4.1 Metrics", styles["subheading"]),
        P(
            "<b>Minimal Pair Preservation Accuracy (MPPA)</b> measures whether the predicted transcript contains the target word. For N evaluation examples, it is the number of examples whose prediction contains the intended target word divided by N. Higher is better.",
            styles["body"],
        ),
        P("MPPA = (# predictions containing the target word) / N", styles["equation"]),
        P(
            "<b>Autocorrection Rate (AR)</b> measures the targeted failure: a prediction contains the confusable word and does not contain the target word. Lower is better.",
            styles["body"],
        ),
        P("AR = (# predictions containing confusable word but not target word) / N", styles["equation"]),
        P(
            "<b>Word Error Rate (WER)</b> measures full-sentence error. It is computed by aligning the reference and prediction token sequences and dividing insertions, deletions, and substitutions by the number of reference tokens. Lower is better; 0% denotes an exact transcript match.",
            styles["body"],
        ),
        P("WER = (substitutions + deletions + insertions) / # reference words", styles["equation"]),
        P("4.2 Tiny-overfit validation", styles["subheading"]),
        P(
            "Before the full run, we used an eight-example tiny-overfit check to validate the training pathway. Base Qwen preserved four targets and autocorrected three. The trained adapter preserved all eight targets with zero autocorrections and zero WER on those same eight training items. This verifies that the adapter can learn and that it is correctly attached; it is not treated as evidence of generalization.",
            styles["body"],
        ),
        KeepTogether([
            P("5. Results", styles["heading"]),
            P("5.1 Held-out development set", styles["subheading"]),
            P(
                "The primary result is the comparison on 264 held-out development examples. The SFT adapter improves target-word preservation by 19.70 percentage points, reduces paired-word autocorrection by 10.98 percentage points, and reduces full-transcript WER by 20.73 percentage points.",
                styles["body"],
            ),
        ]),
        table([
            [P("Model", styles["table_head"]), P("MPPA", styles["table_head"]), P("Autocorrection", styles["table_head"]), P("WER", styles["table_head"])],
            [P("Base Qwen", styles["table"]), P(f"{percent(dev_base['minimal_pair_preservation_accuracy'])} (190/264)", styles["table"]), P(f"{percent(dev_base['autocorrection_rate'])} (44/264)", styles["table"]), P(percent(dev_base["average_wer"]), styles["table"])],
            [P("SFT Qwen", styles["table"]), P(f"<b>{percent(dev_sft['minimal_pair_preservation_accuracy'])} (242/264)</b>", styles["table"]), P(f"<b>{percent(dev_sft['autocorrection_rate'])} (15/264)</b>", styles["table"]), P(f"<b>{percent(dev_sft['average_wer'])}</b>", styles["table"])],
            [P("SFT - Base", styles["table"]), P(f"<b>{point_change(dev_sft['minimal_pair_preservation_accuracy'], dev_base['minimal_pair_preservation_accuracy'])}</b>", styles["table"]), P(f"<b>{point_change(dev_sft['autocorrection_rate'], dev_base['autocorrection_rate'])}</b>", styles["table"]), P(f"<b>{point_change(dev_sft['average_wer'], dev_base['average_wer'])}</b>", styles["table"])],
        ], [1.18 * inch, 1.72 * inch, 1.82 * inch, 1.63 * inch]),
        P("Table 3. Primary held-out development results. Positive MPPA change is desirable; negative autocorrection and WER changes are desirable.", styles["caption"]),
        P(
            "The observed Base-Qwen errors align with the study hypothesis. Examples include <i>cab -> cap</i> in “Put your cab on before noon,” <i>rice -> rise</i> in “The water will rice by morning,” and <i>leaf -> leave</i> in semantically misleading contexts. After SFT, the number of direct paired-word substitutions decreases from 44 to 15 on the held-out set.",
            styles["body"],
        ),
    ])

    figure_rows = [
        ("Dev (264)", dev_base, dev_sft),
        ("Broad (288)", broad_base, broad_sft),
        ("Focused (120)", focused_base, focused_sft),
        ("Multi-voice (144)", voice_base, voice_sft),
    ]
    story.extend([
        P("5.2 Untouched probe results", styles["subheading"]),
        P(
            "We evaluated the SFT adapter on three additional probe suites that were not used during SFT. The broad probe tests a wider range of cases; the focused probe concentrates on known weak conditions; and the multi-voice probe tests speaker-conditioned variation. SFT improves preservation and reduces autocorrection in every probe.",
            styles["body"],
        ),
        ResultFigure(figure_rows),
        P("Figure 2. Target-word preservation for Base Qwen (gray) and SFT Qwen (black) across all held-out evaluation suites. Each horizontal segment connects the two values for the same evaluation set.", styles["caption"]),
        table([
            [P("Evaluation set", styles["table_head"]), P("Base MPPA", styles["table_head"]), P("SFT MPPA", styles["table_head"]), P("Base AR", styles["table_head"]), P("SFT AR", styles["table_head"]), P("Base WER", styles["table_head"]), P("SFT WER", styles["table_head"])],
            *[
                [
                    P(name, styles["table"]),
                    P(percent(base["minimal_pair_preservation_accuracy"]), styles["table"]),
                    P(f"<b>{percent(sft['minimal_pair_preservation_accuracy'])}</b>", styles["table"]),
                    P(percent(base["autocorrection_rate"]), styles["table"]),
                    P(f"<b>{percent(sft['autocorrection_rate'])}</b>", styles["table"]),
                    P(percent(base["average_wer"]), styles["table"]),
                    P(f"<b>{percent(sft['average_wer'])}</b>", styles["table"]),
                ]
                for name, base, sft in figure_rows
            ],
        ], [1.10 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch]),
        P("Table 4. Summary of all held-out results. AR = autocorrection rate. All values are calculated from complete prediction files saved with the imported A100 run.", styles["caption"]),
        P("6. Discussion", styles["heading"]),
        P(
            "The results support the intended intervention: targeted SFT on phoneme-controlled synthetic audio can reduce semantic autocorrection in this setting. The gains are not limited to the tiny-overfit check or the primary development split. They persist on broader, focused, and multi-voice probe sets. The largest preservation gain occurs on the focused weakness probe, where MPPA increases from 66.67% to 86.67% and autocorrection decreases from 25.00% to 10.00%.",
            styles["body"],
        ),
        P(
            "The remaining errors are informative. They are concentrated around difficult contrasts, especially <i>cab/cap</i>, with additional failures involving <i>leaf/leave</i> and <i>pen/pin</i>. This provides a data-driven path for a next intervention: create additional, diverse examples for the remaining difficult contrasts while keeping a new untouched test set.",
            styles["body"],
        ),
        P("7. Limitations", styles["heading"]),
        P(
            "This is a controlled synthetic-speech experiment. The results do not by themselves establish transfer to arbitrary human speakers, microphones, noise conditions, dialects, or spontaneous speech. The evaluation sets are held out from training, but they are constructed within the same general synthetic benchmark framework. The study also does not test explicit phoneme strings as a model input; such a condition would require a carefully designed inference-time phoneme source to avoid target leakage.",
            styles["body"],
        ),
        P("8. Reproducibility and Artifacts", styles["heading"]),
        P(
            "The local repository contains the generated data, the trained adapter, and complete evaluation artifacts. The canonical formatted training set is <font face='Courier'>outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/train.jsonl</font>; the held-out development set is the corresponding <font face='Courier'>dev.jsonl</font>. The trained adapter and predictions are located under <font face='Courier'>runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1/</font>. The run provenance records the A100 GPU, Python/PyTorch stack, Transformers version, PEFT version, and Qwen utility version used for the completed full run.",
            styles["body_left"],
        ),
        P("Conclusion", styles["heading"]),
        P(
            "We built a phoneme-controlled synthetic speech pipeline, used it to generate a targeted minimal-pair transcription dataset, and fine-tuned Qwen2.5-Omni-3B with a compact LoRA adapter. On the primary held-out set, SFT raised spoken-word preservation from 71.97% to 91.67% and reduced direct paired-word autocorrection from 16.67% to 5.68%. Consistent improvements on three untouched probes indicate that the learned behavior generalizes beyond the immediate development set within this synthetic benchmark. The study therefore provides evidence that targeted synthetic audio SFT can make an audio-language model more faithful to acoustically spoken words when semantic context is misleading.",
            styles["body"],
        ),
    ])

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
