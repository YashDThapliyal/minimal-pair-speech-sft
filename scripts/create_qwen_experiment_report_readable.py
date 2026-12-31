#!/usr/bin/env python3
"""Build a spacious, plain-language PDF report for the Qwen speech SFT study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Flowable, HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1"
OUT = ROOT / "output/pdf/qwen_targeted_synthetic_speech_sft_report.pdf"


def summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def s() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=26, leading=31, spaceAfter=13),
        "subtitle": ParagraphStyle("subtitle", parent=base["BodyText"], fontName="Helvetica", fontSize=14, leading=20, textColor=colors.HexColor("#333333"), spaceAfter=15),
        "section": ParagraphStyle("section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=22, leading=27, spaceAfter=10),
        "sub": ParagraphStyle("sub", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=11, spaceAfter=5),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=11.5, leading=16.6, spaceAfter=9),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName="Helvetica", fontSize=9.5, leading=12.5, spaceAfter=5),
        "table": ParagraphStyle("table", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=13),
        "thead": ParagraphStyle("thead", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=9.5, leading=12, alignment=TA_CENTER),
        "callout": ParagraphStyle("callout", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=13, leading=18),
        "card_num": ParagraphStyle("card_num", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=21, leading=24, alignment=TA_CENTER),
        "card_label": ParagraphStyle("card_label", parent=base["BodyText"], fontName="Helvetica", fontSize=9, leading=11, alignment=TA_CENTER),
    }


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#A5A5A5"))
    canvas.setLineWidth(0.4)
    canvas.line(doc.leftMargin, 0.47 * inch, letter[0] - doc.rightMargin, 0.47 * inch)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(doc.leftMargin, 0.29 * inch, "Targeted synthetic speech transcription study")
    canvas.drawRightString(letter[0] - doc.rightMargin, 0.29 * inch, f"Page {doc.page}")
    canvas.restoreState()


class Flow(Flowable):
    labels = ("Choose\nword pairs", "Write\nchallenging text", "Make\nsynthetic audio", "Train\na small adapter", "Test on\nnew audio")

    def __init__(self, width: float) -> None:
        self.width, self.height = width, 87

    def draw(self) -> None:
        c = self.canv
        gap, box_h = 15, 54
        box_w = (self.width - 4 * gap) / 5
        y = 16
        c.setLineWidth(0.85)
        c.setFont("Helvetica", 9.2)
        for i, label in enumerate(self.labels):
            x = i * (box_w + gap)
            c.rect(x, y, box_w, box_h)
            a, b = label.split("\n")
            c.drawCentredString(x + box_w / 2, y + 33, a)
            c.drawCentredString(x + box_w / 2, y + 19, b)
            if i < 4:
                x1, x2, mid = x + box_w + 2, x + box_w + gap - 2, y + box_h / 2
                c.line(x1, mid, x2, mid)
                c.line(x2, mid, x2 - 4, mid + 3)
                c.line(x2, mid, x2 - 4, mid - 3)


def box_table(rows: list[list[Any]], widths: list[float], *, header: bool = True, pad: int = 8) -> Table:
    table = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1 if header else 0)
    instructions = [
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8C8C8C")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
    ]
    if header:
        instructions.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9E9E9")))
    table.setStyle(TableStyle(instructions))
    return table


def card(label: str, before: str, after: str, note: str, styles: dict[str, ParagraphStyle]) -> Table:
    t = Table([
        [p(f"{before} to<br/>{after}", styles["card_num"])],
        [p(label, styles["card_label"])],
        [p(note, styles["card_label"])],
    ], colWidths=[1.72 * inch], rowHeights=[0.46 * inch, 0.32 * inch, 0.27 * inch])
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def cards(base: dict[str, Any], tuned: dict[str, Any], styles: dict[str, ParagraphStyle]) -> Table:
    vals = [
        card("kept the spoken word", pct(base["minimal_pair_preservation_accuracy"]), pct(tuned["minimal_pair_preservation_accuracy"]), "+19.70 percentage points", styles),
        card("changed it to the paired word", pct(base["autocorrection_rate"]), pct(tuned["autocorrection_rate"]), "10.98 points lower", styles),
        card("whole-sentence error", pct(base["average_wer"]), pct(tuned["average_wer"]), "20.73 points lower", styles),
    ]
    return Table([vals], colWidths=[1.86 * inch] * 3, hAlign="LEFT")


def make() -> None:
    if not RUN.exists():
        raise FileNotFoundError(RUN)
    base = summary(RUN / "base_summary.json")
    tuned = summary(RUN / "sft_summary.json")
    broad_base = summary(RUN / "untouched_probes/broad_288/base_summary.json")
    broad_tuned = summary(RUN / "untouched_probes/broad_288/sft_summary.json")
    focused_base = summary(RUN / "untouched_probes/focused_120/base_summary.json")
    focused_tuned = summary(RUN / "untouched_probes/focused_120/sft_summary.json")
    voice_base = summary(RUN / "untouched_probes/multivoice_144/base_summary.json")
    voice_tuned = summary(RUN / "untouched_probes/multivoice_144/sft_summary.json")
    styles = s()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.82 * inch, rightMargin=0.82 * inch, topMargin=0.76 * inch, bottomMargin=0.72 * inch, title="Targeted Synthetic Speech Fine-Tuning")
    story: list[Any] = []

    # 1. Clear executive overview.
    story += [
        p("Can an audio model be taught to write what it actually hears?", styles["title"]),
        p("A plain-language report on targeted synthetic speech training for exact transcription", styles["subtitle"]),
        HRFlowable(width="100%", thickness=1.0, color=colors.black, spaceAfter=15),
        p("The problem", styles["section"]),
        p("An audio-language model can sometimes make a 'helpful' change that is wrong for transcription. If the audio says <b>“Yesterday, we ordered tree coffees,”</b> the model may write <b>“three coffees”</b> because that sounds more sensible. The task here is not to make the sentence sensible. The task is to write the word that was spoken.", styles["body"]),
        box_table([
            [p("<b>Audio actually says</b><br/>Yesterday, we ordered <b>tree</b> coffees.", styles["table"]), p("<b>Wrong correction</b><br/>Yesterday, we ordered <b>three</b> coffees.", styles["table"]), p("<b>Correct transcript</b><br/>Keep the word <b>tree</b>.", styles["table"])],
        ], [1.82 * inch] * 3, header=False, pad=9),
        Spacer(1, 14),
        p("What we did", styles["section"]),
        Flow(5.70 * inch),
        p("We created phoneme-controlled synthetic speech for confusing word pairs, trained a small add-on for Qwen, then tested the original and trained models on new audio that was kept separate from training.", styles["body"]),
        p("The main result", styles["section"]),
        cards(base, tuned, styles),
        PageBreak(),
    ]

    # 2. High-level methodology.
    story += [
        p("1. The project in one page", styles["section"]),
        p("The project is a controlled test of a specific transcription failure: replacing a strange but spoken word with a more likely word.", styles["subtitle"]),
        p("First, choose pairs that sound close", styles["sub"]),
        p("We selected pairs such as <b>tree/three</b>, <b>cab/cap</b>, <b>rice/rise</b>, <b>leaf/leave</b>, <b>pen/pin</b>, and <b>pool/pull</b>. These pairs differ by a small change in the sound of the word.", styles["body"]),
        p("Then, make the surrounding sentence challenging", styles["sub"]),
        p("Some sentences are deliberately odd. This is important: the odd wording encourages a language model to guess the more natural-looking paired word. That lets us measure whether the model follows the audio or follows the sentence's meaning.", styles["body"]),
        p("Next, make synthetic speech", styles["sub"]),
        p("The text is sent through our speech pipeline. The pipeline creates a WAV audio file, records the sound representation used by the speech generator, and checks that the audio was generated correctly.", styles["body"]),
        p("Finally, train and compare", styles["sub"]),
        p("Qwen receives the audio plus an instruction to transcribe it exactly. We train it to output the literal transcript. We then compare the original Qwen and the trained Qwen on audio that neither version used during training.", styles["body"]),
        Spacer(1, 10),
        p("The central question", styles["section"]),
        p("When sound and sentence meaning disagree, can targeted audio training make Qwen rely more on the sound?", styles["callout"]),
        Spacer(1, 16),
        p("Answer: in this controlled synthetic setting, yes. The trained model was consistently more likely to preserve the word that was actually spoken.", styles["body"]),
        PageBreak(),
    ]

    # 3. Data creation and phonemes.
    story += [
        p("2. How the synthetic speech data were made", styles["section"]),
        p("The synthetic-data pipeline turns a known word contrast into an audio example with a clear correct answer.", styles["subtitle"]),
        p("A single example", styles["sub"]),
        box_table([
            [p("<b>Stored item</b>", styles["thead"]), p("<b>Example</b>", styles["thead"]), p("<b>Why it matters</b>", styles["thead"])],
            [p("Target word", styles["table"]), p("tree", styles["table"]), p("This is the word the audio is supposed to contain.", styles["table"])],
            [p("Paired word", styles["table"]), p("three", styles["table"]), p("This is the close alternative the model may incorrectly substitute.", styles["table"])],
            [p("Word sound labels", styles["table"]), p("tree: T R IY<br/>three: TH R IY", styles["table"]), p("This documents the small sound contrast: /t/ versus /th/.", styles["table"])],
            [p("Sentence", styles["table"]), p("Yesterday, we ordered tree coffees.", styles["table"]), p("This is the exact transcript we expect from Qwen.", styles["table"])],
        ], [1.38 * inch, 1.95 * inch, 2.37 * inch]),
        Spacer(1, 15),
        p("Where phonemes fit in", styles["sub"]),
        p("A phoneme is a small unit of sound. The pipeline uses phonemes to choose and document the contrast between two words, and Piper uses its internal sound representation to generate the synthetic speech. It saves an IPA-style representation, Piper's internal phones, and the numeric phone IDs used for synthesis.", styles["body"]),
        p("The phoneme sequence is <b>not</b> pasted into Qwen's prompt. That would give away the answer. Qwen has to distinguish the words from the generated audio itself.", styles["callout"]),
        Spacer(1, 14),
        p("Voice variety and dataset size", styles["sub"]),
        p("Each selected sentence was synthesized in three voices: Amy, Lessac, and Ryan. We used 484 distinct training sentences and 88 separate development sentences. This produced <b>1,452 training WAV files</b> and <b>264 held-out development WAV files</b>.", styles["body"]),
        PageBreak(),
    ]

    # 4. Training.
    story += [
        p("3. What Qwen was trained to do", styles["section"]),
        p("The training task is intentionally simple: listen to the audio and write the words exactly as spoken.", styles["subtitle"]),
        box_table([
            [p("<b>Part of one training example</b>", styles["thead"]), p("<b>What Qwen sees or produces</b>", styles["thead"])],
            [p("Instruction", styles["table"]), p("'Transcribe the audio exactly as spoken. Do not correct grammar, meaning, or likely word choice.'", styles["table"])],
            [p("Input", styles["table"]), p("One synthetic WAV audio file, plus the transcription request.", styles["table"])],
            [p("Correct answer", styles["table"]), p("'Yesterday, we ordered tree coffees.'", styles["table"])],
        ], [2.05 * inch, 3.75 * inch]),
        Spacer(1, 16),
        p("How training was kept practical", styles["sub"]),
        p("We started with Qwen2.5-Omni-3B, an open model that can process audio. Instead of changing the entire model, we trained a small adapter using LoRA. In plain language, this is a compact set of learnable adjustments attached to the original model. The original Qwen weights stay unchanged; the final adapter is about 78 MB.", styles["body"]),
        box_table([
            [p("<b>Choice</b>", styles["thead"]), p("<b>What we used</b>", styles["thead"])],
            [p("Training examples", styles["table"]), p("1,452 synthetic audio/transcript pairs", styles["table"])],
            [p("Training length", styles["table"]), p("3 full passes through the training data", styles["table"])],
            [p("Training hardware", styles["table"]), p("NVIDIA A100 GPU", styles["table"])],
            [p("Learned artifact", styles["table"]), p("A 78 MB LoRA adapter that can be attached to the original Qwen model", styles["table"])],
        ], [2.05 * inch, 3.75 * inch]),
        Spacer(1, 16),
        p("A small check before the full run", styles["sub"]),
        p("We first trained on eight examples on purpose. The original model kept the spoken word in 4 of 8 cases and substituted the paired word in 3 of 8. The small trained adapter got all 8 correct. This only showed that the training connection worked; it was not the final result. The real evaluation used new, held-out audio.", styles["body"]),
        PageBreak(),
    ]

    # 5. Metrics and dev result.
    story += [
        p("4. How we judged the models", styles["section"]),
        p("Each measure answers a different part of the same question: did the model write what the audio said?", styles["subtitle"]),
        p("Spoken-word preservation", styles["sub"]),
        p("This is the percentage of examples where the transcript includes the intended spoken word. If the audio says <i>tree</i> and the model writes <i>tree</i>, it is preserved. Higher is better.", styles["body"]),
        p("Semantic autocorrection", styles["sub"]),
        p("This is the percentage of examples where the model writes the paired alternative instead. If the audio says <i>tree</i> and the model writes <i>three</i>, that is an autocorrection. Lower is better.", styles["body"]),
        p("Whole-sentence error rate", styles["sub"]),
        p("This compares the full predicted sentence with the known correct sentence. It counts word replacements, missing words, and extra words. A score of 0% means the whole transcript matched exactly. Lower is better.", styles["body"]),
        Spacer(1, 13),
        p("The main held-out test: 264 new examples", styles["section"]),
        cards(base, tuned, styles),
        Spacer(1, 14),
        p("The trained model preserved the target in <b>242 of 264</b> cases, compared with <b>190 of 264</b> for the original model. It also made far fewer direct swaps to the paired word: <b>15</b> instead of <b>44</b>.", styles["callout"]),
        PageBreak(),
    ]

    # 6. Dev examples + probe table.
    story += [
        p("5. What changed after training", styles["section"]),
        p("The result is easiest to understand by looking at the exact kind of error the training was designed to reduce.", styles["subtitle"]),
        box_table([
            [p("<b>Audio target</b>", styles["thead"]), p("<b>Original Qwen output</b>", styles["thead"]), p("<b>What happened</b>", styles["thead"])],
            [p("Put your <b>cab</b> on before noon.", styles["table"]), p("Put your <b>cap</b> on before noon.", styles["table"]), p("The model replaced an odd spoken word with a more natural one.", styles["table"])],
            [p("The water will <b>rice</b> by morning.", styles["table"]), p("The water will <b>rise</b> by morning.", styles["table"]), p("The model followed sentence meaning instead of the word in the audio.", styles["table"])],
        ], [1.87 * inch, 1.87 * inch, 2.06 * inch]),
        Spacer(1, 18),
        p("Did this hold up beyond the main development set?", styles["section"]),
        p("Yes. We ran three additional probe sets that were not used for training. They tested broader contrasts, known weak cases, and different synthetic voices.", styles["body"]),
        box_table([
            [p("<b>New test set</b>", styles["thead"]), p("<b>Original Qwen</b>", styles["thead"]), p("<b>Trained Qwen</b>", styles["thead"]), p("<b>What it checks</b>", styles["thead"])],
            [p("Broad probe<br/>288 examples", styles["table"]), p(f"Preserved: {pct(broad_base['minimal_pair_preservation_accuracy'])}<br/>Changed word: {pct(broad_base['autocorrection_rate'])}", styles["table"]), p(f"Preserved: <b>{pct(broad_tuned['minimal_pair_preservation_accuracy'])}</b><br/>Changed word: <b>{pct(broad_tuned['autocorrection_rate'])}</b>", styles["table"]), p("A wider selection of minimal-pair cases.", styles["table"])],
            [p("Focused probe<br/>120 examples", styles["table"]), p(f"Preserved: {pct(focused_base['minimal_pair_preservation_accuracy'])}<br/>Changed word: {pct(focused_base['autocorrection_rate'])}", styles["table"]), p(f"Preserved: <b>{pct(focused_tuned['minimal_pair_preservation_accuracy'])}</b><br/>Changed word: <b>{pct(focused_tuned['autocorrection_rate'])}</b>", styles["table"]), p("Cases chosen because the original model struggled with them.", styles["table"])],
            [p("Multi-voice probe<br/>144 examples", styles["table"]), p(f"Preserved: {pct(voice_base['minimal_pair_preservation_accuracy'])}<br/>Changed word: {pct(voice_base['autocorrection_rate'])}", styles["table"]), p(f"Preserved: <b>{pct(voice_tuned['minimal_pair_preservation_accuracy'])}</b><br/>Changed word: <b>{pct(voice_tuned['autocorrection_rate'])}</b>", styles["table"]), p("Whether the gain remains across synthetic voices.", styles["table"])],
        ], [1.2 * inch, 1.36 * inch, 1.36 * inch, 1.88 * inch]),
        Spacer(1, 13),
        p("Every independent probe improved after training. The biggest preservation gain was on the focused weakness probe: <b>66.67% to 86.67%</b>.", styles["callout"]),
        PageBreak(),
    ]

    # 7. Interpretation + limits and assets.
    story += [
        p("6. What the results mean", styles["section"]),
        p("The experiment succeeded at its stated goal in a controlled synthetic setting.", styles["subtitle"]),
        p("What we can say", styles["sub"]),
        p("Phoneme-controlled synthetic speech created a useful training signal for this transcription behavior. The original model often changed an unusual but spoken word into a more likely word. After targeted audio training, it did that much less often on new sentences, focused weak cases, and different synthetic voices.", styles["body"]),
        p("In short: targeted synthetic audio made Qwen more likely to preserve what it heard when sound and sentence meaning disagreed.", styles["callout"]),
        Spacer(1, 16),
        p("What remains difficult", styles["sub"]),
        p("The trained model did not become perfect. Its remaining mistakes cluster around a few contrasts, especially <b>cab/cap</b>, with additional failures in <b>leaf/leave</b> and <b>pen/pin</b>. These are useful next targets because the evaluation tells us exactly where to focus additional data if we choose to expand the study.", styles["body"]),
        p("What this does not claim", styles["sub"]),
        p("This study uses controlled synthetic audio. It does not yet show that the same improvement will transfer to all natural human recordings, accents, microphones, or spontaneous speech. It also does not test feeding phoneme strings to Qwen; that would risk revealing the answer instead of testing transcription.", styles["body"]),
        Spacer(1, 10),
        p("Materials saved with the project", styles["sub"]),
        box_table([
            [p("<b>Material</b>", styles["thead"]), p("<b>What it contains</b>", styles["thead"])],
            [p("Synthetic data", styles["table"]), p("Generated WAV audio, source metadata, and formatted Qwen training and development JSONL files.", styles["table"])],
            [p("Trained model add-on", styles["table"]), p("The LoRA adapter under <font face='Courier'>runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1/checkpoints/adapter/</font>.", styles["table"])],
            [p("Results", styles["table"]), p("Base and trained predictions, scores, summary files, training configuration, and runtime provenance in the imported full-run folder.", styles["table"])],
        ], [1.75 * inch, 4.05 * inch]),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    make()
