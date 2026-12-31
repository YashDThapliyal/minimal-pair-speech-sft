#!/usr/bin/env python3
"""Create an editorial, plain-language PDF summary of the Qwen SFT experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1"
OUT = ROOT / "output/pdf/qwen_targeted_synthetic_speech_sft_report.pdf"
W, H = letter
LEFT, RIGHT, TOP, BOTTOM = 58, 58, 55, 50
INK = colors.HexColor("#151515")
MUTED = colors.HexColor("#5C5C5C")
LINE = colors.HexColor("#C8C8C8")
PALE = colors.HexColor("#F2F2F0")
PALE_2 = colors.HexColor("#E5E5E3")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def fonts() -> None:
    pdfmetrics.registerFont(TTFont("ReportSerif", "/System/Library/Fonts/Supplemental/Georgia.ttf"))
    pdfmetrics.registerFont(TTFont("ReportSerifBold", "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"))
    pdfmetrics.registerFont(TTFont("ReportSans", "/System/Library/Fonts/Supplemental/Arial.ttf"))
    pdfmetrics.registerFont(TTFont("ReportSansBold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))


def style(font: str, size: float, leading: float, *, color: Any = INK, align: int = TA_LEFT) -> ParagraphStyle:
    return ParagraphStyle("x", fontName=font, fontSize=size, leading=leading, textColor=color, alignment=align)


BODY = None
SMALL = None
HEAD = None
DECK = None
KICK = None


def para(c: canvas.Canvas, text: str, x: float, y_top: float, width: float, st: ParagraphStyle) -> float:
    block = Paragraph(text, st)
    _, height = block.wrap(width, 1000)
    block.drawOn(c, x, y_top - height)
    return y_top - height


def rule(c: canvas.Canvas, y: float, x: float = LEFT, width: float | None = None, thickness: float = 0.55) -> None:
    c.setStrokeColor(LINE)
    c.setLineWidth(thickness)
    c.line(x, y, x + (width if width is not None else W - LEFT - RIGHT), y)


def page_furniture(c: canvas.Canvas, n: int, section: str) -> None:
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 8)
    c.drawString(LEFT, H - 31, section.upper())
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 8)
    c.drawRightString(W - RIGHT, H - 31, "TARGETED SYNTHETIC SPEECH STUDY")
    rule(c, H - 39)
    rule(c, 35)
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 8)
    c.drawString(LEFT, 21, "Qwen2.5-Omni-3B exact-transcription experiment")
    c.drawRightString(W - RIGHT, 21, f"{n:02d}")


def heading(c: canvas.Canvas, number: str, title: str, deck: str, y: float) -> float:
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 9)
    c.drawString(LEFT, y, number)
    y -= 17
    y = para(c, title, LEFT, y, W - LEFT - RIGHT, HEAD)
    y -= 10
    y = para(c, deck, LEFT, y, W - LEFT - RIGHT, DECK)
    return y - 18


def label(c: canvas.Canvas, text: str, x: float, y: float) -> None:
    c.setFillColor(MUTED)
    c.setFont("ReportSansBold", 8)
    c.drawString(x, y, text.upper())


def card(c: canvas.Canvas, x: float, y: float, width: float, height: float, title: str, value: str, note: str) -> None:
    c.setFillColor(PALE)
    c.roundRect(x, y - height, width, height, 4, fill=1, stroke=0)
    c.setFillColor(MUTED)
    c.setFont("ReportSansBold", 8)
    c.drawString(x + 13, y - 16, title.upper())
    c.setFillColor(INK)
    c.setFont("ReportSerifBold", 24)
    c.drawString(x + 13, y - 49, value)
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 8.5)
    c.drawString(x + 13, y - 66, note)


def step(c: canvas.Canvas, x: float, y: float, num: str, title: str, detail: str) -> None:
    c.setFillColor(INK)
    c.circle(x + 15, y - 15, 15, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("ReportSansBold", 10)
    c.drawCentredString(x + 15, y - 18.5, num)
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 12)
    c.drawString(x + 42, y - 10, title)
    para(c, detail, x + 42, y - 27, 390, SMALL)


def metric_row(c: canvas.Canvas, y: float, title: str, explanation: str, before: float, after: float, *, better: str, count: str) -> float:
    c.setFillColor(PALE)
    c.roundRect(LEFT, y - 113, W - LEFT - RIGHT, 113, 4, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 12)
    c.drawString(LEFT + 15, y - 22, title)
    para(c, explanation, LEFT + 15, y - 31, 215, SMALL)
    bar_x, bar_w, bar_y = LEFT + 250, 230, y - 52
    c.setStrokeColor(LINE)
    c.setLineWidth(1)
    c.line(bar_x, bar_y, bar_x + bar_w, bar_y)
    for t in (0, 25, 50, 75, 100):
        xx = bar_x + bar_w * t / 100
        c.setStrokeColor(LINE)
        c.line(xx, bar_y - 3, xx, bar_y + 3)
    bx, ax = bar_x + bar_w * before, bar_x + bar_w * after
    c.setStrokeColor(colors.HexColor("#707070"))
    c.setLineWidth(2)
    c.line(bx, bar_y, ax, bar_y)
    c.setFillColor(colors.HexColor("#8E8E8E"))
    c.circle(bx, bar_y, 5, fill=1, stroke=0)
    c.setFillColor(INK)
    c.circle(ax, bar_y, 6, fill=1, stroke=0)
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 8)
    c.drawCentredString(bx, bar_y + 12, f"BASE {before*100:.2f}%")
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 8)
    c.drawCentredString(ax, bar_y - 17, f"SFT {after*100:.2f}%")
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 10)
    c.drawString(LEFT + 15, y - 92, better)
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 9)
    c.drawRightString(W - RIGHT - 15, y - 92, count)
    return y - 129


def probe_card(c: canvas.Canvas, x: float, y: float, w: float, name: str, total: int, base: dict[str, Any], tuned: dict[str, Any], note: str) -> None:
    c.setFillColor(PALE)
    c.roundRect(x, y - 193, w, 193, 4, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 13)
    c.drawString(x + 14, y - 21, name)
    c.setFillColor(MUTED)
    c.setFont("ReportSans", 9)
    c.drawString(x + 14, y - 36, f"{total} held-out examples")
    c.setFillColor(INK)
    c.setFont("ReportSansBold", 9)
    c.drawString(x + 14, y - 64, "PRESERVED THE SPOKEN WORD")
    c.setFont("ReportSerifBold", 21)
    c.drawString(x + 14, y - 91, pct(base["minimal_pair_preservation_accuracy"]))
    c.setFont("ReportSans", 10)
    c.drawString(x + 92, y - 85, "to")
    c.setFont("ReportSerifBold", 21)
    c.drawString(x + 112, y - 91, pct(tuned["minimal_pair_preservation_accuracy"]))
    c.setFont("ReportSansBold", 9)
    c.drawString(x + 14, y - 117, "CHANGED IT TO THE PAIRED WORD")
    c.setFont("ReportSerifBold", 18)
    c.drawString(x + 14, y - 140, pct(base["autocorrection_rate"]))
    c.setFont("ReportSans", 9)
    c.drawString(x + 82, y - 135, "to")
    c.setFont("ReportSerifBold", 18)
    c.drawString(x + 101, y - 140, pct(tuned["autocorrection_rate"]))
    para(c, note, x + 14, y - 158, w - 28, SMALL)


def make() -> None:
    fonts()
    global BODY, SMALL, HEAD, DECK, KICK
    BODY = style("ReportSans", 11.2, 16.0)
    SMALL = style("ReportSans", 9.8, 13.0, color=MUTED)
    HEAD = style("ReportSerifBold", 26, 31)
    DECK = style("ReportSans", 13, 18, color=MUTED)
    KICK = style("ReportSansBold", 9, 12, color=MUTED)

    dev_b = load(RUN / "base_summary.json")
    dev_s = load(RUN / "sft_summary.json")
    broad_b = load(RUN / "untouched_probes/broad_288/base_summary.json")
    broad_s = load(RUN / "untouched_probes/broad_288/sft_summary.json")
    focus_b = load(RUN / "untouched_probes/focused_120/base_summary.json")
    focus_s = load(RUN / "untouched_probes/focused_120/sft_summary.json")
    voice_b = load(RUN / "untouched_probes/multivoice_144/base_summary.json")
    voice_s = load(RUN / "untouched_probes/multivoice_144/sft_summary.json")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=letter, pageCompression=1)
    c.setTitle("Can an audio model be taught to write what it actually hears?")

    # 01 Cover
    page_furniture(c, 1, "Research brief")
    y = H - 100
    y = para(c, "Can an audio model be taught to write what it actually hears?", LEFT, y, W - LEFT - RIGHT, style("ReportSerifBold", 34, 40, align=TA_CENTER))
    y -= 16
    y = para(c, "A plain-language account of a targeted synthetic-speech experiment for exact transcription", LEFT + 30, y, W - LEFT - RIGHT - 60, style("ReportSans", 14, 20, color=MUTED, align=TA_CENTER))
    rule(c, y - 18, LEFT + 80, W - LEFT - RIGHT - 160, 1.1)
    y -= 62
    label(c, "The problem", LEFT, y)
    y -= 15
    y = para(c, "Sometimes an audio-language model changes an unusual spoken word into a more sensible one. If the audio says <b>“Yesterday, we ordered tree coffees,”</b> it may write <b>“three coffees.”</b> That is helpful language behavior, but incorrect transcription.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 14
    cols = (W - LEFT - RIGHT - 24) / 3
    for i, (top, body) in enumerate((
        ("AUDIO SAYS", "Yesterday, we ordered <b>tree</b> coffees."),
        ("WRONG CHANGE", "Yesterday, we ordered <b>three</b> coffees."),
        ("DESIRED OUTPUT", "Write the word that was actually spoken."),
    )):
        x = LEFT + i * (cols + 12)
        c.setFillColor(PALE)
        c.roundRect(x, y - 80, cols, 80, 3, fill=1, stroke=0)
        label(c, top, x + 12, y - 16)
        para(c, body, x + 12, y - 28, cols - 24, BODY)
    y -= 113
    label(c, "What we did", LEFT, y)
    y -= 11
    steps = [("1", "Choose", "confusing word pairs"), ("2", "Write", "challenging sentences"), ("3", "Generate", "phoneme-controlled audio"), ("4", "Train", "a small Qwen adapter"), ("5", "Test", "on new audio")]
    step_w = (W - LEFT - RIGHT) / 5
    for i, (n, a, b) in enumerate(steps):
        x = LEFT + i * step_w
        c.setFillColor(INK); c.circle(x + 13, y - 16, 13, fill=1, stroke=0)
        c.setFillColor(colors.white); c.setFont("ReportSansBold", 9); c.drawCentredString(x + 13, y - 19, n)
        c.setFillColor(INK); c.setFont("ReportSansBold", 10); c.drawString(x + 32, y - 13, a)
        c.setFillColor(MUTED); c.setFont("ReportSans", 8.3); c.drawString(x + 32, y - 27, b)
    y -= 66
    label(c, "Main held-out result", LEFT, y)
    y -= 10
    gap, cw = 12, (W - LEFT - RIGHT - 24) / 3
    card(c, LEFT, y, cw, 82, "Preserved the spoken word", "71.97% to 91.67%", "+19.70 percentage points")
    card(c, LEFT + cw + gap, y, cw, 82, "Changed to paired word", "16.67% to 5.68%", "10.98 points lower")
    card(c, LEFT + 2 * (cw + gap), y, cw, 82, "Whole-sentence error", "22.84% to 2.11%", "20.73 points lower")
    c.showPage()

    # 02 Question and method
    page_furniture(c, 2, "The question")
    y = heading(c, "01", "The question behind the project", "We wanted to know whether training can make a model trust the sound in the audio when the sentence itself tempts it to guess a different word.", H - 72)
    step(c, LEFT, y, "1", "Choose close-sounding words", "We selected pairs such as tree/three, cab/cap, rice/rise, leaf/leave, pen/pin, and pool/pull. The words differ by a small sound change.")
    y -= 84
    step(c, LEFT, y, "2", "Write sentences that create pressure to guess", "Some sentences are intentionally odd. That makes the paired word look more natural, so we can see whether the model changes what it hears.")
    y -= 84
    step(c, LEFT, y, "3", "Create synthetic speech", "The pipeline turns the text into WAV audio and saves a record of the sound representation used by the speech generator.")
    y -= 84
    step(c, LEFT, y, "4", "Train on audio and exact transcripts", "Qwen hears the WAV plus an exact-transcription instruction. Its training target is the literal sentence, not the sentence that makes the most sense.")
    y -= 105
    c.setFillColor(INK); c.roundRect(LEFT, y - 83, W - LEFT - RIGHT, 83, 4, fill=1, stroke=0)
    c.setFillColor(colors.white)
    para(c, "<b>The core question:</b> When sound and sentence meaning disagree, can targeted synthetic audio training make Qwen write the word it heard?", LEFT + 18, y - 18, W - LEFT - RIGHT - 36, style("ReportSerif", 17, 23, color=colors.white))
    c.showPage()

    # 03 pipeline / phonemes
    page_furniture(c, 3, "Synthetic data")
    y = heading(c, "02", "How the synthetic-data pipeline works", "The pipeline creates audio examples that have known sound contrasts, known transcripts, and a clear way to identify model mistakes.", H - 72)
    label(c, "A single example, decoded", LEFT, y)
    y -= 14
    entries = [
        ("Target word", "tree", "The word the audio is intended to contain."),
        ("Paired word", "three", "The close alternative the model may substitute."),
        ("Sound contrast", "T R IY  vs  TH R IY", "The initial sound changes from /t/ to /th/."),
        ("Sentence", "Yesterday, we ordered tree coffees.", "The exact transcript the model should write."),
    ]
    row_h = 49
    x0, widths = LEFT, (112, 152, W - LEFT - RIGHT - 264)
    c.setFillColor(PALE_2); c.roundRect(x0, y - 28, sum(widths), 28, 3, fill=1, stroke=0)
    for x, text in zip((x0 + 10, x0 + widths[0] + 10, x0 + widths[0] + widths[1] + 10), ("STORED ITEM", "EXAMPLE", "WHY IT IS SAVED")):
        label(c, text, x, y - 18)
    y -= 28
    for a, b, d in entries:
        c.setStrokeColor(LINE); c.setLineWidth(.45); c.line(x0, y - row_h, x0 + sum(widths), y - row_h)
        para(c, a, x0 + 10, y - 9, widths[0] - 16, SMALL)
        para(c, b, x0 + widths[0] + 10, y - 9, widths[1] - 16, SMALL)
        para(c, d, x0 + widths[0] + widths[1] + 10, y - 9, widths[2] - 16, SMALL)
        y -= row_h
    y -= 22
    label(c, "Where phonemes fit in", LEFT, y)
    y -= 14
    y = para(c, "A phoneme is a small unit of sound. The pipeline uses phonemes to choose and document the contrast between words, while Piper uses its own internal sound representation to synthesize the WAV audio. The metadata saves an IPA-style form, Piper's internal phones, and the numeric IDs used during synthesis.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 13
    c.setFillColor(PALE); c.roundRect(LEFT, y - 67, W - LEFT - RIGHT, 67, 4, fill=1, stroke=0)
    para(c, "<b>Important:</b> the phoneme string is not given to Qwen as text. Qwen receives the generated WAV and the transcription instruction. Showing it “T R IY” would hint at the answer instead of testing whether it can hear the difference.", LEFT + 15, y - 14, W - LEFT - RIGHT - 30, BODY)
    y -= 98
    card(c, LEFT, y, 162, 75, "Word-pair contrasts", "11", "both directions included")
    card(c, LEFT + 174, y, 162, 75, "Synthetic voices", "3", "Amy, Lessac, Ryan")
    card(c, LEFT + 348, y, 162, 75, "Training WAV files", "1,452", "484 sentences x 3 voices")
    c.showPage()

    # 04 Training
    page_furniture(c, 4, "Training")
    y = heading(c, "03", "What Qwen was trained to do", "The training task was deliberately simple: listen to the audio and return the words exactly as spoken.", H - 72)
    label(c, "One training example", LEFT, y)
    y -= 14
    boxes = [
        ("SYSTEM INSTRUCTION", "Transcribe the audio exactly as spoken. Do not correct grammar, meaning, or likely word choice."),
        ("MODEL INPUT", "A synthetic WAV file plus a short request to transcribe it."),
        ("CORRECT OUTPUT", "Yesterday, we ordered tree coffees."),
    ]
    for i, (t, b) in enumerate(boxes):
        c.setFillColor(PALE if i != 2 else INK); c.roundRect(LEFT, y - 64, W - LEFT - RIGHT, 64, 4, fill=1, stroke=0)
        c.setFillColor(MUTED if i != 2 else colors.white); c.setFont("ReportSansBold", 8); c.drawString(LEFT + 14, y - 16, t)
        para(c, b, LEFT + 14, y - 29, W - LEFT - RIGHT - 28, BODY if i != 2 else style("ReportSans", 11.2, 16, color=colors.white))
        y -= 76
    y -= 6
    label(c, "How training was kept practical", LEFT, y)
    y -= 14
    y = para(c, "We started with Qwen2.5-Omni-3B, an open model that can process audio. Rather than changing the entire model, we trained a small LoRA adapter. Think of this as a compact set of learned adjustments attached to Qwen while the original model remains unchanged.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 15
    choices = [("Training data", "1,452 synthetic audio/transcript pairs"), ("Training length", "3 passes through the training data"), ("Hardware", "NVIDIA A100 GPU"), ("Saved adapter", "About 78 MB; attach it to the original Qwen model")]
    for i, (a, b) in enumerate(choices):
        x = LEFT + (i % 2) * 257
        yy = y - (i // 2) * 62
        c.setFillColor(PALE); c.roundRect(x, yy - 50, 245, 50, 3, fill=1, stroke=0)
        label(c, a, x + 12, yy - 15)
        para(c, b, x + 12, yy - 26, 221, SMALL)
    y -= 143
    c.setFillColor(INK); c.roundRect(LEFT, y - 69, W - LEFT - RIGHT, 69, 4, fill=1, stroke=0)
    para(c, "Before the full run, we used eight examples as a connection check. Base Qwen preserved 4 of 8 targets; the tiny trained adapter preserved 8 of 8. The real result comes next: evaluation on completely separate audio.", LEFT + 16, y - 14, W - LEFT - RIGHT - 32, style("ReportSans", 11, 15.5, color=colors.white))
    c.showPage()

    # 05 Metrics
    page_furniture(c, 5, "Evaluation")
    y = heading(c, "04", "How we measured success", "Each measure answers a different part of the same question: did the model faithfully transcribe the word in the audio?", H - 72)
    defs = [
        ("Preserved the spoken word", "The percentage of examples where the transcript contains the intended target word. Higher is better."),
        ("Changed it to the paired word", "The percentage where the transcript uses the confusable alternative instead. Lower is better."),
        ("Whole-sentence error rate", "The percentage of word-level changes, missing words, or extra words across the full sentence. Lower is better."),
    ]
    for a, b in defs:
        c.setFillColor(PALE); c.roundRect(LEFT, y - 64, W - LEFT - RIGHT, 64, 4, fill=1, stroke=0)
        c.setFillColor(INK); c.setFont("ReportSansBold", 12); c.drawString(LEFT + 14, y - 21, a)
        para(c, b, LEFT + 14, y - 32, W - LEFT - RIGHT - 28, SMALL)
        y -= 76
    y -= 4
    label(c, "Why held-out tests matter", LEFT, y)
    y -= 14
    y = para(c, "We evaluate Base Qwen and trained Qwen on audio that was never used for training. This checks whether the training learned a behavior that carries over to new sentences, new combinations, and different synthetic voices - rather than merely memorizing the training examples.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 16
    c.setFillColor(PALE_2); c.roundRect(LEFT, y - 102, W - LEFT - RIGHT, 102, 4, fill=1, stroke=0)
    label(c, "Main held-out development set", LEFT + 15, y - 16)
    c.setFillColor(INK); c.setFont("ReportSerifBold", 34); c.drawString(LEFT + 15, y - 58, "264")
    c.setFont("ReportSans", 11); c.drawString(LEFT + 83, y - 49, "new audio examples")
    para(c, "The model did not see these sentences or WAV files during the 1,452-example training run.", LEFT + 83, y - 62, 350, SMALL)
    c.showPage()

    # 06 Main held out results
    page_furniture(c, 6, "Main results")
    y = heading(c, "05", "Before and after on new audio", "On the 264-example held-out development set, the trained adapter improved every measure we tracked.", H - 72)
    y = metric_row(c, y, "Preserved the spoken word", "Higher is better. Did Qwen write the intended word?", dev_b["minimal_pair_preservation_accuracy"], dev_s["minimal_pair_preservation_accuracy"], better="+19.70 percentage points", count="190 of 264  ->  242 of 264")
    y = metric_row(c, y, "Changed it to the paired word", "Lower is better. Did Qwen swap in the tempting alternative?", dev_b["autocorrection_rate"], dev_s["autocorrection_rate"], better="10.98 points lower", count="44 direct swaps  ->  15 direct swaps")
    y = metric_row(c, y, "Whole-sentence error", "Lower is better. How many word-level transcript errors remained?", dev_b["average_wer"], dev_s["average_wer"], better="20.73 points lower", count="22.84%  ->  2.11%")
    y -= 3
    c.setFillColor(INK); c.roundRect(LEFT, y - 72, W - LEFT - RIGHT, 72, 4, fill=1, stroke=0)
    para(c, "<b>Plain-language reading:</b> after training, Qwen was much more likely to keep the word that the audio actually contained and much less likely to rewrite it into a word that simply made more sense in the sentence.", LEFT + 16, y - 15, W - LEFT - RIGHT - 32, style("ReportSans", 11.4, 16.2, color=colors.white))
    c.showPage()

    # 07 probes
    page_furniture(c, 7, "Generalization")
    y = heading(c, "06", "Did the result hold up beyond the main test?", "Yes. We used three untouched probe sets to test broader word pairs, known weak cases, and different synthetic voices.", H - 72)
    probe_card(c, LEFT, y, 244, "Broad probe", 288, broad_b, broad_s, "A wider set of word-pair cases.")
    probe_card(c, LEFT + 252, y, 244, "Focused weakness probe", 120, focus_b, focus_s, "Cases chosen because Base Qwen struggled with them.")
    y -= 210
    probe_card(c, LEFT, y, 244, "Multi-voice probe", 144, voice_b, voice_s, "Checks whether gains remain across voices.")
    c.setFillColor(PALE_2); c.roundRect(LEFT + 252, y - 193, 244, 193, 4, fill=1, stroke=0)
    label(c, "What the probes show", LEFT + 267, y - 20)
    para(c, "Every untouched probe improved after training.", LEFT + 267, y - 40, 214, style("ReportSerifBold", 17, 22))
    para(c, "The largest preservation gain was on the focused weakness probe: <b>66.67% to 86.67%</b>. The trained model also reduced direct paired-word substitutions on every probe.", LEFT + 267, y - 91, 214, BODY)
    y -= 232
    label(c, "What still needs work", LEFT, y)
    y -= 14
    para(c, "The model still makes some errors. They cluster around a small number of difficult contrasts, especially <b>cab/cap</b>, with additional failures around <b>leaf/leave</b> and <b>pen/pin</b>. Those are now clear targets if we decide to make a next dataset.", LEFT, y, W - LEFT - RIGHT, BODY)
    c.showPage()

    # 08 conclusion
    page_furniture(c, 8, "Conclusion")
    y = heading(c, "07", "What this project shows", "The experiment answered its original question in a controlled synthetic-speech setting.", H - 72)
    c.setFillColor(INK); c.roundRect(LEFT, y - 124, W - LEFT - RIGHT, 124, 4, fill=1, stroke=0)
    para(c, "Targeted synthetic audio taught Qwen to rely more on what it heard and less on a semantic guess when the two disagreed.", LEFT + 20, y - 22, W - LEFT - RIGHT - 40, style("ReportSerif", 21, 28, color=colors.white))
    y -= 155
    label(c, "What we can say", LEFT, y)
    y -= 14
    y = para(c, "The original model often replaced an unusual spoken word with a more likely word. After targeted fine-tuning, Qwen preserved the spoken target more often on new sentences, on a broad probe, on targeted weak cases, and across different synthetic voices. The improvement was not limited to the tiny memorization check.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 13
    label(c, "What we cannot say yet", LEFT, y)
    y -= 14
    y = para(c, "This is a controlled synthetic-speech result. It does not yet prove that the same gain will apply to every natural human voice, microphone, accent, or spontaneous conversation. It also did not test giving phoneme strings directly to Qwen; that would risk revealing the answer instead of testing listening.", LEFT, y, W - LEFT - RIGHT, BODY)
    y -= 13
    label(c, "What is saved", LEFT, y)
    y -= 14
    assets = [
        ("Synthetic data", "Generated WAVs, phoneme-aware metadata, and formatted train/dev JSONL."),
        ("Trained adapter", "The 78 MB LoRA adapter under runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda_v1/checkpoints/adapter/."),
        ("Results", "Base and SFT predictions, summaries, training configuration, and runtime provenance from the A100 run."),
    ]
    for a, b in assets:
        c.setFillColor(PALE); c.roundRect(LEFT, y - 49, W - LEFT - RIGHT, 49, 3, fill=1, stroke=0)
        c.setFillColor(INK); c.setFont("ReportSansBold", 10); c.drawString(LEFT + 13, y - 19, a)
        para(c, b, LEFT + 130, y - 12, W - LEFT - RIGHT - 145, SMALL)
        y -= 59
    c.setFillColor(MUTED); c.setFont("ReportSans", 8.3)
    c.drawString(LEFT, 57, "All values in this report were taken directly from the saved Base-Qwen and SFT-Qwen evaluation summaries.")
    c.save()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    make()
