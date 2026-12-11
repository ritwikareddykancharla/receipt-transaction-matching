"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

The .excalidraw file opens and edits at excalidraw.com; the SVG is the copy shown in the README.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "Combined receipt matcher",
    "Black: decision path.   Gray: extraction study.   Red dashed: model call fails or reply is unusable.",
)

d.box("receipt", 40, 260, 240, 140, "Receipt\nOCR text and image\n(SROIE, CORD)", bg=BG_GRAY, size=15)
d.box(
    "rx",
    340,
    210,
    260,
    100,
    "Rules extractor\nmerchant, date, total\nfrom OCR text",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=15,
)
d.box(
    "mx",
    340,
    420,
    260,
    120,
    "Model extractor\nHaiku 5.5 reads OCR text\nor the image",
    bg=BG_VIOLET,
    stroke=STROKE_VIOLET,
    size=15,
)
d.box(
    "feed", 640, 60, 220, 90, "Card feed slice\n10 to 19 charges", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15
)
d.box(
    "score",
    640,
    210,
    220,
    100,
    "Feature scorer\namount, date, merchant\nweighted, ranked",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=15,
)
d.box("study", 640, 420, 220, 120, "Field precision\nand recall against\nlabels", bg=BG_GRAY, size=15)
d.box("router", 940, 210, 220, 100, "Band router\ntop score and margin\n(tuned on dev)", size=15)
d.box("accept", 1240, 90, 260, 80, "Matched\nno model call", bg=BG_GREEN, stroke=STROKE_GREEN, size=15)
d.box("reject", 1240, 220, 260, 80, "No match\nno model call", bg=BG_GREEN, stroke=STROKE_GREEN, size=15)
d.box(
    "adj",
    940,
    420,
    220,
    120,
    'Adjudicator\nHaiku 5.5: top 5 with\nscores, OCR text,\n"none" allowed',
    bg=BG_VIOLET,
    stroke=STROKE_VIOLET,
    size=15,
)
d.box("dec", 1240, 440, 260, 80, "Model's choice\nor no match", bg=BG_GREEN, stroke=STROKE_GREEN, size=15)
d.box("fail", 940, 620, 220, 80, "Bedrock error or\nunreadable reply", bg=BG_RED, stroke=RED, size=15)
d.box("failout", 1240, 620, 260, 80, "Recorded as no match\n(path llm_error)", bg=BG_RED, stroke=RED, size=15)
d.box(
    "others",
    40,
    620,
    820,
    80,
    "Other arms. Rules matcher: scorer plus one threshold and margin, never calls a model.\n"
    "LLM alone: OCR text and every charge in the slice, one model call per receipt.",
    bg="#ffffff",
    size=15,
)

d.arrow([(280, 260), (340, 260)], start="receipt", end="rx")
d.arrow(
    [(160, 400), (160, 480), (340, 480)],
    start="receipt",
    end="mx",
    color=GRAY,
    label="study arm",
    label_at=(176, 440),
)
d.arrow([(600, 260), (640, 260)], start="rx", end="score")
d.arrow([(750, 150), (750, 210)], start="feed", end="score")
d.arrow([(600, 480), (640, 480)], start="mx", end="study", color=GRAY)
d.arrow([(860, 260), (940, 260)], start="score", end="router")
d.arrow(
    [(1050, 210), (1050, 130), (1240, 130)],
    start="router",
    end="accept",
    label="strong and clear",
    label_at=(1066, 100),
)
d.arrow(
    [(1160, 260), (1240, 260)], start="router", end="reject", label="nothing\nplausible", label_at=(1170, 304)
)
d.arrow([(1050, 310), (1050, 420)], start="router", end="adj", label="middle band", label_at=(1066, 352))
d.arrow([(1160, 480), (1240, 480)], start="adj", end="dec")
d.arrow(
    [(1050, 540), (1050, 620)],
    start="adj",
    end="fail",
    color=RED,
    dashed=True,
    label="after retries",
    label_at=(1066, 568),
)
d.arrow([(1160, 660), (1240, 660)], start="fail", end="failout", color=RED, dashed=True)

# shift everything below the title block down so the card-feed box clears the subtitle
for el in d.els[2:]:
    el["y"] += 70

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
