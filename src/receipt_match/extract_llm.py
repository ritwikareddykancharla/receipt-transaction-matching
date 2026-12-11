"""Field extraction with a language model.

Arm (a): the dataset's OCR text, one model call.
Arm (b): the receipt image, one multimodal call (no OCR text given).
Both use the same instructions and the same JSON reply format.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass

from .llm import LLMClient, LLMError
from .normalize import parse_amount, parse_date
from .types import ReceiptFields

SYSTEM = "You read receipts and return the requested fields as one JSON object. No other text."

INSTRUCTIONS = """Return these fields:
- "merchant": the name of the business that issued the receipt, as printed (usually the company name at the top, including a legal suffix such as SDN BHD if printed). Not the cashier, customer or a slogan.
- "date": the transaction date as YYYY-MM-DD. Receipts from this region write dates day first (25/12/2018 is 25 December 2018).
- "total": the final amount the customer paid, as a number without currency (after rounding adjustment, including tax). Not the subtotal, not the cash tendered, not the change.
Use null for a field you cannot find. Correct obvious OCR character errors only when you are sure.
Reply with exactly: {"merchant": ..., "date": ..., "total": ...}"""

MAX_EDGE = 1568


@dataclass
class ExtractionResult:
    fields: ReceiptFields
    ok: bool
    raw: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


def prepare_image(jpeg: bytes, max_edge: int = MAX_EDGE) -> bytes:
    """Downscale so the long edge is at most `max_edge` pixels (the model resizes larger images
    anyway); re-encode as JPEG."""
    from PIL import Image

    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = im.size
    if max(w, h) <= max_edge:
        return jpeg
    s = max_edge / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def parse_fields(text: str) -> tuple[ReceiptFields, bool]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return ReceiptFields(), False
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return ReceiptFields(), False
    merchant = obj.get("merchant")
    date_s = obj.get("date")
    total = obj.get("total")
    return (
        ReceiptFields(
            merchant=str(merchant).strip() if merchant else None,
            date=parse_date(str(date_s)) if date_s else None,
            total=parse_amount(total) if total is not None else None,
        ),
        True,
    )


def text_prompt(ocr: str) -> str:
    return f"TASK: extract_fields\n<receipt_ocr>\n{ocr}\n</receipt_ocr>\n\n{INSTRUCTIONS}"


def image_prompt() -> str:
    return f"TASK: extract_fields\nThe receipt is the attached image.\n\n{INSTRUCTIONS}"


def _run(llm: LLMClient, prompt: str, image: bytes | None) -> ExtractionResult:
    try:
        r = llm.complete(SYSTEM, prompt, image_jpeg=image, max_tokens=1500)
    except LLMError as exc:
        return ExtractionResult(ReceiptFields(), False, f"error: {exc}"[:300])
    fields, ok = parse_fields(r.text)
    return ExtractionResult(
        fields, ok, r.text[:600], r.input_tokens, r.output_tokens, r.cost_usd, r.latency_ms
    )


def extract_fields_llm_text(llm: LLMClient, ocr: str) -> ExtractionResult:
    return _run(llm, text_prompt(ocr), None)


def extract_fields_llm_image(llm: LLMClient, jpeg: bytes) -> ExtractionResult:
    return _run(llm, image_prompt(), prepare_image(jpeg))
