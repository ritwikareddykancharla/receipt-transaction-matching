"""Field extraction from OCR text with hand-written rules (arm c). No model calls.

merchant  the first line near the top that carries a company marker (SDN BHD, ENTERPRISE, ...);
          otherwise the first line in the top six that is not a header, an address or a number
date      the first parseable date on a line mentioning DATE, otherwise anywhere
total     the amount on the highest-priority total line (rounded total > grand/nett total >
          total including tax > plain total), skipping sub-totals, quantities and tax summaries;
          otherwise the largest amount above the payment line
"""

from __future__ import annotations

import re

from .normalize import parse_amount, parse_date
from .types import ReceiptFields

_COMPANY_MARK = re.compile(
    r"\b(SDN|BHD|BERHAD|S/B|PLT|ENTERPRISE|ENTERPRISES|TRADING|RESTORAN|RESTAURANT|CAFE|BAKERY|"
    r"HARDWARE|STATIONERY|MART|MINIMARKET|SUPERMARKET|STORE|SHOP|KEDAI|PERNIAGAAN|SYARIKAT|CO\.|LTD|"
    r"HOLDINGS|INDUSTRIES|MARKETING|SERVICES|PHARMACY|FARMASI)\b",
    re.I,
)
_HEADER = re.compile(r"^(TAX\s+INVOICE|INVOICE|RECEIPT|OFFICIAL RECEIPT|CASH BILL|WELCOME|SIMPLIFIED)", re.I)
_ADDRESS = re.compile(r"\b(JALAN|JLN|LOT|NO\.|TAMAN|LORONG|PERSIARAN|KM\b|\d{5})", re.I)
_REGNO = re.compile(r"^\(?\s*(CO\.?\s*REG|ROC|GST|\d{4,}-[A-Z])", re.I)
_AMOUNT_TOKEN = re.compile(r"(?<![\d.])-?(?:RM\s?)?\d{1,3}(?:,\d{3})*\.\d{2}(?!\d)")

_TOTAL_RULES: list[tuple[int, re.Pattern[str]]] = [
    (5, re.compile(r"ROUND(ED|ING)?\s*(D\s*)?TOTAL|TOTAL\s*(AFTER\s*)?(ADJ|ROUND)", re.I)),
    (4, re.compile(r"GRAND\s*TOTAL|NETT?\s*TOTAL|TOTAL\s*(AMOUNT|AMT|PAYABLE|DUE)|AMOUNT\s*DUE", re.I)),
    (3, re.compile(r"TOTAL[\s\w]*[(,]?\s*(INCL|INCLUSIVE)", re.I)),
    (2, re.compile(r"\bTOTAL\b", re.I)),
]
_TOTAL_SKIP = re.compile(
    r"SUB\s*-?\s*TOTAL|TOTAL\s*(QTY|QUANTITY|ITEM|DISC|SAVING|GST\b|TAX\b)|TAX\s*TOTAL|EXCL|GST\s*SUMMARY",
    re.I,
)
_PAYMENT = re.compile(r"\b(CASH|CHANGE|TENDER|VISA|MASTER|CARD|PAID)\b", re.I)


def _payment_index(lines: list[str]) -> int:
    """First line that records payment (tendered amount or change); later lines are tax summaries."""
    for i, ln in enumerate(lines):
        if _PAYMENT.search(ln) and amounts_in(ln):
            return i
    return len(lines)


def amounts_in(line: str) -> list[float]:
    out = []
    for m in _AMOUNT_TOKEN.finditer(line):
        v = parse_amount(m.group(0))
        if v is not None and v >= 0:
            out.append(v)
    return out


def extract_merchant(lines: list[str]) -> str | None:
    top = [ln.strip() for ln in lines[:8] if ln.strip()]
    for ln in top:
        if _COMPANY_MARK.search(ln) and not _ADDRESS.search(ln.split("(")[0]):
            return re.sub(r"\(\s*\d[\w\-\s]*\)\s*$", "", ln).strip()
    for ln in top[:6]:
        letters = sum(c.isalpha() for c in ln)
        if letters < 3 or _HEADER.search(ln) or _ADDRESS.search(ln) or _REGNO.search(ln):
            continue
        return ln
    return None


def extract_date(lines: list[str]) -> str | None:
    for ln in lines:
        if re.search(r"DATE|TARIKH", ln, re.I):
            d = parse_date(ln)
            if d:
                return d.isoformat()
    for ln in lines:
        d = parse_date(ln)
        if d:
            return d.isoformat()
    return None


def extract_total(lines: list[str]) -> float | None:
    best: tuple[int, int, float] | None = None  # (priority, line index, value)
    pay = _payment_index(lines)
    for i, ln in enumerate(lines):
        if _TOTAL_SKIP.search(ln):
            continue
        for prio, pat in _TOTAL_RULES:
            if pat.search(ln):
                vals = amounts_in(ln)
                if not vals and i + 1 < len(lines):
                    vals = amounts_in(lines[i + 1])
                if vals:
                    cand = (prio if i <= pay else prio - 10, i, vals[-1])
                    # higher priority wins; among equal priority, the later line (final total)
                    if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                        best = cand
                break
    if best is not None:
        return best[2]
    vals = [v for ln in lines[:pay] for v in amounts_in(ln)]
    return max(vals) if vals else None


def extract_fields_rules(ocr_text: str) -> ReceiptFields:
    lines = [ln for ln in ocr_text.splitlines() if ln.strip()]
    d = extract_date(lines)
    return ReceiptFields(
        merchant=extract_merchant(lines),
        date=parse_date(d) if d else None,
        total=extract_total(lines),
    )
