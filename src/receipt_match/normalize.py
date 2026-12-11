"""Parsing and normalisation shared by the extractors, the generator and the scorers."""

from __future__ import annotations

import re
from datetime import date

_MONTHS = {
    m: i + 1
    for i, ms in enumerate(
        [
            ("JAN", "JANUARY"),
            ("FEB", "FEBRUARY"),
            ("MAR", "MARCH"),
            ("APR", "APRIL"),
            ("MAY",),
            ("JUN", "JUNE"),
            ("JUL", "JULY"),
            ("AUG", "AUGUST"),
            ("SEP", "SEPT", "SEPTEMBER"),
            ("OCT", "OCTOBER"),
            ("NOV", "NOVEMBER"),
            ("DEC", "DECEMBER"),
        ]
    )
    for m in ms
}

# Numeric dates: day first (Malaysian receipts), or ISO year first.
_NUM_DATE = re.compile(r"(?<![\d\-/.])(\d{1,4})([/\-.])(\d{1,2})\2(\d{4}|\d{2})(?![\d\-/]|\.\d)")
_TXT_DATE = re.compile(r"(?<!\w)(\d{1,2})[\s\-/.]*([A-Za-z]{3,9})[\s\-/.,]*(\d{2,4})(?!\d)")
_TXT_DATE_MDY = re.compile(r"(?<!\w)([A-Za-z]{3,9})[\s\-/.]*(\d{1,2})[\s,\-/.]+(\d{2,4})(?!\d)")


def _year(y: int) -> int:
    return y + 2000 if y < 100 else y


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        dt = date(_year(y), m, d)
    except ValueError:
        return None
    if not 2010 <= dt.year <= 2030:
        return None
    return dt


def parse_date(text: str | None) -> date | None:
    """First plausible date in `text`. Numeric forms are read day-first unless the first
    group has four digits (ISO)."""
    if not text:
        return None
    s = str(text).strip()
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if re.fullmatch(r"\d{8}", s):  # YYYYMMDD or DDMMYYYY
        return _mk(int(s[:4]), int(s[4:6]), int(s[6:])) or _mk(int(s[4:]), int(s[2:4]), int(s[:2]))
    for m in _NUM_DATE.finditer(s):
        a, b, c = m.group(1), m.group(3), m.group(4)
        if len(a) == 4:
            dt = _mk(int(a), int(b), int(c))
        else:
            if len(a) == 3:
                continue
            dt = _mk(int(c), int(b), int(a))
            if dt is None:  # month-first fallback, e.g. 12/25/2018
                dt = _mk(int(c), int(a), int(b))
        if dt:
            return dt
    for m in _TXT_DATE.finditer(s):
        mon = _MONTHS.get(m.group(2).upper())
        if mon:
            dt = _mk(int(m.group(3)), mon, int(m.group(1)))
            if dt:
                return dt
    for m in _TXT_DATE_MDY.finditer(s):
        mon = _MONTHS.get(m.group(1).upper())
        if mon:
            dt = _mk(int(m.group(3)), mon, int(m.group(2)))
            if dt:
                return dt
    return None


_AMOUNT = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|-?\d+(?:\.\d{1,2})?")


def parse_amount(text: str | float | int | None) -> float | None:
    if text is None:
        return None
    if isinstance(text, int | float):
        return round(float(text), 2)
    s = str(text).replace("RM", "").replace("$", "").replace(" ", "")
    m = _AMOUNT.search(s)
    if not m:
        return None
    try:
        return round(float(m.group(0).replace(",", "")), 2)
    except ValueError:
        return None


_LEGAL = re.compile(
    r"\b(SDN\.?\s*BHD\.?|SDN|BHD|BERHAD|S/B|PLT|LTD|LIMITED|INC|CO|CORP|\(M\)|\(MALAYSIA\)|MALAYSIA)\b\.?",
    re.I,
)


def norm_text(s: str | None) -> str:
    """Upper case, alphanumerics and single spaces only."""
    if not s:
        return ""
    s = s.upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_company(s: str | None) -> str:
    """Company name with legal suffixes and punctuation removed; used for comparing names."""
    if not s:
        return ""
    s = _LEGAL.sub(" ", s.upper())
    s = re.sub(r"\(.*?\)", " ", s)
    return norm_text(s)


def field_equal(field: str, gold: str | None, pred: str | None) -> bool:
    """Scoring rule for extracted fields (see README, "How fields are scored")."""
    if gold is None or pred is None:
        return False
    if field == "total":
        g, p = parse_amount(gold), parse_amount(pred)
        return g is not None and p is not None and abs(g - p) < 0.005
    if field == "date":
        g, p = parse_date(gold), parse_date(pred)
        return g is not None and g == p
    if field == "merchant":
        return norm_text(gold).replace(" ", "") == norm_text(pred).replace(" ", "")
    raise ValueError(field)
