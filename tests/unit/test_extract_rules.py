from __future__ import annotations

from datetime import date

from receipt_match.extract_rules import extract_fields_rules, extract_total
from tests.conftest import RECEIPT_OCR


def test_rules_extractor_on_typical_receipt():
    f = extract_fields_rules(RECEIPT_OCR)
    assert f.merchant == "BOOK TA .K(TAMAN DAYA) SDN BHD"
    assert f.date == date(2018, 12, 25)
    assert f.total == 9.0


def test_total_prefers_rounded_total_and_ignores_tax_summary():
    lines = [
        "SUB-TOTAL 10.20",
        "TOTAL SALES INCL GST 10.23",
        "TOTAL AFTER ADJ INCL GST 10.20",
        "CASH 20.00",
        "GST SUMMARY AMOUNT TAX",
        "TOTAL 9.62 0.58",
    ]
    assert extract_total(lines) == 10.2


def test_total_on_next_line():
    assert extract_total(["ROUNDED TOTAL (RM):", "33.90", "CASH 50.00"]) == 33.9


def test_empty_text():
    f = extract_fields_rules("")
    assert f.merchant is None and f.date is None and f.total is None
