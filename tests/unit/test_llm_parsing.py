from __future__ import annotations

import io
from datetime import date

from PIL import Image

from receipt_match.extract_llm import parse_fields, prepare_image
from receipt_match.llm import cost_usd


def test_parse_fields():
    f, ok = parse_fields('{"merchant": "OJC MARKETING SDN BHD", "date": "2019-01-15", "total": 193.00}')
    assert ok and f.merchant == "OJC MARKETING SDN BHD" and f.date == date(2019, 1, 15) and f.total == 193.0
    f, ok = parse_fields('{"merchant": null, "date": null, "total": "RM 9.00"}')
    assert ok and f.merchant is None and f.total == 9.0
    _, ok = parse_fields("")
    assert not ok


def test_prepare_image_caps_long_edge():
    buf = io.BytesIO()
    Image.new("RGB", (800, 4000), "white").save(buf, "JPEG")
    out = prepare_image(buf.getvalue())
    assert max(Image.open(io.BytesIO(out)).size) == 1568
    small = io.BytesIO()
    Image.new("RGB", (400, 900), "white").save(small, "JPEG")
    assert prepare_image(small.getvalue()) == small.getvalue()


def test_cost():
    assert abs(cost_usd("us.anthropic.claude-haiku-5-5", 1_000_000, 1_000_000) - 0.66) < 1e-9
    assert cost_usd("unknown", 10, 10) == 0.0
