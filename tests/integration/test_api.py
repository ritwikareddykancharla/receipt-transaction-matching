from __future__ import annotations

import json

from fastapi.testclient import TestClient

from receipt_match.api import create_app
from receipt_match.llm import ScriptedClient
from receipt_match.matchers import RulesConfig
from tests.conftest import RECEIPT_OCR

CANDS = [
    {"id": "T1", "descriptor": "BOOK TA K KAJANG", "amount": 9.0, "posted": "2018-12-26"},
    {"id": "T2", "descriptor": "BOOK TA K KAJANG", "amount": 12.4, "posted": "2018-12-27"},
    {"id": "T3", "descriptor": "AEON CO KLANG", "amount": 9.0, "posted": "2018-12-27"},
]


def client(llm=None):
    return TestClient(create_app(llm=llm, cfg=RulesConfig(), ui_dir="/nonexistent"))


def test_health_and_extract():
    c = client()
    assert c.get("/healthz").json()["ok"] is True
    r = c.post("/v1/extract", json={"ocr_text": RECEIPT_OCR})
    assert r.status_code == 200 and r.json() == {
        "merchant": "BOOK TA .K(TAMAN DAYA) SDN BHD",
        "date": "2018-12-25",
        "total": 9.0,
    }
    assert c.post("/v1/extract", json={"ocr_text": RECEIPT_OCR, "method": "llm"}).status_code == 503


def test_match_rules_and_combined_without_model():
    c = client()
    r = c.post("/v1/match", json={"ocr_text": RECEIPT_OCR, "candidates": CANDS, "matcher": "rules"}).json()
    assert r["match"] == "T1" and r["status"] == "matched" and r["llm_calls"] == 0
    assert {x["id"] for x in r["candidates"]} == {"T1", "T2", "T3"}
    r = c.post("/v1/match", json={"ocr_text": RECEIPT_OCR, "candidates": CANDS}).json()
    assert r["status"] in {"matched", "needs_review"}


def test_match_with_model():
    llm = ScriptedClient(lambda s, p, i: json.dumps({"match": "T1", "confidence": 90, "reason": "exact"}))
    r = (
        client(llm)
        .post("/v1/match", json={"ocr_text": RECEIPT_OCR, "candidates": CANDS, "matcher": "llm"})
        .json()
    )
    assert r["match"] == "T1" and r["decided_by"] == "llm" and r["llm_calls"] == 1


def test_validation():
    c = client()
    assert c.post("/v1/match", json={"candidates": CANDS}).status_code == 422
    dup = CANDS + [CANDS[0]]
    assert c.post("/v1/match", json={"ocr_text": RECEIPT_OCR, "candidates": dup}).status_code == 422
    assert c.post("/v1/match", json={"ocr_text": RECEIPT_OCR, "candidates": []}).status_code == 422
