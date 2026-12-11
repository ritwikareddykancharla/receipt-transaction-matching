"""HTTP service exposing the matcher.

    uv run uvicorn receipt_match.api:app_factory --factory --port 8000

POST /v1/extract   receipt OCR text -> merchant, date, total (rules, or the model when RTM_LLM=bedrock)
POST /v1/match     receipt (OCR text and/or fields) + candidate charges -> chosen charge or none,
                   with per-candidate feature scores and which path decided (rules or model)
GET  /healthz      liveness
GET  /             the results UI (static files from ui/)

Configuration (environment):
  RTM_LLM=scripted|bedrock     model backend for the llm and combined matchers (default: none,
                               which makes the combined matcher return "needs_review" for close calls)
  RTM_RULES_CONFIG=path        tuned rules config (default bench/results/rules_config.json)
  RTM_UI_DIR=path              static UI directory (default ui/)
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .extract_llm import extract_fields_llm_text
from .extract_rules import extract_fields_rules
from .llm import BedrockClient, LLMClient
from .matchers import CombinedMatcher, LLMMatcher, RulesConfig, RulesMatcher, rank
from .types import Decision, ReceiptFields, Transaction

ROOT = Path(__file__).resolve().parents[2]


class FieldsIn(BaseModel):
    merchant: str | None = None
    date: dt.date | None = None
    total: float | None = None


class TransactionIn(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    descriptor: str = Field(max_length=200)
    amount: float
    posted: dt.date


class ExtractRequest(BaseModel):
    ocr_text: str = Field(min_length=1, max_length=50_000)
    method: Literal["rules", "llm"] = "rules"


class MatchRequest(BaseModel):
    ocr_text: str = Field(default="", max_length=50_000)
    fields: FieldsIn | None = None
    candidates: list[TransactionIn] = Field(min_length=1, max_length=200)
    matcher: Literal["rules", "llm", "combined"] = "combined"


class CandidateOut(BaseModel):
    id: str
    amount_score: float
    date_score: float
    merchant_score: float
    total_score: float


class MatchResponse(BaseModel):
    match: str | None
    status: Literal["matched", "no_match", "needs_review"]
    confidence: float
    decided_by: str
    fields_used: FieldsIn
    candidates: list[CandidateOut]
    llm_calls: int
    cost_usd: float
    latency_ms: float
    reason: str = ""


def load_config(path: str | None = None) -> RulesConfig:
    p = Path(path or os.getenv("RTM_RULES_CONFIG", ROOT / "bench" / "results" / "rules_config.json"))
    if p.exists():
        return RulesConfig.from_json(json.loads(p.read_text())["config"])
    return RulesConfig()


def make_llm(kind: str | None) -> LLMClient | None:
    if kind == "bedrock":
        return BedrockClient()
    return None


def create_app(
    llm: LLMClient | None = None, cfg: RulesConfig | None = None, ui_dir: str | None = None
) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="Receipt to transaction matching", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "llm": llm.name if llm else None}

    @app.post("/v1/extract", response_model=FieldsIn)
    def extract(req: ExtractRequest) -> FieldsIn:
        if req.method == "llm":
            if llm is None:
                raise HTTPException(503, "no model configured (set RTM_LLM=bedrock)")
            f = extract_fields_llm_text(llm, req.ocr_text).fields
        else:
            f = extract_fields_rules(req.ocr_text)
        return FieldsIn(merchant=f.merchant, date=f.date, total=f.total)

    @app.post("/v1/match", response_model=MatchResponse)
    def match(req: MatchRequest) -> MatchResponse:
        ids = [c.id for c in req.candidates]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "candidate ids must be unique")
        txns = [Transaction(c.id, c.descriptor, c.amount, c.posted) for c in req.candidates]
        if req.fields is not None:
            fields = ReceiptFields(req.fields.merchant, req.fields.date, req.fields.total)
        elif req.ocr_text:
            fields = extract_fields_rules(req.ocr_text)
        else:
            raise HTTPException(422, "send ocr_text, fields, or both")
        status = "matched"
        if req.matcher == "rules":
            d: Decision = RulesMatcher(cfg).match(fields, txns, req.ocr_text)
        elif llm is None:
            if req.matcher == "llm":
                raise HTTPException(503, "no model configured (set RTM_LLM=bedrock)")
            # combined without a model: decide the clear cases, flag the rest for a person
            m = CombinedMatcher(llm=None, cfg=cfg)  # type: ignore[arg-type]
            scores = rank(fields, txns, cfg)
            band = m.band(scores)
            if band == "accept":
                d = Decision(scores[0].id, 1.0, "rules", scores=scores)
            elif band == "reject":
                d = Decision(None, 0.0, "rules_no_match", scores=scores)
            else:
                d = Decision(None, 0.0, "needs_review", scores=scores)
                status = "needs_review"
        elif req.matcher == "llm":
            if not req.ocr_text:
                raise HTTPException(422, "the llm matcher needs ocr_text")
            d = LLMMatcher(llm, cfg).match(fields, txns, req.ocr_text)
        else:
            d = CombinedMatcher(llm, cfg).match(fields, txns, req.ocr_text)
        if status != "needs_review" and d.txn_id is None:
            status = "no_match"
        return MatchResponse(
            match=d.txn_id,
            status=status,  # type: ignore[arg-type]
            confidence=round(d.confidence, 4),
            decided_by=d.path,
            fields_used=FieldsIn(merchant=fields.merchant, date=fields.date, total=fields.total),
            candidates=[
                CandidateOut(
                    id=s.id,
                    amount_score=round(s.amount, 3),
                    date_score=round(s.date, 3),
                    merchant_score=round(s.merchant, 3),
                    total_score=round(s.total, 3),
                )
                for s in d.scores
            ],
            llm_calls=d.llm_calls,
            cost_usd=d.cost_usd,
            latency_ms=round(d.latency_ms, 2),
            reason=d.llm_reason,
        )

    ui = Path(ui_dir or os.getenv("RTM_UI_DIR", ROOT / "ui"))
    if ui.exists():
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")
    return app


def app_factory() -> FastAPI:
    return create_app(llm=make_llm(os.getenv("RTM_LLM")))
