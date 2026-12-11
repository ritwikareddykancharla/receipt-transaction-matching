"""The three matchers.

RulesMatcher     weighted amount, date and merchant scores; the top candidate is accepted when its
                 score clears a threshold and beats the runner-up by a margin, else "no match".
                 Weights and thresholds are tuned on the dev split (bench/tune_rules.py).
LLMMatcher       one model call that sees the receipt's OCR text and every candidate charge.
CombinedMatcher  the rules scores decide clear cases with no model call: a strong, well separated
                 top candidate is accepted; a receipt with no plausible candidate is "no match".
                 Everything in between goes to the model with the top candidates, their feature
                 scores and an explicit "none" option.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass

from .features import FeatureParams, score_all
from .llm import LLMClient, LLMError
from .types import CandidateScore, Decision, ReceiptFields, Transaction

CARD_FACTS = """Facts about card data:
- A charge usually posts 0 to 3 days after the date printed on the receipt, and never before it.
- The charged amount can differ from the receipt total: a tip of up to about 20% may be added, the total may be rounded to 0.05 or 0.10, or a foreign-currency settlement may differ by up to about 3%.
- Card descriptors are truncated and abbreviated, may start with a payment processor prefix (for example "SQ *" or "IPAY88*") and may end with a store number or a city.
- The same merchant can have several charges in one week. Pick the charge this receipt paid for.
- Every receipt here was submitted as a company-card expense. Ignore the payment method printed on the receipt (CASH, change given, card type): it is not reliable evidence in this set. Decide from merchant, date and amount only.
- Some receipts have no matching charge in the list. Answer "none" when no charge fits the receipt's merchant, date and amount."""

SYSTEM = "You match an expense receipt to the card transaction that paid for it. Reply with one JSON object and nothing else."


@dataclass(frozen=True)
class RulesConfig:
    w_amount: float = 0.45
    w_date: float = 0.2
    w_merchant: float = 0.35
    threshold: float = 0.75
    margin: float = 0.05
    # combined matcher bands
    accept_threshold: float = 0.9
    accept_margin: float = 0.15
    reject_threshold: float = 0.5
    llm_top_k: int = 5
    features: FeatureParams = FeatureParams()

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> RulesConfig:
        d = dict(d)
        fp = FeatureParams(**d.pop("features", {}))
        return cls(**d, features=fp)


def rank(fields: ReceiptFields, txns: list[Transaction], cfg: RulesConfig) -> list[CandidateScore]:
    out = []
    for t, a, d, m in score_all(fields, txns, cfg.features):
        total = cfg.w_amount * a + cfg.w_date * d + cfg.w_merchant * m
        out.append(CandidateScore(t.id, a, d, m, total))
    out.sort(key=lambda s: (-s.total, s.id))
    return out


def _top2(scores: list[CandidateScore]) -> tuple[float, float]:
    top = scores[0].total if scores else 0.0
    second = scores[1].total if len(scores) > 1 else 0.0
    return top, top - second


class RulesMatcher:
    name = "rules"

    def __init__(self, cfg: RulesConfig) -> None:
        self.cfg = cfg

    def match(self, fields: ReceiptFields, txns: list[Transaction], ocr_text: str = "") -> Decision:
        t0 = time.perf_counter()
        scores = rank(fields, txns, self.cfg)
        top, margin = _top2(scores)
        ok = bool(scores) and top >= self.cfg.threshold and margin >= self.cfg.margin
        # confidence for the precision-recall sweep: the top score, reduced when the margin is short
        conf = top - max(0.0, self.cfg.margin - margin)
        return Decision(
            txn_id=scores[0].id if ok else None,
            confidence=conf,
            path="rules" if ok else "rules_no_match",
            latency_ms=(time.perf_counter() - t0) * 1000,
            scores=scores,
        )


def format_txn(t: Transaction) -> str:
    return f"{t.id} | posted {t.posted.isoformat()} | {t.amount:.2f} | {t.descriptor}"


_JSON = re.compile(r"\{.*\}", re.S)


def parse_choice(text: str, valid_ids: set[str]) -> tuple[str | None, float, str, bool]:
    """Returns (txn_id or None, confidence in [0,1], reason, parsed_ok)."""
    m = _JSON.search(text or "")
    if not m:
        return None, 0.0, "", False
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, 0.0, "", False
    choice = str(obj.get("match", "")).strip()
    try:
        conf = float(obj.get("confidence", 0)) / 100.0
    except (TypeError, ValueError):
        conf = 0.0
    reason = str(obj.get("reason", ""))[:300]
    if choice.lower() in {"none", "null", "", "no match"}:
        return None, max(0.0, min(1.0, conf)), reason, True
    if choice not in valid_ids:
        return None, 0.0, reason, False
    return choice, max(0.0, min(1.0, conf)), reason, True


def llm_alone_prompt(ocr_text: str, txns: list[Transaction]) -> str:
    lines = "\n".join(format_txn(t) for t in txns)
    return f"""TASK: match_receipt
{CARD_FACTS}

<receipt_ocr>
{ocr_text}
</receipt_ocr>

<card_transactions>
{lines}
</card_transactions>

Reply with one JSON object: {{"match": "<transaction id, or none>", "confidence": <0-100, how sure you are that this answer is right>, "reason": "<at most 20 words>"}}"""


def adjudicate_prompt(
    ocr_text: str, fields: ReceiptFields, shortlist: list[tuple[Transaction, CandidateScore]]
) -> str:
    rows = "\n".join(
        f"{format_txn(t)} | scores: amount {s.amount:.2f}, date {s.date:.2f}, merchant {s.merchant:.2f}"
        for t, s in shortlist
    )
    f = fields.to_json()
    return f"""TASK: adjudicate_match
{CARD_FACTS}

A rules engine read the receipt as merchant={f["merchant"]!r}, date={f["date"]!r}, total={f["total"]!r}. Its reading can be wrong; check it against the receipt text.
It shortlisted the charges below with feature scores from 0 to 1 (1 = agrees). The scores are hints, not answers.

<receipt_ocr>
{ocr_text}
</receipt_ocr>

<shortlist>
{rows}
</shortlist>

Choose the charge this receipt paid for, or "none" if no charge on the shortlist fits.
Reply with one JSON object: {{"match": "<transaction id, or none>", "confidence": <0-100, how sure you are that this answer is right>, "reason": "<at most 20 words>"}}"""


def _llm_decision(
    llm: LLMClient, prompt: str, valid: set[str], t0: float, scores: list[CandidateScore]
) -> Decision:
    t_call = time.perf_counter()
    try:
        r = llm.complete(SYSTEM, prompt, max_tokens=1500)
    except LLMError as exc:
        return Decision(
            None,
            0.0,
            "llm_error",
            llm_calls=1,
            latency_ms=(time.perf_counter() - t0) * 1000,
            scores=scores,
            raw=str(exc)[:300],
        )
    choice, conf, reason, ok = parse_choice(r.text, valid)
    return Decision(
        txn_id=choice,
        confidence=conf if choice else 0.0,
        path="llm" if ok else "llm_error",
        llm_calls=1,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        cost_usd=r.cost_usd,
        # local work plus the model call's own latency (for a cached answer, the latency of the call that produced it)
        latency_ms=(t_call - t0) * 1000 + r.latency_ms,
        scores=scores,
        llm_reason=reason,
        raw=r.text[:600],
    )


class LLMMatcher:
    name = "llm"

    def __init__(self, llm: LLMClient, cfg: RulesConfig | None = None) -> None:
        self.llm = llm
        self.cfg = cfg or RulesConfig()

    def match(self, fields: ReceiptFields, txns: list[Transaction], ocr_text: str = "") -> Decision:
        t0 = time.perf_counter()
        scores = rank(fields, txns, self.cfg)  # recorded for the UI only; not shown to the model
        return _llm_decision(self.llm, llm_alone_prompt(ocr_text, txns), {t.id for t in txns}, t0, scores)


class CombinedMatcher:
    name = "combined"

    def __init__(self, llm: LLMClient, cfg: RulesConfig) -> None:
        self.llm = llm
        self.cfg = cfg

    def band(self, scores: list[CandidateScore]) -> str:
        top, margin = _top2(scores)
        if top >= self.cfg.accept_threshold and margin >= self.cfg.accept_margin:
            return "accept"
        if top < self.cfg.reject_threshold:
            return "reject"
        return "llm"

    def match(self, fields: ReceiptFields, txns: list[Transaction], ocr_text: str = "") -> Decision:
        t0 = time.perf_counter()
        scores = rank(fields, txns, self.cfg)
        band = self.band(scores)
        top, _ = _top2(scores)
        if band == "accept":
            return Decision(
                scores[0].id, 1.0, "rules", latency_ms=(time.perf_counter() - t0) * 1000, scores=scores
            )
        if band == "reject":
            return Decision(
                None, 0.0, "rules_no_match", latency_ms=(time.perf_counter() - t0) * 1000, scores=scores
            )
        by_id = {t.id: t for t in txns}
        shortlist = [(by_id[s.id], s) for s in scores[: self.cfg.llm_top_k]]
        prompt = adjudicate_prompt(ocr_text, fields, shortlist)
        return _llm_decision(self.llm, prompt, {t.id for t, _ in shortlist}, t0, scores)
