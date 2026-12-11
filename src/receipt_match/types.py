"""Plain data types passed between the extractors, the generator and the matchers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any


@dataclass
class ReceiptFields:
    """The three fields matching depends on. Any of them may be missing."""

    merchant: str | None = None
    date: date | None = None
    total: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "merchant": self.merchant,
            "date": self.date.isoformat() if self.date else None,
            "total": self.total,
        }


@dataclass
class Transaction:
    id: str
    descriptor: str
    amount: float
    posted: date
    # Generator metadata. Never shown to a matcher; used only for scoring and error analysis.
    kind: str = "background"  # true | decoy_amount | decoy_date | background | amount_twin
    noise: str = ""

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "descriptor": self.descriptor,
            "amount": self.amount,
            "posted": self.posted.isoformat(),
        }

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["posted"] = self.posted.isoformat()
        return d


@dataclass
class Case:
    """One receipt with the card-feed slice a matcher sees for it."""

    receipt_id: str
    candidates: list[Transaction]
    true_id: str | None  # None means the receipt has no matching transaction
    decoy_rate: float
    seed: int
    has_decoys: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "true_id": self.true_id,
            "decoy_rate": self.decoy_rate,
            "seed": self.seed,
            "has_decoys": self.has_decoys,
            "candidates": [t.to_json() for t in self.candidates],
        }


@dataclass
class CandidateScore:
    id: str
    amount: float
    date: float
    merchant: float
    total: float

    def to_json(self) -> dict[str, float | str]:
        return {
            "id": self.id,
            "amount": round(self.amount, 3),
            "date": round(self.date, 3),
            "merchant": round(self.merchant, 3),
            "total": round(self.total, 3),
        }


@dataclass
class Decision:
    """A matcher's answer for one receipt."""

    txn_id: str | None  # None = "no matching transaction"
    confidence: float  # used to draw precision-recall curves; higher = more sure of txn_id
    path: str  # rules | rules_no_match | llm | llm_error
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    scores: list[CandidateScore] = field(default_factory=list)
    llm_reason: str = ""
    raw: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "txn_id": self.txn_id,
            "confidence": round(self.confidence, 4),
            "path": self.path,
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": round(self.latency_ms, 2),
            "scores": [s.to_json() for s in self.scores],
            "llm_reason": self.llm_reason,
        }


def transaction_from_json(d: dict[str, Any]) -> Transaction:
    return Transaction(
        id=d["id"],
        descriptor=d["descriptor"],
        amount=float(d["amount"]),
        posted=date.fromisoformat(d["posted"]),
        kind=d.get("kind", "background"),
        noise=d.get("noise", ""),
    )


def case_from_json(d: dict[str, Any]) -> Case:
    return Case(
        receipt_id=d["receipt_id"],
        candidates=[transaction_from_json(t) for t in d["candidates"]],
        true_id=d["true_id"],
        decoy_rate=float(d["decoy_rate"]),
        seed=int(d["seed"]),
        has_decoys=bool(d.get("has_decoys", False)),
    )


def fields_from_json(d: dict[str, Any] | None) -> ReceiptFields:
    d = d or {}
    return ReceiptFields(
        merchant=d.get("merchant"),
        date=date.fromisoformat(d["date"]) if d.get("date") else None,
        total=float(d["total"]) if d.get("total") is not None else None,
    )
