"""Feature scores for one (receipt, transaction) pair, each in [0, 1].

These encode what a careful engineer knows about card data without looking at the generator:
charges post a few days after purchase, restaurants add tips, some charges settle in another
currency, and descriptors are truncated, prefixed by a processor and suffixed with a store number
or city. The merchant score uses general string similarity; it does not use the generator's
abbreviation table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from rapidfuzz import fuzz

from .normalize import norm_company, norm_text
from .types import ReceiptFields, Transaction

_PREFIX = re.compile(r"^[A-Z0-9]{2,8}\s?\*\s?")
_STORE_NO = re.compile(r"\s#\d+$")


@dataclass(frozen=True)
class FeatureParams:
    tip_max: float = 0.25  # largest tip share treated as plausible
    fx_tol: float = 0.035  # relative difference treated as currency settlement
    round_abs: float = 0.10  # absolute difference treated as rounding
    max_lag: int = 3  # days between receipt date and posting treated as normal


def clean_descriptor(desc: str) -> str:
    d = _PREFIX.sub("", desc.upper().strip())
    d = _STORE_NO.sub("", d)
    return norm_text(d)


def amount_score(total: float | None, amount: float, p: FeatureParams = FeatureParams()) -> float:
    if total is None or total <= 0:
        return 0.3  # unknown: neither evidence for nor against
    diff = amount - total
    rel = diff / total
    if abs(diff) < 0.005:
        return 1.0
    if abs(diff) <= p.round_abs + 1e-9:
        return 0.92
    if abs(rel) <= p.fx_tol:
        return 0.82
    if 0 < rel <= p.tip_max:
        return 0.72 - 0.4 * rel
    return max(0.0, 0.45 - 1.5 * abs(rel))


def date_score(receipt_date: date | None, posted: date, p: FeatureParams = FeatureParams()) -> float:
    if receipt_date is None:
        return 0.4
    lag = (posted - receipt_date).days
    if 0 <= lag <= p.max_lag:
        return 1.0 - 0.04 * lag
    if lag == -1:
        return 0.25
    if p.max_lag < lag <= p.max_lag + 3:
        return 0.35
    return 0.0


def merchant_score(merchant: str | None, descriptor: str) -> float:
    if not merchant:
        return 0.3
    a = norm_company(merchant)
    b = clean_descriptor(descriptor)
    if not a or not b:
        return 0.0
    # descriptors are truncated, so compare against the start of the name as well
    head = a[: max(len(b), 6)]
    s = max(
        fuzz.token_set_ratio(a, b),
        fuzz.partial_ratio(b, a) if len(b) >= 6 else 0,
        fuzz.ratio(head, b),
        fuzz.ratio(a.replace(" ", ""), b.replace(" ", "")),
    )
    return s / 100.0


def score_all(
    fields: ReceiptFields, txns: list[Transaction], p: FeatureParams = FeatureParams()
) -> list[tuple[Transaction, float, float, float]]:
    return [
        (
            t,
            amount_score(fields.total, t.amount, p),
            date_score(fields.date, t.posted, p),
            merchant_score(fields.merchant, t.descriptor),
        )
        for t in txns
    ]
