"""Seeded generator of card transactions from labelled receipts.

For every receipt it builds the slice of a card feed that a matcher would search: the real
charge (unless the receipt is one of the no-match cases), unrelated charges at other merchants,
and, for a controlled share of receipts, look-alike charges at the same merchant in the same week.

Everything is drawn from `random.Random` seeded with a string built from (seed, receipt id,
purpose), so a receipt's feed does not depend on the order receipts are processed in, and the
look-alike charges for a receipt are the same at every decoy rate: raising the rate only adds
receipts to the set that has them (the sets are nested). Background charges are identical across
rates, so results at different rates are paired.

Noise applied to the real charge (rates are module constants, see `AMOUNT_NOISE`, `LAG_WEIGHTS`):
  descriptor   processor style: truncated to 22 characters, legal suffix dropped, words abbreviated,
               a processor prefix (SQ *, IPAY88*, ...), a store number or a city suffix
  amount       exact; tip of 5-20% added; cash rounding to 0.05; or a foreign-currency settlement
               that differs by -2% to +3%
  date         posted 0 to 3 days after the receipt date
Look-alike charges (same merchant, same week):
  decoy_amount a different amount, further from the receipt total than twice the real charge's
               deviation plus 2% of the total (and at least 4%), by up to a further 36%; posted inside
               the plausible 0-3 day window
  decoy_date   the receipt total exactly (or the real charged amount), posted on a date the real
               charge cannot have: 1-4 days before the receipt, or 5-6 days after
Unrelated charges: 8 to 14 at other merchants within +-7 days, and with probability 0.3 one
`amount_twin`, a charge at another merchant for exactly the receipt total.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import date, timedelta

from .normalize import norm_company
from .types import Case, Transaction

DECOY_RATES = (0.0, 0.10, 0.25, 0.50)
NO_MATCH_RATE = 0.15
AMOUNT_NOISE = (("exact", 0.62), ("tip", 0.14), ("rounding", 0.14), ("fx", 0.10))
LAG_WEIGHTS = ((0, 0.30), (1, 0.35), (2, 0.20), (3, 0.15))
AMOUNT_TWIN_RATE = 0.30

PROCESSOR_PREFIXES = ("SQ *", "IPAY88*", "MOLPAY*", "GRAB*", "SP *", "PAYPAL *", "TST* ")
CITIES = ("KUALA LUMPUR", "PETALING JAYA", "SHAH ALAM", "SUBANG JAYA", "KAJANG", "PUCHONG", "KLANG", "CHERAS")
ABBREV = {
    "SYARIKAT": "SYKT",
    "PERNIAGAAN": "PERNIAG",
    "RESTORAN": "REST",
    "RESTAURANT": "REST",
    "ENTERPRISE": "ENT",
    "ENTERPRISES": "ENT",
    "TRADING": "TRDG",
    "HARDWARE": "HDWR",
    "MARKETING": "MKTG",
    "SUPERMARKET": "SPMKT",
    "STATIONERY": "STNRY",
    "INTERNATIONAL": "INTL",
    "CORPORATION": "CORP",
    "INDUSTRIES": "IND",
    "MANAGEMENT": "MGMT",
    "SERVICES": "SVCS",
    "BAKERY": "BKRY",
    "HOLDINGS": "HLDGS",
}
GENERIC_MERCHANTS = (
    "GRAB*RIDE KUALA LUMPUR",
    "TNG EWALLET RELOAD",
    "SHOPEE MY",
    "LAZADA MY",
    "STARBUCKS KLCC",
    "PETRONAS SS2",
    "SHELL PUCHONG",
    "TESCO EXTRA CHERAS",
    "GOOGLE*WORKSPACE",
    "AMAZON WEB SERVICES",
    "AIRASIA.COM",
    "UNIFI BILL PAYMENT",
    "WATSONS 1 UTAMA",
    "POPULAR BOOKSTORE MV",
)


@dataclass(frozen=True)
class GoldReceipt:
    id: str
    company: str
    date: date
    total: float


def _rng(seed: int, rid: str, purpose: str) -> random.Random:
    return random.Random(f"{seed}|{rid}|{purpose}")


def _choice_weighted(rng: random.Random, items: tuple[tuple[object, float], ...]) -> object:
    r = rng.random()
    acc = 0.0
    for item, w in items:
        acc += w
        if r < acc:
            return item
    return items[-1][0]


def make_descriptor(company: str, rng: random.Random) -> tuple[str, str]:
    """Card-statement descriptor for a company name, and the style used."""
    name = norm_company(company) or company.upper()
    words = name.split()
    style = rng.choice(("plain_city", "processor", "store_number", "abbrev", "plain_city", "abbrev"))
    if style == "abbrev" or (style == "processor" and rng.random() < 0.5):
        words = [ABBREV.get(w, w) for w in words]
    if len(words) > 2 and rng.random() < 0.15:
        words = words[1:]  # trade name only, first word dropped
        style += "+drop_first"
    base = " ".join(words)
    if style.startswith("processor"):
        prefix = rng.choice(PROCESSOR_PREFIXES)
        desc = (prefix + base.replace(" ", rng.choice((" ", ""))))[:22]
    elif style.startswith("store_number"):
        desc = f"{base[:17].rstrip()} #{rng.randint(10, 9999)}"
    else:
        desc = f"{base[:22].rstrip()} {rng.choice(CITIES)}"[:25]
    desc = re.sub(r"\s+", " ", desc).strip()
    return desc, style


def _true_amount(total: float, rng: random.Random) -> tuple[float, str]:
    kind = _choice_weighted(rng, AMOUNT_NOISE)
    if kind == "tip":
        return round(total * (1 + rng.uniform(0.05, 0.20)), 2), "tip"
    if kind == "rounding":
        step = rng.choice((0.05, 0.10))
        rounded = round(round(total / step) * step, 2)
        if abs(rounded - total) < 0.005:
            rounded = round(total + step / 2 if rng.random() < 0.5 else total - step / 2, 2)
            rounded = round(round(rounded / 0.05) * 0.05, 2)
        return rounded, f"rounding_{step:.2f}"
    if kind == "fx":
        return round(total * (1 + rng.uniform(-0.02, 0.03)), 2), "fx"
    return round(total, 2), "exact"


def _lag(rng: random.Random) -> int:
    return int(_choice_weighted(rng, LAG_WEIGHTS))  # type: ignore[arg-type]


def _background_amount(rng: random.Random, total: float) -> float:
    scale = max(5.0, total)
    return round(max(1.0, rng.lognormvariate(0, 0.8) * scale * rng.uniform(0.3, 1.5)), 2)


def build_case(
    rec: GoldReceipt, others: list[str], seed: int, decoy_rate: float, no_match_rate: float = NO_MATCH_RATE
) -> Case:
    rid = rec.id
    r_main = _rng(seed, rid, "main")
    r_bg = _rng(seed, rid, "background")
    r_dec = _rng(seed, rid, "decoys")
    txns: list[Transaction] = []

    has_match = r_main.random() >= no_match_rate
    desc, style = make_descriptor(rec.company, r_main)
    amount, anoise = _true_amount(rec.total, r_main)
    lag = _lag(r_main)
    if has_match:
        txns.append(
            Transaction(
                "",
                desc,
                amount,
                rec.date + timedelta(days=lag),
                kind="true",
                noise=f"{anoise};lag{lag};{style}",
            )
        )

    # unrelated charges at other merchants
    pool = [o for o in others if norm_company(o) != norm_company(rec.company)]
    n_bg = r_bg.randint(8, 14)
    for _ in range(n_bg):
        if r_bg.random() < 0.7 and pool:
            bdesc, _ = make_descriptor(r_bg.choice(pool), r_bg)
        else:
            bdesc = r_bg.choice(GENERIC_MERCHANTS)
        txns.append(
            Transaction(
                "", bdesc, _background_amount(r_bg, rec.total), rec.date + timedelta(days=r_bg.randint(-7, 7))
            )
        )
    if r_bg.random() < AMOUNT_TWIN_RATE and pool:
        bdesc, _ = make_descriptor(r_bg.choice(pool), r_bg)
        txns.append(
            Transaction(
                "",
                bdesc,
                round(rec.total, 2),
                rec.date + timedelta(days=r_bg.randint(0, 3)),
                kind="amount_twin",
            )
        )

    # look-alike charges at the same merchant, same week (nested across rates via u)
    u = r_dec.random()
    n_dec = r_dec.choice((1, 1, 2, 3))
    decoys: list[Transaction] = []
    true_dev = abs(amount - rec.total)
    for _ in range(n_dec):
        ddesc = desc if r_dec.random() < 0.6 else make_descriptor(rec.company, r_dec)[0]
        if r_dec.random() < 0.55:
            need = max(2 * true_dev / rec.total + 0.02, 0.04)  # relative distance the decoy must exceed
            delta = r_dec.uniform(need + 0.005, need + 0.36)
            sign = r_dec.choice((-1, 1))
            if sign < 0 and rec.total * (1 - delta) < 0.5:
                sign = 1
            damt = round(rec.total * (1 + sign * delta), 2)
            decoys.append(
                Transaction(
                    "", ddesc, damt, rec.date + timedelta(days=r_dec.randint(0, 3)), kind="decoy_amount"
                )
            )
        else:
            damt = rec.total if r_dec.random() < 0.6 else amount
            offset = r_dec.choice((-4, -3, -2, -1, 5, 6))
            decoys.append(
                Transaction("", ddesc, round(damt, 2), rec.date + timedelta(days=offset), kind="decoy_date")
            )
    # Ids and display order are drawn once for every charge, decoys included, so a receipt
    # without decoys shows an identical list at every rate. Ids are opaque: no positional signal.
    r_ids = _rng(seed, rid, "ids")
    used: set[int] = set()
    keyed: list[tuple[float, Transaction]] = []
    for t in txns + decoys:
        n = r_ids.randint(100, 999)
        while n in used:
            n = r_ids.randint(100, 999)
        used.add(n)
        t.id = f"T{n}"
        keyed.append((r_ids.random(), t))
    has_decoys = u < decoy_rate
    shown = [(k, t) for k, t in keyed if has_decoys or not t.kind.startswith("decoy")]
    shown.sort(key=lambda kt: kt[0])
    cands = [t for _, t in shown]
    true_id = next((t.id for t in cands if t.kind == "true"), None)
    return Case(rid, cands, true_id, decoy_rate, seed, has_decoys)


def build_cases(
    receipts: list[GoldReceipt], seed: int, decoy_rate: float, no_match_rate: float = NO_MATCH_RATE
) -> list[Case]:
    others = sorted({r.company for r in receipts})
    return [build_case(r, others, seed, decoy_rate, no_match_rate) for r in receipts]
