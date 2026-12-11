"""Scoring: match precision and recall, Wilson and bootstrap intervals, precision-recall sweeps."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate and 95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Outcome:
    """One matcher decision on one case, reduced to what scoring needs."""

    receipt_id: str
    seed: int
    has_match: bool
    predicted: bool  # matcher suggested a transaction
    correct: bool  # suggested the true transaction
    confidence: float
    no_llm: bool
    cost_usd: float
    latency_ms: float


def counts(outs: Sequence[Outcome]) -> dict[str, int]:
    return {
        "n": len(outs),
        "has_match": sum(o.has_match for o in outs),
        "no_match": sum(not o.has_match for o in outs),
        "suggested": sum(o.predicted for o in outs),
        "correct": sum(o.correct for o in outs),
        "no_match_correct": sum((not o.has_match) and (not o.predicted) for o in outs),
        "no_llm": sum(o.no_llm for o in outs),
    }


def precision(outs: Sequence[Outcome]) -> float:
    s = sum(o.predicted for o in outs)
    return sum(o.correct for o in outs) / s if s else float("nan")


def recall(outs: Sequence[Outcome]) -> float:
    h = sum(o.has_match for o in outs)
    return sum(o.correct for o in outs) / h if h else float("nan")


def no_match_accuracy(outs: Sequence[Outcome]) -> float:
    nm = [o for o in outs if not o.has_match]
    return sum(not o.predicted for o in nm) / len(nm) if nm else float("nan")


def f1(outs: Sequence[Outcome]) -> float:
    p, r = precision(outs), recall(outs)
    return 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else 0.0


def bootstrap_ci(
    outs: Sequence[Outcome],
    stat: Callable[[Sequence[Outcome]], float],
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval, resampling receipts (all seeds of a receipt
    move together, so repeated generator seeds are not treated as independent receipts)."""
    by_r: dict[str, list[Outcome]] = defaultdict(list)
    for o in outs:
        by_r[o.receipt_id].append(o)
    keys = sorted(by_r)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample: list[Outcome] = []
        for _k in range(len(keys)):
            sample.extend(by_r[keys[rng.randrange(len(keys))]])
        v = stat(sample)
        if v == v:
            vals.append(v)
    vals.sort()
    point = stat(outs)
    if not vals:
        return (point, float("nan"), float("nan"))
    return (point, vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))])


def paired_diff(
    a: Sequence[Outcome],
    b: Sequence[Outcome],
    stat: Callable[[Sequence[Outcome]], float],
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """stat(b) - stat(a) with a 95% interval, resampling the same receipts for both arms."""
    ka = defaultdict(list)
    kb = defaultdict(list)
    for o in a:
        ka[o.receipt_id].append(o)
    for o in b:
        kb[o.receipt_id].append(o)
    keys = sorted(set(ka) & set(kb))
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sa: list[Outcome] = []
        sb: list[Outcome] = []
        for _k in range(len(keys)):
            k = keys[rng.randrange(len(keys))]
            sa.extend(ka[k])
            sb.extend(kb[k])
        va, vb = stat(sa), stat(sb)
        if va == va and vb == vb:
            diffs.append(vb - va)
    diffs.sort()
    point = stat(b) - stat(a)
    if not diffs:
        return (point, float("nan"), float("nan"))
    return (point, diffs[int(0.025 * len(diffs))], diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))])


def pr_curve(outs: Sequence[Outcome], points: int = 41) -> list[dict[str, float]]:
    """Precision and recall when only suggestions with confidence >= t are kept, for a sweep of t."""
    has = sum(o.has_match for o in outs)
    sugg = sorted((o for o in outs if o.predicted), key=lambda o: -o.confidence)
    if not sugg or not has:
        return []
    out = []
    thresholds = sorted({round(o.confidence, 4) for o in sugg}, reverse=True)
    if len(thresholds) > points:
        step = len(thresholds) / points
        thresholds = [thresholds[int(i * step)] for i in range(points)] + [thresholds[-1]]
    for t in thresholds:
        kept = [o for o in sugg if o.confidence >= t]
        c = sum(o.correct for o in kept)
        out.append({"t": t, "precision": c / len(kept), "recall": c / has, "n": len(kept)})
    return out


def percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)
