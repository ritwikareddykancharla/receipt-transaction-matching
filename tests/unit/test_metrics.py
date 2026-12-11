from __future__ import annotations

from receipt_match.metrics import (
    Outcome,
    bootstrap_ci,
    no_match_accuracy,
    paired_diff,
    pr_curve,
    precision,
    recall,
    wilson,
)


def _o(rid, has, pred, corr, conf=0.5, seed=1):
    return Outcome(rid, seed, has, pred, corr, conf, True, 0.0, 0.0)


def test_wilson_known_value():
    p, lo, hi = wilson(8, 10)
    assert p == 0.8 and 0.49 < lo < 0.45 + 0.05 and 0.94 < hi < 0.97


def test_precision_recall_no_match():
    outs = [
        _o("a", True, True, True),
        _o("b", True, True, False),
        _o("c", True, False, False),
        _o("d", False, False, False),
    ]
    assert precision(outs) == 0.5
    assert recall(outs) == 1 / 3
    assert no_match_accuracy(outs) == 1.0


def test_bootstrap_contains_point():
    outs = [_o(str(i), True, True, i % 4 != 0) for i in range(200)]
    p, lo, hi = bootstrap_ci(outs, precision)
    assert lo <= p <= hi and hi - lo < 0.2


def test_paired_diff_zero_for_identical_arms():
    outs = [_o(str(i), True, True, i % 3 != 0) for i in range(100)]
    d, lo, hi = paired_diff(outs, outs, precision)
    assert d == 0 and lo == 0 and hi == 0


def test_pr_curve_monotone_recall():
    outs = [_o(str(i), True, True, i % 2 == 0, conf=i / 100) for i in range(100)]
    curve = pr_curve(outs)
    recalls = [pt["recall"] for pt in curve]
    assert recalls == sorted(recalls)
    assert curve[-1]["recall"] == 0.5
