from __future__ import annotations

from receipt_match.generator import build_cases, make_descriptor
from receipt_match.types import Case


def _by_id(cases: list[Case]) -> dict[str, Case]:
    return {c.receipt_id: c for c in cases}


def test_deterministic(receipts):
    a = [c.to_json() for c in build_cases(receipts, 1, 0.25)]
    b = [c.to_json() for c in build_cases(receipts, 1, 0.25)]
    assert a == b


def test_order_of_receipts_does_not_matter(receipts):
    a = _by_id(build_cases(receipts, 2, 0.5))
    b = _by_id(build_cases(list(reversed(receipts)), 2, 0.5))
    assert {k: v.to_json() for k, v in a.items()} == {k: v.to_json() for k, v in b.items()}


def test_decoys_are_nested_and_lists_identical_without_decoys(receipts):
    rates = (0.0, 0.1, 0.25, 0.5)
    by_rate = {r: _by_id(build_cases(receipts, 3, r)) for r in rates}
    for rid in by_rate[0.0]:
        flags = [by_rate[r][rid].has_decoys for r in rates]
        assert flags == sorted(flags)  # once a receipt has decoys it keeps them at higher rates
        for r in rates:
            c = by_rate[r][rid]
            if not c.has_decoys:
                assert c.to_json()["candidates"] == by_rate[0.0][rid].to_json()["candidates"]
            assert c.has_decoys == any(t.kind.startswith("decoy") for t in c.candidates)


def test_true_charge_is_explainable_and_decoys_are_not(receipts):
    for c in build_cases(receipts, 1, 1.0):
        rec = next(r for r in receipts if r.id == c.receipt_id)
        true = next((t for t in c.candidates if t.kind == "true"), None)
        if true is None:
            assert c.true_id is None
            continue
        lag = (true.posted - rec.date).days
        assert 0 <= lag <= 3
        assert -0.021 * rec.total - 0.01 <= true.amount - rec.total <= 0.2 * rec.total + 0.01
        for t in c.candidates:
            if t.kind == "decoy_amount":
                assert abs(t.amount - rec.total) > 2 * abs(true.amount - rec.total)
            if t.kind == "decoy_date":
                lag_d = (t.posted - rec.date).days
                assert lag_d < 0 or lag_d > 3


def test_no_match_share_close_to_rate(receipts):
    many = receipts * 1
    cases = [c for s in range(1, 11) for c in build_cases(many, s, 0.0)]
    share = sum(c.true_id is None for c in cases) / len(cases)
    assert 0.08 < share < 0.24


def test_ids_unique(receipts):
    for c in build_cases(receipts, 1, 0.5):
        ids = [t.id for t in c.candidates]
        assert len(ids) == len(set(ids))


def test_descriptor_shapes():
    import random

    seen = set()
    for i in range(50):
        d, style = make_descriptor("SYARIKAT PERNIAGAAN GIN KEE SDN BHD", random.Random(i))
        assert len(d) <= 25 and d == d.upper()
        assert "SDN" not in d
        seen.add(style.split("+")[0])
    assert {"plain_city", "processor", "store_number", "abbrev"} <= seen
