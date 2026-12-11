"""All three matchers over generated feeds, with a scripted model that answers from the
rules scores. Checks the plumbing and the accounting, not model quality."""

from __future__ import annotations

import json
import re

from receipt_match.generator import build_cases
from receipt_match.llm import ScriptedClient
from receipt_match.matchers import CombinedMatcher, LLMMatcher, RulesConfig, RulesMatcher
from receipt_match.metrics import Outcome, precision, recall
from receipt_match.types import ReceiptFields


def responder(system: str, prompt: str, img: bool) -> str:
    ids = re.findall(r"^(T\d+) \|", prompt, re.M)
    return json.dumps({"match": ids[0] if ids else "none", "confidence": 50, "reason": "first listed"})


def test_three_matchers_run_and_account(receipts):
    cfg = RulesConfig()
    llm = ScriptedClient(responder)
    matchers = {
        "rules": RulesMatcher(cfg),
        "llm": LLMMatcher(llm, cfg),
        "combined": CombinedMatcher(llm, cfg),
    }
    for rate in (0.0, 0.5):
        cases = build_cases(receipts, 1, rate)
        gold = {r.id: ReceiptFields(r.company, r.date, r.total) for r in receipts}
        for name, m in matchers.items():
            outs = []
            for c in cases:
                d = m.match(gold[c.receipt_id], c.candidates, "ocr text")
                assert d.txn_id is None or d.txn_id in {t.id for t in c.candidates}
                if name == "rules":
                    assert d.llm_calls == 0
                if name == "llm":
                    assert d.llm_calls == 1
                outs.append(
                    Outcome(
                        c.receipt_id,
                        1,
                        c.true_id is not None,
                        d.txn_id is not None,
                        d.txn_id is not None and d.txn_id == c.true_id,
                        d.confidence,
                        d.llm_calls == 0,
                        d.cost_usd,
                        d.latency_ms,
                    )
                )
            if name == "rules":
                # with gold fields the tuned-by-default rules should be strong on this toy feed
                assert precision(outs) > 0.8 and recall(outs) > 0.7
