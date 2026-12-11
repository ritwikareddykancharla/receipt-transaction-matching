from __future__ import annotations

import json
from datetime import date

from receipt_match.features import amount_score, clean_descriptor, date_score, merchant_score
from receipt_match.llm import ScriptedClient
from receipt_match.matchers import CombinedMatcher, LLMMatcher, RulesConfig, RulesMatcher, parse_choice
from receipt_match.types import ReceiptFields, Transaction


def test_amount_score_orders_explanations():
    assert amount_score(10.0, 10.0) == 1.0
    assert (
        amount_score(10.0, 10.05)
        > amount_score(10.0, 10.3)
        > amount_score(10.0, 11.5)
        > amount_score(10.0, 9.0)
    )
    assert amount_score(None, 10.0) == 0.3


def test_date_score_never_before_receipt():
    d = date(2018, 1, 10)
    assert date_score(d, date(2018, 1, 10)) == 1.0
    assert (
        date_score(d, date(2018, 1, 13)) > date_score(d, date(2018, 1, 15)) > date_score(d, date(2018, 1, 8))
    )


def test_merchant_score_handles_processor_prefix_and_store_number():
    assert clean_descriptor("SQ *MR D I Y #4421") == "MR D I Y"
    assert merchant_score("MR D.I.Y. (JOHOR) SDN BHD", "SQ *MR D I Y #4421") > 0.9
    assert merchant_score("MR D.I.Y. (JOHOR) SDN BHD", "AEON CO KLANG") < 0.6


def _txns():
    return [
        Transaction("T1", "BOOK TA K KAJANG", 9.0, date(2018, 12, 26)),
        Transaction("T2", "BOOK TA K KAJANG", 12.4, date(2018, 12, 26)),
        Transaction("T3", "AEON CO KLANG", 9.0, date(2018, 12, 27)),
    ]


FIELDS = ReceiptFields("BOOK TA .K (TAMAN DAYA) SDN BHD", date(2018, 12, 25), 9.0)


def test_rules_matcher_picks_exact_charge():
    d = RulesMatcher(RulesConfig()).match(FIELDS, _txns())
    assert d.txn_id == "T1" and d.path == "rules" and d.llm_calls == 0


def test_rules_matcher_says_no_match_when_nothing_fits():
    txns = [Transaction("T9", "AEON CO KLANG", 55.0, date(2018, 11, 1))]
    d = RulesMatcher(RulesConfig()).match(FIELDS, txns)
    assert d.txn_id is None and d.path == "rules_no_match"


def test_parse_choice():
    ids = {"T1", "T2"}
    assert parse_choice('{"match": "T2", "confidence": 80, "reason": "x"}', ids)[:2] == ("T2", 0.8)
    assert parse_choice('text {"match": "none", "confidence": 90}', ids)[0] is None
    assert parse_choice('{"match": "T7"}', ids)[3] is False
    assert parse_choice("not json", ids)[3] is False


def test_llm_matcher_uses_model_reply():
    llm = ScriptedClient(lambda s, p, img: json.dumps({"match": "T2", "confidence": 70, "reason": "r"}))
    d = LLMMatcher(llm).match(FIELDS, _txns(), "receipt text")
    assert d.txn_id == "T2" and d.llm_calls == 1 and d.path == "llm"
    assert llm.calls == 1


def test_combined_skips_model_for_clear_cases_and_asks_for_close_ones():
    calls = []

    def responder(system, prompt, img):
        calls.append(prompt)
        assert "<shortlist>" in prompt and "scores: amount" in prompt
        return json.dumps({"match": "none", "confidence": 60, "reason": "r"})

    cfg = RulesConfig(accept_threshold=0.85, accept_margin=0.1, reject_threshold=0.5)
    m = CombinedMatcher(ScriptedClient(responder), cfg)
    clear = m.match(FIELDS, [_txns()[0], _txns()[2]], "ocr")
    assert clear.txn_id == "T1" and clear.llm_calls == 0
    close = m.match(
        FIELDS, _txns()[:2] + [Transaction("T4", "BOOK TA K KAJANG", 9.02, date(2018, 12, 27))], "ocr"
    )
    assert close.llm_calls == 1 and close.txn_id is None
    nothing = m.match(FIELDS, [Transaction("T9", "AEON CO KLANG", 55.0, date(2018, 11, 1))], "ocr")
    assert nothing.path == "rules_no_match" and nothing.llm_calls == 0
    assert len(calls) == 1


def test_config_round_trip():
    cfg = RulesConfig(w_amount=0.3, w_date=0.3, w_merchant=0.4)
    assert RulesConfig.from_json(json.loads(json.dumps(cfg.to_json()))) == cfg
