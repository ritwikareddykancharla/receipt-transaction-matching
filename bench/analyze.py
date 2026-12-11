"""Compute every reported number from the raw outputs and write bench/results/results.json.

    uv run python -m bench.analyze

Also writes example traces for the error categories to bench/traces/.
Intervals: 95% bootstrap over receipts (1,000 resamples; a receipt's three seeds move together),
Wilson intervals where a single proportion over independent receipts is reported.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime

from bench.common import DATASET, RESULTS, TRACES, read_jsonl_gz, read_spend, write_json
from receipt_match.dataset import gold_receipt, load_records
from receipt_match.llm import PRICE_SOURCE, PRICES_PER_MTOK
from receipt_match.metrics import (
    Outcome,
    bootstrap_ci,
    counts,
    f1,
    no_match_accuracy,
    paired_diff,
    percentile,
    pr_curve,
    precision,
    recall,
)
from receipt_match.normalize import field_equal, norm_company
from receipt_match.types import case_from_json, fields_from_json

ARMS = ["rules", "llm", "combined"]
ABLATIONS = ["rules@llm_text", "rules@llm_image", "rules@gold"]
EXTRA = ["llm_sonnet"]  # optional arm, analysed only if present
RATES = [0.0, 0.1, 0.25, 0.5]
RAW_M = RESULTS / "matching_raw"
RAW_E = RESULTS / "extraction_raw"


def r4(x: float) -> float | None:
    return None if x != x else round(x, 4)


def ci_dict(t: tuple[float, float, float]) -> dict:
    return {"value": r4(t[0]), "lo": r4(t[1]), "hi": r4(t[2])}


# ---------------------------------------------------------------- extraction


def cord_total_gold(rec: dict) -> str | None:
    t = (rec.get("gt_parse") or {}).get("total")
    if isinstance(t, list):
        t = t[0] if t else None
    if not isinstance(t, dict):
        return None
    v = t.get("total_price")
    if isinstance(v, list):
        v = v[0] if v else None
    return v


def cord_rupiah(gold: str) -> int | None:
    """CORD totals are whole rupiah: '60.000', '28,000', 'Rp 165000.00', '9.500,00' -> 60000 ..."""
    s = re.sub(r"[^0-9.,]", "", gold)
    s = re.sub(r"[.,]\d{2}$", "", s)  # drop a two-digit decimal part
    digits = re.sub(r"[.,]", "", s)
    return int(digits) if digits else None


def cord_total_equal(gold: str | None, pred: float | None) -> bool:
    if gold is None or pred is None:
        return False
    g = cord_rupiah(gold)
    return g is not None and abs(pred - g) < 0.5


def load_raw(name: str) -> list[dict]:
    p = RAW_E / f"{name}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.open()]


class FieldOutcome:
    def __init__(self, rid: str, has_gold: bool, predicted: bool, correct: bool) -> None:
        self.receipt_id = rid
        self.has_match = has_gold
        self.predicted = predicted
        self.correct = correct


def field_prec(xs) -> float:
    s = sum(x.predicted for x in xs)
    return sum(x.correct for x in xs) / s if s else float("nan")


def field_rec(xs) -> float:
    h = sum(x.has_match for x in xs)
    return sum(x.correct for x in xs) / h if h else float("nan")


def extraction_section() -> dict:
    sroie = {r["id"]: r for r in load_records("sroie", "test")}
    cord = {r["id"]: r for r in load_records("cord", "test")}
    out: dict = {"sroie_test": {}, "cord_test": {}, "notes": {}}
    fields_sroie = ["merchant", "merchant_name", "date", "total"]

    def sroie_outcomes(rows: list[dict]) -> dict[str, list[FieldOutcome]]:
        res: dict[str, list[FieldOutcome]] = {f: [] for f in fields_sroie}
        for row in rows:
            e = sroie[row["id"]]["entities"]
            f = row["fields"]
            for fld in fields_sroie:
                gold_key = {
                    "merchant": "company",
                    "merchant_name": "company",
                    "date": "date",
                    "total": "total",
                }[fld]
                g = (e.get(gold_key) or "").strip() or None
                p = f.get("merchant" if fld.startswith("merchant") else fld)
                p = None if p in (None, "") else str(p)
                if fld == "merchant_name":
                    ok = (
                        g is not None
                        and p is not None
                        and norm_company(g) == norm_company(p)
                        and norm_company(g) != ""
                    )
                else:
                    ok = field_equal(fld, g, p)
                res[fld].append(FieldOutcome(row["id"], g is not None, p is not None, ok))
        return res

    def cord_outcomes(rows: list[dict]) -> dict[str, list[FieldOutcome]]:
        res: dict[str, list[FieldOutcome]] = {"total": []}
        for row in rows:
            g = cord_total_gold(cord[row["id"]])
            p = row["fields"].get("total")
            res["total"].append(FieldOutcome(row["id"], g is not None, p is not None, cord_total_equal(g, p)))
        return res

    for ds, fn, _recs in (("sroie", sroie_outcomes, sroie), ("cord", cord_outcomes, cord)):
        key = f"{ds}_test"
        per_arm_pooled: dict[str, dict[str, list[FieldOutcome]]] = {}
        for arm in ("rules", "llm_text", "llm_image"):
            reps = [load_raw(f"{arm}__{ds}-test__r{k}") for k in range(3)]
            reps = [r for r in reps if r]
            if not reps:
                continue
            per_rep = [fn(r) for r in reps]
            pooled = {f: [x for pr in per_rep for x in pr[f]] for f in per_rep[0]}
            per_arm_pooled[arm] = pooled
            arm_out: dict = {"repeats": len(reps), "receipts": len(reps[0]), "fields": {}}
            for fld, xs in pooled.items():
                pr = [field_prec(p[fld]) for p in per_rep]
                rc = [field_rec(p[fld]) for p in per_rep]
                arm_out["fields"][fld] = {
                    "precision": ci_dict(bootstrap_ci(xs, field_prec)),
                    "recall": ci_dict(bootstrap_ci(xs, field_rec)),
                    "recall_by_repeat": [r4(x) for x in rc],
                    "precision_by_repeat": [r4(x) for x in pr],
                }
            # run-to-run agreement on the extracted values
            if len(reps) > 1:
                agree = 0
                for i in range(len(reps[0])):
                    vals = {json.dumps(r[i]["fields"], sort_keys=True) for r in reps}
                    agree += len(vals) == 1
                arm_out["all_repeats_identical"] = r4(agree / len(reps[0]))
            rows_all = [x for r in reps for x in r]
            costs = [x.get("cost_usd", 0.0) for x in rows_all]
            lats = [x.get("latency_ms", 0.0) for x in rows_all]
            arm_out["cost_per_receipt_usd"] = r4(sum(costs) / len(costs)) if costs else 0.0
            arm_out["cost_per_receipt_usd_exact"] = sum(costs) / len(costs) if costs else 0.0
            arm_out["latency_ms_p50"] = round(percentile(lats, 0.5), 1)
            arm_out["latency_ms_p95"] = round(percentile(lats, 0.95), 1)
            arm_out["unparseable_replies"] = sum(not x["ok"] for x in rows_all)
            arm_out["input_tokens_mean"] = round(
                sum(x.get("input_tokens", 0) for x in rows_all) / len(rows_all), 1
            )
            out[key][arm] = arm_out
        # paired: image minus text, per field (recall, which here equals accuracy on labelled receipts)
        if "llm_text" in per_arm_pooled and "llm_image" in per_arm_pooled:
            out[key]["image_minus_text"] = {
                fld: {
                    "recall": ci_dict(
                        paired_diff(
                            per_arm_pooled["llm_text"][fld], per_arm_pooled["llm_image"][fld], field_rec
                        )
                    ),
                    "precision": ci_dict(
                        paired_diff(
                            per_arm_pooled["llm_text"][fld], per_arm_pooled["llm_image"][fld], field_prec
                        )
                    ),
                }
                for fld in per_arm_pooled["llm_text"]
            }
        if "rules" in per_arm_pooled and "llm_text" in per_arm_pooled:
            out[key]["text_llm_minus_rules"] = {
                fld: {
                    "recall": ci_dict(
                        paired_diff(per_arm_pooled["rules"][fld], per_arm_pooled["llm_text"][fld], field_rec)
                    )
                }
                for fld in per_arm_pooled["rules"]
            }
    out["notes"] = {
        "merchant": "normalised exact match of the company name (upper case, punctuation and spaces removed)",
        "merchant_name": "company name with legal suffixes (SDN BHD, BHD, ...) and parenthesised parts removed, then compared",
        "date": "same calendar date after parsing (labels day-first)",
        "total": "same amount to the cent",
        "cord_total": "CORD amounts are whole rupiah written with thousands separators; compared as digit strings",
        "cord_labels": "CORD v2 gt_parse has menu items, sub_total and total groups; no store name and no date, so only the total is scored",
        "precision": "correct / receipts where the arm returned a value",
        "recall": "correct / receipts with a label for the field",
    }
    return out


# ---------------------------------------------------------------- matching


def load_cases() -> dict[tuple[str, int, float], object]:
    rows = read_jsonl_gz(DATASET / "feeds-test.jsonl.gz")
    out = {}
    for r in rows:
        c = case_from_json(r)
        out[(c.receipt_id, c.seed, c.decoy_rate)] = c
    return out


PAYMENT_WORDS = re.compile(r"cash|tender|paid by|not.{0,20}card", re.I)


def declined_citing_payment(rows: list[dict]) -> int:
    """Receipts with a real charge where the model answered none and its reason cites the printed payment method."""
    return sum(
        1
        for r in rows
        if r["true_id"]
        and r["decision"]["txn_id"] is None
        and r["decision"]["path"] == "llm"
        and PAYMENT_WORDS.search(r["decision"].get("llm_reason") or "")
    )


def run1_section() -> dict | None:
    """First matching run, before the prompts said to ignore the payment method printed on receipts."""
    d = RESULTS / "matching_raw_run1"
    if not d.exists():
        return None
    out: dict = {
        "note": "prompt said receipts with no match may have been paid in cash; superseded",
        "arms": {},
    }
    for arm in ARMS:
        rows = read_jsonl_gz(d / f"{arm}.jsonl.gz")
        r50 = [r for r in rows if r["decoy_rate"] == 0.5]
        os_ = [to_outcome(r) for r in r50]
        out["arms"][arm] = {
            "precision_0.5": r4(precision(os_)),
            "recall_0.5": r4(recall(os_)),
            "no_match_accuracy_0.5": r4(no_match_accuracy(os_)),
            "declined_citing_payment_method_all_rates": declined_citing_payment(rows),
            "missed_matches_all_rates": sum(
                1 for r in rows if r["true_id"] and r["decision"]["txn_id"] != r["true_id"]
            ),
        }
    return out


def to_outcome(row: dict) -> Outcome:
    d = row["decision"]
    return Outcome(
        receipt_id=row["receipt_id"],
        seed=row["seed"],
        has_match=row["true_id"] is not None,
        predicted=d["txn_id"] is not None,
        correct=d["txn_id"] is not None and d["txn_id"] == row["true_id"],
        confidence=d["confidence"],
        no_llm=d["llm_calls"] == 0,
        cost_usd=d["cost_usd"],
        latency_ms=d["latency_ms"],
    )


def classify(row: dict, case, src_fields, gold_fields) -> str:
    d = row["decision"]
    pred, true = d["txn_id"], row["true_id"]
    if pred is not None and pred == true:
        return "correct"
    if pred is None and true is None:
        return "correct"
    if d["path"] == "llm_error":
        return "model_reply_unusable"
    kinds = {t.id: t.kind for t in case.candidates}
    if pred is not None:
        k = kinds.get(pred, "background")
        base = {
            "decoy_amount": "picked_lookalike_wrong_amount",
            "decoy_date": "picked_lookalike_impossible_date",
            "amount_twin": "picked_other_merchant_same_amount",
            "background": "picked_other_merchant",
        }[k]
        return base + ("__receipt_had_no_match" if true is None else "")
    # missed a real match
    sf = src_fields
    gf = gold_fields
    if gf is not None and sf is not None:
        if sf.total is None or gf.total is None or abs(sf.total - gf.total) > 0.005:
            return "missed_match__total_misread"
        if sf.date != gf.date:
            return "missed_match__date_misread"
    true_t = next(t for t in case.candidates if t.id == true)
    noise = true_t.noise.split(";")[0]
    if noise in ("tip", "fx"):
        return f"missed_match__amount_{noise}"
    return "missed_match__other"


def matching_section() -> tuple[dict, dict]:
    cases = load_cases()
    recs = {r["id"]: r for r in load_records("sroie", "test")}
    from receipt_match.extract_rules import extract_fields_rules
    from receipt_match.types import ReceiptFields

    gold = {}
    for rid, r in recs.items():
        g = gold_receipt(r)
        if g:
            gold[rid] = ReceiptFields(g.company, g.date, g.total)
    srcs = {"rules": {rid: extract_fields_rules(r["ocr_text"]) for rid, r in recs.items()}, "gold": gold}
    for s in ("llm_text", "llm_image"):
        p = RAW_E / f"{s}__sroie-test__r0.jsonl"
        if p.exists():
            srcs[s] = {
                json.loads(line)["id"]: fields_from_json(json.loads(line)["fields"]) for line in p.open()
            }

    all_arms = [a for a in ARMS + ABLATIONS + EXTRA if (RAW_M / f"{a}.jsonl.gz").exists()]
    rows_by_arm = {a: read_jsonl_gz(RAW_M / f"{a}.jsonl.gz") for a in all_arms}
    out: dict = {"arms": {}, "paired": {}, "pr_curves": {}, "errors": {}, "degradation": {}}
    outcomes: dict[str, dict[float, list[Outcome]]] = {}
    for arm, rows in rows_by_arm.items():
        by_rate: dict[float, list[Outcome]] = defaultdict(list)
        by_rate_decoyed: dict[float, list[Outcome]] = defaultdict(list)
        lat_by_rate: dict[float, list[float]] = defaultdict(list)
        for row in rows:
            o = to_outcome(row)
            by_rate[row["decoy_rate"]].append(o)
            if row["has_decoys"]:
                by_rate_decoyed[row["decoy_rate"]].append(o)
            lat_by_rate[row["decoy_rate"]].append(o.latency_ms)
        outcomes[arm] = by_rate
        arm_out = {}
        for rate in sorted(by_rate):
            os_ = by_rate[rate]
            c = counts(os_)
            costs = [o.cost_usd for o in os_]
            lats = lat_by_rate[rate]
            correct = c["correct"] + c["no_match_correct"]
            arm_out[str(rate)] = {
                "counts": c,
                "precision": ci_dict(bootstrap_ci(os_, precision)),
                "recall": ci_dict(bootstrap_ci(os_, recall)),
                "f1": ci_dict(bootstrap_ci(os_, f1)),
                "no_match_accuracy": ci_dict(bootstrap_ci(os_, no_match_accuracy)),
                "share_without_llm_call": r4(c["no_llm"] / c["n"]),
                "cost_per_receipt_usd": sum(costs) / len(costs),
                "cost_per_correct_decision_usd": sum(costs) / correct if correct else None,
                "latency_ms_p50": round(percentile(lats, 0.5), 2),
                "latency_ms_p95": round(percentile(lats, 0.95), 2),
                "precision_by_seed": [
                    r4(precision([o for o in os_ if o.seed == s])) for s in sorted({o.seed for o in os_})
                ],
                "recall_by_seed": [
                    r4(recall([o for o in os_ if o.seed == s])) for s in sorted({o.seed for o in os_})
                ],
                "on_receipts_with_lookalikes": (
                    {
                        "n": len(by_rate_decoyed[rate]),
                        "precision": ci_dict(bootstrap_ci(by_rate_decoyed[rate], precision)),
                        "recall": ci_dict(bootstrap_ci(by_rate_decoyed[rate], recall)),
                    }
                    if by_rate_decoyed[rate]
                    else None
                ),
            }
            out["pr_curves"].setdefault(arm, {})[str(rate)] = pr_curve(os_)
        out["arms"][arm] = arm_out

        # error categories, pooled over seeds and rates, and at the 50% rate
        src = arm.split("@")[1] if "@" in arm else ("rules" if arm in ("rules", "combined") else None)
        cat_all: Counter = Counter()
        cat_50: Counter = Counter()
        examples: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            case = cases[(row["receipt_id"], row["seed"], row["decoy_rate"])]
            sf = srcs.get(src, {}).get(row["receipt_id"]) if src else None
            cat = classify(row, case, sf, gold.get(row["receipt_id"]))
            if cat == "correct":
                continue
            cat_all[cat] += 1
            if row["decoy_rate"] == 0.5:
                cat_50[cat] += 1
            examples[cat].append(row)
        out["errors"][arm] = {
            "all_rates": dict(cat_all.most_common()),
            "rate_0.5": dict(cat_50.most_common()),
            "declined_citing_payment_method": declined_citing_payment(rows),
        }
        if arm in ARMS:
            write_traces(arm, examples, cases, recs, srcs.get(src) if src else None, gold)

    # paired comparisons per rate (same receipts, same seeds)
    pairs = [("rules", "combined"), ("llm", "combined"), ("rules", "llm")]
    pairs += [("rules", a) for a in ABLATIONS + EXTRA if a in outcomes]
    if "llm_sonnet" in outcomes:
        pairs.append(("llm", "llm_sonnet"))
    for a, b in pairs:
        if a not in outcomes or b not in outcomes:
            continue
        key = f"{b}_minus_{a}"
        out["paired"][key] = {}
        for rate in RATES:
            if rate not in outcomes[a] or rate not in outcomes[b]:
                continue
            oa, ob = outcomes[a][rate], outcomes[b][rate]
            # compare on the same seeds only (the Sonnet arm runs seed 1 only)
            common = {o.seed for o in oa} & {o.seed for o in ob}
            oa = [o for o in oa if o.seed in common]
            ob = [o for o in ob if o.seed in common]
            out["paired"][key][str(rate)] = {
                "precision": ci_dict(paired_diff(oa, ob, precision)),
                "recall": ci_dict(paired_diff(oa, ob, recall)),
                "no_match_accuracy": ci_dict(paired_diff(oa, ob, no_match_accuracy)),
            }
    # degradation: value at 50% minus value at 0%, same receipts
    for arm, by_rate in outcomes.items():
        if 0.0 in by_rate and 0.5 in by_rate:
            out["degradation"][arm] = {
                "precision": ci_dict(paired_diff(by_rate[0.0], by_rate[0.5], precision)),
                "recall": ci_dict(paired_diff(by_rate[0.0], by_rate[0.5], recall)),
            }
    return out, {a: len(r) for a, r in rows_by_arm.items()}


def write_traces(
    arm: str, examples: dict, cases: dict, recs: dict, src_fields: dict | None, gold: dict
) -> None:
    safe = arm.replace("@", "_at_")
    for cat, rows in examples.items():
        # deterministic pick: spread over the sorted list
        rows = sorted(rows, key=lambda r: (r["decoy_rate"], r["seed"], r["receipt_id"]))
        picks = [rows[int(i * len(rows) / 3)] for i in range(min(3, len(rows)))]
        for n, row in enumerate(picks):
            case = cases[(row["receipt_id"], row["seed"], row["decoy_rate"])]
            sf = src_fields.get(row["receipt_id"]) if src_fields else None
            g = gold.get(row["receipt_id"])
            trace = {
                "arm": arm,
                "category": cat,
                "receipt_id": row["receipt_id"],
                "seed": row["seed"],
                "decoy_rate": row["decoy_rate"],
                "true_id": row["true_id"],
                "fields_used_by_rules": sf.to_json() if sf else None,
                "gold_fields": g.to_json() if g else None,
                "candidates": [t.to_json() for t in case.candidates],
                "decision": row["decision"],
                "model_reply": row.get("raw", ""),
                "receipt_ocr_text": recs[row["receipt_id"]]["ocr_text"],
            }
            write_json(TRACES / f"{safe}__{cat}__{n + 1}.json", trace)


def main() -> None:
    if TRACES.exists():
        shutil.rmtree(TRACES)
    TRACES.mkdir(parents=True)
    extraction = extraction_section()
    matching, n_rows = matching_section()
    manifest = json.loads((DATASET / "manifest.json").read_text())
    rules_cfg = json.loads((RESULTS / "rules_config.json").read_text())
    spend = read_spend()
    pilot_est = RESULTS / "pilot" / "estimate.json"
    results = {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": f"{platform.platform()}, Python {platform.python_version()}",
        "model": "us.anthropic.claude-haiku-5-5",
        "prices_per_mtok_usd": {k: {"input": v[0], "output": v[1]} for k, v in PRICES_PER_MTOK.items()},
        "price_source": PRICE_SOURCE,
        "dataset": manifest,
        "rules_config": rules_cfg,
        "pilot_estimate": json.loads(pilot_est.read_text()) if pilot_est.exists() else None,
        "spend": spend,
        "decision_rows": n_rows,
        "extraction": extraction,
        "matching": matching,
        "matching_run1": run1_section(),
    }
    write_json(RESULTS / "results.json", results)
    n_traces = len(list(TRACES.glob("*.json")))
    print(f"wrote results.json and {n_traces} traces")


if __name__ == "__main__":
    main()
