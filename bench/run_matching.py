"""Run the matchers on the test split: 345 SROIE test receipts x 3 seeds x 4 decoy rates.

    uv run python -m bench.run_matching --limit 5       # pilot, writes bench/results/pilot/
    uv run python -m bench.run_matching                 # full run

Headline arms
  rules      OCR text + rules extractor -> rules matcher (no model call anywhere)
  llm        OCR text + every candidate -> Claude Haiku 5.5, one call
  combined   OCR text + rules extractor -> rules scores; the model adjudicates the middle band
Ablations (no extra model calls; reuse extraction outputs)
  rules@llm_text   rules matcher on fields extracted by the model from OCR text (repeat 0)
  rules@llm_image  rules matcher on fields extracted by the model from the image (repeat 0)
  rules@gold       rules matcher on the dataset's labels (upper bound for the matching logic)

Model answers are cached by prompt within a seed: a receipt whose candidate list is identical at
two decoy rates (it received no look-alikes at the lower rate) sends the same prompt and gets the
recorded answer. The cache tag includes the seed, so seeds never share answers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bench.common import (
    CACHE,
    DATASET,
    RESULTS,
    CachedLLM,
    add_spend,
    pmap,
    read_jsonl_gz,
    read_spend,
    write_jsonl_gz,
)
from receipt_match.dataset import gold_receipt, load_records
from receipt_match.extract_rules import extract_fields_rules
from receipt_match.llm import BedrockClient
from receipt_match.matchers import CombinedMatcher, LLMMatcher, RulesConfig, RulesMatcher
from receipt_match.types import ReceiptFields, case_from_json, fields_from_json

HEADLINE = ("rules", "llm", "combined")
ABLATIONS = ("rules@llm_text", "rules@llm_image", "rules@gold")


def load_extracted(arm: str, raw_dir: Path) -> dict[str, ReceiptFields]:
    path = raw_dir / f"{arm}__sroie-test__r0.jsonl"
    out = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            out[row["id"]] = fields_from_json(row["fields"])
    return out


def decision_row(case, arm: str, d) -> dict:
    j = d.to_json()
    j["scores"] = j["scores"][:5]
    return {
        "arm": arm,
        "receipt_id": case.receipt_id,
        "seed": case.seed,
        "decoy_rate": case.decoy_rate,
        "has_decoys": case.has_decoys,
        "true_id": case.true_id,
        "decision": j,
        "raw": d.raw,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default=",".join(HEADLINE + ABLATIONS))
    ap.add_argument("--model", default="us.anthropic.claude-haiku-5-5")
    ap.add_argument("--rates", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--suffix", default="", help="appended to output names, e.g. for another model")
    args = ap.parse_args()
    arms = args.arms.split(",")
    out_dir = RESULTS / ("pilot" if args.limit else "") / "matching_raw"
    raw_dir = RESULTS / ("pilot" if args.limit else "") / "extraction_raw"

    cfg = RulesConfig.from_json(json.loads((RESULTS / "rules_config.json").read_text())["config"])
    recs = {r["id"]: r for r in load_records("sroie", "test")}
    rows = read_jsonl_gz(DATASET / "feeds-test.jsonl.gz")
    cases = [case_from_json(r) for r in rows]
    if args.limit:
        keep = sorted({c.receipt_id for c in cases})[: args.limit]
        cases = [c for c in cases if c.receipt_id in keep]
    if args.rates:
        rates = {float(x) for x in args.rates.split(",")}
        cases = [c for c in cases if c.decoy_rate in rates]
    if args.seeds:
        seeds = {int(x) for x in args.seeds.split(",")}
        cases = [c for c in cases if c.seed in seeds]

    sources: dict[str, dict[str, ReceiptFields]] = {
        "rules": {rid: extract_fields_rules(r["ocr_text"]) for rid, r in recs.items()},
    }
    gold = {}
    for rid, r in recs.items():
        g = gold_receipt(r)
        if g:
            gold[rid] = ReceiptFields(g.company, g.date, g.total)
    sources["gold"] = gold
    for src in ("llm_text", "llm_image"):
        if f"rules@{src}" in arms:
            sources[src] = load_extracted(src, raw_dir)

    need_llm = any(a in arms for a in ("llm", "combined"))
    cached = (
        CachedLLM(BedrockClient(args.model), CACHE / "llm.jsonl", spent_before=read_spend()["total_usd"])
        if need_llm
        else None
    )
    t0 = time.time()
    try:
        for arm in arms:
            src = arm.split("@")[1] if "@" in arm else "rules"

            def one(case, arm=arm, src=src):
                fields = sources[src][case.receipt_id]
                ocr = recs[case.receipt_id]["ocr_text"]
                if arm == "llm":
                    m = LLMMatcher(cached.with_tag(f"match-llm-s{case.seed}"), cfg)
                elif arm == "combined":
                    m = CombinedMatcher(cached.with_tag(f"match-combined-s{case.seed}"), cfg)
                else:
                    m = RulesMatcher(cfg)
                return decision_row(case, arm, m.match(fields, case.candidates, ocr))

            workers = 8 if arm in ("llm", "combined") else 1
            out = pmap(one, cases, workers=workers)
            write_jsonl_gz(out_dir / f"{arm}{args.suffix}.jsonl.gz", out)
            print(f"{arm}: {len(out)} decisions, {time.time() - t0:.0f}s")
    finally:
        if cached is not None:
            add_spend(f"matching{'-pilot' if args.limit else ''}{args.suffix}", cached)
            print(
                f"fresh calls {cached.fresh_calls}, cache hits {cached.hits}, spent ${cached.fresh_cost:.4f}"
            )


if __name__ == "__main__":
    main()
