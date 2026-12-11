"""Field extraction arms on SROIE and CORD.

    uv run python -m bench.run_extraction --limit 5 --repeats 1     # pilot
    uv run python -m bench.run_extraction                           # full: SROIE test + CORD test, k=3

Arms: rules (OCR text + rules, no model), llm_text (OCR text + Claude Haiku 5.5),
llm_image (receipt image + Claude Haiku 5.5). The rules arm also runs on the SROIE train split
(the dev split), because the rules matcher is tuned there.
Writes bench/results/extraction_raw/<arm>__<dataset>-<split>__r<k>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time

from bench.common import CACHE, RESULTS, CachedLLM, add_spend, pmap, read_spend
from receipt_match.dataset import image_bytes, load_records
from receipt_match.extract_llm import extract_fields_llm_image, extract_fields_llm_text
from receipt_match.extract_rules import extract_fields_rules
from receipt_match.llm import BedrockClient

RAW = RESULTS / "extraction_raw"


def _row(rec: dict, fields, ok: bool = True, raw: str = "", **kw) -> dict:
    return {"id": rec["id"], "fields": fields.to_json(), "ok": ok, "raw": raw, **kw}


def run_rules(dataset: str, split: str, recs: list[dict]) -> None:
    rows = []
    for r in recs:
        t0 = time.perf_counter()
        f = extract_fields_rules(r["ocr_text"])
        rows.append(_row(r, f, latency_ms=round((time.perf_counter() - t0) * 1000, 3)))
    write_rows(f"rules__{dataset}-{split}__r0", rows)


def write_rows(name: str, rows: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / f"{name}.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {name}: {len(rows)} rows")


def run_llm(cached: CachedLLM, arm: str, dataset: str, split: str, recs: list[dict], repeats: int) -> None:
    for k in range(repeats):
        llm = cached.with_tag(f"extract-r{k}")

        def one(rec: dict, llm=llm) -> dict:
            if arm == "llm_text":
                res = extract_fields_llm_text(llm, rec["ocr_text"])
            else:
                res = extract_fields_llm_image(llm, image_bytes(rec))
            return _row(
                rec,
                res.fields,
                res.ok,
                res.raw,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                cost_usd=res.cost_usd,
                latency_ms=round(res.latency_ms, 1),
            )

        rows = pmap(one, recs)
        write_rows(f"{arm}__{dataset}-{split}__r{k}", rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N receipts per split (pilot)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arms", default="rules,llm_text,llm_image")
    ap.add_argument("--datasets", default="sroie,cord")
    args = ap.parse_args()
    global RAW
    if args.limit:
        RAW = RESULTS / "pilot" / "extraction_raw"
    arms = args.arms.split(",")
    spent = read_spend()["total_usd"]
    cached = (
        CachedLLM(BedrockClient(), CACHE / "llm.jsonl", spent_before=spent) if set(arms) - {"rules"} else None
    )
    jobs = []
    if "sroie" in args.datasets:
        jobs += [("sroie", "train", False), ("sroie", "test", True)]
    if "cord" in args.datasets:
        jobs += [("cord", "test", True)]
    t0 = time.time()
    try:
        for dataset, split, use_llm in jobs:
            recs = load_records(dataset, split)
            if args.limit:
                recs = recs[: args.limit]
            if "rules" in arms:
                run_rules(dataset, split, recs)
            if use_llm and cached is not None:
                for arm in ("llm_text", "llm_image"):
                    if arm in arms:
                        run_llm(cached, arm, dataset, split, recs, args.repeats)
    finally:
        if cached is not None:
            add_spend(f"extraction{'-pilot' if args.limit else ''}", cached)
            print(
                f"fresh calls {cached.fresh_calls}, cache hits {cached.hits}, "
                f"spent ${cached.fresh_cost:.4f} in {time.time() - t0:.0f}s"
            )


if __name__ == "__main__":
    main()
