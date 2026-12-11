"""Extrapolate the full-run Bedrock cost from the 5-receipt pilot, before running the full benchmark.

    uv run python -m bench.estimate_cost

Reads the pilot outputs under bench/results/pilot/ and writes bench/results/pilot/estimate.json.
"""

from __future__ import annotations

import json

from bench.common import DATASET, RESULTS, read_jsonl_gz, write_json

PILOT = RESULTS / "pilot"


def main() -> None:
    manifest = json.loads((DATASET / "manifest.json").read_text())
    n_test = manifest["splits"]["test"]["receipts_used"]
    est: dict = {
        "pilot_receipts": 5,
        "full_receipts_sroie_test": n_test,
        "full_receipts_cord_test": 100,
        "items": [],
    }
    raw = PILOT / "extraction_raw"
    for arm in ("llm_text", "llm_image"):
        for ds, n_full in (("sroie", 347), ("cord", 100)):
            rows = [json.loads(line) for line in (raw / f"{arm}__{ds}-test__r0.jsonl").open()]
            per = sum(r.get("cost_usd", 0.0) for r in rows) / len(rows)
            est["items"].append(
                {
                    "what": f"extraction {arm} {ds} test, 3 repeats",
                    "usd_per_call": per,
                    "calls": n_full * 3,
                    "usd": per * n_full * 3,
                }
            )
    for arm in ("llm", "combined"):
        rows = read_jsonl_gz(PILOT / "matching_raw" / f"{arm}.jsonl.gz")
        # cost of unique prompts actually sent in the pilot, scaled by receipts
        seen = set()
        cost = 0.0
        for r in rows:
            d = r["decision"]
            key = (r["seed"], r["receipt_id"], r["raw"], d["input_tokens"])
            if d["llm_calls"] and key not in seen:
                seen.add(key)
                cost += d["cost_usd"]
        est["items"].append(
            {
                "what": f"matching {arm}, 3 seeds x 4 rates (identical prompts within a seed answered once)",
                "pilot_usd": cost,
                "usd": cost * n_test / 5,
            }
        )
    est["total_usd"] = round(sum(i["usd"] for i in est["items"]), 3)
    est["cap_usd"] = 8.0
    write_json(PILOT / "estimate.json", est)
    print(json.dumps(est, indent=2))


if __name__ == "__main__":
    main()
