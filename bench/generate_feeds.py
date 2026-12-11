"""Generate the card-transaction feeds for every receipt, seed and decoy rate.

    uv run python -m bench.generate_feeds

Writes bench/dataset/feeds-<split>.jsonl.gz (one row per receipt x seed x rate) and
bench/dataset/manifest.json with counts and SHA-256 checksums. The output is byte-identical on
every run (fixed seeds, gzip mtime 0).
"""

from __future__ import annotations

import hashlib
import json

from bench.common import DATASET, write_jsonl_gz
from receipt_match.dataset import gold_receipt, load_records
from receipt_match.generator import DECOY_RATES, NO_MATCH_RATE, build_cases

SEEDS = (1, 2, 3)
SPLITS = {"dev": "train", "test": "test"}  # our name -> SROIE split


def main() -> None:
    manifest: dict = {
        "source": "rth/sroie-2019-v2@ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c",
        "seeds": list(SEEDS),
        "decoy_rates": list(DECOY_RATES),
        "no_match_rate": NO_MATCH_RATE,
        "splits": {},
    }
    for name, sroie_split in SPLITS.items():
        recs = load_records("sroie", sroie_split)
        gold = [g for g in (gold_receipt(r) for r in recs) if g is not None]
        excluded = sorted({r["id"] for r in recs} - {g.id for g in gold})
        rows = []
        for seed in SEEDS:
            for rate in DECOY_RATES:
                for c in build_cases(gold, seed, rate):
                    rows.append(c.to_json())
        path = DATASET / f"feeds-{name}.jsonl.gz"
        write_jsonl_gz(path, rows)
        n_cands = [len(r["candidates"]) for r in rows]
        manifest["splits"][name] = {
            "sroie_split": sroie_split,
            "receipts_total": len(recs),
            "receipts_used": len(gold),
            "excluded_missing_label": excluded,
            "cases": len(rows),
            "no_match_cases": sum(r["true_id"] is None for r in rows),
            "candidates_mean": round(sum(n_cands) / len(n_cands), 2),
            "candidates_max": max(n_cands),
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(name, manifest["splits"][name]["cases"], "cases", manifest["splits"][name]["sha256"][:12])
    (DATASET / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
