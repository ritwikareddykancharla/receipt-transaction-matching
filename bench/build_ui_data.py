"""Copy results and a set of recorded example cases into ui/data/ for the static page.

    uv run python -m bench.build_ui_data

Examples are chosen by a fixed rule from seed 1 of the test run: receipts that have look-alike
charges at the 50% rate, grouped by which arms got them right, plus no-match receipts. Each
example carries the recorded decisions of the three matchers at every decoy rate, and the rules
feature scores for every candidate. Receipt images are downscaled copies of the SROIE scans.
"""

from __future__ import annotations

import io
import json
import shutil
from collections import defaultdict

from bench.common import DATASET, RESULTS, ROOT, read_jsonl_gz, write_json
from receipt_match.dataset import gold_receipt, image_bytes, load_records
from receipt_match.extract_rules import extract_fields_rules
from receipt_match.matchers import RulesConfig, rank
from receipt_match.types import case_from_json

UI_DATA = ROOT / "ui" / "data"
ARMS = ("rules", "llm", "combined")
PER_GROUP = 3


def main(raw_dir: str = "matching_raw", results_file: str = "results.json") -> None:
    res = json.loads((RESULTS / results_file).read_text())
    UI_DATA.mkdir(parents=True, exist_ok=True)
    write_json(UI_DATA / "results.json", res)
    shutil.copy(ROOT / "doc" / "architecture.svg", UI_DATA / "architecture.svg")

    cfg = RulesConfig.from_json(json.loads((RESULTS / "rules_config.json").read_text())["config"])
    recs = {r["id"]: r for r in load_records("sroie", "test")}
    cases = {}
    for row in read_jsonl_gz(DATASET / "feeds-test.jsonl.gz"):
        if row["seed"] == 1:
            c = case_from_json(row)
            cases[(c.receipt_id, c.decoy_rate)] = c
    dec: dict[tuple[str, float], dict[str, dict]] = defaultdict(dict)
    for arm in ARMS:
        for row in read_jsonl_gz(RESULTS / raw_dir / f"{arm}.jsonl.gz"):
            if row["seed"] == 1:
                dec[(row["receipt_id"], row["decoy_rate"])][arm] = row["decision"]

    def right(rid: str, rate: float, arm: str) -> bool:
        c = cases[(rid, rate)]
        return dec[(rid, rate)][arm]["txn_id"] == c.true_id

    groups: dict[str, list[str]] = defaultdict(list)
    for (rid, rate), c in sorted(cases.items()):
        if rate != 0.5 or not c.has_decoys:
            continue
        ok = tuple(right(rid, rate, a) for a in ARMS)
        if c.true_id is None:
            key = "no matching charge" + ("" if all(ok) else ", some arm wrong")
        elif ok == (False, True, True):
            key = "rules wrong, model arms right"
        elif ok == (True, False, True):
            key = "LLM alone wrong"
        elif not ok[2]:
            key = "combined wrong"
        elif all(ok):
            key = "all three right"
        else:
            key = "other"
        groups[key].append(rid)
    order = [
        "rules wrong, model arms right",
        "LLM alone wrong",
        "combined wrong",
        "all three right",
        "no matching charge, some arm wrong",
        "no matching charge",
        "other",
    ]
    chosen: list[tuple[str, str]] = []
    for g in order:
        ids = groups.get(g, [])
        step = max(1, len(ids) // PER_GROUP)
        for rid in ids[::step][:PER_GROUP]:
            chosen.append((g, rid))

    img_dir = UI_DATA / "receipts"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    from PIL import Image

    examples = []
    for group, rid in chosen:
        rec = recs[rid]
        g = gold_receipt(rec)
        fields = extract_fields_rules(rec["ocr_text"])
        im = Image.open(io.BytesIO(image_bytes(rec))).convert("RGB")
        w = 460
        im = im.resize((w, max(1, round(im.size[1] * w / im.size[0]))), Image.LANCZOS)
        im.save(img_dir / f"{rid}.jpg", "JPEG", quality=68, optimize=True)
        rates = {}
        for rate in (0.0, 0.1, 0.25, 0.5):
            c = cases[(rid, rate)]
            scores = {
                s.id: {
                    "amount": round(s.amount, 3),
                    "date": round(s.date, 3),
                    "merchant": round(s.merchant, 3),
                    "total": round(s.total, 3),
                }
                for s in rank(fields, c.candidates, cfg)
            }
            rates[str(rate)] = {
                "true_id": c.true_id,
                "has_decoys": c.has_decoys,
                "candidates": [
                    {
                        "id": t.id,
                        "descriptor": t.descriptor,
                        "amount": t.amount,
                        "posted": t.posted.isoformat(),
                        "kind": t.kind,
                    }
                    for t in c.candidates
                ],
                "scores": scores,
                "decisions": {
                    a: {k: dec[(rid, rate)][a].get(k) for k in ("txn_id", "path", "confidence", "llm_reason")}
                    for a in ARMS
                },
            }
        examples.append(
            {
                "receipt_id": rid,
                "label": f"{rid.replace('sroie-test-', 'Receipt ')}: {group}",
                "group": group,
                "image": f"data/receipts/{rid}.jpg",
                "gold": {"merchant": g.company, "date": g.date.isoformat(), "total": g.total} if g else {},
                "rules_fields": fields.to_json(),
                "rates": rates,
            }
        )
    write_json(UI_DATA / "cases.json", {"seed": 1, "examples": examples})
    print(f"ui/data: results.json, cases.json with {len(examples)} examples")


if __name__ == "__main__":
    main()
