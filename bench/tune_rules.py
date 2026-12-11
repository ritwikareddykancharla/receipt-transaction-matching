"""Tune the rules matcher and the combined matcher's no-model bands on the dev split only.

    uv run python -m bench.tune_rules

Dev split = SROIE train (624 usable receipts) x 3 generator seeds x 4 decoy rates, with fields
from the OCR-plus-rules extractor (no model involved, so tuning costs nothing).

1. Rules matcher: grid over the three feature weights (step 0.05, summing to 1), the acceptance
   threshold and the required margin over the runner-up; objective = F1 of suggested matches,
   pooled over all rates.
2. Combined matcher, auto-accept band: among (threshold, margin) pairs whose dev precision is at
   least 99.5%, the one that auto-accepts the most receipts.
3. Combined matcher, auto-reject band: the highest top-score threshold below which at most 1% of
   the dev receipts that have a true match in the top 5 would be rejected without the model.
Writes bench/results/rules_config.json.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from bench.common import DATASET, RESULTS, read_jsonl_gz, write_json
from receipt_match.dataset import load_records
from receipt_match.extract_rules import extract_fields_rules
from receipt_match.features import FeatureParams, score_all
from receipt_match.matchers import RulesConfig
from receipt_match.types import case_from_json

ACCEPT_PRECISION = 0.995
REJECT_LOSS = 0.01


def load_dev_features(params: FeatureParams):
    recs = {r["id"]: r for r in load_records("sroie", "train")}
    fields = {rid: extract_fields_rules(r["ocr_text"]) for rid, r in recs.items()}
    rows = read_jsonl_gz(DATASET / "feeds-dev.jsonl.gz")
    feats, truth = [], []
    for row in rows:
        c = case_from_json(row)
        sc = score_all(fields[c.receipt_id], c.candidates, params)
        f = np.array([[a, d, m] for _, a, d, m in sc], dtype=float)
        is_true = np.array([t.id == c.true_id for t, *_ in sc], dtype=bool)
        feats.append(f)
        truth.append(is_true)
    return feats, truth


def evaluate(feats, truth, w: np.ndarray):
    """Per case: top score, margin, whether top is true, whether a true match exists,
    whether the true match is within the top 5."""
    top = np.empty(len(feats))
    margin = np.empty(len(feats))
    top_true = np.empty(len(feats), dtype=bool)
    has = np.empty(len(feats), dtype=bool)
    in5 = np.empty(len(feats), dtype=bool)
    for i, (f, t) in enumerate(zip(feats, truth, strict=True)):
        s = f @ w
        order = np.argsort(-s, kind="stable")
        top[i] = s[order[0]]
        margin[i] = s[order[0]] - (s[order[1]] if len(s) > 1 else 0.0)
        top_true[i] = t[order[0]]
        has[i] = t.any()
        in5[i] = t[order[:5]].any()
    return top, margin, top_true, has, in5


def main() -> None:
    params = FeatureParams()
    feats, truth = load_dev_features(params)
    thresholds = np.round(np.arange(0.40, 0.981, 0.01), 3)
    margins = np.array([0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2])
    best = None
    grid = [i / 20 for i in range(21)]
    for wa, wd in itertools.product(grid, grid):
        wm = round(1 - wa - wd, 3)
        if wm < 0:
            continue
        w = np.array([wa, wd, wm])
        top, margin, top_true, has, _ = evaluate(feats, truth, w)
        n_has = has.sum()
        for th in thresholds:
            ok_t = top >= th
            for mg in margins:
                sugg = ok_t & (margin >= mg)
                ns = sugg.sum()
                if ns == 0:
                    continue
                corr = (sugg & top_true).sum()
                p, r = corr / ns, corr / n_has
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                if best is None or f1 > best[0]:
                    best = (f1, p, r, wa, wd, wm, float(th), float(mg))
    assert best is not None
    f1, p, r, wa, wd, wm, th, mg = best
    print(f"rules: F1 {f1:.4f} P {p:.4f} R {r:.4f} weights a={wa} d={wd} m={wm} threshold={th} margin={mg}")

    w = np.array([wa, wd, wm])
    top, margin, top_true, has, in5 = evaluate(feats, truth, w)
    acc = None
    for a_th in np.round(np.arange(0.5, 1.0001, 0.01), 3):
        for a_mg in [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3]:
            sel = (top >= a_th) & (margin >= a_mg)
            if sel.sum() == 0:
                continue
            prec = (sel & top_true).sum() / sel.sum()
            if prec >= ACCEPT_PRECISION and (acc is None or sel.sum() > acc[0]):
                acc = (int(sel.sum()), float(a_th), float(a_mg), float(prec))
    assert acc is not None
    print(
        f"accept band: threshold {acc[1]} margin {acc[2]} covers {acc[0]}/{len(top)} dev cases, precision {acc[3]:.4f}"
    )

    n_in5 = (has & in5).sum()
    rej = 0.0
    for r_th in np.round(np.arange(0.2, 0.9, 0.01), 3):
        lost = ((top < r_th) & has & in5).sum() / n_in5
        if lost <= REJECT_LOSS:
            rej = float(r_th)
    covered = (top < rej).sum()
    print(f"reject band: top < {rej} covers {covered}/{len(top)} dev cases")

    cfg = RulesConfig(
        w_amount=wa,
        w_date=wd,
        w_merchant=wm,
        threshold=th,
        margin=mg,
        accept_threshold=acc[1],
        accept_margin=acc[2],
        reject_threshold=rej,
        features=params,
    )
    out = {
        "config": cfg.to_json(),
        "dev": {
            "cases": len(top),
            "rules_f1": round(f1, 4),
            "rules_precision": round(p, 4),
            "rules_recall": round(r, 4),
            "accept_band_cases": acc[0],
            "accept_band_precision": round(acc[3], 4),
            "reject_band_cases": int(covered),
            "llm_band_cases": int(len(top) - acc[0] - covered),
        },
        "method": {
            "objective": "F1 of suggested matches on dev, pooled over seeds 1-3 and decoy rates 0, 0.1, 0.25, 0.5",
            "accept_band_rule": f"largest dev coverage with precision >= {ACCEPT_PRECISION}",
            "reject_band_rule": f"highest threshold losing <= {REJECT_LOSS:.0%} of dev receipts whose true match is in the top 5",
        },
    }
    write_json(RESULTS / "rules_config.json", out)
    print(json.dumps(out["dev"]))


if __name__ == "__main__":
    main()
