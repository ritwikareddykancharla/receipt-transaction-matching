"""Loading the unpacked SROIE and CORD records (see scripts/fetch_data.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .generator import GoldReceipt
from .normalize import parse_amount, parse_date
from .ocr import ocr_text

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("RTM_DATA_DIR", ROOT / "data"))


def load_records(dataset: str, split: str) -> list[dict[str, Any]]:
    path = DATA / dataset / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python scripts/fetch_data.py` first")
    with path.open() as f:
        recs = [json.loads(line) for line in f]
    for r in recs:
        r["ocr_text"] = ocr_text(r)
    return recs


def gold_receipt(rec: dict[str, Any]) -> GoldReceipt | None:
    """Gold fields for generating card charges; None when a label is missing or unparseable."""
    e = rec.get("entities") or {}
    company = (e.get("company") or "").strip()
    d = parse_date(e.get("date"))
    total = parse_amount(e.get("total"))
    if not company or d is None or total is None or total <= 0:
        return None
    return GoldReceipt(rec["id"], company, d, total)


def image_bytes(rec: dict[str, Any]) -> bytes:
    return (DATA / rec["image"]).read_bytes()
