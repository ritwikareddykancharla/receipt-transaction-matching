"""Shared helpers for the benchmark scripts: paths, the response cache, a spend guard, parallel map."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from receipt_match.llm import LLMClient, LLMResponse  # noqa: E402

RESULTS = ROOT / "bench" / "results"
CACHE = ROOT / "bench" / "cache"
TRACES = ROOT / "bench" / "traces"
DATASET = ROOT / "bench" / "dataset"
MAX_CONCURRENCY = int(os.getenv("RTM_CONCURRENCY", "8"))
SPEND_CAP_USD = float(os.getenv("RTM_SPEND_CAP_USD", "8.0"))


class SpendCapReached(RuntimeError):
    pass


class CachedLLM:
    """Wraps a client. Responses are stored by a hash of (model, system, prompt, image, tag), so
    re-running a script does not pay twice and an identical prompt within one tag is answered
    once. `fresh_cost` counts only calls that reached Bedrock in this process."""

    simulated = False

    def __init__(
        self, inner: LLMClient, path: Path, cap_usd: float = SPEND_CAP_USD, spent_before: float = 0.0
    ):
        self.inner = inner
        self.name = inner.name
        self.path = path
        self.cap = cap_usd
        self.spent_before = spent_before
        self.lock = threading.Lock()
        self.mem: dict[str, dict[str, Any]] = {}
        self.fresh_calls = 0
        self.fresh_cost = 0.0
        self.fresh_in = 0
        self.fresh_out = 0
        self.hits = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open() as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.mem[rec["key"]] = rec
        self.tag = ""

    def key(self, system: str, prompt: str, image: bytes | None, tag: str, max_tokens: int) -> str:
        h = hashlib.sha256()
        for part in (self.name, system, prompt, tag, str(max_tokens)):
            h.update(part.encode())
            h.update(b"\x00")
        if image is not None:
            h.update(hashlib.sha256(image).digest())
        return h.hexdigest()

    def complete_tagged(
        self, system: str, prompt: str, image_jpeg: bytes | None, max_tokens: int, tag: str
    ) -> LLMResponse:
        k = self.key(system, prompt, image_jpeg, tag, max_tokens)
        with self.lock:
            rec = self.mem.get(k)
            if rec is not None:
                self.hits += 1
                return LLMResponse(rec["text"], rec["in"], rec["out"], rec["ms"], self.name, False)
            if self.spent_before + self.fresh_cost >= self.cap:
                raise SpendCapReached(f"spend cap ${self.cap:.2f} reached")
        r = self.inner.complete(system, prompt, image_jpeg=image_jpeg, max_tokens=max_tokens)
        rec = {
            "key": k,
            "text": r.text,
            "in": r.input_tokens,
            "out": r.output_tokens,
            "ms": round(r.latency_ms, 1),
        }
        with self.lock:
            self.mem[k] = rec
            self.fresh_calls += 1
            self.fresh_cost += r.cost_usd
            self.fresh_in += r.input_tokens
            self.fresh_out += r.output_tokens
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return r

    def with_tag(self, tag: str) -> TaggedLLM:
        return TaggedLLM(self, tag)


class TaggedLLM:
    """LLMClient view of a CachedLLM with a fixed cache tag (for example the repeat index)."""

    simulated = False

    def __init__(self, cached: CachedLLM, tag: str) -> None:
        self.cached = cached
        self.tag = tag
        self.name = cached.name

    def complete(
        self, system: str, prompt: str, image_jpeg: bytes | None = None, max_tokens: int = 400
    ) -> LLMResponse:
        return self.cached.complete_tagged(system, prompt, image_jpeg, max_tokens, self.tag)


def pmap[T, R](fn: Callable[[T], R], items: Iterable[T], workers: int = MAX_CONCURRENCY) -> list[R]:
    items = list(items)
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def spend_ledger_path() -> Path:
    return RESULTS / "spend.json"


def read_spend() -> dict[str, Any]:
    p = spend_ledger_path()
    if p.exists():
        return json.loads(p.read_text())
    return {"runs": [], "total_usd": 0.0}


def add_spend(name: str, cached: CachedLLM) -> None:
    led = read_spend()
    led["runs"].append(
        {
            "run": name,
            "model": cached.name,
            "fresh_calls": cached.fresh_calls,
            "cache_hits": cached.hits,
            "input_tokens": cached.fresh_in,
            "output_tokens": cached.fresh_out,
            "usd": round(cached.fresh_cost, 4),
        }
    )
    led["total_usd"] = round(sum(r["usd"] for r in led["runs"]), 4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    spend_ledger_path().write_text(json.dumps(led, indent=2) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def write_jsonl_gz(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as raw, __import__("io").TextIOWrapper(raw) as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
