"""Download SROIE (ICDAR 2019) and CORD v2 from pinned Hugging Face revisions, verify checksums,
and unpack them into data/ as JSONL records plus JPEG images.

    uv run python scripts/fetch_data.py            # both datasets
    uv run python scripts/fetch_data.py --only sroie

Sources (pinned):
  SROIE: https://huggingface.co/datasets/rth/sroie-2019-v2 (deduplicated SROIE 2019 train 626, test 347;
         images, OCR lines with boxes, and the four key fields company/date/address/total)
  CORD:  https://huggingface.co/datasets/naver-clova-ix/cord-v2 (test split, 100 receipts; CC BY 4.0)

Output layout (data/ is git-ignored):
  data/sroie/{train,test}.jsonl     one record per receipt: id, split, ocr_lines, entities, image path
  data/sroie/images/{id}.jpg        original image, re-encoded as JPEG
  data/cord/test.jsonl              id, ocr_lines, gt_parse (CORD's own labels)
  data/cord/images/{id}.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SOURCES = {
    "sroie": {
        "repo": "rth/sroie-2019-v2",
        "revision": "ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c",
        "files": {
            "data/train-00000-of-00001.parquet": "SHA256_SROIE_TRAIN",
            "data/test-00000-of-00001.parquet": "SHA256_SROIE_TEST",
        },
    },
    "cord": {
        "repo": "naver-clova-ix/cord-v2",
        "revision": "7f0115a4b758a71d6473b8d085751692da2fef98",
        "files": {
            "data/test-00000-of-00001-9c204eb3f4e11791.parquet": "SHA256_CORD_TEST",
        },
    },
}

CHECKSUMS_PATH = ROOT / "scripts" / "checksums.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str) -> list[Path]:
    from huggingface_hub import hf_hub_download

    src = SOURCES[name]
    pinned = json.loads(CHECKSUMS_PATH.read_text()) if CHECKSUMS_PATH.exists() else {}
    paths = []
    for fname in src["files"]:
        p = Path(
            hf_hub_download(
                src["repo"], fname, repo_type="dataset", revision=src["revision"], cache_dir=DATA / "hf"
            )
        )
        digest = sha256(p)
        key = f"{src['repo']}@{src['revision']}:{fname}"
        if key in pinned and pinned[key] != digest:
            sys.exit(f"checksum mismatch for {key}: expected {pinned[key]}, got {digest}")
        if key not in pinned:
            print(f"recording checksum for {key}: {digest}")
            pinned[key] = digest
        paths.append(p)
    CHECKSUMS_PATH.write_text(json.dumps(pinned, indent=2, sort_keys=True) + "\n")
    return paths


def _save_jpeg(img_bytes: bytes, out: Path) -> tuple[int, int]:
    from PIL import Image

    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    im.save(out, "JPEG", quality=90)
    return im.size


def unpack_sroie(paths: list[Path]) -> None:
    import pyarrow.parquet as pq

    out_dir = DATA / "sroie"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for p in paths:
        split = "train" if "train" in p.name else "test"
        table = pq.read_table(p)
        rows = table.to_pylist()
        with (out_dir / f"{split}.jsonl").open("w") as f:
            for i, row in enumerate(rows):
                rid = f"sroie-{split}-{i:04d}"
                img = row["image"]
                w, h = _save_jpeg(img["bytes"], out_dir / "images" / f"{rid}.jpg")
                objs = row["objects"]
                lines = []
                for text, box in zip(objs["text"], objs["bbox"], strict=False):
                    lines.append({"text": text, "box": box})
                rec = {
                    "id": rid,
                    "split": split,
                    "source_name": img.get("path"),
                    "width": w,
                    "height": h,
                    "ocr_lines": lines,
                    "entities": objs["entities"],
                    "image": f"sroie/images/{rid}.jpg",
                }
                f.write(json.dumps(rec) + "\n")
        print(f"sroie {split}: {len(rows)} receipts")


def unpack_cord(paths: list[Path]) -> None:
    import pyarrow.parquet as pq

    out_dir = DATA / "cord"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for p in paths:
        rows = pq.read_table(p).to_pylist()
        with (out_dir / "test.jsonl").open("w") as f:
            for i, row in enumerate(rows):
                rid = f"cord-test-{i:04d}"
                w, h = _save_jpeg(row["image"]["bytes"], out_dir / "images" / f"{rid}.jpg")
                gt = json.loads(row["ground_truth"])
                lines = []
                for vl in gt.get("valid_line", []):
                    words = [w_["text"] for w_ in vl.get("words", [])]
                    ys = [min(q["quad"]["y1"], q["quad"]["y2"]) for q in vl.get("words", [])]
                    xs = [q["quad"]["x1"] for q in vl.get("words", [])]
                    lines.append(
                        {
                            "text": " ".join(words),
                            "y": min(ys) if ys else 0,
                            "x": min(xs) if xs else 0,
                            "category": vl.get("category"),
                        }
                    )
                lines.sort(key=lambda ln: (ln["y"], ln["x"]))
                rec = {
                    "id": rid,
                    "split": "test",
                    "width": w,
                    "height": h,
                    "ocr_lines": [{"text": ln["text"], "category": ln["category"]} for ln in lines],
                    "gt_parse": gt.get("gt_parse", {}),
                    "image": f"cord/images/{rid}.jpg",
                }
                f.write(json.dumps(rec) + "\n")
        print(f"cord test: {len(rows)} receipts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(SOURCES))
    args = ap.parse_args()
    names = [args.only] if args.only else list(SOURCES)
    for name in names:
        paths = download(name)
        {"sroie": unpack_sroie, "cord": unpack_cord}[name](paths)


if __name__ == "__main__":
    main()
