"""Turn the dataset's OCR segments (text plus box) into reading-order lines of text.

SROIE ships one OCR segment per text box. Segments whose vertical centres are close are joined
left to right into one line, so "TOTAL:" and "9.00" printed on the same row become "TOTAL: 9.00".
"""

from __future__ import annotations

from typing import Any


def _geom(box: Any) -> tuple[float, float, float, float] | None:
    """Returns (x_min, y_min, y_max, height) for SROIE's [[x1..x4], [y1..y4]] boxes."""
    try:
        xs, ys = box[0], box[1]
        y0, y1 = float(min(ys)), float(max(ys))
        return float(min(xs)), y0, y1, max(1.0, y1 - y0)
    except (TypeError, IndexError, ValueError):
        return None


def lines_from_segments(segments: list[dict[str, Any]]) -> list[str]:
    items = []
    for i, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        g = _geom(seg.get("box"))
        if g is None:
            items.append((float(i) * 1000, 0.0, 1.0, text))
            continue
        x, y0, y1, h = g
        items.append(((y0 + y1) / 2, x, h, text))
    items.sort(key=lambda it: (it[0], it[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for it in items:
        if rows:
            last = rows[-1]
            cy = sum(r[0] for r in last) / len(last)
            h = sum(r[2] for r in last) / len(last)
            if abs(it[0] - cy) <= 0.5 * min(h, it[2]):
                last.append(it)
                continue
        rows.append([it])
    return [" ".join(r[3] for r in sorted(row, key=lambda r: r[1])) for row in rows]


def ocr_text(record: dict[str, Any]) -> str:
    segs = record.get("ocr_lines", [])
    if segs and "box" in segs[0]:
        return "\n".join(lines_from_segments(segs))
    return "\n".join(s.get("text", "") for s in segs)
