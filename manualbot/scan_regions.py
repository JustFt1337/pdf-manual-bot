"""Validate scan overlays against local OCR before they can obscure the source."""
import json
import math
import re
import unicodedata
from collections import defaultdict

import pymupdf as pdf

from .technical_notation import compact_digit_groups
from .recovery import valid as valid_translation


# A folio, numeric table entry or bare electrical rating is not evidence for
# an instruction. Ask for review instead of allowing the model to invent one.
# Limit this heuristic to bare values with optional compact unit symbols.
_UNIT_SYMBOL = re.compile(
    r"[pnumkMGTµμ]?(?:A|Ah|V|W|Hz|F|Ω|Ω|s|m|g|L)|dB(?:A|u|V|m)?|VAC|VDC|VA|[CFK]"
)


def _looks_like_prose(source):
    if not re.search(r"[A-Za-z]{2}", source):
        return False
    if not re.search(r"\d", source):
        return True
    symbols = re.split(r"[\s\d+.,−–—/%:±°×·²³<>=-]+", source.strip())
    return any(s and not _UNIT_SYMBOL.fullmatch(s) for s in symbols)


def _json(path, maximum):
    if path.stat().st_size > maximum:
        raise ValueError("Oversized scan checkpoint")
    return json.loads(path.read_text(encoding="utf-8"))


def clean_value(value):
    if not isinstance(value, str) or not 0 < len(value) <= 8192:
        return None
    if any(unicodedata.category(c) in {"Cf", "Cs", "Cc"} and c not in "\t\r\n" for c in value):
        return None
    return " ".join(compact_digit_groups(value).split()) or None


def _rect(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 4
            or not all(type(v) in (float, int) and -1e7 < v < 1e7 for v in values)):
        return None
    r = pdf.Rect(values)
    return r if r.width > 0 and r.height > 0 else None


def _ocr_index(path, data):
    # The .words companion retains individual words even when an OCR item spans
    # multiple detected regions. Older checkpoints may only have whole items.
    try:
        records = _json(path.with_suffix(".words"), 16_000_000)
        if not isinstance(records, list):
            raise ValueError
        pairs = [(r[:4], r[4], None) for r in records if isinstance(r, list) and len(r) >= 5]
    except (OSError, ValueError, RecursionError):
        pairs = []
    if not pairs:
        pairs = [(it.get("box"), it.get("text") or data.get("source", {}).get(str(i)), it.get("words"))
                 for i, it in enumerate(data.get("items", ())) if isinstance(it, dict)]
    words, buckets = [], defaultdict(list)
    for coords, text, parts in pairs:
        r = _rect(coords)
        if r is None or not isinstance(text, str) or not text.strip():
            continue
        masks = [r]
        if parts:
            if not isinstance(parts, list):
                continue
            masks = [_rect(v) for v in parts]
            if any(m is None or not (r + (-1, -1, 1, 1)).contains(m) for m in masks):
                continue
        start, stop = math.floor(r.y0 / 32), math.floor(r.y1 / 32)
        if stop - start > 512:
            continue
        idx = len(words)
        words.append((r, text, masks))
        for band in range(start, stop + 1):
            buckets[band].append(idx)
    return words, buckets


def _anchor(rect, index):
    words, buckets = index
    area = rect + (-1.5, -1.5, 1.5, 1.5)
    ids = {i for band in range(math.floor(area.y0 / 32), math.floor(area.y1 / 32) + 1)
           for i in buckets.get(band, ())}
    selected, masks = [], []
    ink_boxes = 0.0
    for i in sorted(ids):
        word, text, footprints = words[i]
        # Deliberately abstain when a rectangle bisects a word or cached OCR item.
        fraction = (area & word).get_area() / word.get_area()
        clipped = word & rect
        if fraction >= 0.75 and clipped.get_area() >= 0.6 * word.get_area():
            # A legacy item can contain several words; only its actual word
            # boxes may be whitened, and none may straddle the candidate.
            local = [r & rect for r in footprints]
            if any(q.get_area() < 0.6 * p.get_area() for p, q in zip(footprints, local, strict=True)):
                return "", []
            selected.append(text)
            masks.extend(list(q) for q in local)
            ink_boxes += sum(q.get_area() for q in local)
        elif fraction > 0.25:
            return "", []
    # Never use a few distant OCR words to justify washing out most of a figure.
    return (" ".join(selected), masks) if ink_boxes >= 0.04 * rect.get_area() else ("", [])


def read_scan_regions(path, page, data):
    """Return sanitized, compactly indexed boxes/values; rejected requests a QA warning."""
    result = {"boxes": [], "values": {}, "anchors": {}, "rejected": False}
    try:
        raw = _json(path, 8_000_000)
    except (OSError, ValueError, RecursionError):
        return {**result, "rejected": True}
    if not isinstance(raw, dict):
        return {**result, "rejected": True}
    boxes, values = raw.get("boxes"), raw.get("values")
    if not isinstance(boxes, list) or not isinstance(values, dict) or len(boxes) > 4000:
        return {**result, "rejected": True}
    result["rejected"] = raw.get("rejected") is True
    index = _ocr_index(path, data)
    accepted = []
    bounds = page.rect
    for key, value in values.items():
        if not isinstance(key, str) or not re.fullmatch(r"0|[1-9][0-9]{0,3}", key) or int(key) >= len(boxes):
            result["rejected"] = True
            continue
        box = boxes[int(key)]
        if not isinstance(box, list) or len(box) != 5:
            result["rejected"] = True
            continue
        r = _rect(box[:4])
        count = box[4]
        if (r is None or not (bounds + (-1,-1,1,1)).contains(r)
                or not (count == "cell" or type(count) is int and 1 <= count <= 512)):
            result["rejected"] = True
            continue
        r &= bounds
        if r.is_empty:
            result["rejected"] = True
            continue
        source, masks = _anchor(r, index)
        target = clean_value(value)
        if source and target == " ".join(source.split()):
            continue  # Untranslated labels should not be painted over.
        if (not source or not target or not _looks_like_prose(source)
                or not re.search("[А-Яа-яЁё]", target)
                or len(target) > max(96, 4 * len(source))
                or (len(source) >= 80 and len(target) < len(source) * 0.25)
                or not valid_translation(source, target)):
            result["rejected"] = True
            continue
        accepted.append((r, count, target, masks))

    # Neither overlay can be trusted to erase shared source text or artwork.
    blocked = set()
    active = []
    for pos in sorted(range(len(accepted)), key=lambda i: accepted[i][0].y0):
        r = accepted[pos][0]
        active = [i for i in active if accepted[i][0].y1 > r.y0]
        for other in active:
            b = accepted[other][0]
            if b.x1 <= r.x0 or r.x1 <= b.x0 or (pos in blocked and other in blocked):
                continue
            if (r & b).get_area() > 0.08 * min(r.get_area(), b.get_area()):
                blocked.update((pos, other))
        active.append(pos)
    for pos, (r, count, value, masks) in enumerate(accepted):
        if pos in blocked:
            result["rejected"] = True
            continue
        key = str(len(result["boxes"]))
        result["boxes"].append([*r, count])
        result["values"][key] = value
        result["anchors"][key] = masks
    return result
