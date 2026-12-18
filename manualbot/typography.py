"""Recover row and column boundaries before translation and select shared type sizes."""

from collections import defaultdict
from itertools import pairwise
from statistics import median

import pymupdf as pdf

from .archive_layout import FONTS, wrap


def table_items(page, items):
    rules = defaultdict(set)
    for g in page.get_cdrawings():
        x, y, r, b = g["rect"]
        if b - y < 0.65 and r - x > page.rect.width * 0.45:
            rules[round(x, 1), round(r, 1)].add(round(y, 2))
    skip = set()
    for (x, r), ys in rules.items():
        if len(ys) < 3:
            continue
        width = r - x
        candidates = [
            (i, pdf.Rect(it["box"]))
            for i, it in enumerate(items)
            if i not in skip
            and "cell" not in it
            and it["horizontal"]
            and it["box"][0] >= x - 1
            and it["box"][2] <= r + 1
            and min(ys) < it["box"][1] < max(ys)
        ]
        if len(candidates) < 4:
            continue

        def slot(b, count, x=x, width=width):
            pos = ((b.x0 + b.x1) * 0.5 - x) * count / width
            return (
                int(pos)
                if abs(pos - int(pos) - 0.5) * width / count < 2.1
                and b.width <= width / count + 1
                else None
            )

        scores = {
            c: sum(slot(b, c) is not None for _, b in candidates) for c in range(2, 9)
        }
        cols = max(scores, key=scores.get)
        aligned = scores[cols] >= len(candidates) * 0.64
        starts = defaultdict(int)
        for _, b in candidates:
            starts[round(b.x0 / 3) * 3] += 1
        left = sorted(
            k
            for k, v in starts.items()
            if v >= 4 and abs(k - x) <= 10 or v >= 4 and abs(k - x - width / 2) <= 10
        )
        if not aligned:
            if len(left) != 2 or left[1] - left[0] < width * 0.4:
                continue
            cols = 2
        for top, bot in pairwise(sorted(ys)):
            if not 10 < bot - top < page.rect.height * 0.45:
                continue
            row = [(i, b) for i, b in candidates if top < (b.y0 + b.y1) / 2 < bot]
            if not row or any(b.y0 < top - 1 or b.y1 > bot + 1 for _, b in row):
                continue
            by_col = defaultdict(list)
            for i, b in row:
                if aligned:
                    col = slot(b, cols)
                else:
                    col = min(range(cols), key=lambda j: abs(left[j] - b.x0))
                    if (
                        abs(left[col] - b.x0) > 4
                        or b.x1 > x + width * (col + 1) / cols + 1
                    ):
                        col = None
                if col is None:
                    break
                by_col[col].append(i)
            else:
                for col, ids in by_col.items():
                    ids.sort(key=lambda i: items[i]["box"][1])
                    if any(
                        items[j]["box"][1] < items[i]["box"][3] - 1
                        for i, j in pairwise(ids)
                    ):
                        continue
                    it = items[ids[0]]
                    bounds = pdf.Rect()
                    for i in ids:
                        bounds |= pdf.Rect(items[i]["box"])
                    it["box"] = list(bounds)
                    it["text"] = " ".join(items[i]["text"] for i in ids)
                    it["cell"] = [
                        x + width * col / cols + 2.5,
                        top + 1,
                        x + width * (col + 1) / cols - 2.5,
                        bot - 1,
                    ]
                    it["center"] = aligned
                    skip.update(ids[1:])
    return [it for i, it in enumerate(items) if i not in skip]


def fit_cell(item, value, size):
    area = pdf.Rect(item["cell"])
    font = FONTS[item["bold"]]
    parts = wrap(value.replace(" • ", "\n• "), font, size, area.width)
    if not parts or (1.11 * len(parts) - 0.08) * size > area.height:
        return None
    y = area.y0 + (area.height - (1.11 * len(parts) - 0.08) * size) / 2
    lines = []
    for part in parts:
        w = font.text_length(part, fontsize=size)
        if w > area.width + 0.01:
            return None
        x = area.x0 + ((area.width - w) / 2 if item["center"] else 0)
        lines.append((pdf.Rect(x, y, x + w, y + size * 1.02), part))
        y += 1.11 * size
    return lines


def balance_columns(page, items, changes):
    # Only move the implicit boundary of a two-column table with no vertical rules.
    columns = defaultdict(list)
    for i, it in enumerate(items):
        if it.get("center"):
            columns[it["cell"][0]].append(i)
    if len(columns) != 2:
        return
    left, right = sorted(columns)
    a, b = columns[left], columns[right]
    if min(len(a), len(b)) < 3:
        return
    end = items[b[0]]["cell"][2]
    if abs(right - (left + end) / 2) > 5:
        return
    if any(
        abs(g["rect"][0] - right) < 6 and g["rect"][3] - g["rect"][1] > 8
        for g in page.get_cdrawings()
    ):
        return
    if any(abs(items[i]["cell"][2] - right + 5) > 0.5 for i in a):
        return
    if any(abs(items[i]["cell"][2] - end) > 0.5 for i in b):
        return
    if any(
        not it.get("center")
        and it["box"][0] < right < it["box"][2]
        and any(
            it["box"][1] < items[i]["cell"][3] and it["box"][3] > items[i]["cell"][1]
            for i in a + b
        )
        for it in items
    ):
        return

    def score(shift):
        penalty = 0
        for i in a + b:
            it = items[i]
            rect = it["cell"].copy()
            rect[2 if i in a else 0] += shift
            for k in range(12):
                if fit_cell(
                    {**it, "cell": rect},
                    changes.get(i, it["text"]),
                    it["size"] * (1 - 0.05 * k),
                ):
                    break
            penalty += k * k
        return penalty, abs(shift)

    move = min((k * (end - left) / 40 for k in range(-8, 9)), key=score)
    for i in a + b:
        items[i]["cell"][2 if i in a else 0] += move


def table_plans(items, changes):
    groups = defaultdict(list)
    for i, item in enumerate(items):
        if "cell" in item:
            groups[round(item["size"], 1)].append(i)
    plans = {}
    for ids in groups.values():
        if not any(i in changes for i in ids):
            continue
        base = median(items[i]["size"] for i in ids)
        sizes = [
            base * f
            for f in (
                1,
                0.95,
                0.9,
                0.85,
                0.8,
                0.75,
                0.7,
                0.65,
                0.6,
                0.55,
                0.5,
                0.45,
                0.4,
            )
        ]
        fits = {}
        for i in ids:
            text = changes.get(i, items[i]["text"])
            for index, size in enumerate(sizes):
                if fit_cell(items[i], text, size):
                    fits[i] = index
                    break
        if not fits:
            continue
        shared = (
            max(fits.values())
            if max(fits.values()) <= 3
            else min(3, sorted(fits.values())[int(0.90 * (len(fits) - 1))])
        )
        for i, idx in fits.items():
            size = sizes[max(idx, shared)]
            plans[i] = (
                size,
                fit_cell(items[i], changes.get(i, items[i]["text"]), size),
            )
    return plans


def native_fit(index, item, text, boxes, obstacles, bounds, gray, page):
    from .fixed_layout import lines_for, plain

    box = boxes[index]
    fs = item["size"]
    if fs < 5 or fs > 48:
        return None
    light = sum(pdf.sRGB_to_pdf(item["color"])) > 1.92
    near = [
        b
        for j, b in enumerate(boxes + obstacles)
        if j != index
        and b.intersects(box + (-page.width * 0.4, -1, page.width * 0.4, fs * 2.7))
    ]
    # A running header owns one half of the line. Captions share the figure's axis.
    header = box.y1 < page.height * 0.07 and box.width < page.width * 0.4
    center = (
        abs((box.x0 + box.x1 - page.width) / 2) < page.width * 0.032
        and box.width < page.width * 0.58
    )
    right_align = header and box.x0 > page.width * 0.5
    left = box.x0
    right = min(page.width - 6, bounds.x1, box.x1 + max(36, box.width * 0.15))
    if item["bold"] and box.height < fs * 1.35:
        right = min(page.width - 16, box.x0 + page.width * 0.7)
    if header:
        if right_align:
            left = page.width * 0.505
            right = box.x1
        else:
            right = page.width * 0.495
    if center:
        extent = min(box.x0 - 12, page.x1 - box.x1 - 12, page.width * 0.21)
        left = box.x0 - extent
        right = box.x1 + extent
    for b in near:
        if b.y0 < box.y1 and b.y1 > box.y0:
            if b.x0 >= box.x1 - 0.1:
                right = min(right, b.x0 - 1)
            if b.x1 <= box.x0 + 0.1:
                left = max(left, b.x1 + 1)
    if right <= left:
        return None
    for height in [
        max(box.height, fs * 1.04),
        box.height + fs * 1.17,
        box.height + fs * 2.25,
    ]:
        area = pdf.Rect(left, box.y0, right, box.y0 + height)
        lines = lines_for(text, item, area, fs)
        if not lines:
            continue
        for line, _ in lines:
            dx = (
                (box.x1 + box.x0 - line.width) / 2 - line.x0
                if center
                else box.x1 - line.x1
                if right_align
                else 0
            )
            line.x0 += dx
            line.x1 += dx
        if all(
            page.contains(line)
            and plain(gray, line, light)
            and not any(
                (line & b).height > 0.55 and (line & b).width > 0.55 for b in near
            )
            for line, _ in lines
        ):
            return fs, lines
    return None


def leaders(items, boxes, changes):
    # The PDF extractor sometimes separates dot leaders from the title.
    for i in list(changes):
        box = boxes[i]
        if "cell" in items[i]:
            continue
        if (
            i + 1 < len(boxes)
            and items[i + 1]["text"].strip() == "..."
            and abs(boxes[i + 1].y0 - box.y0) < 1
            and box.x1 <= boxes[i + 1].x0 < box.x1 + 20
        ):
            box = boxes[i] = box | boxes[i + 1]
            boxes[i + 1] = pdf.Rect()
        elif not items[i]["text"].rstrip().endswith("..."):
            continue
        if box.width < items[i]["size"] * 14:
            continue
        title = changes[i].rstrip(". …")
        font = FONTS[items[i]["bold"]]
        size = items[i]["size"]
        space = box.width - font.text_length(title + " ", fontsize=size) - 2
        dots = int(space / font.text_length(". ", fontsize=size))
        if dots >= 2:
            changes[i] = title + " " + (". " * dots).rstrip()
