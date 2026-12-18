"""Fit translations with no document identity, model lookup or authored coordinates."""

import itertools
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import pymupdf as pdf
from PIL import ImageDraw

from .archive import directory, staged_output, write
from .archive_layout import FONTS, SYMBOLS, draw
from .fixed_layout import background, erase, lines_for, place


def normalize(text):
    return re.sub(
        r"\s+",
        " ",
        text.translate(SYMBOLS)
        .replace("：", ":")
        .replace("☰", "≡")
        .replace("⏺", "•")
        .replace("≡", "[меню]"),
    ).strip()


def contents(source, value, width, font, size):
    number = re.search(r"\.{3}\s*(\d+)\s*$", source)
    if not number or width < 12 * size:
        return value
    key = number[1]
    title = re.sub(r"\s*[.…]*\s*" + key + r"\s*$", "", value).strip(" .…")
    used = font.text_length(title + "  " + key, fontsize=size)
    count = int((width - used - 2) / font.text_length(".", fontsize=size))
    return title + " " + "." * max(3, count) + " " + key


def reverse_color(img, r):
    b = tuple(int(x) for x in r)
    if b[2] <= b[0] or b[3] <= b[1]:
        return (255, 255, 255)
    crop = img.crop(b)
    colors = crop.getcolors(1000000)
    return max(colors)[1] if colors else crop.getpixel((0, 0))


def masks(image, item):
    # Cover only OCR word envelopes. Leave line art, headers and margins untouched.
    result = []
    for coords in item["words"]:
        r = pdf.Rect(coords)
        rect = (r + (-0.46, -0.45, 0.46, 0.45)) & pdf.Rect(
            0, 0, image.width, image.height
        )
        col = reverse_color(image, rect + (-1, -1, 1, 1))
        if min(col) < 185:
            outer = rect + (-1, -1, 1, 1)
            col = reverse_color(image, outer)
            if min(col) < 155:
                return []
        result.append((rect, col))
    return result


LABELS = {
    "Number": "Номер",
    "Volume": "Громкость",
    "Level": "Уровень",
    "Tune": "Строй",
    "Reverb": "Реверберация",
    "Channel": "Канал",
    "Knobs": "Регуляторы",
    "Factory Reset": "Сброс настроек",
    "Software Manual.": "Руководство по ПО.",
    "Setup.": "Настройка.",
    "Input Gain": "Усиление входа",
    "Headphone Level": "Громкость наушников",
    "Monitor Level": "Уровень мониторов",
    "Instrument": "Инструмент",
    "Line": "Линейный",
    "Pad Gain": "Усиление пэда",
    "MIDI Note": "Нота MIDI",
    "Mode": "Режим",
    "Wireless": "Беспроводная связь",
    "Phones Mode": "Режим наушников",
}
SHORT = {
    "БАС-БАРАБАН": "БОЧКА",
    "ФЛЕЙТОВЫЕ": "ФЛЕЙТЫ",
    "ПРИМЕЧАНИЕ": "ПРИМ.",
    "Индикация подменю": "Подменю",
    "ЯЗЫЧКОВЫЕ ДУХОВЫЕ": "ЯЗЫЧКОВЫЕ",
    "Название": "Имя",
    "МЕДНЫЕ ДУХОВЫЕ": "МЕДНЫЕ",
    "ЭТНИЧЕСКИЕ ИНСТРУМЕНТЫ": "ЭТНИЧЕСКИЕ",
}


def translations(data):
    changes = {}
    for k, src in data["source"].items():
        value = data.get("revised", {}).get(k, data["ru"][k])
        if normalize(src) == normalize(value) and not data.get("ocr"):
            m = re.fullmatch(r"([A-Z]\. )?(.+)", src)
            if m and m[2] in LABELS:
                value = (m[1] or "") + LABELS[m[2]]
        if normalize(src) == normalize(value) or not value.strip():
            continue
        if not re.search("[a-zA-Z]{2}", src):
            continue
        changes[int(k)] = normalize(value)
    return changes


def adjust(item, box, text):
    if "..." in item["text"]:
        text = contents(
            item["text"],
            text,
            box.width,
            FONTS[item["bold"]],
            min(item["size"], box.height / 1.03),
        )
    return text


def cell_bounds(page, boxes):
    edges = defaultdict(list)
    for g in page.get_cdrawings():
        x, y, r, b = g["rect"]
        if b - y < 0.55 and 12 < r - x < page.rect.width * 0.88:
            edges[round(x, 1), round(r, 1)].append(y)
    grid = []
    for (x, r), ys in edges.items():
        ys = sorted(set(ys))
        if len(ys) < 3:
            continue
        for top, bot in itertools.pairwise(ys):
            if 5 < bot - top < 65:
                grid.append(pdf.Rect(x + 0.7, top + 0.55, r - 0.7, bot - 0.55))
    result = {}
    if not grid:
        return result
    by_y = defaultdict(list)
    for cell in grid:
        for i in range(int(cell.y0), int(cell.y1) + 1):
            by_y[i].append(cell)
    grouped = defaultdict(list)
    for i, b in enumerate(boxes):
        mid = (b.y0 + b.y1) / 2
        for cell in by_y[int(mid)]:
            if (
                cell.y0 + 0.15 * cell.height < mid < cell.y1 - 0.15 * cell.height
                and cell.x0 - 2 <= b.x0
                and b.x1 <= cell.x1 + 2
                and cell.height * 0.73 < b.height < cell.height * 1.65
            ):
                grouped[tuple(cell)].append(i)
                break
    for cell, ids in grouped.items():
        if len(ids) == 1:
            area = pdf.Rect(cell)
            if not any(
                j != ids[0]
                and area.intersects(b)
                and (b & area).get_area() > 0.32 * b.get_area()
                for j, b in enumerate(boxes)
            ):
                result[ids[0]] = area
    return result


def shared_lines(items, changes, boxes):
    seen = set()
    for i, item in enumerate(items):
        key = (item["text"], tuple(round(x) for x in boxes[i]))
        if key in seen:
            if i in changes:
                for j in range(i):
                    if items[j]["text"] == item["text"] and boxes[j].intersects(
                        boxes[i]
                    ):
                        items[j]["color"] = item["color"]
            changes.pop(i, None)
            boxes[i] = pdf.Rect()
        seen.add(key)
    for j in list(changes):
        i = j - 1
        if i not in changes or "cell" in items[i] or "cell" in items[j]:
            continue
        a, b = boxes[i], boxes[j]
        if (
            abs(a.x0 - b.x0) < 2
            and 0.5 * a.height < b.y0 - a.y0 < a.height * 1.04
            and (items[i]["text"].endswith("-") or re.match("[a-z]", items[j]["text"]))
            and not re.search(r"[.!?]$", items[i]["text"])
        ):
            changes[i] += " " + changes.pop(j)
            boxes[i] |= b
            boxes[j] = pdf.Rect()
            items[i]["words"] += items[j]["words"]


def restore_scan_text(page, image, item, value, obstacles):
    """Place an OCR translation only over its words and verified blank space."""
    box = pdf.Rect(item["box"])
    bounds = page.rect
    words = [pdf.Rect(w) for w in item["words"]]
    if not words or box.is_empty or not bounds.contains(box):
        return None
    masks = [w + (-0.5, -0.5, 0.5, 0.5) for w in words]
    margin = box + (-1.5, -1.5, 1.5, 1.5)
    if not bounds.contains(margin) or any(margin.intersects(r) for r in obstacles):
        return None
    if any(w.is_empty or not box.contains(w) for w in words):
        return None

    def pixels(rect):
        return (
            math.floor(2 * rect.x0), math.floor(2 * rect.y0),
            math.ceil(2 * rect.x1), math.ceil(2 * rect.y1),
        )

    # Keep a small gutter between the OCR line and nearby text or model output.
    right = min(bounds.x1 - 1.5, box.x1 + 32)
    for r in obstacles:
        if r.x0 >= box.x1 and r.y0 < margin.y1 and r.y1 > margin.y0:
            right = min(right, r.x0 - 1.5)
    right = max(box.x1, right)
    crop = pdf.Rect(margin.x0, margin.y0, right + 1.5, margin.y1)
    left, top, _, _ = pixels(crop)
    patch = image.crop(pixels(crop))
    bg = patch.getpixel((0, 0))
    pen = ImageDraw.Draw(patch)
    for rect in masks:
        x, y, x1, y1 = pixels(rect)
        pen.rectangle((x - left, y - top, x1 - left - 1, y1 - top - 1), fill=bg)

    def blank(rect):
        x, y, x1, y1 = pixels(rect)
        sample = patch.crop((x - left, y - top, x1 - left, y1 - top))
        return all(low >= 244 for low, _ in sample.getextrema())

    if min(bg) < 244 or not blank(margin):
        return None
    style = {"bold": item.get("bold", False)}
    base = min(item.get("size", box.height), box.height / 1.03, 18)
    areas = [box]
    if right > box.x1:
        areas.append(pdf.Rect(box.x0, box.y0, right, box.y1))
    for factor in (1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        size = base * factor
        if size < 6.5:
            break
        for area in areas:
            lines = lines_for(value, style, area, size)
            if not lines or any(
                not blank(r + (-0.5, -0.5, 0.5, 0.5)) for r, _ in lines
            ):
                continue
            for rect in masks:
                page.draw_rect(rect, color=None, fill=tuple(c / 255 for c in bg))
            for r, line in lines:
                draw(
                    page, r.x0, r.y0 + size * 0.81, line, size,
                    style["bold"], (0.12, 0.10, 0.10), True,
                )
            return size, [r for r, _ in lines]
    return None


def anchored_scan_masks(page, image, anchors, lines):
    # Do not erase the band rectangle: it can span diagrams or table rules.
    words = [pdf.Rect(coords) for coords in anchors]
    if not words or any(word.is_empty for word in words):
        return None
    masks = [word + (-0.5, -0.5, 0.5, 0.5) for word in words]
    checked = [mask + (-0.8, -0.8, 0.8, 0.8) for mask in masks]
    checked.extend(line + (-0.65, -0.65, 0.65, 0.65) for line, _ in lines)
    area = pdf.Rect()
    for r in checked:
        if not page.rect.contains(r):
            return None
        area |= r

    def pixels(r):
        return (math.floor(2*r.x0), math.floor(2*r.y0), math.ceil(2*r.x1), math.ceil(2*r.y1))

    left, top, _, _ = pixels(area)
    sample = image.crop(pixels(area))
    x, y, _, _ = pixels(checked[0])
    bg = sample.getpixel((x - left, y - top))
    if min(bg) < 225:
        return None
    pen = ImageDraw.Draw(sample)
    for r in masks:
        x, y, x1, y1 = pixels(r)
        pen.rectangle((x-left, y-top, x1-left-1, y1-top-1), fill=bg)
    for r in checked:
        x, y, x1, y1 = pixels(r)
        extrema = sample.crop((x-left, y-top, x1-left, y1-top)).getextrema()
        if any(lo < base-18 or hi > base+18 for (lo, hi), base in zip(extrema, bg, strict=True)):
            return None
    return masks, tuple(c / 255 for c in bg)


def scan_layout(page, data, regions, *, checks=None, covered_keys=None):
    if checks is None:
        checks = Counter()
    boxes = regions["boxes"]
    image = background(page, 2)
    raw = []
    for k, value in regions["values"].items():
        box = boxes[int(k)]
        rect = pdf.Rect(box[:4]) & page.rect
        if not rect.is_empty:
            raw.append((int(k), rect, box[4], value))
    has_regions = bool(raw)
    if not raw:
        for k, value in data["ru"].items():
            b = pdf.Rect(data["items"][int(k)]["box"])
            if value != data["source"][k]:
                if (
                    raw
                    and abs(raw[-1][1].x0 - b.x0) < 2
                    and 0 < b.y0 - raw[-1][1].y0
                    and b.y0 <= raw[-1][1].y1 + 1
                ):
                    idx, prev, count, first = raw.pop()
                    raw.append((idx, prev | b, count + 1, first + " " + value))
                else:
                    raw.append((int(k), b, 1, value))
    records = []
    miss = []
    rendered = []
    obstacles = [box for _, box, _, _ in raw]
    for k, box, count, value in raw:
        anchors = regions.get("anchors", {}).get(str(k))
        cell = count == "cell"
        step = box.height / (1 if cell else count)
        center = (
            not cell
            and abs((box.x0 + box.x1) / 2 - page.rect.width / 2)
            < page.rect.width * 0.036
            and step > 13
        )
        item = {"bold": (step > 10.2 and not cell)}
        base = min(9 if cell else 21, step * 0.94)
        text = normalize(value) if cell else value.translate(SYMBOLS)
        rect = pdf.Rect(box)
        if not cell and count == 1 and not center:
            stop = min(
                [page.rect.x1 - 9, box.x1 + 40]
                + [
                    b.x0 - 1
                    for _, b, _, _ in raw
                    if b.x0 > box.x1 and b.y0 < box.y1 and b.y1 > box.y0
                ]
            )
            if stop > box.x1 + 1:
                clip = image.crop(
                    (
                        int(box.x1 * 2) + 1,
                        int(box.y0 * 2),
                        int(stop * 2),
                        int(box.y1 * 2),
                    )
                )
                if clip.convert("L").getextrema()[0] > 232:
                    rect.x1 = stop
        lines = []
        for j in range(38):
            size = base * 0.96**j
            if anchors is not None and size < 6.5:
                break
            t = contents(value, text, rect.width, FONTS[item["bold"]], size)
            lines = lines_for(t, item, rect, size)
            if lines:
                break
        if not lines:
            miss.append((k, value))
            checks["layout-fit"] += 1
            continue
        if center:
            for r, _ in lines:
                dx = (page.rect.width - r.width) / 2 - r.x0
                r.x0 += dx
                r.x1 += dx
        if anchors is not None:
            safe = anchored_scan_masks(page, image, anchors, lines)
            if not safe:
                miss.append((k, value))
                checks["layout-artwork"] += 1
                continue
            masks, fill = safe
            for rect in masks:
                page.draw_rect(rect, color=None, fill=fill)
            color = (0.12, 0.10, 0.10)
        else:
            bg = reverse_color(image, pdf.Rect(*(x * 2 for x in box)))
            if min(bg) > 230:
                bg = (255, 255, 255)
            page.draw_rect(box, color=None, fill=tuple(c / 255 for c in bg))
            color = (0.12, 0.10, 0.10) if sum(bg) > 385 else (1, 1, 1)
        for r, line in lines:
            draw(page, r.x0, r.y0 + size * 0.81, line, size, item["bold"], color, True)
        records.append([k, round(size, 3), [list(r) for r, _ in lines]])
        if has_regions:
            # A vision band can include blank gutters or unrelated text. Only
            # words actually covered by its masks count as translated.
            rendered.extend(masks if anchors is not None else [box + (-2, -2, 2, 2)])
            obstacles.extend(r for r, _ in lines)
    uncovered = []
    if has_regions:
        from .recovery import valid

        ocr_boxes = [pdf.Rect(item["box"]) for item in data["items"]]
        for key, value in data["ru"].items():
            source = data["source"][key]
            index = int(key)
            item = data["items"][index]
            covered = []
            for bounds in item["words"] or [item["box"]]:
                r = pdf.Rect(bounds)
                center = pdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                covered.append(any(center in region for region in rendered))
            if all(covered):
                if covered_keys is not None:
                    covered_keys.add(index)
                continue
            if normalize(value) == normalize(source) or not re.search("[А-Яа-яЁё]", value):
                continue
            if not any(covered) and valid(source, value):
                result = restore_scan_text(
                    page, image, item, normalize(value),
                    obstacles + [r for i, r in enumerate(ocr_boxes) if i != index],
                )
                if result:
                    size, rects = result
                    obstacles.extend(rects)
                    records.append(
                        [len(boxes) + index, round(size, 3), [list(r) for r in rects]]
                    )
                    continue
            uncovered.append(index)
            checks["layout-fit"] += 1
    return records, miss, uncovered


def split_labels(items, boxes, changes):
    for i in list(changes):
        if i + 1 not in changes:
            continue
        a, b = boxes[i : i + 2]
        suffix = items[i + 1]["text"]
        if (
            b.x0 > a.x0 + 10
            and abs(b.x1 - a.x1) < 1
            and a.intersects(b)
            and items[i]["text"].endswith(suffix)
        ):
            # Only split an actual repeated translation. Guessing from a word
            # such as «только» can silently remove a technical restriction.
            repeated = re.search(r"(?<!\w)" + re.escape(changes[i + 1]) + r"$", changes[i], re.IGNORECASE)
            if repeated is None or not (prefix := changes[i][:repeated.start()].strip()):
                continue
            changes[i] = prefix
            a.x1 = b.x0 - 4
            items[i]["color"] = 0x184769
            items[i]["size"] = min(9, a.height * 0.8)


def contrast_risk(gray, line, images):
    for image in images:
        part = line & image
        if part.get_area() <= 0.08 * line.get_area():
            continue
        clip = (int(part.x0 + 0.95), int(part.y0 + 0.95), int(part.x1), int(part.y1))
        if clip[0] >= clip[2] or clip[1] >= clip[3]:
            continue
        lo, hi = gray.crop(clip).getextrema()
        if hi - lo > 65:
            return True
    return False


def improve_fit(i, item, value, result, reserve, bounds, gray, obstacles):
    from .fixed_layout import plain

    box = reserve[i]
    light = sum(pdf.sRGB_to_pdf(item["color"])) > 1.92
    right = min(bounds.x1, box.x1 + 95)
    bottom = min(bounds.y1, box.y1 + 12)
    near = [
        b
        for j, b in enumerate(reserve + obstacles)
        if j != i and b.intersects(box + (-1, -1, 96, 13))
    ]
    for b in near:
        if b.x0 >= box.x1 - 0.1 and b.y0 < box.y1 and b.y1 > box.y0:
            right = min(right, b.x0 - 0.5)
        if b.y0 >= box.y1 - 0.1 and b.x0 < box.x1 and b.x1 > box.x0:
            bottom = min(bottom, b.y0 - 0.5)
    for text in dict.fromkeys([value, SHORT.get(value, value)]):
        size = min(7, item["size"])
        while size > result[0] + 0.05:
            for w, h in [(box.x1, box.y1), (right, box.y1), (right, bottom)]:
                area = pdf.Rect(box.x0, box.y0, w, h)
                if area.is_empty:
                    continue
                ls = lines_for(text, item, area, size)
                if ls and all(
                    bounds.contains(r)
                    and plain(gray, r, light)
                    and not any((b & r).get_area() > 0.03 * r.get_area() for b in near)
                    for r, _ in ls
                ):
                    result = size, ls
                    break
            size -= 0.25
        if result[0] >= 5.5:
            break
    return result


def split_highlight(page, box, value, item):
    # A short heading and a highlighted note can share a PDF text block.
    heading, sep, body = value.partition(": ")
    if not sep or len(heading) > 24 or box.height < item["size"] * 2 or ":" not in body:
        return None
    for g in page.get_cdrawings():
        if g["type"] != "f" or len(g["items"]) != 1 or g["items"][0][0] != "re":
            continue
        r = pdf.Rect(g["rect"])
        if (
            r.x0 > box.x0
            or r.x1 < box.x1
            or abs(r.y1 - box.y1) > 2
            or not 0.35 * box.height < r.height < 0.63 * box.height
        ):
            continue
        top = pdf.Rect(box.x0, box.y0, box.x1, r.y0)
        lower = r & box
        for step in range(10):
            size = item["size"] * 0.95**step
            first = lines_for(heading + ":", item, top, size)
            last = lines_for(body, item, lower, size)
            if first and last:
                return size, first + last
    return None


def plan_vertical(page, scratch, items, boxes, changes, reserve):
    """Place isolated right-angle labels, never arbitrary diagonals or artwork."""
    candidates = []
    for i, value in changes.items():
        item = items[i]
        dx, dy = item.get("direction", (1, 0))
        if abs(dx) > 0.01 or abs(dy) < 0.99 or item["size"] < 6.5:
            continue
        box = boxes[i]
        if box.is_empty or not page.rect.contains(pdf.Rect(item["box"])):
            continue
        guard = box + (-0.75, -0.75, 0.75, 0.75)
        if not page.rect.contains(guard) or any(
            guard.intersects(other) for j, other in enumerate(reserve) if i != j
        ):
            continue
        font = FONTS[item["bold"]]
        text = normalize(value)
        advance = font.text_length(text, fontsize=1)
        height = font.ascender - font.descender
        if advance <= 0 or height <= 0:
            continue
        size = min(item["size"], (box.height - 1) / advance, (box.width - 1) / height)
        if size < 6.5:
            continue
        turn = 90 if dy < 0 else 270
        length = advance * size
        middle = (box.x0 + box.x1) / 2
        offset = (font.ascender + font.descender) * size / 2
        x = middle + offset if turn == 90 else middle - offset
        top = (box.y0 + box.y1 - length) / 2
        y = top + length if turn == 90 else top
        half = height * size / 2
        glyphs = pdf.Rect(middle - half, top, middle + half, top + length)
        candidates.append((i, text, size, turn, x, y, glyphs, guard))
    if not candidates:
        return []

    for i, *_ in candidates:
        scratch.add_redact_annot(boxes[i], fill=False, cross_out=False)
    scratch.apply_redactions(images=0, graphics=0)
    winners = []
    for i, text, size, turn, x, y, glyphs, guard in candidates:
        pix = scratch.get_pixmap(matrix=pdf.Matrix(2, 2), colorspace=pdf.csRGB, clip=guard, annots=False)
        if pix.width and pix.height and min(pix.samples) >= 239:
            winners.append((i, text, size, turn, x, y, glyphs))
    for i, *_ in winners:
        page.add_redact_annot(boxes[i], fill=False, cross_out=False)
    if winners:
        page.apply_redactions(images=0, graphics=0)
    records = []
    for i, text, size, turn, x, y, glyphs in winners:
        draw(page, x, y, text, size, items[i]["bold"], (0.12, 0.10, 0.10), True, rotate=turn)
        records.append([i, round(size, 3), [list(glyphs)]])
    return records


def plan_page(page, scratch, data):
    items = data["items"]
    boxes = [pdf.Rect(it["box"]) & page.rect for it in items]
    changes = translations(data)
    from .typography import leaders
    leaders(items,boxes,changes)
    shared_lines(items, changes, boxes)
    split_labels(items, boxes, changes)
    for i in list(changes):
        if not changes[i] or (
            len(items[i]["text"]) <= 3
            and items[i]["text"].isupper()
            and len(changes[i]) > 6
        ):
            changes.pop(i)
    outlines = [
        pdf.Rect(g["rect"])
        for g in page.get_cdrawings()
        if g["type"] == "s"
        and len(g["items"]) >= 4
        and 1 < g["rect"][2] - g["rect"][0] < 18
        and 2 < g["rect"][3] - g["rect"][1] < 18
    ]
    grid = cell_bounds(page, boxes) if not data["ocr"] else {}
    from .typography import balance_columns, table_plans

    balance_columns(page, items, changes)

    planned = table_plans(items, changes)
    plans = {}
    patches = {}
    original = background(page) if data["ocr"] else None
    cover = {}
    candidates = []
    for i in changes:
        if not items[i]["horizontal"] or boxes[i].width <= 1 or boxes[i].height <= 1:
            continue
        if data["ocr"]:
            cover[i] = masks(original, items[i])
            if not cover[i]:
                continue
        candidates.append(i)
    if data["ocr"]:
        raster = original.copy()
        pen = ImageDraw.Draw(raster)
        for i in candidates:
            for r, color in cover[i]:
                pen.rectangle(tuple(r), fill=color)
    else:
        erase(scratch, [boxes[i] for i in set(candidates) | set(planned)])
        raster = background(scratch)
    gray = raster.convert("L")
    glyphs = {}
    for i in candidates:
        a = boxes[i]
        strokes = [b for b in outlines if a.contains(b)]
        if len(strokes) >= 3:
            bg = reverse_color(raster, a)
            patches[i] = bg
            ImageDraw.Draw(gray).rectangle(tuple(a), fill=int(sum(bg) / 3))
        elif len(strokes) == 2:
            glyphs[i] = []
            for b in strokes:
                area = (b + (-0.35, -0.35, 0.35, 0.35)) & a
                bg = reverse_color(raster, area + (-1, -1, 1, 1))
                glyphs[i].append((area, bg))
                ImageDraw.Draw(gray).rectangle(tuple(area), fill=int(sum(bg) / 3))
    reserve = boxes.copy()
    for i, b in grid.items():
        reserve[i] = b
    for i, (size, lines) in planned.items():
        cell = pdf.Rect(items[i]["cell"])
        if page.rect.contains(cell) and all(
            gray.crop(tuple(r)).getextrema()[0] > 150 for r, _ in lines
        ):
            plans[i] = (size, lines)
            reserve[i] = cell
    # Respect clear gutters. Even when the following column starts slightly
    # lower, do not flow into its left edge or across an image.
    graphics = [
        pdf.Rect(im["bbox"])
        for im in page.get_image_info()
        if pdf.Rect(im["bbox"]).get_area() < page.rect.get_area() * 0.65
    ]
    starts = Counter(
        round(b.x0 / 3) * 3 for b in boxes if b.height >= 5 and b.width > 40
    )
    gutters = [x for x, c in starts.items() if c >= 3]
    for i in candidates:
        if i in plans:
            continue
        b = boxes[i]
        it = items[i]
        value = adjust(it, b, changes[i])
        bounds = pdf.Rect(page.rect)
        for x in gutters:
            if b.x1 + 4 < x and x - b.x0 > page.rect.width * 0.22:
                bounds.x1 = min(bounds.x1, x - 3)
        obstacles = [r for r in graphics if (r & b).get_area() < 0.05 * b.get_area()]
        if b.width > page.rect.width * 0.18:
            bounds.x1 = min(bounds.x1, b.x1 + max(8, b.width * 0.08))
        if i in grid:
            bounds = grid[i]
        tone = reverse_color(raster, reserve[i])
        if sum(tone) < 330:
            it["color"] = 0xFFFFFF
        elif sum(tone) > 620 and sum(pdf.sRGB_to_pdf(it["color"])) > 2.3:
            it["color"] = 0x202020
        result = None
        if not data["ocr"] and i not in grid and "cell" not in it:
            from .typography import native_fit

            result = native_fit(
                i, it, value, reserve, obstacles, bounds, gray, page.rect
            )
        if not result:
            result = place(i, it, value, reserve + obstacles, bounds, gray, 0)
        if (
            not result
            and not data["ocr"]
            and not any(g.intersects(b) and not g.contains(b) for g in graphics)
        ):
            a = reserve[i]
            sample = (
                raster.crop((int(a.x0 + 1), int(a.y0 + 1), int(a.x1), int(a.y1)))
                if min(a.width, a.height) > 4
                else None
            )
            if sample and (
                i in patches
                or sample.convert("L").getextrema()[1]
                - sample.convert("L").getextrema()[0]
                < 55
            ):
                for step in range(24):
                    fs = it["size"] * 0.95**step
                    ls = lines_for(value, it, a, fs)
                    if ls and all(
                        not any(
                            bj.intersects(r)
                            and (bj & r).get_area() > 0.15 * r.get_area()
                            for j, bj in enumerate(reserve)
                            if j != i
                        )
                        for r, _ in ls
                    ):
                        result = fs, ls
                        break
        if not result and not data["ocr"]:
            # A stroked outline or a highlighted link can survive redaction.
            # Only cover a near-solid background inside the original label.
            a = reserve[i]
            sample = (
                raster.crop((int(a.x0 + 1), int(a.y0 + 1), int(a.x1), int(a.y1)))
                if min(a.width, a.height) > 3
                else None
            )
            colors = sample.getcolors(100000) if sample else None
            dominant = max(colors)[0] / (sample.width * sample.height) if colors else 0
            corners = [
                raster.getpixel(
                    (
                        min(raster.width - 1, max(0, int(x))),
                        min(raster.height - 1, max(0, int(y))),
                    )
                )
                for x in (a.x0 + 2, a.x1 - 2)
                for y in (a.y0 + 2, a.y1 - 2)
            ]
            solid = dominant > 0.67 or (
                dominant > 0.10
                and max(max(abs(q - t) for q, t in zip(c, tone)) for c in corners) < 45
            )
            if (
                solid
                and sum(tone) < 660
                and not any(g.intersects(a) and not g.contains(a) for g in graphics)
            ):
                from .fixed_layout import sizes

                for size in sizes(it, a):
                    ls = lines_for(value, it, a, size)
                    if ls and not any(
                        (a & u).get_area() > 0.12 * min(a.get_area(), u.get_area())
                        for j, u in enumerate(reserve)
                        if i != j and a.intersects(u)
                    ):
                        result = (size, ls)
                        patches[i] = tone
                        break
        if not result and not data["ocr"]:
            # Font metric boxes often extend into adjacent table rows.
            # Retry within the central band of the original line.
            a = boxes[i]
            inner = a + (0, a.height * 0.19, 0, -a.height * 0.19)
            crop = gray.crop(tuple(inner))
            if min(crop.size) > 1 and not any(
                g.intersects(inner) and not g.contains(inner) for g in graphics
            ):
                lo, hi = crop.getextrema()
                if (
                    hi - lo < 65
                    or max(crop.histogram()) > 0.68 * crop.width * crop.height
                ):
                    for step in range(25):
                        size = min(it["size"], inner.height * 0.96) * 0.95**step
                        ls = lines_for(value, it, inner, size)
                        if ls and all(
                            not any(
                                r.intersects(u) for j, u in enumerate(reserve) if i != j
                            )
                            for r, _ in ls
                        ):
                            result = size, ls
                            break
        if not result:
            continue
        if i in patches:
            split = split_highlight(page, b, value, it)
            if split and not any(
                r.intersects(u)
                for r, _ in split[1]
                for j, u in enumerate(reserve)
                if i != j
            ):
                result = split
        if result[0] < 5.5:
            result = improve_fit(i, it, value, result, reserve, bounds, gray, obstacles)
        fs, lines = result
        if not data["ocr"] and any(contrast_risk(gray, r, graphics) for r, _ in lines):
            # Keep original artwork when the replacement would cross visible ink.
            safe = None
            for step in range(14):
                size = fs * 0.96**step
                ls = lines_for(value, it, b, size)
                if ls and not any(
                    contrast_risk(gray, r, graphics)
                    or any(r.intersects(u) for j, u in enumerate(reserve) if i != j)
                    for r, _ in ls
                ):
                    safe = size, ls
                    break
            if not safe:
                continue
            fs, lines = safe
        if any(not page.rect.contains(r) for r, _ in lines):
            continue
        plans[i] = (fs, lines)
        reserved = pdf.Rect(reserve[i])
        for r, _ in lines:
            reserved |= r
        reserve[i] = reserved
    if data["ocr"]:
        shape = page.new_shape()
        for i in plans:
            for rect, color in cover[i]:
                shape.draw_rect(rect)
                shape.finish(color=None, fill=tuple(c / 255 for c in color))
        if plans:
            shape.commit()
    else:
        erase(page, [boxes[i] for i in plans])
        for i in plans:
            for area, col in glyphs.get(i, []):
                page.draw_rect(area, color=None, fill=tuple(c / 255 for c in col))
        # Restore the original fills under outlined text, including partial line highlights.
        fills = (
            [
                (pdf.Rect(g["rect"]), g["fill"])
                for g in page.get_cdrawings()
                if g["type"] == "f"
                and g.get("fill")
                and len(g["items"]) == 1
                and g["items"][0][0] == "re"
                and g.get("fill_opacity", 1) == 1
            ]
            if patches
            else []
        )
        for i, col in patches.items():
            if i not in plans:
                continue
            page.draw_rect(boxes[i], color=None, fill=tuple(c / 255 for c in col))
            for rect, fill in fills:
                part = rect & boxes[i]
                if (
                    not part.is_empty
                    and part.width >= boxes[i].width * 0.9
                    and rect.height <= boxes[i].height * 1.5
                ):
                    page.draw_rect(part, color=None, fill=fill)
    records = []
    for i, (size, lines) in plans.items():
        item = items[i]
        for r, line in lines:
            draw(
                page,
                r.x0,
                r.y0 + size * 0.81,
                line,
                size,
                item["bold"],
                pdf.sRGB_to_pdf(item["color"]),
                True,
            )
        records.append([i, round(size, 3), [list(r) for r, _ in lines]])
    if not data["ocr"]:
        records.extend(plan_vertical(page, scratch, items, boxes, changes, reserve))
    placed = {i for i, _, _ in records}
    return records, [(i, changes[i]) for i in changes if i not in placed]


def destinations(pg):
    def geometry(value):
        if isinstance(value, (pdf.Point, pdf.Rect)):
            return tuple(round(v, 2) for v in value)
        return value

    return Counter(
        tuple(geometry(link.get(key)) for key in (
            "kind", "from", "page", "to", "zoom", "uri", "file", "nameddest", "name",
        ))
        for link in pg.get_links()
    )


def validate(page, source, records):
    if page.rect != source.rect:
        raise ValueError("Page dimensions changed")
    issues = []
    if destinations(source) != destinations(page):
        issues.append("links")
    text = page.get_text()
    if "\x00" in text:
        issues.append("font")
    if not re.search("[А-Яа-яЁё]", text):
        issues.append("no-cyrillic")
    lines = sorted(
        [(pdf.Rect(r), i) for i, _, rects in records for r in rects],
        key=lambda t: t[0].y0,
    )
    for n, (r, i) in enumerate(lines):
        if not page.rect.contains(r):
            issues.append(["outside", i])
        for b, j in lines[n + 1 :]:
            if b.y0 >= r.y1:
                break
            if i != j and (r & b).get_area() > 0.08 * min(r.get_area(), b.get_area()):
                issues.append(["overlap", i, j])
    return issues


def compose_one(job, *, partial=False, tick=None):
    src, cache, out = job
    if src.resolve() == out.resolve():
        raise ValueError("Исходный PDF нельзя заменять результатом.")
    with staged_output(out) as staged:
        report = _compose_staged(src, cache, staged, partial, tick)
    print(src.name, len(report), sum(len(x["blocks"]) for x in report),
          sum(len(x["miss"]) for x in report), flush=True)
    return report


def _compose_staged(src, cache, tmp, partial, tick):
    from .auto import visible_scan_image
    from .recovery import translation_issue, valid

    folder = directory(src, cache)
    report = []
    scans_to_review = set()
    ocr_without_text = set()
    with pdf.open(src) as doc, pdf.open(src) as scratch:
        annotations = []
        for pg in doc:
            kind, value = doc.xref_get_key(pg.xref, "Annots")
            if kind == "xref":
                value = doc.xref_object(int(value.split()[0]))
            annotations.append(value if value.startswith("[") else None)
        for n, page in enumerate(doc, 1):
            d = json.loads((folder / f"{n:04}.json").read_text(encoding="utf8"))
            if not partial and not d.get("done"):
                raise ValueError(f"Incomplete page {n}")
            diagnostics = Counter()
            checks = d.get("translation_checks", {})
            if not isinstance(checks, dict):
                checks = {}
            known_checks = ("technical-values", "critical-wording", "invalid-translation")
            accepted = {}
            unverified = {}
            for k, text in d["source"].items():
                candidate = d["ru"].get(k)
                if candidate is None or (isinstance(candidate, str) and not candidate.strip()):
                    reason = checks.get(k)
                    unverified[int(k)] = reason if reason in known_checks else "translation-missing"
                elif reason := translation_issue(text, candidate):
                    unverified[int(k)] = reason
                else:
                    accepted[k] = candidate
            d["ru"] = accepted
            d["revised"] = {
                k: value for k, value in d.get("revised", {}).items()
                if k in d["ru"] and valid(d["source"][k], value)
            }
            for k in unverified:
                d["ru"][str(k)] = d["source"][str(k)]
            if d["ocr"] and not d["source"]:
                ocr_without_text.add(n)
            segments = folder / f"{n:04}.regions"
            regions = None
            if d["ocr"] and segments.exists():
                from .auto_scan import read_scan_regions

                regions = read_scan_regions(segments, page, d)
                if regions["rejected"]:
                    scans_to_review.add(n)
                diagnostics.update(regions.get("issues", ()) or (["scan-response"] if regions["rejected"] else ()))
            if regions and regions["values"]:
                covered = set()
                records, miss, uncovered = scan_layout(page, d, regions, checks=diagnostics, covered_keys=covered)
            else:
                records, miss = plan_page(page, scratch[n - 1], d)
                covered = {index for index, _, _ in records}
                uncovered = []
                if miss:
                    diagnostics["layout-fit"] += len(miss)
            for index in covered:
                unverified.pop(index, None)
            diagnostics.update(unverified.values())
            missing = sorted(set(unverified) | set(uncovered))
            if missing and not partial:
                raise ValueError(f'На странице {n} есть непроверенные фрагменты перевода.')
            report.append(
                {
                    "page": n,
                    "blocks": records,
                    "miss": miss,
                    "ocr": d["ocr"],
                    "missing": missing,
                    "incomplete": bool(missing or miss),
                    "diagnostics": diagnostics,
                }
            )
            if tick:
                tick(n, len(doc))
        for i, annots in enumerate(annotations):
            if annots:
                doc.xref_set_key(doc[i].xref, "Annots", annots)
        doc.save(tmp, garbage=3, deflate=True)
    with pdf.open(src) as orig, pdf.open(tmp) as final:
        for a, b, row in zip(orig, final, report, strict=True):
            row["issues"] = validate(b, a, row["blocks"])
            if "links" in row["issues"]:
                raise ValueError(f'Изменились ссылки на странице {row["page"]}; PDF не сохранён.')
            if row["page"] in scans_to_review:
                row["issues"].append("scan-region-review")
            image_boxes = [pdf.Rect(g["bbox"]) for g in a.get_image_info()]
            images = [r for r in image_boxes if r.get_area() < 0.65 * a.rect.get_area()]
            checks = row["diagnostics"]
            if row["page"] in ocr_without_text and visible_scan_image(a, has_images=bool(image_boxes)):
                checks["ocr-no-text"] += 1
            for issue in row["issues"]:
                if isinstance(issue, list) and issue[0] == "overlap":
                    checks["layout-overlap"] += 1
            row["small"] = [i for i, size, _ in row["blocks"] if size < 5]
            if row["small"]:
                checks["layout-font"] += len(row["small"])
            row["diagnostics"] = dict(sorted(checks.items()))
            row["image_candidates"] = [
                i
                for i, _, lines in row["blocks"]
                if any(
                    (pdf.Rect(line) & img).get_area() > 0.08 * pdf.Rect(line).get_area()
                    for line in lines
                    for img in images
                )
            ]
    write(folder / "result.layout", report)
    return report


def batch_outputs(sources, output):
    paths = [output / (s.stem + "_RU.pdf") for s in sources]
    targets = {p.resolve() for p in paths}
    if len(targets) != len(paths) or targets.intersection(s.resolve() for s in sources):
        raise ValueError("Имена результатов пересекаются с другими PDF. Выберите отдельную выходную папку.")
    return paths


def compose_auto(sources, root, output, workers):
    paths = batch_outputs(sources, output)
    output.mkdir(exist_ok=True, parents=True)
    jobs = [(s, root, target) for s, target in zip(sources, paths, strict=True)]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        results = list(pool.map(compose_one, jobs))
    write(
        output / "layout-report.json",
        {
            src.name: [
                {k: v for k, v in row.items() if k != "blocks"}
                | {"placed": len(row["blocks"])}
                for row in rows
            ]
            for src, rows in zip(sources, results, strict=True)
        },
    )
    return results
