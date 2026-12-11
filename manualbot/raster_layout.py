"""Place translations of raster labels without touching the source artwork."""
import math
import re
from itertools import accumulate
from operator import add

from PIL import Image, ImageDraw
import pymupdf as fitz

from .settings import MIN_FONT_SCALE
from .trial_pdf import normalize, text_lines


CAPTION_SIZES = (9.5, 8.5)
CAPTION_MARGIN = 4
MIN_BACKGROUND = 235
PANEL_ABBREVIATIONS = {('on', 'включено'): 'Вкл.', ('off', 'выключено'): 'Выкл.'}


def raster_caption(fragment, translation):
    source = normalize(fragment['text'])
    if fragment.get('outlined_warning'):
        return '\n'.join(normalize(line) for line in translation.splitlines() if line.strip())
    translation = normalize(translation)
    if len(source) <= 32:
        gloss = re.fullmatch(re.escape(source) + r'\s*\(([А-Яа-яЁё][А-Яа-яЁё\s-]*)\)', translation, re.I)
        if gloss:
            translation = gloss[1]
        translation = PANEL_ABBREVIATIONS.get((source.casefold(), translation.casefold()), translation)
        callout = fragment.get('caption_callout')
        prefix = f'№ {callout}. ' if callout else ''
        return f'{prefix}«{source}» — {translation}'
    # Full warnings already remain visible in the artwork. Repeating the
    # foreign paragraph would consume the space needed for its translation.
    return translation


def caption_rows(key, text, room, font, size):
    if any(not font.has_glyph(ord(char)) for char in text if not char.isspace()):
        raise ValueError(f'{key}: шрифт не поддерживает символ в пояснении к рисунку.')
    measure = lambda line: font.text_length(line, fontsize=size)
    lines = text_lines(text, measure, room.width, key)
    rows = []
    for i, line in enumerate(lines):
        top = room.y0 + i * round(size * 1.37, 1)
        baseline = top + font.ascender * size
        rows.append((line, baseline, fitz.Rect(room.x0, top, room.x0 + measure(line),
                                              baseline - font.descender * size), None))
    area = fitz.Rect(room.x0, room.y0, max(rect.x1 for _, _, rect, _ in rows), rows[-1][2].y1)
    return {'font': 'PT', 'size': size, 'color': (0, 0, 0), 'rows': rows, 'box': area,
            'text': text, 'badge': None}


def caption_block(keys, captions, width, columns, font, size):
    gutter = 12
    column_width = (width - gutter * (columns - 1)) / columns
    placed, area = {}, fitz.Rect()
    y = 0
    for start in range(0, len(keys), columns):
        bottom = y
        for column, key in enumerate(keys[start:start + columns]):
            x = column * (column_width + gutter)
            plan = caption_rows(key, captions[key][0], fitz.Rect(x, y, x + column_width, 0), font, size)
            placed[key] = plan
            area |= plan['box']
            bottom = max(bottom, plan['box'].y1)
        y = bottom + 4
    return placed, area


def place_raster_captions(page, captions, occupied, font, groups=(), *, nearby_warnings=None):
    """Fit captions in the nearest blank part of the rendered source page."""
    pixels = page.get_pixmap(colorspace=fitz.csGRAY)
    detailed = page.get_pixmap(matrix=fitz.Matrix(3, 3), colorspace=fitz.csGRAY)
    detail_image = Image.frombytes('L', (detailed.width, detailed.height), detailed.samples)
    occupied_mask = Image.frombytes('L', (pixels.width, pixels.height), pixels.samples).point(
        lambda value: 255 if value < MIN_BACKGROUND else 0)
    draw = ImageDraw.Draw(occupied_mask)
    for rect in occupied:
        draw.rectangle(tuple(rect), fill=255)
    page_area = page.rect + (16, 14, -16, -14)
    positioned = {}
    nearby_warnings = nearby_warnings or {}

    def find_room(keys, anchor, *, combined=False):
        width_px, height_px = occupied_mask.size
        pixels = occupied_mask.tobytes()
        prefix = [[0] * (width_px + 1)]
        # Summed pixels let each candidate check the entire footprint in constant time.
        for y in range(height_px):
            row = pixels[y * width_px:(y + 1) * width_px]
            prefix.append([0, *map(add, prefix[-1][1:], accumulate(row))])
        candidates = []
        available = page_area.width - 2 * CAPTION_MARGIN
        sizes = CAPTION_SIZES
        nearby = len(keys) == 1 and keys[0] in nearby_warnings
        if nearby:
            anchor = fitz.Rect(nearby_warnings[keys[0]])
            sizes = (*sizes, CAPTION_SIZES[0] * MIN_FONT_SCALE)
        if combined:
            layouts = [(width, columns) for width in sorted({460, available}) for columns in (3, 4, 5)]
        elif len(keys) > 1:
            layouts = [(width, columns) for width in sorted({235, 295, 370, 460, available}) for columns in (2, 3)]
        else:
            widths = {110, 130, 145, 155, 245, available}
            if nearby:
                widths.update({*range(68, 109, 2), anchor.x0 - page_area.x0 - 2*CAPTION_MARGIN,
                               page_area.x1 - anchor.x1 - 2*CAPTION_MARGIN})
            layouts = [(width, 1) for width in sorted(widths)]
        plans = {}
        for size, (width, columns) in ((size, layout) for size in sizes for layout in layouts):
            if width <= 0 or width + 2 * CAPTION_MARGIN > page_area.width:
                continue
            try:
                block, area = caption_block(keys, captions, width, columns, font, size)
            except ValueError:
                continue
            layout_id = len(plans)
            plans[layout_id] = block, area
            max_x = int(page_area.x1 - area.width - CAPTION_MARGIN)
            max_y = int(page_area.y1 - area.height - CAPTION_MARGIN)
            min_x = int(page_area.x0 + CAPTION_MARGIN)
            min_y = int(page_area.y0 + CAPTION_MARGIN)
            xs = set(range(min_x, max_x + 1, 5)) | {max_x, round(anchor.x1 + 8)}
            ys = set(range(min_y, max_y + 1, 5)) | {max_y, round(anchor.y1 + 8)}
            if nearby:
                xs.add(math.floor(anchor.x0 - area.width - 8))
                ys.add(round((anchor.y0 + anchor.y1 - area.height) / 2))
            for x in sorted(xs):
                for y in sorted(ys):
                    if not (min_x <= x <= max_x and min_y <= y <= max_y):
                        continue
                    left, top = x - CAPTION_MARGIN, y - CAPTION_MARGIN
                    right = int(x + area.width + CAPTION_MARGIN + 1)
                    bottom = int(y + area.height + CAPTION_MARGIN + 1)
                    if prefix[bottom][right] - prefix[bottom][left] != prefix[top][right] - prefix[top][left]:
                        continue
                    guard = (left, top, right, bottom)
                    dx = max(anchor.x0 - right, left - anchor.x1, 0)
                    dy = max(anchor.y0 - bottom, top - anchor.y1, 0)
                    if nearby and dx + dy > 36:
                        continue
                    candidates.append((-size, dx + dy, abs(x - anchor.x0), y, x, layout_id, guard))
        for _, _, _, y, x, layout_id, guard in sorted(candidates):
            block, area = plans[layout_id]
            shifted = (x, y, x, y)
            area = area + shifted
            left, top, right, bottom = area + (-2, -2, 2, 2)
            crop = (math.floor(left * 3) - detailed.x, math.floor(top * 3) - detailed.y,
                    math.ceil(right * 3) - detailed.x, math.ceil(bottom * 3) - detailed.y)
            low, high = detail_image.crop(crop).getextrema()
            if low != high or low < MIN_BACKGROUND:
                continue
            for key, plan in block.items():
                rows = [(line, baseline + y, rect + shifted, native) for line, baseline, rect, native in plan['rows']]
                positioned[key] = {**plan, 'rows': rows, 'box': plan['box'] + shifted,
                                   'raster_anchor': captions[key][1]}
            draw.rectangle(guard, fill=255)
            break

    initial_mask = occupied_mask.copy()
    for references, anchor in groups:
        keys = [key for key in captions if key in references and key not in positioned]
        if len(keys) > 1:
            find_room(keys, anchor)
    for key, (_, anchor) in sorted(captions.items(), key=lambda item: -len(item[1][0])):
        if key not in positioned:
            find_room([key], anchor)
    if len(captions) > 1 and len(positioned) < len(captions) and not nearby_warnings:
        # A shared legend can fit in one band when separate notes fragment the available space.
        previous = positioned.copy()
        positioned.clear()
        occupied_mask = initial_mask
        draw = ImageDraw.Draw(occupied_mask)
        anchor = fitz.Rect()
        representatives = {}
        for key, (text, box) in captions.items():
            representatives.setdefault(text, key)
            anchor |= box
        find_room(list(representatives.values()), anchor, combined=True)
        if positioned:
            for key, (text, box) in captions.items():
                representative = representatives[text]
                if key != representative:
                    positioned[key] = {**positioned[representative], 'raster_anchor': box, 'caption_alias': representative}
        else:
            positioned = previous
    return positioned, [key for key in captions if key not in positioned]
