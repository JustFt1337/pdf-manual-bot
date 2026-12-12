"""Source-anchored assembly for the full edition, not a second translation route."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import re
from statistics import median
from tempfile import TemporaryDirectory
from unicodedata import normalize as unicode_normalize
from urllib.parse import urlsplit

import pymupdf as fitz
from PIL import Image, ImageChops

from .inline_symbols import _cid, draw_native
from .native_reference import (
    ARTWORK_DESCRIPTIONS, CAPTION_PAIRS, RASTER_NOTES, REVIEWED_BLUETOOTH_FINDINGS, UNREADABLE_CIRCLES, WARNING_LINES,
)
from .pdf import _open, _render, _rgb, _unchanged
from .raster_layout import place_raster_captions, raster_caption
from .settings import MAX_OUTPUT, MIN_FONT_SCALE
from .trial_pdf import EDITION_TITLE, FONT_FILES, is_unicolor, normalize, safe_uri, text_lines
from .vision_png import page_image


class NativeLayoutError(ValueError):
    """A fragment could not be rendered without changing the source structure."""


@dataclass
class Glyph:
    text: str
    box: fitz.Rect
    origin: tuple
    size: float
    color: int
    bold: bool
    horizontal: bool
    font: str
    direction: tuple = (1., 0.)

    @property
    def key(self):
        return self.text, tuple(round(v, 2) for v in self.origin)


def glyphs(page):
    flags = fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES
    return [Glyph(char['c'], fitz.Rect(char['bbox']), char['origin'], span['size'], span['color'],
                  bool(span['flags'] & fitz.TEXT_FONT_BOLD), line['dir'] == (1., 0.), span['font'], line['dir'])
            for block in page.get_text('rawdict', flags=flags)['blocks']
            for line in block.get('lines', ()) for span in line['spans'] for char in span['chars']
            if not char['c'].isspace()]


def locate(glyph, box):
    # Inventory boxes are sometimes based on ink rather than the font's full ascender/descender.
    x = (glyph.box.x0 + glyph.box.x1) / 2
    return box.x0 - .12 <= x <= box.x1 + .12 and box.y0 - .12 <= glyph.origin[1] <= box.y1 + .12


def fragment_glyphs(chars, fragment):
    box = fitz.Rect(fragment['box'])
    candidates = [char for char in chars if locate(char, box)]
    expected = re.sub(r'\s+', '', fragment['text'])
    actual = ''.join(char.text for char in candidates)
    if expected and len(actual) > len(expected) and all(len(char.text) == 1 for char in candidates):
        start = actual.find(expected)
        if start >= 0 and actual.find(expected, start + 1) < 0:
            return candidates[start:start + len(expected)]
    return candidates


def preserved_native_markers(source, fragments):
    candidates = defaultdict(list)
    for key, row in fragments.items():
        text = row['text'].strip()
        if not row.get('visual') and 1 <= len(text) <= 3:
            candidates[row['page']].append((key, text, fitz.Rect(row['box'])))
    found = set()
    with _open(source) as pdf:
        for page, targets in candidates.items():
            source_glyphs = glyphs(pdf[page - 1])
            for key, text, box in targets:
                inside = [glyph for glyph in source_glyphs if locate(glyph, box)]
                if (inside and ''.join(glyph.text for glyph in inside) == text
                        and all(glyph.font.startswith(('Wingdings', 'Webdings', 'ZapfDingbats')) for glyph in inside)):
                    found.add(key)
    return found


def bluetooth_mask(page, box):
    matches = [glyph for glyph in glyphs(page) if glyph.text == 'Ġ'
               and glyph.font.startswith('RolandOwnersManual') and locate(glyph, fitz.Rect(box))]
    if len(matches) != 1:
        return None
    glyph = matches[0]
    scale = 128 / glyph.size
    matrix = fitz.Matrix(scale, scale).pretranslate(-glyph.origin[0], -glyph.origin[1])
    pixels = page.get_pixmap(matrix=matrix, clip=glyph.box, colorspace=fitz.csGRAY, annots=False)
    mask = Image.frombytes('L', (pixels.width, pixels.height), pixels.samples).point(lambda ink: 255 if ink < 175 else 0)
    bounds = mask.getbbox()
    if bounds:
        return (pixels.x + bounds[0], pixels.y + bounds[1]), mask.crop(bounds)
    return None


def reviewed_bluetooth_findings(source, output, regions, findings):
    candidates = [row for row in findings if row['severity'] == 'critical' and row['repair'] == 'none']
    if not candidates:
        return []
    with Path(source).open('rb') as stream:
        rules = REVIEWED_BLUETOOTH_FINDINGS.get(hashlib.file_digest(stream, 'sha256').hexdigest(), {})
    candidates = [(row, rules.get((row['id'], row['issue']))) for row in candidates]
    candidates = [(row, keys) for row, keys in candidates if keys]
    if not candidates:
        return []

    by_id = {row['id']: row for row in regions}
    verified = set()
    with _open(source) as original, fitz.open(output) as result:
        for ident in {key for _, keys in candidates for key in keys}:
            row = by_id.get(ident, {})
            icons = [icon for icon in row.get('source_icons', ()) if icon['encoding'] == icon['text'] == 'Ġ']
            if len(icons) != 1:
                continue
            before = bluetooth_mask(original[row['source_page'] - 1], row['source_box'])
            after = bluetooth_mask(result[row['output_page'] - 1], icons[0]['box'])
            if before and after and before[0] == after[0] and before[1].size == after[1].size:
                # Allow rounding of two antialiased samples at the threshold.
                if ImageChops.difference(before[1], after[1]).histogram()[-1] <= 2:
                    verified.add(ident)
    return [row for row, keys in candidates if set(keys) <= verified and
            (row['source_page'], row['output_page']) == (by_id[row['id']]['source_page'], by_id[row['id']]['output_page'])]


def bounds(rects):
    box = fitz.Rect()
    for rect in rects:
        box |= rect
    return box


def fit_text(key, text, box, chars, room, fonts, centered=False, *, symbols=None, single_line=False,
             accept_rows=None, minimum_points=6.8):
    base = chars[0]
    name = 'PTBold' if base.bold else 'PT'
    font = fonts[name]
    symbols = symbols or {}
    parts = (re.compile('([' + re.escape(''.join(symbols)) + '])').split
             if symbols else lambda line: [line])
    if any(c not in symbols and not font.has_glyph(ord(c)) for c in text if not c.isspace()):
        raise NativeLayoutError(f'{key}: для перевода требуется исходная пиктограмма или дополнительный шрифт.')
    # Retain source typography. A smaller size is permitted only within a bounded range.
    minimum = min(base.size, max(minimum_points, MIN_FONT_SCALE * base.size))
    sizes = [base.size - i * .25 for i in range(int((base.size - minimum) / .25) + 1)] + [minimum]
    for size in sizes:
        top = size * min([-font.ascender, *(d[2] for d in symbols.values())])
        bottom = size * max([-font.descender, *(d[3] for d in symbols.values())])
        step = size * 1.22
        baseline = max(base.origin[1], room.y0 - top)
        center = (box.x0 + box.x1) / 2
        width = (2 * min(center - room.x0, room.x1 - center) if centered else room.width) - .4
        def part_width(part):
            return size * symbols[part][1] if part in symbols else font.text_length(part, fontsize=size)

        def measure(line):
            return sum(part_width(part) for part in parts(line))
        try:
            lines = text_lines(text, measure, width, key)
        except ValueError:
            continue
        if single_line and len(lines) != 1:
            continue
        last_baseline = room.y1 - bottom - (len(lines) - 1) * step
        if last_baseline < room.y0 - top:
            continue
        baseline = min(baseline, last_baseline)
        choices = (baseline, last_baseline, room.y0 - top) if accept_rows else (baseline,)
        for first in dict.fromkeys(choices):
            rows = []
            for i, line in enumerate(lines):
                x = center - measure(line) / 2 if centered else room.x0
                y = first + i * step
                for part in filter(None, parts(line)):
                    w = part_width(part)
                    native = symbols.get(part)
                    rect = (fitz.Rect(x, y + top, x + w, y + bottom) if native is None else
                            fitz.Rect(x, y + native[2] * size, x + w, y + native[3] * size))
                    rows.append((part, y, rect, native[0] if native else None))
                    x += w
            if accept_rows is None or accept_rows(rows, name, size):
                return name, size, _rgb(base.color), rows
    raise NativeLayoutError(f'{key}: русский текст не помещается в исходный блок без пересечения соседних элементов.')


def measured_line_ink(text, font_name, size, advance):
    with fitz.open() as sample:
        page = sample.new_page(width=advance + 4, height=2 * size + 4)
        page.insert_font(fontname='InkTest', fontfile=str(FONT_FILES[font_name]))
        page.insert_text((2, size + 2), text, fontname='InkTest', fontsize=size)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(8, 8), colorspace=fitz.csGRAY)
        ink = Image.frombytes('L', (pixmap.width, pixmap.height), pixmap.samples).point(lambda value: 255 - value).getbbox()
    if not ink or ink[0] / 8 < 1.95:
        return None
    return fitz.Rect(0, ink[1] / 8 - size - 2, max(advance, ink[2] / 8 - 2), ink[3] / 8 - size - 2)


def fit_preset_slot(key, text, base, slot, fonts):
    name = 'PTBold' if base.bold else 'PT'
    font = fonts[name]
    for factor in (1, .95, .90, MIN_FONT_SCALE):
        size = base.size * factor

        def measure(line):
            return font.text_length(line, fontsize=size)

        try:
            lines = text_lines(text, measure, slot.width - .4, key)
        except ValueError:
            continue
        if len(lines) > 2:
            continue
        rows = []
        for i, line in enumerate(lines):
            ink = measured_line_ink(line, name, size, measure(line))
            if ink is None:
                break
            y = base.origin[1] + (i - (len(lines)-1)/2) * size * .96
            x = slot.x0 + .05
            placed = ink + (x, y, x, y)
            if rows and placed.intersects(rows[-1][2]):
                break
            rows.append((line, y, placed, None))
        area = bounds(row[2] for row in rows)
        shift = (slot.y0 + slot.y1 - area.y0 - area.y1) / 2 if len(lines) == 2 else max(
            slot.y0 + .03 - area.y0, min(0, slot.y1 - .03 - area.y1))
        if len(rows) == len(lines) and slot.contains(area + (0, shift, 0, shift)):
            return name, size, _rgb(base.color), [(line, y+shift, rect+(0, shift, 0, shift), draw)
                                                  for line, y, rect, draw in rows]
    raise NativeLayoutError(f'{key}: русский текст не помещается внутри позиции пресета.')


def fit_tight_source_lines(key, text, chars, room, fonts, accept_rows, *, minimum_points=6.8, centered=False):
    base = chars[0]
    baselines = sorted({round(char.origin[1], 2) for char in chars})
    gaps = [b - a for a, b in zip(baselines, baselines[1:])]
    if (gaps and max(gaps) - min(gaps) > .12) or any(
            not char.horizontal or (char.bold, char.color) != (base.bold, base.color)
            or abs(char.size - base.size) > .02 for char in chars):
        return None
    if gaps and not base.size <= median(gaps) < base.size * 1.22:
        return None
    name = 'PTBold' if base.bold else 'PT'
    font = fonts[name]
    if any(not font.has_glyph(ord(char)) for char in text if not char.isspace()):
        return None
    for factor in (1, .95, .90, MIN_FONT_SCALE):
        size = max(min(minimum_points, base.size), base.size * factor)
        def measure(line):
            return font.text_length(line, fontsize=size)
        try:
            lines = text_lines(text, measure, room.width - .4, key)
        except ValueError:
            continue
        if len(lines) > len(baselines):
            continue
        rows = []
        for line, y in zip(lines, baselines):
            ink = measured_line_ink(line, name, size, measure(line))
            if ink is None:
                break
            x = (room.x0 + room.x1 - measure(line)) / 2 if centered else room.x0
            rect = ink + (x, y, x, y)
            shift = ((room.y0 + room.y1 - rect.y0 - rect.y1) / 2 if centered
                     else max(room.y0 - rect.y0, min(0, room.y1 - rect.y1)))
            if not centered and abs(shift) > min(.6, base.size * .085):
                break
            rect += (0, shift, 0, shift)
            row = (line, y + shift, rect, None)
            if not room.contains(rect) or any(rect.intersects(prior[2]) for prior in rows):
                break
            rows.append(row)
        if len(rows) == len(lines) and accept_rows(rows, name, size):
            return name, size, _rgb(base.color), rows
    return None


def tight_run_in_label(key, text, chars, room, fonts, accept_rows):
    base = chars[0]
    separator = next((index for index, char in enumerate(chars) if char.text == ':'), None)
    label, colon, body = text.partition(':')
    if (separator is None or not colon or not body.strip() or '\n' in text or ':' in body
            or not all(char.bold for char in chars[:separator]) or any(char.bold for char in chars[separator + 1:])
            or any(not char.horizontal or char.color != base.color or abs(char.size-base.size) > .02 for char in chars)):
        return []
    baselines = sorted({round(char.origin[1], 2) for char in chars})
    gaps = [b-a for a, b in zip(baselines, baselines[1:])]
    if not 2 <= len(baselines) <= 5 or any(not base.size <= gap < 1.3*base.size for gap in gaps):
        return []
    bold_prefix = label + (colon if chars[separator].bold else '')
    for factor in (1, .95, .90, MIN_FONT_SCALE):
        size = base.size * factor

        def pieces(line):
            return ([('PTBold', bold_prefix), ('PT', line[len(bold_prefix):])]
                    if line.startswith(bold_prefix) else [('PT', line)])

        def width(name, wording):
            return fonts[name].text_length(wording, fontsize=size)

        try:
            lines = text_lines(text, lambda line: sum(width(name, part) for name, part in pieces(line)), room.width - .4, key)
        except ValueError:
            continue
        if len(lines) > len(baselines) or not lines[0].startswith(bold_prefix):
            continue
        parts = []
        for line, baseline in zip(lines, baselines):
            x = room.x0
            for name, wording in pieces(line):
                if not wording:
                    continue
                advance = width(name, wording)
                ink = measured_line_ink(wording, name, size, advance)
                if ink is None:
                    break
                rect = ink + (x, baseline, x, baseline)
                shift = max(room.y0-rect.y0, min(0, room.y1-rect.y1))
                rect += (0, shift, 0, shift)
                row = wording, baseline+shift, rect, None
                if (abs(shift) > (min(gaps)-size)/2 or not room.contains(rect)
                        or not accept_rows([row], name, size)
                        or any(rows_overlap(row, name, size, prior['rows'][0], prior) for prior in parts)):
                    break
                parts.append({'font': name, 'size': size, 'color': _rgb(base.color), 'rows': [row]})
                x += advance
            else:
                continue
            break
        else:
            return parts
    return []


ORTHOGONAL_ROTATIONS = {(1., 0.): 0, (0., -1.): 90, (-1., 0.): 180, (0., 1.): 270}


def native_direction(group):
    directions = {tuple(round(value, 5) for value in char.direction) for char in group}
    if len(directions) == 1:
        direction, = directions
        if direction in ORTHOGONAL_ROTATIONS:
            return direction
    return None


def rotated_text_plan(key, text, group, fonts, occupied):
    direction = native_direction(group)
    if direction is None:
        raise NativeLayoutError(f'{key}: строка содержит неподдерживаемые углы поворота.')
    dx, dy = direction
    matrix = fitz.Matrix(dx, -dy, dy, dx, 0, 0)
    inverse = ~matrix
    straight = [replace(char, box=char.box * matrix, origin=tuple(fitz.Point(char.origin) * matrix)) for char in group]
    band = bounds(char.box for char in straight)
    if max(char.origin[1] for char in straight) - min(char.origin[1] for char in straight) > .25:
        raise NativeLayoutError(f'{key}: повёрнутый блок содержит несколько строк.')
    midpoint = (band.tl + band.br) / 2
    room = fitz.Rect(band)
    for obstacle in occupied:
        obstacle = obstacle * matrix
        if not obstacle.intersects(band):
            continue
        if obstacle.y0 >= midpoint.y:
            room.y1 = min(room.y1, obstacle.y0 - .1)
        elif obstacle.y1 <= midpoint.y:
            room.y0 = max(room.y0, obstacle.y1 + .1)
        elif obstacle.x0 >= midpoint.x:
            room.x1 = min(room.x1, obstacle.x0 - .1)
        elif obstacle.x1 <= midpoint.x:
            room.x0 = max(room.x0, obstacle.x1 + .1)
    text = normalize(text)
    name, size, color, rows = fit_text(key, text, band, straight, room, fonts, centered=True, single_line=True)
    (line, baseline, rect, _), = rows
    origin = fitz.Point(rect.x0, baseline) * inverse
    placed = rect * inverse
    if any(placed.intersects(box) for box in occupied):
        raise NativeLayoutError(f'{key}: повёрнутая подпись пересекает соседний текст.')
    return {'font': name, 'size': size, 'color': color, 'box': placed, 'text': text, 'badge': None,
            'rows': [(line, baseline, placed, None)], 'origin': origin, 'rotation': ORTHOGONAL_ROTATIONS[direction]}


def rows_overlap(first, first_font, first_size, second, other):
    """Font metrics can overlap at the PDF's original line spacing."""
    text, baseline, box, native = first
    prior_text, prior_baseline, prior_box, prior_native = second
    if not box.intersects(prior_box):
        return False
    if native or prior_native or any(key in other for key in ('rotation', 'caption_parts', 'styled_rows')):
        return True
    overlap = box & prior_box
    room = (box | prior_box) + (-2, -2, 2, 2)
    crop = overlap - (room.x0, room.y0, room.x0, room.y0)
    images = []
    with fitz.open() as doc:
        for wording, y, x, font, size in ((text, baseline, box.x0, first_font, first_size),
                                          (prior_text, prior_baseline, prior_box.x0, other['font'], other['size'])):
            page = doc.new_page(width=room.width, height=room.height)
            page.insert_font(fontname='NativeTest', fontfile=str(FONT_FILES[font]))
            page.insert_text((x - room.x0, y - room.y0), wording, fontname='NativeTest', fontsize=size)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=crop, colorspace=fitz.csGRAY)
            images.append(Image.frombytes('L', (pixmap.width, pixmap.height), pixmap.samples).point(
                lambda sample: 255 if sample < 224 else 0))
    return ImageChops.multiply(*images).getbbox() is not None


def mixed_cell_lines(text, chars, room, fonts, accept_rows):
    """Keep the baselines and separate font sizes of a mixed-style table cell."""
    lines = defaultdict(list)
    for char in chars:
        lines[round(char.origin[1], 2)].append(char)
    wording = text.splitlines()
    bases = [min(group, key=lambda char: char.origin[0]) for _, group in sorted(lines.items())]
    if (len(bases) != len(wording) or len({(round(c.size, 2), c.bold) for c in bases}) < 2
            or any(not line.strip() for line in wording)
            or any(len({(round(c.size, 2), c.bold, c.color) for c in group}) != 1 for group in lines.values())):
        return []
    result = []
    for base, line in zip(bases, wording):
        name = 'PTBold' if base.bold else 'PT'
        font = fonts[name]
        if any(not font.has_glyph(ord(c)) for c in line if not c.isspace()):
            return []
        x, y = base.origin
        for scale in (1, .95, .90, MIN_FONT_SCALE):
            size = max(min(6.8, base.size), base.size * scale)
            rect = fitz.Rect(x, y - size * font.ascender, x + font.text_length(line, fontsize=size),
                             y - size * font.descender)
            row = (line, y, rect, None)
            if (room.contains(rect) and accept_rows([row], name, size)
                    and not any(rows_overlap(row, name, size, prior['rows'][0], prior) for prior in result)):
                result.append({'font': name, 'size': size, 'color': _rgb(base.color), 'rows': [row]})
                break
        else:
            return []
    return result


def ruled_cell_around(box, drawings):
    """Recover a cell whose thin filled rules were missed by table detection."""
    rules = [(row['rect'], row.get('fill')) for row in drawings
             if row.get('fill') and len(row['items']) == 1 and row['items'][0][0] == 're']
    vertical = [(rect, ink) for rect, ink in rules if 0 < rect.width <= .8 and rect.height >= box.height
                and rect.y0 <= box.y0 and rect.y1 >= box.y1]
    left = max(((rect, ink) for rect, ink in vertical if rect.x1 <= box.x0),
               key=lambda item: item[0].x1, default=None)
    right = min(((rect, ink) for rect, ink in vertical if rect.x0 >= box.x1),
                key=lambda item: item[0].x0, default=None)
    if not left or not right or left[1] != right[1]:
        return None
    x0, x1 = left[0].x1, right[0].x0
    horizontal = [rect for rect, ink in rules if ink == left[1] and 0 < rect.height <= .8
                  and abs(rect.x0 - x0) <= .8 and abs(rect.x1 - x1) <= .8]
    top = max((rect.y1 for rect in horizontal if rect.y1 <= box.y0), default=None)
    bottom = min((rect.y0 for rect in horizontal if rect.y0 >= box.y1), default=None)
    if top is None or bottom is None:
        return None
    if any(max(abs(rect.y0 - top), abs(rect.y1 - bottom)) > 3 for rect, _ in (left, right)):
        return None
    return fitz.Rect(x0, top, x1, bottom)


def neighboring_stroked_cells(fragment, chars, drawings):
    lines = fragment.get('source_lines', ())
    if len(lines) < 2:
        return []
    left = [char for char in chars if locate(char, fitz.Rect(lines[0]['box']))]
    right = [char for char in chars if char not in left]
    left_text = re.sub(r'\s+', '', lines[0]['text'])
    if (not left or not right or ''.join(char.text for char in left) != left_text
            or max(char.box.x1 for char in left) >= min(char.box.x0 for char in right)):
        return []
    x_left, x_right = min(c.box.x0 for c in left), max(c.box.x1 for c in right)
    between_left, between_right = max(c.box.x1 for c in left), min(c.box.x0 for c in right)
    baselines = [char.origin[1] for char in chars]
    rules = [row['rect'] for row in drawings if row['type'] == 's' and 0 < row['width'] <= 1
             and len(row['items']) == 1 and row['items'][0][0] == 'l'
             and row['rect'].width < .05 and row['rect'].y0 < min(baselines)
             and row['rect'].y1 > max(baselines)]
    separators = [row for row in rules if between_left < row.x0 < between_right]
    if len(separators) != 1:
        return []
    separator = separators[0]
    sides = [row for row in rules if abs(row.y0 - separator.y0) < .5 and abs(row.y1 - separator.y1) < .5]
    before = max((row.x0 for row in sides if row.x0 <= x_left), default=None)
    after = min((row.x0 for row in sides if row.x0 >= x_right), default=None)
    if before is None or after is None:
        return []
    return [(left, fitz.Rect(before + 1, separator.y0 + .6, separator.x0 - 1, separator.y1 - .6)),
            (right, fitz.Rect(separator.x0 + 1, separator.y0 + .6, after - 1, separator.y1 - .6))]


def fit_cell_label(key, text, box, chars, cell, fonts):
    try:
        return fit_text(key, text, box, chars, cell, fonts, centered=True, minimum_points=0)
    except NativeLayoutError:
        if not re.fullmatch(r'[А-ЯЁ]{8,}', text):
            raise
        # Allow a two-line signal word at a consonant boundary only. Both
        # sides must contain a vowel and the exact label stays in the inventory.
        consonants = set('БВГДЖЗКЛМНПРСТФХЦЧШЩ')
        vowels = set('АЕЁИОУЫЭЮЯ')
        font = fonts['PTBold' if chars[0].bold else 'PT']
        splits = [i for i in range(3, len(text)-2)
                  if text[i-1] in consonants and text[i] in consonants
                  and vowels.intersection(text[:i]) and vowels.intersection(text[i:])]
        for i in sorted(splits, key=lambda n: max(font.text_length(text[:n] + '-'), font.text_length(text[n:]))):
            try:
                return fit_text(key, text[:i] + '-\n' + text[i:], box, chars, cell, fonts,
                                centered=True, minimum_points=0)
            except NativeLayoutError:
                continue
        raise


def fit_numbered_items(key, original, translation, chars, room, fonts, accept_rows):
    from .logical_text import numbered_ranges
    original_items, target_items = numbered_ranges(original), numbered_ranges(translation)
    paragraphs = not original_items and not target_items
    if paragraphs:
        original_items = [('', text.strip()) for text in re.split(r'\n[ \t]*\n', original)]
        target_items = [('', text.strip()) for text in re.split(r'\n[ \t]*\n', translation)]
        if len(original_items) != 2 or len(target_items) != 2 or not all(text for _, text in original_items+target_items):
            return None
    if not original_items or [marker for marker, _ in original_items] != [marker for marker, _ in target_items]:
        return None
    offset, runs, markers = 0, [], []
    for token, body in original_items:
        wanted = re.sub(r'\s+', '', token + body)
        group = chars[offset:offset + len(wanted)]
        if ''.join(char.text for char in group) != wanted:
            return None
        lead = group[:len(token)]
        writing = group[len(token):]
        if lead and (lead[-1].box.x1 > writing[0].origin[0] - 3 or
                     abs(lead[0].origin[1] - writing[0].origin[1]) > .2):
            return None
        offset += len(group)
        markers.extend(lead)
        runs.append(writing)
    if offset != len(chars):
        return None
    if paragraphs and ((runs[0][0].size, runs[0][0].bold) == (runs[1][0].size, runs[1][0].bold) or
                       runs[0][-1].origin[1] >= runs[1][0].origin[1]):
        return None
    parts = []
    for i, (run, (_, text)) in enumerate(zip(runs, target_items)):
        box = bounds(char.box for char in run)
        end = runs[i+1][0].origin[1]-run[0].size*.72 if i+1 < len(runs) else room.y1
        lane = fitz.Rect(run[0].origin[0], max(box.y0-.3, room.y0), room.x1, min(room.y1,end))
        try:
            name, size, color, rows = fit_text(key, text, box, run, lane, fonts, minimum_points=0,
                                              accept_rows=accept_rows)
        except NativeLayoutError:
            tight = fit_tight_source_lines(key, text, run, lane, fonts, accept_rows, minimum_points=0)
            if tight is None:
                return None
            name, size, color, rows = tight
        parts.extend({'font': name, 'size': size, 'color': color, 'rows': [row]} for row in rows)
    boxes = [row['rows'][0][2] for row in parts]
    if any(box.intersects(marker.box) for box in boxes for marker in markers):
        return None
    return parts, markers


def heading_bands(page, drawings):
    return [shape['rect'] for shape in drawings if shape.get('fill') and shape.get('fill_opacity') == 1
            and max(shape['fill']) < .97 and len(shape['items']) == 1 and shape['items'][0][0] == 're'
            and 6 <= shape['rect'].height <= 28 and shape['rect'].width >= .45*page.rect.width]


def decorated_source_parts(chars, bands):
    from itertools import groupby

    rows = [list(line) for _, line in groupby(chars, key=lambda char: round(char.origin[1], 2))]
    parts = []
    previous = None
    for row in rows:
        base = row[0]
        word = ''.join(char.text for char in row)
        band = next((rect for rect in bands if rect.x0 <= base.origin[0] <= rect.x0 + 24
                     and rect.y0 < base.origin[1] < rect.y1 and row[-1].box.x1 <= rect.x1), None)
        mark = re.match(r'^(\d{1,2}\.)(?=\D)|^(•)', word)
        token = next((value for value in mark.groups() if value), '') if mark else ''
        marked = row[:len(token)]
        body = row[len(token):]
        if not body or (token != '•' and marked and body[0].origin[0] - marked[-1].box.x1 < 3):
            token, marked, body = '', [], row
        is_title = not token and len(row) <= 68 and all(char.bold for char in row) and word.endswith(':')
        if (previous is None or band is not None or token or is_title or parts[-1]['heading']
                or base.origin[1] - previous[0].origin[1] >= 1.65 * base.size
                or (parts[-1]['marker'] == '•' and word[0].isupper() and previous[-1].text in '.?!')):
            parts.append({'glyphs': body.copy(), 'marker': token, 'marked': marked, 'band': band,
                          'heading': band is not None or is_title})
        else:
            parts[-1]['glyphs'].extend(body)
        previous = row
    return parts


def fit_decorated_parts(key, char_groups, text, page, fonts, drawings, obstacles, earlier):
    from .logical_text import layout_target_parts

    target = layout_target_parts(text)
    if [part['marker'] for part in char_groups] != [marker for marker, _ in target]:
        raise NativeLayoutError(f'{key}: русский текст не помещается без однозначной привязки заголовков и пунктов.')
    placed = []
    retained = []
    decorations = []
    bands = heading_bands(page, drawings)
    for index, (part, (_, wording)) in enumerate(zip(char_groups, target)):
        chars = part['glyphs']
        base = chars[0]
        original = bounds(char.box for char in chars)
        band = part['band']
        top, bottom = base.origin[1] - base.size * 1.12, chars[-1].origin[1] + base.size * .42
        right = page.rect.x1 - 14
        if band is not None:
            top, bottom, right = band.y0 + .5, band.y1 - .5, band.x1 - 2
        else:
            if index + 1 < len(char_groups):
                next_part = char_groups[index + 1]
                next_base = next_part['glyphs'][0]
                next_top = (next_part['band'].y0 if next_part['band'] is not None else
                            next_base.origin[1] - next_base.size * .64)
                bottom = min(bottom + base.size * .55, next_top - .25)
            for other in bands:
                if other.y1 <= base.origin[1]:
                    top = max(top, other.y1 + .3)
                elif other.y0 >= chars[-1].origin[1]:
                    bottom = min(bottom, other.y0 - .3)
            for art in obstacles:
                if art.y1 > top and art.y0 < bottom and art.x0 >= original.x1 - .25:
                    right = min(right, art.x0 - .6)
        room = fitz.Rect(base.origin[0], top, right, bottom)
        name = 'PTBold' if all(char.bold for char in chars) else 'PT'
        font = fonts[name]
        if not wording or any(not font.has_glyph(ord(char)) for char in wording if not char.isspace()):
            raise NativeLayoutError(f'{key}: недопустимый глиф в связанном фрагменте.')
        for factor in (1, .95, .90, MIN_FONT_SCALE):
            size = base.size * factor
            def measure(line):
                return font.text_length(line, fontsize=size)
            try:
                lines = text_lines(wording, measure, room.width - .4, key)
            except ValueError:
                continue
            if band is not None and len(lines) != 1:
                continue
            rows = []
            for line_index, line in enumerate(lines):
                ink = measured_line_ink(line, name, size, measure(line))
                if ink is None:
                    break
                baseline = base.origin[1] + line_index * size * 1.15
                area = ink + (room.x0, baseline, room.x0, baseline)
                if not room.contains(area):
                    shift = max(room.y0-area.y0, min(0, room.y1-area.y1))
                    if abs(shift) > size * .2:
                        break
                    baseline += shift
                    area += (0, shift, 0, shift)
                row = (line, baseline, area, None)
                if (not room.contains(area) or any(area.intersects(other) for other in obstacles)
                        or any(rows_overlap(row, name, size, previous['rows'][0], previous) for previous in placed)
                        or any(area.intersects(previous[2]) for previous in rows)
                        or not earlier([row], name, size)):
                    break
                rows.append(row)
            else:
                placed.extend({'font': name, 'size': size, 'color': _rgb(base.color), 'rows': [row]} for row in rows)
                retained.extend(part['marked'])
                decorations.append({'role': 'band_heading' if band is not None else 'heading' if part['heading'] else
                                    'list_item' if part['marker'] else 'body', 'source_box': list(original),
                                    'band': list(band) if band is not None else None,
                                    'marker': part['marker'], 'box': list(bounds(row[2] for row in rows))})
                break
        else:
            raise NativeLayoutError(f'{key}: русский текст не помещается в связанный блок ({index + 1}).')
    return placed, retained, decorations


def fit_connector_lines(key, text, chars, page, fonts, protected, *, source_boxes=()):
    if source_boxes:
        rows = [[char for char in chars if locate(char, box)] for box in source_boxes]
        if not all(rows) or Counter(char.key for row in rows for char in row) != Counter(char.key for char in chars):
            return None
    else:
        by_baseline = defaultdict(list)
        for char in chars:
            by_baseline[round(char.origin[1], 2)].append(char)
        rows = list(by_baseline.values())
    target_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) != len(target_lines) or len(target_lines) < 2:
        return None
    parts = []
    for row, text in zip(rows, target_lines):
        begin = row[0]
        name = 'PTBold' if begin.bold else 'PT'
        font = fonts[name]
        x, y = begin.origin
        allowed = bounds(char.box for char in row) + (-.3, -.35, begin.size * 1.6, .35)
        for factor in (1, .95, .90, MIN_FONT_SCALE):
            size = begin.size * factor
            ink = measured_line_ink(text, name, size, font.text_length(text, fontsize=size))
            if ink is None:
                continue
            placed = ink + (x, y, x, y)
            if (page.rect.contains(placed) and allowed.contains(placed)
                    and not any(placed.intersects(box) for box in protected)
                    and not any(placed.intersects(part['rows'][0][2]) for part in parts)):
                parts.append({'font': name, 'size': size, 'color': _rgb(begin.color),
                              'rows': [(text, y, placed, None)]})
                break
        else:
            raise NativeLayoutError(f'{key}: русский текст не помещается на исходных линиях схемы.')
    return parts


def fit_inline_artwork(key, text, chars, page, fonts, protected, earlier):
    from itertools import groupby

    marker = warning_marker(chars)
    if marker is not None:
        prefix = re.match(r'^\s*' + re.escape(marker.text) + r'\s+', text)
        if not prefix:
            return None
        text, chars = text[prefix.end():], chars[1:]
    groups = [list(row) for _, row in groupby(chars, key=lambda char: round(char.origin[1], 2))]
    if not 1 <= len(groups) <= 4 or any(not c.horizontal for c in chars):
        return None
    origin = chars[0]
    shapes = [*page.cluster_drawings(), *(fitz.Rect(row['bbox']) for row in page.get_image_info())]
    runs = [[]]
    anchors = []
    right = max(char.box.x1 for char in chars)
    for row in groups:
        x, y = row[0].origin
        for before, after in zip(row, row[1:]):
            if after.origin[0]-before.box.x1 < origin.size * .72:
                continue
            plugs = [rect for rect in shapes if before.box.x1 - .3 <= rect.x0 < rect.x1 <= after.origin[0] + .3
                     and 2 <= rect.height <= origin.size * 1.4 and 3 <= rect.width <= origin.size * 3
                     and y - origin.size * 1.15 <= rect.y0 < y <= rect.y1 + 1.8]
            if len(plugs) != 1:
                continue
            anchor = plugs[0]
            runs[-1].append((x, anchor.x0 - 1.2, y))
            anchors.append(anchor)
            runs.append([])
            x = max(anchor.x1 + 1.2, after.origin[0] - .8)
        runs[-1].append((x, right, y))
    if not anchors:
        return None
    target = [item.strip() for item in re.split(r'(?=\([^()]{2,30}\))', normalize(text)) if item.strip()]
    if len(target) != len(runs):
        raise NativeLayoutError(f'{key}: русский текст не помещается без привязки пояснений к пиктограммам.')
    name = 'PTBold' if all(char.bold for char in chars) else 'PT'
    font = fonts[name]
    local_art = [rect for rect in shapes if rect in anchors or rect.width <= 40 and rect.height <= 28]
    for factor in (1, .95, .90, MIN_FONT_SCALE):
        size = origin.size * factor
        parts = []
        for wording, slots in zip(target, runs):
            words = wording.split()
            for x, end, y in slots:
                count = 0
                for index in range(1, len(words) + 1):
                    if font.text_length(' '.join(words[:index]), fontsize=size) > end-x-.3:
                        break
                    count = index
                if not count:
                    continue
                line = ' '.join(words[:count])
                ink = measured_line_ink(line, name, size, font.text_length(line, fontsize=size))
                if ink is None:
                    break
                rect = ink + (x, y, x, y)
                row = (line, y, rect, None)
                if (any(rect.intersects(obstacle) for obstacle in [*local_art, *protected])
                        or not earlier([row], name, size)):
                    break
                parts.append({'font': name, 'size': size, 'color': _rgb(origin.color), 'rows': [row]})
                words = words[count:]
                if not words:
                    break
            if words:
                break
        else:
            return parts, marker, anchors
    raise NativeLayoutError(f'{key}: русский текст не помещается между исходными пиктограммами.')


def symbol_text(glyph):
    if glyph.font.startswith('RolandOwnersManual') and glyph.text == 'ň':
        return '♪'
    if glyph.font.startswith('Wingdings') and glyph.text == 'ü':
        return '✓'
    return glyph.text


def source_symbols(page, group, text, *, replace_circle=False):
    icons = [c for c in group if (c.font.startswith('RolandOwnersManual') and c.text in ('Ġ', 'ň'))
             or c.text == '〇' or symbol_text(c) == '✓' and c.text == 'ü']
    result = {}
    for c in icons:
        wording = symbol_text(c)
        if text.count(wording) != sum(symbol_text(icon) == wording for icon in icons):
            raise NativeLayoutError('Нет однозначного соответствия исходной пиктограммы.')
        if replace_circle and wording == '〇':
            circle = fitz.Font('cjk')
            entry = (('NativeCircle', wording, None), circle.text_length(wording, fontsize=1),
                     -circle.ascender, -circle.descender)
        else:
            mapping = _cid(page, c.font, c.text)
            if mapping is None:
                raise NativeLayoutError('Нет однозначного соответствия исходной пиктограммы.')
            entry = ((c.font, c.text, mapping[1]), c.box.width / c.size,
                     (c.box.y0 - c.origin[1]) / c.size, (c.box.y1 - c.origin[1]) / c.size)
        if wording in result and (result[wording][0] != entry[0] or any(
                abs(a-b) > .05 for a, b in zip(entry[1:], result[wording][1:]))):
            raise NativeLayoutError('У исходной пиктограммы несколько начертаний.')
        result[wording] = entry
    return result


def paragraph_members(entries, source, eligible):
    """Join only explicit splits of a continuous, left-aligned source paragraph."""
    parents = defaultdict(list)
    for key, group in eligible.items():
        row = entries[key]
        lines = row.get('source_line_range')
        if row.get('parent_id') and lines and lines[0] == lines[1] and source[key]:
            parents[row['parent_id'], group].append((lines[0], key))
    for parts in parents.values():
        run = []
        for line, key in sorted(parts):
            chars = source[key]
            b = chars[0]
            single_line = all(abs(c.origin[1] - b.origin[1]) < .25 for c in chars)
            if run:
                prior = source[run[-1][1]]
                a = prior[0]
                if not (line == run[-1][0] + 1 and abs(a.origin[0] - b.origin[0]) < .5
                        and .9 * a.size <= b.origin[1] - a.origin[1] <= 1.55 * a.size
                        and (a.size, a.font, a.color) == (b.size, b.font, b.color)
                        and single_line):
                    if len(run) > 1:
                        yield [k for _, k in run]
                    run = []
            if single_line:
                run.append((line, key))
        if len(run) > 1:
            yield [k for _, k in run]


def warning_marker(chars):
    if len(chars) < 2:
        return None
    mark, body = chars[:2]
    is_list_glyph = (mark.text == '•' or mark.text == '¹' and mark.font.startswith('RolandOwnersManual')
                     or mark.font.startswith('Wingdings') and not body.font.startswith('Wingdings'))
    if is_list_glyph and (
            abs(mark.origin[1] - body.origin[1]) < .25
            and 0 < body.origin[0] - mark.origin[0] <= 2 * body.size
            and mark.box.x1 <= body.origin[0] + .12):
        return mark
    return None


def warning_members(source, eligible):
    """Recognize hanging continuations of marked items within a warning group."""
    groups = defaultdict(list)
    for key, group in eligible.items():
        if source[key]:
            groups[group].append(key)
    for keys in groups.values():
        run, base, previous = [], None, None
        for key in sorted(keys, key=lambda key: (source[key][0].origin[1], source[key][0].origin[0])):
            chars = source[key]
            mark = warning_marker(chars)
            first = chars[1] if mark else chars[0]
            single_line = all(abs(c.origin[1] - first.origin[1]) < .25 for c in chars)
            if (run and not mark and single_line and abs(first.origin[0] - base.origin[0]) < .5
                    and .9 * base.size <= first.origin[1] - previous.origin[1] <= 1.55 * base.size
                    and all((c.size, c.font, c.color) == (base.size, base.font, base.color) for c in chars)):
                run.append(key)
                previous = first
                continue
            if len(run) > 1:
                yield run
            run = [key] if mark and single_line else []
            base = previous = first
        if len(run) > 1:
            yield run


def conjunction_continuations(entries, source, available):
    single_lines = {key: group[0] for key in available if entries[key].get('logical_unit')
                    and not entries[key].get('artwork_ids') and not entries[key].get('cell_box')
                    and (group := source[key]) and len({round(char.origin[1], 2) for char in group}) == 1}
    claimed = set()
    for key, line in sorted(single_lines.items(), key=lambda item: item[1].origin[1]):
        value = entries[key]['text'].rstrip()
        if key in claimed or len(value) < 30 or not re.search(r'(?:\b(?:and|or|and/or)|,)\s*$', value):
            continue
        matches = [ident for ident, other in single_lines.items() if ident not in claimed
                   and abs(line.origin[0] - other.origin[0]) <= .35
                   and .9 * line.size <= other.origin[1] - line.origin[1] <= 1.4 * line.size
                   and (line.font, line.color, line.size) == (other.font, other.color, other.size)
                   and re.match(r'[a-z]|[A-Z]{2,}\b', entries[ident]['text'].lstrip())]
        if len(matches) == 1:
            sibling = matches[0]
            claimed.update((key, sibling))
            yield key, sibling


def paragraph_boxes(pieces, rows, measure):
    """Map the rewrapped text back to the original fragment IDs, not whole lines."""
    starts = []
    index = 0
    for key, text in pieces.items():
        starts.append((key, index, index + len(text)))
        index += len(text) + 1
    rects = defaultdict(list)
    index = 0
    for line, _, rect, _ in rows:
        for key, start, end in starts:
            left, right = max(0, start - index), min(len(line), end - index)
            if left < right:
                rects[key].append(fitz.Rect(rect.x0 + measure(line[:left]), rect.y0,
                                            rect.x0 + measure(line[:right]), rect.y1))
        index += len(line) + 1
    return dict(rects)


def link_span(key, text, group, records, reference):
    """Map one source destination to the corresponding wording, not the entire paragraph."""
    anchors = [anchor for anchor, _ in records]
    targets = [dest for _, dest in records]
    if any(dest != targets[0] for dest in targets):
        raise NativeLayoutError(f'{key}: несколько целей в одном переводимом фрагменте.')
    active = [c for c in group if any((c.box.tl + c.box.br) / 2 in a for a in anchors)]
    if len(active) == len(group):
        return 0, len(text), active[0].color
    if targets[0]['kind'] == fitz.LINK_URI:
        uri = targets[0]['uri']
        printed = ''.join(char.text for char in active).rstrip('.,;')
        target = urlsplit(uri)
        if target.scheme in ('http', 'https') and target.hostname and not target.query and not target.fragment:
            path = target.path.rstrip('/')
            permitted = {target.netloc + path, target.netloc.removeprefix('www.') + path}
            literals = [uri, printed] if printed in permitted else [uri]
        else:
            literals = [uri]
        pattern = re.compile(r'(?<![\w./-])(?:' + '|'.join(map(re.escape, literals)) + r')(?![\w/-])')
    elif reference:
        page = rf'\(стр\. {reference[1]}\)'
        # A quoted section title plus its page reference, or an explicit page reference alone.
        quoted_page = rf'«[^«»]+»\s+(?:на\s+)?(?:стр\.|странице|страницу)\s*{reference[1]}\b'
        pattern = re.compile(rf'«[^«»]+» {page}|{quoted_page}|{page}', re.IGNORECASE)
        if not pattern.search(text) and ''.join(char.text for char in active).count('>') == 1:
            path = re.search(r'(?i)\b(?:в разделе|в подразделе)\s+([^,.;<>]+\s*>\s*[^,.;<>]+)(?=[,.;])', text)
            if path:
                return *path.span(1), active[0].color
    else:
        raise NativeLayoutError(f'{key}: нет проверяемой привязки ссылки.')
    matches = list(pattern.finditer(text))
    if not active or len(matches) != 1:
        raise NativeLayoutError(f'{key}: не найдена однозначная область ссылки в переводе.')
    return *matches[0].span(), active[0].color


TOC_ENTRY = re.compile(r'(\d+(?:\.\d+)*\.)\s*(.+?)\.{4,}\s*(\d+)\s*(?=\n|$)')


def toc_entries(text):
    entries = TOC_ENTRY.findall(text)
    return entries if entries and not TOC_ENTRY.sub('', text).strip() else []


def fit_plain_toc(key, original, translation, chars, fonts, accept_rows):
    leader = r'(-{8,})(\d{1,3}(?:-\d{1,3})?)'
    pattern = re.compile(r'^' + leader + r'\n([^\n]+)$|^([^\n-][^\n]*?)' + leader + r'$', re.M)

    def entries(text):
        if pattern.sub('', text).strip():
            return []
        return [(a or b, first or last) for _, first, a, b, _, last in pattern.findall(text)]

    before, after = entries(original), entries(translation)
    if not before or [number for _, number in before] != [number for _, number in after]:
        return None
    baselines = defaultdict(list)
    for char in chars:
        baselines[round(char.origin[1], 2)].append(char)
    if len(before) != len(baselines):
        return None
    parts = []
    for (y, line), (title, number) in zip(sorted(baselines.items()), after):
        line.sort(key=lambda c: c.origin[0])
        printed = re.search(leader + r'$', ''.join(c.text for c in line))
        if printed is None or printed[2] != number:
            return None
        base = line[0]
        left, right = base.origin[0], line[-1].box.x1
        name = 'PTBold' if base.bold else 'PT'
        font = fonts[name]
        for factor in (1, .95, .90, MIN_FONT_SCALE):
            size = base.size * factor
            width = lambda value: font.text_length(value, fontsize=size)
            count = int((right - left - width(title + number)) / width('-'))
            if count < 4:
                continue
            wording = title + '-' * count + number
            ink = measured_line_ink(wording, name, size, width(wording))
            if ink is not None:
                row = (wording, y, ink + (left, y, left, y), None)
                if accept_rows([row], name, size):
                    parts.append({'font': name, 'size': size, 'color': _rgb(base.color), 'rows': [row]})
                    break
        else:
            raise NativeLayoutError(f'{key}: строка оглавления не помещается в исходную область.')
    return parts


def layout_linked_toc(key, original, translation, chars, records, fonts, accept_rows):
    before, after = toc_entries(original), toc_entries(translation)
    lines = defaultdict(list)
    for char in chars:
        lines[round(char.origin[1], 2)].append(char)
    if not before or len(before) != len(after) or len(before) != len(lines):
        raise NativeLayoutError(f'{key}: не совпали строки связанного оглавления.')
    planned = []
    for ((section, _, number), (new_section, title, old_number), (y, line)) in zip(before, after, sorted(lines.items())):
        if (section, number) != (new_section, old_number) or not ''.join(c.text for c in line).endswith(number):
            raise NativeLayoutError(f'{key}: изменился номер раздела или исходной цели оглавления.')
        options = {record.get('page_label', record['page'] + 1) for anchor, record in records if record['kind'] == fitz.LINK_GOTO
                   and record.get('source_page') == int(number) and anchor.y0 <= y <= anchor.y1}
        if len(options) != 1:
            raise NativeLayoutError(f'{key}: строка оглавления не совпадает с исходной целью.')
        number = str(options.pop())
        base = line[0]
        name = 'PTBold' if base.bold else 'PT'
        font = fonts[name]
        left, right = base.origin[0], line[-1].box.x1
        wording = f'{section} {title.strip()}'
        for scale in (1, .95, .90, MIN_FONT_SCALE):
            size = base.size * scale
            width = lambda value: font.text_length(value, fontsize=size)
            count = int((right - left - width(wording + number)) / width('.'))
            if count >= 4:
                text = wording + '.' * count + number
                row = (text, y, fitz.Rect(left, y - size * font.ascender, left + width(text),
                                         y - size * font.descender), None)
                if accept_rows([row], name, size):
                    planned.append({'font': name, 'size': size, 'color': _rgb(base.color), 'rows': [row]})
                    break
        else:
            raise NativeLayoutError(f'{key}: строка оглавления не помещается в исходную область.')
    return planned


def linked_rows(rows, font, size, span):
    """Recolour the active wording and return one exact click rectangle per wrapped line."""
    start, stop, ink = span
    index = 0
    last_baseline = None
    drawing = []
    boxes = {}
    for text, baseline, rect, icon in rows:
        if last_baseline is not None and last_baseline != baseline:
            index += 1  # The wrapper replaces one normalized space with a line break.
        last_baseline = baseline
        left, right = max(0, start - index), min(len(text), stop - index)
        index += len(text)
        if left >= right:
            drawing.append((text, baseline, rect, icon, None))
            continue
        if icon:
            drawing.append((text, baseline, rect, icon, _rgb(ink)))
            click = rect
        else:
            ends = (0, left, right, len(text))
            xs = [rect.x0 + font.text_length(text[:end], fontsize=size) for end in ends]
            for i, (a, b) in enumerate(zip(ends, ends[1:])):
                if a < b:
                    drawing.append((text[a:b], baseline, fitz.Rect(xs[i], rect.y0, xs[i+1], rect.y1),
                                    None, _rgb(ink) if i == 1 else None))
            click = fitz.Rect(xs[1], rect.y0, xs[2], rect.y1)
        boxes[baseline] = boxes.get(baseline, fitz.Rect()) | click
    # Font metric rectangles can overlap at normal line spacing. Divide the
    # click areas at the midpoint between adjacent line centres, not baselines.
    clicks = list(boxes.values())
    for upper, lower in zip(clicks, clicks[1:]):
        if upper.y1 > lower.y0:
            upper.y1 = lower.y0 = (upper.y1 + lower.y0) / 2
    return drawing, clicks


def ruled_prose_edge(drawings, cell, size, *, inset=1):
    """A nearby aligned separator can establish a prose band's right edge."""
    rules = []
    for drawing in drawings:
        items = drawing['items']
        rect = drawing['rect']
        if (rect is not None and drawing['type'] == 's' and len(items) == 1
                and items[0][0] == 'l' and rect.height < .1
                and -1 <= cell.x0 - rect.x0 <= inset and rect.x1 >= cell.x1
                and 0 <= rect.y0 - cell.y1 <= 4 * size):
            rules.append((rect.y0, rect.x1))
    return min(rules)[1] if rules else None


def insert_native_page(destination, source):
    destination.insert_pdf(source.parent, from_page=source.number, to_page=source.number, links=False)
    page = destination[-1]
    if source.parent.xref_get_key(source.xref, 'Group')[0] != 'null':
        # insert_pdf omits the page-level transparency group. Graft its whole
        # object so indirect blending color spaces are copied as well.
        pdf = fitz.mupdf
        original = pdf.pdf_load_object(fitz._as_pdf_document(source.parent), source.xref)
        target_doc = fitz._as_pdf_document(destination)
        target = pdf.pdf_load_object(target_doc, page.xref)
        group = pdf.pdf_dict_gets(original, 'Group')
        pdf.pdf_dict_puts(target, 'Group', pdf.pdf_graft_object(target_doc, group))
    return page


def blank_image_margin(page, group, rect):
    """Test the rendered background, not the bounds of the graphic resource."""
    with fitz.open() as copy:
        row = insert_native_page(copy, page)
        removed = {c.key for c in group}
        unchanged = Counter(c.key for c in glyphs(page) if c.key not in removed)
        try:
            row = draw_page(row, {}, {'source': group}, unchanged)
        except NativeLayoutError:
            # An inconclusive scratch-page probe cannot justify wider placement.
            return False
        pixmap = row.get_pixmap(matrix=fitz.Matrix(3, 3), clip=rect, colorspace=fitz.csGRAY)
        return is_unicolor(pixmap) and pixmap.pixel(0, 0) == (255,)


def solid_heading_room(page, group, source_cell, x0, x1):
    """Measure a solid banner in the rendered page after removing just its heading."""
    clip = fitz.Rect(x0, source_cell.y0 - 2, x1, source_cell.y1 + 2) & page.rect
    if clip.width < 4 or clip.height < 4:
        return fitz.Rect()
    with fitz.open() as copy:
        scratch = insert_native_page(copy, page)
        removed = {char.key for char in group}
        remaining = Counter(char.key for char in glyphs(page) if char.key not in removed)
        try:
            scratch = draw_page(scratch, {}, {'heading': group}, remaining)
        except NativeLayoutError:
            return fitz.Rect()
        pix = scratch.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip, colorspace=fitz.csRGB)
    sample_x = min(3, pix.width - 1)
    sample_y = round(3 * (group[0].origin[1] - .35 * group[0].size)) - pix.y
    if not 0 <= sample_y < pix.height:
        return fitz.Rect()
    shade = pix.pixel(sample_x, sample_y)
    if min(shade) >= 224:
        return fitz.Rect()
    top, bottom = sample_y, sample_y
    while top > 0 and pix.pixel(sample_x, top - 1) == shade:
        top -= 1
    while bottom + 1 < pix.height and pix.pixel(sample_x, bottom + 1) == shade:
        bottom += 1
    right = sample_x
    for x in range(sample_x + 1, pix.width):
        if any(pix.pixel(x, y) != shade for y in range(top + 1, bottom)):
            break
        right = x
    return fitz.Rect(x0, (pix.y + top + 1) / 3, (pix.x + right) / 3, (pix.y + bottom) / 3)


def raster_note(page, key, fragment, text, note, fonts, *, occupied, links):
    number, literal, original_box, note_box = note
    anchor, room = fitz.Rect(original_box), fitz.Rect(note_box)
    if (not fragment.get('visual') or fragment['page'] != number or page.number + 1 != number
            or fragment['text'] != literal or tuple(fragment['box']) != original_box
            or not page.rect.contains(anchor) or not page.rect.contains(room)):
        raise NativeLayoutError(f'{key}: подтверждённая позиция не совпадает с исходной надписью.')
    guard = room + (-2, -2, 2, 2)
    if (not page.rect.contains(guard) or any(guard.intersects(box) for box in [*occupied, *links])
            or not is_unicolor(page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=guard))):
        raise NativeLayoutError(f'{key}: область пояснения пересекается с содержимым страницы.')
    baseline = room.y0 + 10
    style = Glyph('', room, (room.x0, baseline), 8.5, 0, False, True, '')
    caption = f'«{literal}» — {normalize(text)}'
    name, size, color, rows = fit_text(key, caption, room, [style], room, fonts)
    return {'font': name, 'size': size, 'color': color, 'rows': rows, 'text': caption,
            'box': bounds(rect for _, _, rect, _ in rows), 'badge': None, 'raster_anchor': anchor}


def page_plan(page, entries, translations, fonts, refs, *, headings=(), prose=None, warnings=(), page_links=(),
              raster_notes=None, caption_pairs=None, figure_labels=None, unreadable_circles=(), duplicates=None,
              raster_keys=()):
    chars = glyphs(page)
    anchors = {key: fitz.Rect(row['box']) for key, row in entries.items()}
    raster_notes = raster_notes or {}
    caption_pairs = caption_pairs or {}
    figure_labels = figure_labels or {}
    connector_diagrams = {fragment['connector_diagram'] for fragment in entries.values()
                          if fragment.get('connector_diagram')}
    source = {key: ([] if key in raster_notes or key in raster_keys else fragment_glyphs(chars, entries[key]))
              for key in translations}
    from .logical_text import normalize_source
    entries = dict(entries)
    for key in translations:
        fragment = entries[key]
        if members := fragment.get('logical_members'):
            source[key] = [char for ref in members for char in fragment_glyphs(chars, entries[ref])]
            anchors[key] = bounds(anchors[ref] for ref in members)
            entries[key] = {**fragment, 'text': fragment['logical_text'], 'box': list(anchors[key])}
    trailing = {}
    translations = dict(translations)
    for key, group in source.items():
        fragment = entries[key]
        if not fragment.get('logical_unit') or fragment.get('logical_members'):
            continue
        marker = re.search(r'\n[ \t]*(\d{1,2}\.)\s*$', fragment['text'])
        if not marker or not all(char.horizontal for char in group) or len(group) <= len(marker[1]):
            continue
        marker_chars = group[-len(marker[1]):]
        prior = group[:-len(marker[1])]
        a, b = prior[-1], marker_chars[0]
        next_body = any(other is not group and other and
                        abs(other[0].origin[1] - b.origin[1]) < .2 and
                        3 < other[0].origin[0] - marker_chars[-1].box.x1 <= 5 * b.size
                        for other in source.values())
        if (''.join(char.text for char in marker_chars) != marker[1] or
                not .3 * a.size <= b.origin[1] - a.origin[1] <= 3 * max(a.size, b.size) or not next_body):
            continue
        suffix = re.search(r'\n[ \t]*' + re.escape(marker[1]) + r'\s*$', translations[key])
        if not suffix:
            continue
        trailing[key] = (marker[1], bounds(char.box for char in marker_chars), [char.key for char in marker_chars])
        entries[key] = {**fragment, 'text': fragment['text'][:marker.start()].rstrip()}
        source[key] = prior
        anchors[key] = bounds(char.box for char in prior)
        translations[key] = translations[key][:suffix.start()].strip()
    deleted = {}
    for key, fragment in (duplicates or {}).items():
        group = fragment_glyphs(chars, fragment)
        if (fragment.get('visual') or not group or not all(c.horizontal for c in group)
                or re.sub(r'\s+', '', fragment['text']) != ''.join(c.text for c in group)
                or any(anchor.intersects(c.box) for _, anchor, _ in page_links for c in group)):
            raise NativeLayoutError(f'{key}: нельзя исключить дубль без риска для исходного текста или ссылок.')
        deleted[key] = group
    # Some PDFs paint several glyphs at the same origin (for example index
    # leaders). They belong to one fragment unless another block claims them.
    ownership = Counter(key for group in [*source.values(), *deleted.values()] for key in {c.key for c in group})
    if any(n > 1 for n in ownership.values()):
        raise NativeLayoutError(f'Стр. {page.number + 1}: пересекаются границы заменяемых надписей.')
    paragraphs = {}
    links_by_id = defaultdict(list)
    for key, anchor, target in page_links:
        if key in translations:
            links_by_id[key].append((anchor, target))
        elif any(anchor.intersects(rect) for ident, rect in anchors.items()
                 if ident in translations and ident not in raster_keys):
            raise NativeLayoutError(f'Стр. {page.number + 1}: ссылка пересекает несколько фрагментов перевода.')
    entries = dict(entries)
    translations = dict(translations)
    eligible = {key: group for key, group in {**figure_labels, **(prose or {})}.items()
                if key in translations and key not in refs and not entries[key].get('visual')
                and not any(anchor.intersects(anchors[key]) for _, anchor, _ in page_links)
                and all(c.horizontal and c.text not in ('Ġ', 'ň', '〇') for c in source[key])
                and re.sub(r'\s+', '', entries[key]['text']) == ''.join(c.text for c in source[key])
                and len(translations[key].splitlines()) == 1 and translations[key].strip()}
    warning_prose = {key: group for key, group in eligible.items() if key in warnings}
    runs = list(warning_members(source, warning_prose))
    claimed = {key for run in runs for key in run}
    runs.extend(paragraph_members(entries, source, {key: group for key, group in eligible.items()
                                                   if key not in claimed and not (
                                                       key in warning_prose and warning_marker(source[key]))}))
    claimed.update(key for run in runs for key in run)
    runs.extend(conjunction_continuations(entries, source, eligible.keys() - claimed))
    for first, *rest in runs:
        keys = [first, *rest]
        if first in figure_labels and not all(
                not entries[a]['text'].rstrip().endswith(('.', '?', '!', ':'))
                and entries[b]['text'].lstrip()[:1].islower() for a, b in zip(keys, rest)):
            # A figure can have independent captions split from one extraction block.
            continue
        paragraphs[first] = {key: normalize(translations[key]) for key in keys}
        entries[first] = {**entries[first], 'text': ' '.join(entries[key]['text'] for key in keys)}
        anchors[first] = bounds(anchors[key] for key in keys)
        translations[first] = ' '.join(paragraphs[first].values())
        for key in rest:
            source[first].extend(source.pop(key))
            del translations[key]
    native = {key: bounds(c.box for c in group) or anchors[key] for key, group in source.items()}
    untouched = [c.box for c in chars if c.key not in ownership]
    # Figure footprints and native graphics stay where they were. Treat graphic edges as fences,
    # but not coloured fills which already contain the entire source text.
    drawings = page.get_drawings()
    translated_outlines = matching_glyph_outlines(page, source, drawings)
    drawings = [row for row in drawings if row['seqno'] not in translated_outlines]
    drawing_boxes = [d['rect'] for d in drawings if d['rect'] is not None]
    image_boxes = [fitz.Rect(info['bbox']) for info in page.get_image_info()]
    obstacles = untouched + drawing_boxes + image_boxes
    planned = {}
    for key in sorted(translations, key=lambda key: (anchors[key].y0, anchors[key].x0)):
        fragment, box, group = entries[key], anchors[key], source[key]
        if key in raster_notes or key in raster_keys:
            continue
        if fragment.get('visual') or not group:
            raise NativeLayoutError(f'{key}: растровой подписи нужна проверенная привязка русского пояснения.')
        expected = re.sub(r'\s+', '', fragment['text'])
        observed = ''.join(c.text for c in group)
        semantic = ''.join(symbol_text(c) for c in group)
        equivalent = (fragment.get('logical_unit') and
                      normalize_source(expected) in (normalize_source(observed), normalize_source(semantic)))
        if expected not in (observed, semantic) and not equivalent:
            raise NativeLayoutError(f'{key}: исходные глифы не совпали с привязкой фрагмента.')
        text = translations[key].translate(str.maketrans('（）：', '():'))
        text = re.sub(r'(?<=\d)″', '"', text)
        if group[0].text == '●' and fragment['text'].startswith('●\x01'):
            written = re.match(r'^\s*[●•]\s+', text)
            body_start = next((i for i in range(1, len(group)) if group[i].text != '\x01'), None)
            if written and body_start is not None:
                marker = group[0]
                ownership.pop(marker.key)
                obstacles.append(marker.box)
                source[key] = group = group[1:]
                native[key] = box = bounds(c.box for c in group[body_start - 1:])
                text = text[written.end():]
        text = re.sub(r'(?m)^([ \t]*)●(?=\s)', r'\1•', text)
        text = re.sub(r'(?<=[A-G])[♯♭]', lambda sign: '#' if sign[0] == '♯' else 'b', text)
        pluses = [glyph for glyph in group if glyph.text == '+']
        substitutions = [any(plus_minus_rule(draw, glyph) for draw, _ in translated_outlines.values())
                         for glyph in pluses]
        if any(substitutions):
            signs = list(re.finditer(r'[+±]', text))
            if len(signs) != len(substitutions):
                raise NativeLayoutError(f'{key}: нельзя привязать составной знак ± к переводу.')
            for match, replace_sign in reversed(list(zip(signs, substitutions))):
                if replace_sign:
                    text = text[:match.start()] + '±' + text[match.end():]
        if not all(c.horizontal for c in group):
            if key in links_by_id or semantic != observed:
                raise NativeLayoutError(f'{key}: повёрнутая подпись содержит ссылку или пиктограмму.')
            occupied = untouched + [rect for ident, rect in native.items() if ident != key]
            occupied.extend(row['box'] for row in planned.values())
            planned[key] = rotated_text_plan(key, text, group, fonts, occupied)
            continue
        if key in caption_pairs and (fragment['text'], text) == caption_pairs[key][:2]:
            lines = fragment.get('source_lines', [])
            if len(lines) != 2 or key in links_by_id:
                raise NativeLayoutError(f'{key}: не подтверждены две области подписей схемы.')
            rows = []
            for line, caption in zip(lines, caption_pairs[key][2]):
                part = [c for c in group if locate(c, fitz.Rect(line['box']))]
                if not part or ''.join(c.text for c in part) != re.sub(r'\s+', '', line['text']):
                    raise NativeLayoutError(f'{key}: подпись схемы не совпала с исходными глифами.')
                ink = bounds(c.box for c in part)
                room = ink + (0, 0, 0, 3)
                if not is_unicolor(page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=fitz.Rect(ink.x0, ink.y1, ink.x1, room.y1))):
                    raise NativeLayoutError(f'{key}: под подписью схемы нет свободного места.')
                name, size, color, placed_rows = fit_text(key, caption, ink, part, room, fonts, centered=True)
                if len(placed_rows) != 1:
                    raise NativeLayoutError(f'{key}: подпись схемы должна занимать одну строку.')
                rows.append({'font': name, 'size': size, 'color': color, 'rows': placed_rows})
            combined = [entry for row in rows for entry in row['rows']]
            placed = bounds(rect for _, _, rect, _ in combined)
            if any(rect.intersects(box) for _, _, rect, _ in combined for box in (
                    untouched + [r for ident, r in native.items() if ident != key]
                    + [row['box'] for row in planned.values()])):
                raise NativeLayoutError(f'{key}: подпись схемы перекрывает соседний текст.')
            planned[key] = {'font': name, 'size': size, 'color': color, 'rows': combined, 'box': placed,
                            'text': '\n'.join(caption_pairs[key][2]), 'badge': None, 'caption_parts': rows}
            continue
        if semantic != observed:
            text = text.replace('ň', '♪')
            if any(c.text == 'ü' and symbol_text(c) == '✓' for c in group):
                text = re.sub(r'(?m)^([ \t]*)ü(?=[ \t])', r'\1✓', text)
        if (preset := fragment.get('preset_slot')) and key not in links_by_id:
            slot = fitz.Rect(preset)
            name, size, color, rows = fit_preset_slot(key, text, group[0], slot, fonts)
            area = bounds(row[2] for row in rows)
            if any(area.intersects(other['box']) for other in planned.values()):
                raise NativeLayoutError(f'{key}: позиция пресета пересекает соседний текст.')
            planned[key] = {'font': name, 'size': size, 'color': color, 'rows': rows,
                            'box': area, 'text': text, 'badge': None}
            continue
        label_lines = fragment.get('source_lines', ())
        separated_labels = (
            fragment.get('artwork_ids') and 3 <= len(label_lines) <= 5
            and all(len(row['text']) <= 24 and fitz.Rect(row['box']).height <= 13 for row in label_lines)
            and max(row['box'][0] for row in label_lines) > min(row['box'][2] for row in label_lines) + 10
            and len({round(row['box'][1], 1) for row in label_lines}) == len(label_lines)
        )
        inline_callouts = (
            fragment.get('artwork_ids') and len(label_lines) == 4
            and all(label_lines[i]['text'].strip().isdigit() for i in (0, 2))
            and all(a['box'][2] < b['box'][0] and abs(a['box'][3] - b['box'][3]) < 8
                    for a, b in zip(label_lines, label_lines[1:]))
        )
        if ((set(fragment.get('artwork_ids', ())) & connector_diagrams or separated_labels or inline_callouts)
                and '\n' in text
                and key not in links_by_id and semantic == observed):
            retained_labels = [anchors[ident] for ident in raster_keys if ident in figure_labels]
            protected = [*untouched, *retained_labels,
                         *(row[2] for plan in planned.values() for row in plan['rows'])]
            parts = fit_connector_lines(key, text, group, page, fonts, protected,
                                        source_boxes=[fitz.Rect(row['box']) for row in label_lines] if inline_callouts else ())
            if parts:
                rows = [part['rows'][0] for part in parts]
                planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                                'text': text, 'badge': None, 'styled_rows': parts}
                continue
        if key not in links_by_id and '--------' in fragment['text'] and all(c.horizontal for c in group):
            def clears_toc(rows, name, size):
                return (not any(row[2].intersects(rect) for row in rows for rect in untouched)
                        and not any(rows_overlap(row, name, size, prior, plan) for plan in planned.values()
                                    for prior in plan['rows'] for row in rows))

            parts = fit_plain_toc(key, fragment['text'], text, group, fonts, clears_toc)
            if parts:
                rows = [part['rows'][0] for part in parts]
                planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                                'text': '\n'.join(row[0] for row in rows), 'badge': None, 'styled_rows': parts}
                continue
        explicit_icon_gloss = re.search(r'\n[ \t]*\([^()\n]{2,30}\)', fragment['text'])
        if (fragment.get('artwork_ids') and not fragment.get('cell_box')
                and key not in links_by_id and semantic == observed
                and (fragment.get('logical_members') and '\n' in text or explicit_icon_gloss and '(' in text)):
            def clears_inline(rows, name, size):
                return not any(rows_overlap(row, name, size, prior, plan) for plan in planned.values()
                               for prior in plan['rows'] for row in rows)

            inline = fit_inline_artwork(key, text, group, page, fonts, untouched, clears_inline)
            if inline:
                parts, marker, inline_anchors = inline
                rows = [part['rows'][0] for part in parts]
                planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows, 'text': text,
                                'badge': None, 'styled_rows': parts, 'inline_graphics': [list(rect) for rect in inline_anchors]}
                if marker is not None:
                    ownership.pop(marker.key)
                    source[key] = [char for char in group if char.key != marker.key]
                continue
        if (fragment.get('logical_unit') and not fragment.get('cell_box') and not fragment.get('logical_members')
                and key not in links_by_id and key not in paragraphs and '\n' in text and semantic == observed):
            bands = heading_bands(page, drawings)
            design = decorated_source_parts(group, bands)
            if len(design) > 1 and (any(part['band'] is not None for part in design)
                                     or sum(bool(part['marker'] and part['marker'] != '•') for part in design) >= 2):
                def clears_prior(rows, name, size):
                    return not any(rows_overlap(row, name, size, prior, plan) for plan in planned.values()
                                   for prior in plan['rows'] for row in rows)

                art = [rect for rect in drawing_boxes if rect not in bands and not rect.contains(box)]
                parts, retained, layout_groups = fit_decorated_parts(key, design, text, page, fonts, drawings,
                                                                      [*untouched, *art, *image_boxes], clears_prior)
                rows = [part['rows'][0] for part in parts]
                retained_keys = {char.key for char in retained}
                for marker_key in retained_keys:
                    ownership.pop(marker_key)
                source[key] = [char for char in group if char.key not in retained_keys]
                planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows, 'text': text,
                                'badge': None, 'styled_rows': parts, 'numbered_source_markers': sorted(retained_keys),
                                'layout_groups': layout_groups}
                if key in trailing:
                    planned[key]['retained_trailing_marker'] = trailing[key]
                continue
        badge = None
        marker_baseline = None
        native_section = False
        prefix = (re.match(r'^([0-9]{1,2})[ \t]*\n', fragment['text'])
                  or re.match(r'^([0-9]+(?:\.[0-9]+)*\.)(?:[ \t]*\n|[ ]*\t)', fragment['text']))
        if prefix:
            number = prefix[1]
            marker, body = group[:len(number)], group[len(number):]
            section = (number.endswith('.') and body and key not in links_by_id
                       and all(c.bold and c.color == body[0].color for c in marker))
            sequence = re.fullmatch(r'(\d{1,2})\.', number)
            numbered_list = (sequence and key not in links_by_id and any(
                abs(row['box'][0] - fragment['box'][0]) < .3
                and abs(row['box'][1] - fragment['box'][1]) <= 45
                and abs(int(peer[1]) - int(sequence[1])) == 1
                for row in entries.values() if (peer := re.match(r'^([0-9]{1,2})\.[ \t]*\n', row['text']))))
            white_badge = body and all(c.color == 0xffffff for c in marker) and body[0].color != 0xffffff
            if (body and (section or white_badge or numbered_list) and ''.join(c.text for c in marker) == number
                    and abs(marker[0].origin[1] - body[0].origin[1]) <= .35 * marker[0].size
                    and 0 <= body[0].box.x0 - marker[-1].box.x1 <= 3 * marker[0].size):
                lead = re.match(re.escape(number) + (r'\s+' if (section or numbered_list) else r'\n'), text)
                if not lead:
                    raise NativeLayoutError(f'{key}: изменён номер шага или элемента панели.')
                badge = bounds(c.box for c in marker)
                marker_baseline = marker[0].origin[1]
                native_section = bool(section)
                obstacles.append(badge)
                for c in marker:
                    ownership.pop(c.key)
                source[key] = group = body
                native[key] = box = bounds(c.box for c in body)
                text = text[lead.end():]
        candidate_marker = warning_marker(group) if key not in links_by_id and key not in paragraphs else None
        source_bullet = (candidate_marker if candidate_marker and re.match(
            r'^' + re.escape(candidate_marker.text) + r'[ \t]*\n', fragment['text']) else None)
        if source_bullet:
            encoded = source_bullet.font.startswith('Wingdings')
            markers = re.escape(source_bullet.text) + ('|•' if encoded else '')
            bullet_text = re.match(r'^\s*(?:' + markers + r')\s+', text)
            if not bullet_text and not encoded:
                raise NativeLayoutError(f'{key}: изменён исходный маркер списка.')
            if bullet_text:
                text = text[bullet_text.end():]
            text = re.sub(r'(?m)^([ \t]*•)[ \t]*\n[ \t]*(?=\S)', r'\1 ', text)
            ownership.pop(source_bullet.key)
            obstacles.append(source_bullet.box)
            source[key] = group = group[1:]
            native[key] = box = bounds(c.box for c in group)
        source_warning = warning_marker(group) if key in warning_prose else None
        warning_edge = None
        if source_warning:
            mark = source_warning.text
            text = normalize(text)
            if not text.startswith(mark + ' '):
                raise NativeLayoutError(f'{key}: изменён исходный маркер предупреждения.')
            warning_edge = ruled_prose_edge(drawings, native[key], group[1].size, inset=2 * group[1].size)
            if key in paragraphs:
                paragraphs[key][key] = paragraphs[key][key][len(mark) + 1:]
            text = text[len(mark) + 1:]
            ownership.pop(source_warning.key)
            obstacles.append(source_warning.box)
            source[key] = group = group[1:]
            native[key] = box = bounds(c.box for c in group)
        if key in refs:
            before, after = refs[key]
            text = re.sub(rf'\([ \t]*(?:стр\.|p\.)[ \t]*{before}[ \t]*(?:оригинала[ \t]*)?\)',
                          f'(стр. {after})', text, flags=re.IGNORECASE)
            text = re.sub(rf'(«[^«»]+»\s+(?:на\s+)?(?:стр\.|странице|страницу)\s*){before}\b',
                          lambda match: match[1] + str(after), text, flags=re.IGNORECASE)
        linked = links_by_id.get(key)
        if linked and toc_entries(fragment['text']):
            parts = layout_linked_toc(key, fragment['text'], text, group, linked, fonts,
                                      lambda rows, _font, _size: not any(
                                          row[2].intersects(other['box']) for row in rows for other in planned.values()))
            rows = [part['rows'][0] for part in parts]
            planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                            'text': '\n'.join(row[0] for row in rows), 'badge': None, 'styled_rows': parts}
            continue
        if linked:
            # Preserve explicit line breaks (e.g. a standalone URL), but align offsets with text_lines.
            text = '\n'.join(normalize(line) for line in text.splitlines() if line.strip())
            span = link_span(key, text, group, linked, refs.get(key))
        if fragment.get('independent_cells') and not linked and not badge:
            columns = [fitz.Rect(value) for value in fragment['independent_cells']]
            wording = [line.strip() for line in text.splitlines() if line.strip()]
            if len(wording) != len(columns):
                raise NativeLayoutError(f'{key}: русский текст не помещается без отдельного заголовка для каждой ячейки.')
            parts = []
            for cell, label in zip(columns, wording):
                cell_glyphs = [char for char in group if cell.x0 <= char.origin[0] <= cell.x1
                               and cell.y0 <= char.origin[1] <= cell.y1]
                if not cell_glyphs:
                    raise NativeLayoutError(f'{key}: нет привязки текста ячейки к исходным глифам.')
                room = cell + (1, .6, -1, -.6)
                name, size, color, rows = fit_text(key, label, room, cell_glyphs, room, fonts,
                                                  centered=True, minimum_points=0)
                parts.extend({'font': name, 'size': size, 'color': color, 'rows': [row]} for row in rows)
            rows = [part['rows'][0] for part in parts]
            planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                            'text': text, 'badge': None, 'styled_rows': parts, 'table_cells': [list(cell) for cell in columns]}
            continue
        cells = neighboring_stroked_cells(fragment, group, drawings) if not linked and not badge else []
        if cells:
            label, separator, body = text.partition('\n')
            if not separator or not body.strip():
                raise NativeLayoutError(f'{key}: перевод не помещается без отдельных значений для двух ячеек.')
            parts = []
            for index, ((cell_glyphs, cell), wording) in enumerate(zip(cells, (label, normalize(body)))):
                source_box = bounds(char.box for char in cell_glyphs)
                if index == 0:
                    source_box.x0, source_box.x1 = cell.x0, cell.x1
                if index == 0:
                    name, size, color, rows = fit_cell_label(key, wording, source_box, cell_glyphs, cell, fonts)
                else:
                    name, size, color, rows = fit_text(key, wording, source_box, cell_glyphs, cell, fonts,
                                                      minimum_points=0)
                parts.extend({'font': name, 'size': size, 'color': color, 'rows': [row]} for row in rows)
            rows = [part['rows'][0] for part in parts]
            planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                            'text': text, 'badge': None, 'styled_rows': parts}
            continue
        source_cell = native[key]
        solid_badge = None
        if fragment['text'].strip() in ('MEMO', 'NOTE') and all(c.color == 0xffffff for c in group):
            solid_badge = min((d['rect'] for d in drawings if d['type'] in ('f', 'fs') and
                               d['fill_opacity'] == 1 and d['rect'].contains(source_cell) and
                               d['rect'].height <= 2 * source_cell.height),
                              key=lambda rect: rect.get_area(), default=None)
        source_columns = fragment.get('source_columns')
        centered = (source_columns is None and source_warning is None and source_bullet is None and key not in paragraphs
                    and abs((box.x0 + box.x1 - page.rect.width) / 2) < 2)
        if centered:
            baselines = defaultdict(list)
            for char in group:
                baselines[round(char.origin[1], 1)].append(char.box)
            lines = [bounds(rects) for rects in baselines.values()]
            centered = all(abs((line.x0 + line.x1 - page.rect.width) / 2) < 2 for line in lines)
        # The original ink width is not the width of a section heading. Let it use
        # the same band up to the first neighbouring element instead of wrapping it.
        right_edge = source_cell.x1 if 'translation_from' in fragment else page.rect.x1 - 12
        widened_prose = False
        if key not in headings and key not in paragraphs and not native_section:
            usual_edge = box.x1 + max(55, box.width * .25)
            rule_edge = (ruled_prose_edge(drawings, source_cell, group[0].size)
                         if key in eligible and key not in figure_labels and not linked and not centered and badge is None
                         and solid_badge is None and all(
                             abs(c.origin[1] - group[0].origin[1]) < .25 for c in group) else None)
            right_edge = min(right_edge, max(usual_edge, rule_edge or usual_edge))
            widened_prose = right_edge > usual_edge
        if warning_edge is not None:
            right_edge = min(page.rect.x1 - 12, warning_edge)
        cell_geometry = fragment.get('cell_box') or fragment.get('layout_cell')
        cell_box = fitz.Rect(cell_geometry) if cell_geometry else None
        if cell_box is not None:
            right_edge = cell_box.x1 - 1
        x0 = group[0].origin[0] if source_warning or source_bullet or badge is not None else box.x0
        room = fitz.Rect(x0, source_cell.y0 - .8, right_edge,
                         min(page.rect.y1, source_cell.y1 + max(4, group[0].size * .55)))
        if centered:
            room.x0 = max(page.rect.x0 + 12, box.x0 - (room.x1 - box.x1))
        if solid_badge is not None:
            room = solid_badge + (3, .4, -3, -.4)
            box = solid_badge
            centered = True
        elif not centered and not linked and key not in figure_labels:
            for art in [*drawing_boxes, *image_boxes]:
                if (art.intersects(room) and art.width <= source_cell.width * .25 and art.height > 2
                        and source_cell.x0 <= art.x0 < art.x1 < source_cell.x0 + source_cell.width * .3
                        and not any(art.intersects(c.box) for c in group)):
                    room.x0 = max(room.x0, art.x1 + 1)
        def fenced(room):
            if source_columns is not None:
                room.x0 = max(room.x0, source_columns[0])
                room.x1 = min(room.x1, source_columns[1])
            if cell_box is not None:
                room &= cell_box + (1, 1, -1, -1)
            for obstacle in [*obstacles, *(r for ident, r in native.items() if ident != key),
                             *(row['box'] for row in planned.values())]:
                if obstacle.width < .01:
                    obstacle = obstacle + (-.15, 0, .15, 0)
                if obstacle.height < .01:
                    obstacle = obstacle + (0, -.15, 0, .15)
                if not room.intersects(obstacle):
                    continue
                if obstacle.y0 >= source_cell.y1 - 1:
                    room.y1 = min(room.y1, obstacle.y0 - .25)
                elif obstacle.x0 >= source_cell.x1 - 1:
                    room.x1 = min(room.x1, obstacle.x0 - .35)
                elif obstacle.x1 <= source_cell.x0 + 1:
                    room.x0 = max(room.x0, obstacle.x1 + .35)
                elif obstacle.y1 <= source_cell.y0 + 1:
                    room.y0 = max(room.y0, obstacle.y1 + .25)
                elif obstacle.contains(source_cell) or cell_box is not None and obstacle.contains(cell_box):
                    room &= obstacle
                elif obstacle in drawing_boxes or obstacle in image_boxes:
                    # An existing artwork overlap is not permission to spread text across it.
                    room &= source_cell
            return room

        room = fenced(room)
        reflowed = False
        def clears_earlier_rows(rows, font, size):
            area = bounds(rect for _, _, rect, _ in rows)
            return not any(rows_overlap(row, font, size, old, plan)
                           for plan in planned.values() if area.intersects(plan['box'])
                           for old in plan['rows'] for row in rows)

        def place_in_room():
            minimum_points = 0 if fragment.get('logical_unit') else 6.8
            try:
                return fit_text(key, text, box, group, room, fonts, centered, symbols=symbols,
                                accept_rows=clears_earlier_rows, minimum_points=minimum_points)
            except NativeLayoutError:
                if cell_box is not None and not symbols and not linked and abs(
                        (box.x0 + box.x1 - cell_box.x0 - cell_box.x1) / 2) <= 5:
                    cell_room = cell_box + (1, .6, -1, -.6)
                    try:
                        return fit_text(key, text, cell_room, group, cell_room, fonts, centered=True,
                                        accept_rows=clears_earlier_rows, minimum_points=minimum_points)
                    except NativeLayoutError:
                        pass
                # Break a compound name at its existing operator inside a bounded cell.
                compound = re.fullmatch(r'([^\s+]+)\s*\+\s*([^\s+]+)', text)
                if cell_box is not None and not symbols and not linked and compound:
                    wrapped = compound[1] + '+\n' + compound[2]
                    try:
                        return fit_text(key, wrapped, box, group, room, fonts, centered,
                                        accept_rows=clears_earlier_rows, minimum_points=minimum_points)
                    except NativeLayoutError:
                        pass
                if not symbols and not linked and not centered:
                    tight = fit_tight_source_lines(key, text, group, room, fonts, clears_earlier_rows,
                                                   minimum_points=minimum_points)
                    if tight is not None:
                        return tight
                raise

        try:
            symbols = source_symbols(page, group, text, replace_circle=key in unreadable_circles)
        except NativeLayoutError as exc:
            raise NativeLayoutError(f'{key}: {exc}') from exc
        if fragment.get('logical_unit') and not (linked or symbols or centered or badge or source_bullet or source_warning):
            inline_label = tight_run_in_label(key, text, group, room, fonts, clears_earlier_rows)
            if inline_label:
                rows = [part['rows'][0] for part in inline_label]
                planned[key] = {**inline_label[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                                'text': text, 'badge': None, 'styled_rows': inline_label}
                if key in trailing:
                    planned[key]['retained_trailing_marker'] = trailing[key]
                continue
            numbered = fit_numbered_items(key, fragment['text'], text, group, room, fonts, clears_earlier_rows)
            if numbered:
                parts, retained = numbered
                rows = [part['rows'][0] for part in parts]
                retained_keys = {char.key for char in retained}
                for char_key in retained_keys:
                    ownership.pop(char_key)
                source[key] = [char for char in group if char.key not in retained_keys]
                planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'rows': rows,
                                'text': ' '.join(row[0] for row in rows), 'badge': None, 'styled_rows': parts,
                                'numbered_source_markers': sorted(retained_keys)}
                continue
        if ('\n' in text and not symbols and not linked and not centered and not badge and solid_badge is None
                and not source_warning and not source_bullet and key not in paragraphs):
            styled_cell = cell_box if cell_box is not None else ruled_cell_around(source_cell, drawings)
            if styled_cell is not None:
                parts = mixed_cell_lines(text, group, room & styled_cell, fonts, clears_earlier_rows)
                if parts:
                    rows = [part['rows'][0] for part in parts]
                    planned[key] = {**parts[0], 'box': bounds(row[2] for row in rows), 'text': text, 'rows': rows,
                                    'badge': None, 'styled_rows': parts}
                    continue
        try:
            placement = place_in_room()
        except NativeLayoutError:
            banner = None
            if (centered and not linked and not symbols and solid_badge is None
                    and all(c.color == 0xffffff and c.horizontal
                            and abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                baseline = group[0].origin[1]
                banner = next((band for band in heading_bands(page, drawings)
                               if band.x0 <= box.x0 < box.x1 <= band.x1
                               and band.y0 < baseline < band.y1
                               and abs((band.x0 + band.x1 - box.x0 - box.x1) / 2) < 2), None)
            if banner is not None:
                band_room = banner + (1, .4, -1, -.4)
                others = [*untouched, *(rect for ident, rect in native.items() if ident != key),
                          *(anchor for _, anchor, _ in page_links)]

                def clears_band(rows, name, size):
                    return (clears_earlier_rows(rows, name, size)
                            and not any(rect.intersects(other) for _, _, rect, _ in rows for other in others))

                placement = fit_tight_source_lines(key, text, group, band_room, fonts, clears_band, centered=True)
                if placement is None:
                    raise
            elif (fragment.get('allow_local_reflow') and not fragment.get('artwork_ids')
                    and cell_box is None and not linked and not symbols and not centered and not badge
                    and solid_badge is None and source_warning is None and key not in paragraphs
                    and all(c.horizontal for c in group)):
                extra = group[0].size * 2.5
                extended = fenced(fitz.Rect(room.x0, room.y0, room.x1, min(page.rect.y1 - 12, room.y1 + extra)))
                placement = fit_text(key, text, box, group, extended, fonts, accept_rows=clears_earlier_rows,
                                     minimum_points=0 if fragment.get('logical_unit') else 6.8)
                area = bounds(rect for _, _, rect, _ in placement[3]) + (-.5, -.5, .5, .5)
                protected_rects = [*untouched, *drawing_boxes, *image_boxes,
                                   *(r for ident, r in native.items() if ident != key),
                                   *(anchor for _, anchor, _ in page_links)]
                if (not page.rect.contains(area) or any(area.intersects(other) for other in protected_rects)
                        or not blank_image_margin(page, group, area)):
                    raise NativeLayoutError(f'{key}: перенос затрагивает исходное содержимое.')
                reflowed = True
            elif (key in headings and not linked and not symbols and solid_badge is None
                    and all(c.color == 0xffffff and abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                candidate = solid_heading_room(page, group, source_cell, box.x0, right_edge)
                placement = fit_text(key, text, box, group, candidate, fonts, single_line=True,
                                     accept_rows=clears_earlier_rows)
                if any(row.intersects(other) for _, _, row, _ in placement[3]
                       for other in untouched + [rect for ref, rect in native.items() if ref != key]):
                    raise NativeLayoutError(f'{key}: заголовок на плашке затрагивает соседний текст.')
            elif (linked and key in refs and solid_badge is None and badge is None and not centered
                    and all(abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                # Try one additional line in the same band. Reapply all text and graphic fences.
                extra = group[0].size * 1.22
                edge = ruled_prose_edge(drawings, source_cell, group[0].size)
                link_edge = min(page.rect.x1 - 12, max(right_edge, edge or right_edge))
                room = fenced(fitz.Rect(box.x0, max(page.rect.y0, source_cell.y0 - extra), link_edge,
                                        min(page.rect.y1, source_cell.y1 + extra)))
                placement = fit_text(key, text, box, group, room, fonts, symbols=symbols)
                if len({baseline for _, baseline, _, _ in placement[3]}) > 2:
                    raise NativeLayoutError(f'{key}: ссылка требует больше двух строк.')
                if any(rect.intersects(obstacle) for _, _, rect, _ in placement[3]
                       for obstacle in untouched + [c.box for ident, gs in source.items() if ident != key for c in gs]):
                    raise NativeLayoutError(f'{key}: перенос ссылки затрагивает соседний исходный текст.')
            elif (key in figure_labels and key not in paragraphs and not linked and not centered
                  and not badge and solid_badge is None and not symbols
                  and all(abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                # Overlapping outlines of stacked cards are not reliable fences. Keep the
                # label in its original band and check the actual background under all new ink.
                label_room = fitz.Rect(group[0].origin[0], source_cell.y0 - .3,
                                       min(page.rect.x1 - 12, source_cell.x1 + 2 * group[0].size),
                                       source_cell.y1 + 4)
                placement = fit_text(key, text, box, group, label_room, fonts)
                guard = bounds(rect for _, _, rect, _ in placement[3]) + (-.5, -.5, .5, .5)
                others = [*untouched, *(r for ident, r in native.items() if ident != key),
                          *(row['box'] for row in planned.values()), *(rect for _, rect, _ in page_links)]
                if (len(placement[3]) != 1 or not page.rect.contains(guard)
                        or any(guard.intersects(rect) for rect in others)
                        or not blank_image_margin(page, group, guard)):
                    raise NativeLayoutError(f'{key}: расширение подписи затрагивает содержимое схемы.')
            elif (key in eligible and key not in paragraphs and not linked and not centered
                  and not badge and solid_badge is None and not symbols and source_warning is None
                  and any(img.intersects(source_cell) for img in image_boxes)
                  and all(abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                # PDF images may have wide white margins around their visible artwork.
                # Only relax the image fence when the complete new text footprint is white
                # after removing just the original text from a scratch copy.
                span_room = fitz.Rect(box.x0, source_cell.y0 - 1, page.rect.x1 - 12,
                                      source_cell.y1 + max(4, group[0].size * .55))
                placement = fit_text(key, text, box, group, span_room, fonts)
                row_guard = bounds(rect for _, _, rect, _ in placement[3]) + (-.5, -.5, .5, .5)
                others = [*untouched, *(c.box for ident, gs in source.items() if ident != key for c in gs),
                          *(row['box'] for row in planned.values()), *(rect for _, rect, _ in page_links)]
                if (len(placement[3]) != 1 or not page.rect.contains(row_guard)
                        or any(row_guard.intersects(rect) for rect in others)
                        or not blank_image_margin(page, group, row_guard)):
                    raise NativeLayoutError(f'{key}: не помещается, нет свободного поля изображения.')
            elif (key in eligible and key not in figure_labels and key not in paragraphs and not linked
                  and not centered and not badge and solid_badge is None and not symbols
                  and source_warning is None and all(abs(c.origin[1] - group[0].origin[1]) < .25 for c in group)):
                # For an isolated line of prose, try the rest of its band without moving neighbours.
                wider = fenced(fitz.Rect(room.x0, room.y0, page.rect.x1 - 12, room.y1))
                placement = fit_text(key, text, box, group, wider, fonts)
                if len(placement[3]) != 1 or any(rect.intersects(other) for _, _, rect, _ in placement[3]
                                                for other in [*untouched, *(r for ident, r in native.items() if ident != key),
                                                              *(anchor for _, anchor, _ in page_links)]):
                    raise NativeLayoutError(f'{key}: расширение строки затрагивает соседний блок.')
            else:
                # A short, conventional label keeps the original backing and readable type.
                short = {'памятка': 'Пам.', 'примечание': 'Прим.'}.get(text.strip().casefold())
                if solid_badge is None or short is None:
                    raise
                text = short
                placement = fit_text(key, text, box, group, room, fonts, centered)
        name, size, color, rows = placement
        if source_columns is not None and any(
                rect.x0 < source_columns[0] - .15 or rect.x1 > source_columns[1] + .15 for _, _, rect, _ in rows):
            raise NativeLayoutError(f'{key}: перевод выходит за пределы исходных полей абзаца.')
        if cell_box is not None and not all(cell_box.contains(rect) for _, _, rect, _ in rows):
            raise NativeLayoutError(f'{key}: перевод выходит за пределы исходной ячейки.')
        placed = bounds(rect for _, _, rect, _ in rows)
        if widened_prose and any(rect.intersects(obstacle) for _, _, rect, _ in rows
                                  for obstacle in untouched + [r for ident, r in native.items() if ident != key]):
            raise NativeLayoutError(f'{key}: расширение строки затрагивает соседний текст.')
        if not page.rect.contains(placed) or not clears_earlier_rows(rows, name, size):
            raise NativeLayoutError(f'{key}: перевод пересекает соседний блок.')
        planned[key] = {'font': name, 'size': size, 'color': color, 'rows': rows, 'box': placed, 'text': text, 'badge': badge, 'prefix': prefix[1] if badge else None}
        if marker_baseline is not None:
            planned[key]['marker_baseline'] = marker_baseline
        if key in trailing:
            planned[key]['retained_trailing_marker'] = trailing[key]
        if reflowed:
            planned[key]['local_reflow'] = True
        if source_warning:
            planned[key]['warning_marker'] = source_warning
        if source_bullet:
            planned[key]['list_marker'] = source_bullet
        if linked:
            drawing, clicks = linked_rows(rows, fonts[name], size, span)
            if not clicks:
                raise NativeLayoutError(f'{key}: потеряна область ссылки после переноса.')
            planned[key].update(link_rows=drawing, click_boxes=clicks)
        if key in paragraphs:
            pieces = paragraphs[key]
            boxes = paragraph_boxes(pieces, rows, lambda t: fonts[name].text_length(t, fontsize=size))
            if boxes.keys() != pieces.keys():
                raise NativeLayoutError(f'{key}: потеряна привязка строк абзаца.')
            other_text = untouched + [c.box for ref, glyphs_ in source.items() if ref != key for c in glyphs_]
            if any(rect.intersects(obstacle) for rects in boxes.values() for rect in rects for obstacle in other_text):
                raise NativeLayoutError(f'{key}: перенос абзаца затрагивает соседний исходный текст.')
            planned[key]['members'] = {ref: (boxes[ref], value) for ref, value in pieces.items()}
    for key in sorted(translations.keys() & raster_notes.keys()):
        if key in links_by_id:
            raise NativeLayoutError(f'{key}: растровая надпись содержит ссылку.')
        planned[key] = raster_note(page, key, entries[key], translations[key], raster_notes[key], fonts,
                                   occupied=[*anchors.values(), *(c.box for c in chars),
                                             *(row['box'] for row in planned.values())],
                                   links=[anchor for _, anchor, _ in page_links])
    return planned, {key: group for key, group in {**source, **deleted}.items() if group}, Counter(
        c.key for c in chars if c.key not in ownership)


def redaction_areas(page, source, unchanged):
    protected = [char.box for char in glyphs(page) if char.key in unchanged]
    for group in source.values():
        rows = defaultdict(list)
        for char in group:
            center = (char.box.tl + char.box.br) / 2
            rows[round(center.y, 2)].append(center.x)
        for y, xs in rows.items():
            strip = fitz.Rect(min(xs) - .01, y - .01, max(xs) + .01, y + .01)
            if len(xs) > 1 and any(strip.intersects(box) for box in protected):
                for x in sorted(set(xs)):
                    yield fitz.Rect(x - .01, y - .01, x + .01, y + .01)
            else:
                yield strip


def source_leader_ink(page, source):
    """Find painted leader dots that structured text extraction skipped."""
    runs = defaultdict(list)
    for group in source.values():
        by_baseline = defaultdict(list)
        for char in group:
            if char.horizontal and char.text == '.':
                x, y = char.origin
                by_baseline[round(y, 2)].append(x)
        for y, xs in by_baseline.items():
            if len(set(xs)) >= 3:
                runs[y].append((min(xs), max(xs)))
    if not runs:
        return []
    return [fitz.Rect(box) for span in page.get_texttrace() if span['type'] in (0, 1) and span['opacity'] > 0
            for codepoint, _, (x, y), box in span['chars'] if codepoint == ord('.')
            and any(left < x < right for left, right in runs.get(round(y, 2), ()))]


def plus_minus_rule(path, glyph):
    rect = path['rect']
    if path['type'] != 'f' or len(path['items']) != 1 or path['items'][0][0] != 're':
        return False
    return (abs(rect.x0 - glyph.box.x0) <= .15 and abs(rect.x1 - glyph.box.x1) <= .15
            and .04 <= rect.height <= .4 and .55 <= rect.y0 - glyph.origin[1] <= 1.65)


def matching_glyph_outlines(page, source, draws):
    replaced = {char.key: char for chars in source.values() for char in chars}
    strokes = {row['seqno'] - 1: row for row in draws
               if row['type'] == 's' and 0 < row['width'] <= .35}
    outlines = {}
    pluses = [glyph for glyph in replaced.values() if glyph.text == '+']
    for path in draws:
        for glyph in pluses:
            if plus_minus_rule(path, glyph):
                outlines[path['seqno']] = (path, glyph.origin[1])
                break
    if not strokes:
        return outlines
    for span in page.get_texttrace():
        draw = strokes.get(span['seqno'])
        if draw is None or span['type'] != 0:
            continue
        stroke = draw['rect']
        for code, _, origin, _ in span['chars']:
            char = replaced.get((chr(code), tuple(round(n, 2) for n in origin))) if 0 <= code <= 0x10ffff else None
            if (char and char.horizontal and char.font == span['font']
                    and stroke.width > 0 and stroke.height > 0
                    and (char.box + (-.25, -.25, .55 if 'italic' in char.font.casefold() else .25, .25))
                    .contains(stroke)):
                outlines[draw['seqno']] = (draw, char.origin[1])
                break
    return outlines


def remove_replaced_glyph_outlines(page, source):
    draws = page.get_drawings()
    outlines = matching_glyph_outlines(page, source, draws)
    if not outlines:
        return

    def paths(items):
        result = Counter()
        for item in items:
            path = {key: value for key, value in item.items() if key != 'seqno'}
            if path['type'] == 'f':
                # MuPDF drops zero-length segments from filled paths on rewrite.
                path['items'] = [segment for segment in path['items'] if not (
                    segment[0] in ('l', 'c') and all(point == segment[1] for point in segment[2:]))]
            result[repr(path)] += 1
        return result

    expected = paths(item for item in draws if item['seqno'] not in outlines)
    lines = defaultdict(list)
    for outline, baseline in outlines.values():
        lines[round(baseline * 2) / 2].append(outline['rect'])
    for boxes in lines.values():
        runs = []
        for box in sorted(boxes, key=lambda row: row.x0):
            if runs and box.x0 - runs[-1].x1 <= 5:
                runs[-1] |= box
            else:
                runs.append(fitz.Rect(box))
        for run in runs:
            page.add_redact_annot(run + (-1, -1, 1, 1), fill=False, cross_out=False)
    page.apply_redactions(images=0, graphics=1, text=1)
    actual = paths(page.get_drawings())
    if actual != expected:
        lost = [item for item in draws if item['seqno'] not in outlines and paths([item]) & (expected - actual)]
        bounds_text = ', '.join(f"{row['type']} {tuple(round(value, 1) for value in row['rect'])}"
                                for row in lost[:4])
        raise NativeLayoutError(f'Стр. {page.number + 1}: не удалено контуров {sum((actual - expected).values())}, '
                                f'затронуто других путей {sum((expected - actual).values())}. {bounds_text}')


def retained_text_strokes(page, unchanged):
    strokes = {}
    for span in page.get_texttrace():
        if span['type'] != 1 or not span['chars'] or not span['linewidth']:
            continue
        glyphs = [(chr(code), tuple(round(n, 2) for n in origin)) for code, _, origin, _ in span['chars']]
        if all(glyph in unchanged for glyph in glyphs):
            strokes[span['font'], tuple(glyphs)] = float(span['linewidth'])
    return strokes


def restore_retained_text_strokes(page, original, unchanged):
    after = retained_text_strokes(page, unchanged)
    number = rb'[-+]?(?:\d+(?:\.\d*)?|\.\d+)'
    for key, width in original.items():
        current = after.get(key)
        if current is None or abs(width - current) <= .0001:
            continue
        # A retained stroke can inherit its width from a text run removed by MuPDF.
        # Repair only a unique literal directly tied to the original text matrix.
        glyphs = key[1]
        literal = ''.join(char for char, _ in glyphs)
        if not re.fullmatch(r'[A-Za-z0-9 -]+', literal):
            continue
        point = fitz.Point(glyphs[0][1]) * ~page.transformation_matrix
        def shown(value):
            return re.escape(b'(' + value.encode('ascii') + b')') + rb'\s*Tj'
        between = rb'\s*(?:' + number + rb'\s+' + number + rb'\s+T[Dd]\s+)?'
        literal_form = shown(literal)
        if len(literal) > 1:
            literal_form += rb'|' + between.join(shown(char) for char in literal)
        prefix = rb'\bBT(?:(?!\b(?:BT|ET)\b)[A-Za-z0-9 /+.\r\n\t-]){1,160}?\b[12]\s+Tr\s+'
        pattern = re.compile(prefix + rb'\s+'.join([number] * 4) + rb'\s+(' + number + rb')\s+(' + number
                             + rb')\s+Tm\s+(?:0 G\s+)?(' + literal_form + rb')(?=\s)')
        matches = []
        for xref in page.get_contents():
            stream = page.parent.xref_stream(xref)
            for match in pattern.finditer(stream):
                if max(abs(float(value) - coordinate) for value, coordinate in zip(match.groups()[:2], point)) <= .015:
                    matches.append((xref, stream, match))
        if len(matches) == 1:
            xref, stream, match = matches[0]
            change = f'{width:.6g} w '.encode('ascii') + match[3] + f' {current:.6g} w'.encode('ascii')
            page.parent.update_stream(xref, stream[:match.start(3)] + change + stream[match.end(3):])
            page = page.parent.reload_page(page)
    return page


def draw_page(page, planned, source, unchanged):
    resources = {}
    has_replacement_circle = False
    soft_positions = {origin for (char, origin) in unchanged if char == '\u00ad'}

    def painted_discretionaries(current_page):
        return Counter((span['font'], span['size'], span['dir'], codepoint, glyph, position)
                       for span in current_page.get_texttrace() for codepoint, glyph, origin, _ in span['chars']
                       if (position := tuple(round(value, 2) for value in origin)) in soft_positions)

    discretionaries = painted_discretionaries(page) if soft_positions else None
    for key, data in planned.items():
        for _, _, _, native in data['rows']:
            if native and native[2] is None:
                has_replacement_circle = True
            elif native:
                match = _cid(page, *native[:2])
                if match is None or match[1] != native[2]:
                    raise NativeLayoutError(f'{key}: не найден исходный шрифт пиктограммы.')
                resources[match[0]] = match[2]
    if source:
        strokes = retained_text_strokes(page, unchanged)
        remove_replaced_glyph_outlines(page, source)
        for area in redaction_areas(page, source, unchanged):
            page.add_redact_annot(area, fill=False, cross_out=False)
        page.apply_redactions(images=0, graphics=0, text=0)
        if strokes:
            page = restore_retained_text_strokes(page, strokes, unchanged)
        if resources:
            doc = page.parent
            for name, xref in resources.items():
                doc.xref_set_key(page.xref, 'Resources/Font/' + name, f'{xref} 0 R')
            page = doc.reload_page(page)
    actual = Counter(c.key for c in glyphs(page))
    # Raw text extraction may reclassify the same painted hyphen after redaction
    # splits the surrounding text run. Accept only the same PDF glyph evidence.
    if discretionaries and painted_discretionaries(page) == discretionaries:
        for origin in soft_positions:
            soft, hard = ('\u00ad', origin), ('-', origin)
            lost = unchanged[soft] - actual[soft]
            if lost > 0 and actual[hard] - unchanged[hard] == lost:
                actual[soft] += lost
                actual[hard] -= lost
    if actual != unchanged:
        missing, extra = unchanged - actual, actual - unchanged
        # MuPDF can shift a retained text origin across a 0.01 pt rounding
        # boundary when rewriting a stream. Accept only unique one-to-one matches.
        for (char, (x, y)), count in missing.items():
            matches = [key for key, n in extra.items() if n == count and key[0] == char
                       and abs(key[1][0] - x) <= .01001 and abs(key[1][1] - y) <= .01001]
            if len(matches) != 1:
                break
            del extra[matches[0]]
        else:
            missing = Counter()
        if missing or extra:
            raise NativeLayoutError(f'Стр. {page.number + 1}: замена затронула соседние глифы или оставила исходный текст.')
    for name in {part['font'] for plan in planned.values()
                 for part in (plan.get('caption_parts') or plan.get('styled_rows') or [plan])}:
        page.insert_font(fontname='Native' + name, fontfile=str(FONT_FILES[name]))
    if has_replacement_circle:
        page.insert_font(fontname='NativeCircle', fontbuffer=fitz.Font('cjk').buffer)
    # Draw pieces in reading order: splitting text around a source icon must not
    # move the icon to the end of the extraction order.
    for key, data in planned.items():
        if 'caption_alias' in data:
            continue
        if 'rotation' in data:
            page.insert_text(data['origin'], data['text'], fontsize=data['size'], fontname='Native' + data['font'],
                             color=data['color'], rotate=data['rotation'])
            continue
        if parts := data.get('caption_parts') or data.get('styled_rows'):
            for part in parts:
                (text, baseline, rect, _), = part['rows']
                page.insert_text((rect.x0, baseline), text, fontsize=part['size'],
                                 fontname='Native' + part['font'], color=part['color'])
            continue
        rows = data.get('link_rows') or [(*row, None) for row in data['rows']]
        for text, baseline, rect, native, ink in rows:
            color = data['color'] if ink is None else ink
            if native and native[2] is None:
                page.insert_text((rect.x0, baseline), text, fontsize=data['size'], fontname=native[0], color=color)
            elif native:
                try:
                    page = draw_native(page, [(native, data['size'], color, baseline, rect)])
                except ValueError as exc:
                    raise NativeLayoutError(f'{key}: {exc}') from exc
            else:
                page.insert_text((rect.x0, baseline), text, fontsize=data['size'],
                                 fontname='Native' + data['font'], color=color)
    return page


def link_plan(doc, pages, entries, *, source_numbering=False):
    links, refs = defaultdict(list), {}
    named = None
    for before, after in pages.items():
        page = doc[before - 1]
        page_chars = None
        for link in page.get_links():
            anchor = link['from']
            hits = [key for key, frag in entries[before].items() if anchor.intersects(fitz.Rect(frag['box']))]
            if len(hits) > 1:
                if page_chars is None:
                    page_chars = glyphs(page)
                physical_hits = [key for key in hits if any(anchor.contains((char.box.tl + char.box.br) / 2)
                                 for char in fragment_glyphs(page_chars, entries[before][key]))]
                if physical_hits:
                    hits = physical_hits
            key = hits[0] if len(hits) == 1 else None
            kind = link['kind']
            if kind == fitz.LINK_URI:
                target = {'kind': kind, 'uri': safe_uri(link['uri'])}
            elif kind in (fitz.LINK_GOTO, fitz.LINK_NAMED):
                number, point = link.get('page', -1) + 1, link.get('to')
                if kind == fitz.LINK_NAMED:
                    if named is None:
                        named = doc.resolve_names()
                    dest = named.get(link.get('nameddest'), {})
                    number = dest.get('page', -1) + 1
                    point = (fitz.Point(dest['to']) * doc[number - 1].transformation_matrix
                             if number in pages and 'to' in dest else None)
                if number not in pages or not isinstance(point, fitz.Point):
                    raise NativeLayoutError(f'Стр. {before}: нет сохранённой цели внутренней ссылки.')
                target = {'kind': fitz.LINK_GOTO, 'page': pages[number] - 1, 'to': point}
                if source_numbering:
                    target['page_label'] = number
                if key is None and hits and all(toc_entries(entries[before][ident]['text']) for ident in hits):
                    if page_chars is None:
                        page_chars = glyphs(page)
                    makers = []
                    for ident in hits:
                        block = fitz.Rect(entries[before][ident]['box'])
                        rows = defaultdict(list)
                        for char in page_chars:
                            if locate(char, block) and anchor.y0 <= char.origin[1] <= anchor.y1:
                                rows[char.origin[1]].append(char.text)
                        for y, row in rows.items():
                            if re.search(r'\.{4,}' + str(number) + r'$', ''.join(row)):
                                makers.append((anchor.y1-y, ident))
                    makers.sort()
                    if makers and (len(makers) == 1 or makers[1][0] - makers[0][0] > .2):
                        key = makers[0][1]
                if key is not None:
                    ref = number, target.get('page_label', pages[number])
                    if toc_entries(entries[before][key]['text']):
                        target['source_page'] = number
                    elif refs.setdefault(key, ref) != ref:
                        raise NativeLayoutError(f'{key}: неоднозначная ссылка на страницу.')
            else:
                raise NativeLayoutError(f'Стр. {before}: неподдерживаемая аннотация ссылки.')
            links[after].append((key, anchor, target))
    return links, refs


def raster_anchor_ok(page, anchor, chars):
    return (not anchor.is_empty and page.rect.contains(anchor) and not any(locate(char, anchor) for char in chars)
            and not is_unicolor(page.get_pixmap(clip=anchor, colorspace=fitz.csGRAY)))


def unresolved_raster_anchors(source, fragments):
    if not fragments:
        return []
    with Path(source).open('rb') as stream:
        reviewed = RASTER_NOTES.get(hashlib.file_digest(stream, 'sha256').hexdigest(), {})
    by_page = defaultdict(list)
    for key, fragment in fragments.items():
        if key not in reviewed:
            by_page[fragment['page']].append(key)
    unresolved = []
    with _open(source) as doc:
        for number, keys in by_page.items():
            page = doc[number - 1]
            chars = glyphs(page)
            unresolved.extend(key for key in keys if not raster_anchor_ok(page, fitz.Rect(fragments[key]['box']), chars))
    return unresolved


def raster_anchor_candidates(source, fragment, limit):
    """Offer the actual boundaries of nearby PDF graphics."""
    with _open(source) as doc:
        page = doc[fragment['page'] - 1]
        previous = fitz.Rect(fragment['box'])
        neighbourhood = (previous + (-96, -96, 96, 96)) & page.rect
        chars = glyphs(page)
        boxes = [*page.cluster_drawings(), *(fitz.Rect(row['bbox']) for row in page.get_image_info())]
        def distance(box):
            dx = max(previous.x0 - box.x1, box.x0 - previous.x1, 0)
            dy = max(previous.y0 - box.y1, box.y0 - previous.y1, 0)
            return dx + dy, abs((previous.tl + previous.br) / 2 - (box.tl + box.br) / 2), tuple(box)

        possible = {tuple(box & page.rect) for box in boxes if box.intersects(neighbourhood)}
        options, images = [], []
        for box in sorted(map(fitz.Rect, possible), key=distance):
            if len(options) >= limit:
                break
            if (box.width < 10 or box.height < 4 or box.get_area() > .65 * page.rect.get_area()
                    or not raster_anchor_ok(page, box, chars)):
                continue
            options.append({'region_id': f'r{len(options) + 1}', 'box': list(box), 'image': len(options) + 2})
            images.append(page_image(page, box))
        return options, images


def automatic_raster_captions(page, fragments, selected):
    chars = glyphs(page)
    captions = {}
    for key in sorted(selected, key=lambda ident: (fragments[ident]['box'][1], fragments[ident]['box'][0], ident)):
        fragment = fragments[key]
        anchor = fitz.Rect(fragment['box'])
        if not raster_anchor_ok(page, anchor, chars):
            raise NativeLayoutError(f'{key}: область растровой надписи нуждается в подтверждении по оригиналу.')
        captions[key] = raster_caption(fragment, selected[key]), anchor
    return captions


def figure_caption_groups(captions, figures, entries, headings, explained):
    references = []
    for key in headings & entries.keys():
        if match := re.search(r'\(\s*(?:FIG\.|РИС\.)\s*(\d+)\s*\)', entries[key]['text'], re.I):
            references.append((entries[key]['box'][3], match[1]))
    unnumbered, numbered, aliases = [], defaultdict(set), {}
    for _, figure, ids in figures:
        keys = (set(figure.get('translated_labels', [])) | (set(ids) & explained)) & captions.keys()
        if not keys:
            continue
        top = min(captions[key][1].y0 for key in keys)
        prior = max((ref for ref in references if ref[0] <= top), default=None)
        if prior is None:
            unnumbered.append((keys, fitz.Rect(figure['box'])))
        else:
            numbered[prior].update(keys)
    for (_, number), keys in sorted(numbered.items()):
        notes = [key for key in captions if key in keys]
        distinct, area = {}, fitz.Rect()
        for key in notes:
            text, anchor = captions[key]
            area |= anchor
            if text in distinct:
                aliases[key] = distinct[text], anchor
            else:
                distinct[text] = key
        key = notes[0]
        text, anchor = captions[key]
        captions[key] = f'К рис. {number}\n{text}', anchor
        unnumbered.append((set(distinct.values()), area))
    for key in aliases:
        del captions[key]
    return unnumbered, aliases


def check_native_text_directions(source, fragments):
    """Detect unsupported directions before paying for translations."""
    by_page = defaultdict(list)
    for key, fragment in fragments.items():
        if not fragment.get('visual'):
            by_page[fragment['page']].append((key, fitz.Rect(fragment['box'])))
    with _open(source) as doc:
        for number, entries in by_page.items():
            chars = glyphs(doc[number - 1])
            for key, box in entries:
                group = [char for char in chars if locate(char, box)]
                if any(not char.horizontal for char in group) and native_direction(group) is None:
                    raise NativeLayoutError(f'{key} · стр. {number}: неподдерживаемый угол или несколько направлений текста.')


def native_heading_splits(source, fragments):
    """Separate a heading from a body only when the source typography establishes the boundary."""
    by_page = defaultdict(list)
    for key, fragment in fragments.items():
        lines = fragment.get('source_lines', ())
        if (not fragment.get('visual') and len(lines) >= 3
                and 4 <= len(lines[0]['text'].strip()) <= 90 and lines[0]['text'].strip().isupper()):
            by_page[fragment['page']].append((key, fragment, lines))
    verified = {}
    with _open(source) as doc:
        for number, entries in by_page.items():
            chars = glyphs(doc[number - 1])
            for key, fragment, lines in entries:
                if normalize(' '.join(line['text'] for line in lines)) != normalize(fragment['text']):
                    continue
                title = [char for char in chars if locate(char, fitz.Rect(lines[0]['box']))]
                next_line = [char for char in chars if locate(char, fitz.Rect(lines[1]['box']))]
                prose_boxes = [fitz.Rect(line['box']) for line in lines[1:5]]
                prose = [char for char in chars if any(locate(char, box) for box in prose_boxes)]
                if (not title or not next_line or not prose or not all(char.horizontal for char in [*title, *prose])
                        or median(char.size for char in title) < 1.2 * median(char.size for char in prose)
                        or max(char.origin[1] for char in title) >= min(char.origin[1] for char in next_line)):
                    continue
                parts = []
                for kind, piece in (('heading', lines[:1]), ('body', lines[1:])):
                    parts.append({**fragment, 'id': f'{key}.{kind}', 'source_lines': list(piece),
                                  'text': '\n'.join(line['text'].strip() for line in piece),
                                  'box': list(bounds(fitz.Rect(line['box']) for line in piece)),
                                  'layout_parent': key, 'layout_role': kind})
                verified[key] = parts
    return verified


def verify_native(candidate, geometry, toc, annotations, checks, original, pages, masks, *, source_numbering=False):
    with fitz.open(candidate) as doc:
        extracted_glyphs = {}
        if len(doc) != len(geometry) or doc.get_toc() != toc:
            raise NativeLayoutError('Не сохранились страницы или оглавление.')
        if source_numbering and any(doc[after - 1].get_label() != str(before) for before, after in pages.items()):
            raise NativeLayoutError('Метки страниц PDF не совпадают с исходной нумерацией.')
        for number, records in annotations.items():
            page = doc[number-1]
            if tuple(page.rect) != geometry[number]:
                raise NativeLayoutError(f'Стр. {number}: изменилась геометрия исходной страницы.')
            actual = page.get_links()
            for _, anchor, target in records:
                for i, link in enumerate(actual):
                    if (link['kind'] == target['kind'] and
                        max(abs(a-b) for a,b in zip(anchor, link['from'])) < .2 and
                        (link.get('uri') == target['uri'] if target['kind'] == fitz.LINK_URI else
                         link['page'] == target['page'] and
                         max(abs(a-b) for a,b in zip(link['to'], target['to'])) < .2)):
                        actual.pop(i)
                        break
                else:
                    raise NativeLayoutError(f'Стр. {number}: не сохранилась исходная ссылка.')
            if actual:
                raise NativeLayoutError(f'Стр. {number}: найдены непривязанные ссылки.')
        for before, after in pages.items():
            if not _unchanged(_render(original[before - 1]), _render(doc[after - 1]), masks[after]):
                raise NativeLayoutError(f'Стр. {before}: изменилось изображение вне заменяемого текста.')
        for row in checks:
            padding = .03 if 'rotation' in row else .15
            clip = fitz.Rect(row['box']) + (-padding, -padding, padding, padding)
            page = doc[row['output_page'] - 1]
            if 'preserved_figure_callout' in row:
                anchor = fitz.Rect(row['source_box'])
                before = original[row['source_page'] - 1]
                matrix = fitz.Matrix(3, 3)
                if before.get_pixmap(matrix=matrix, clip=anchor).samples != page.get_pixmap(matrix=matrix, clip=anchor).samples:
                    raise NativeLayoutError(f'{row["id"]}: исходный номер выноски изменился.')
                continue
            if 'preserved_raster_label' in row:
                anchor = fitz.Rect(row['preserved_raster_label']['box'])
                before = original[row['source_page'] - 1]
                matrix = fitz.Matrix(3, 3)
                if before.get_pixmap(matrix=matrix, clip=anchor).samples != page.get_pixmap(matrix=matrix, clip=anchor).samples:
                    raise NativeLayoutError(f'{row["id"]}: исходная растровая надпись изменилась.')
            for graphic in row.get('inline_graphics', ()):
                before = original[row['source_page'] - 1]
                matrix = fitz.Matrix(3, 3)
                if before.get_pixmap(matrix=matrix, clip=graphic).samples != page.get_pixmap(matrix=matrix, clip=graphic).samples:
                    raise NativeLayoutError(f'{row["id"]}: изменилась встроенная пиктограмма.')
            step = row.get('preserved_step')
            text = row['text']
            if step:
                text = text.split('\n', 1)[1]
                step_box = fitz.Rect(step['box']) + (-.15, -.15, .15, .15)
                if normalize(page.get_textbox(step_box)) != step['text']:
                    baseline = step.get('baseline')
                    on_baseline = [char for char in glyphs(page) if baseline is not None
                                   and abs(char.origin[1] - baseline) <= .04 and locate(char, step_box)]
                    if ''.join(char.text for char in sorted(on_baseline, key=lambda char: char.origin[0])) != step['text']:
                        raise NativeLayoutError(f'{row["id"]}: не сохранился номер шага.')
            signs = row.get('source_icons', [])
            native_symbols = {icon['text']: icon['encoding'] for icon in signs}
            captured = (' '.join(page.get_textbox(fitz.Rect(box) + (-.15, -.15, .15, .15))
                                 for box in row['text_boxes']) if row.get('separate_captions') else page.get_textbox(clip))
            for char, encoding in native_symbols.items():
                text = text.replace(char, encoding)
            if unicode_normalize('NFC', normalize(captured)) != unicode_normalize('NFC', normalize(text)):
                runs = row.get('verification_rows')
                if runs:
                    number = row['output_page']
                    if number not in extracted_glyphs:
                        extracted_glyphs[number] = glyphs(page)
                    saved = extracted_glyphs[number]
                    for wording, baseline, position, native in runs:
                        area = fitz.Rect(position)
                        chars = [char for char in saved if char.horizontal and abs(char.origin[1] - baseline) < .04
                                 and area.x0 - .04 <= (char.box.x0 + char.box.x1) / 2 <= area.x1 + .04]
                        observed = ''.join(char.text for char in sorted(chars, key=lambda char: char.origin[0]))
                        expected = native[1] if native is not None else re.sub(r'\s+', '', wording)
                        if unicode_normalize('NFC', observed) != unicode_normalize('NFC', expected):
                            raise NativeLayoutError(f'{row["id"]}: сохранённый текст не совпал с переводом.')
                else:
                    raise NativeLayoutError(f'{row["id"]}: сохранённый текст не совпал с переводом.')
            if 'rotation' in row:
                actual = [char for char in glyphs(page) if locate(char, clip)]
                if ORTHOGONAL_ROTATIONS.get(native_direction(actual)) != row['rotation']:
                    raise NativeLayoutError(f'{row["id"]}: угол повёрнутой подписи изменился после сохранения.')


def render_native_edition(source, output, trial, translations, decisions, *, page_cache=None, output_limit=MAX_OUTPUT,
                          deferred_pages=()):
    expected = {row['fragment_id'] for batch in trial.batches for row in batch}
    if set(translations) != expected:
        raise NativeLayoutError('Набор переводов не совпадает с обязательными ID.')
    entries, figures = defaultdict(dict), defaultdict(list)
    prose = {key: group['id'] for group in trial.groups if group.get('kind') in ('body', 'warning')
             for key in group['ids']}
    figure_labels = {key: group['id'] for group in trial.groups
                     if (figure := group.get('figure')) and figure.get('separate_native')
                     for key in group['ids'] + figure.get('labels', [])}
    figure_labels.update({key: frag['connector_diagram'] for key, frag in trial.fragments.items()
                          if frag.get('connector_diagram')})
    warnings = {key for group in trial.groups if group.get('kind') == 'warning' for key in group['ids']}
    headings = {key for group in trial.groups if group.get('kind') == 'heading' for key in group['ids']}
    headings.update(key for key, frag in trial.fragments.items() if frag.get('source_banner_heading'))
    for group in trial.groups:
        figure = group.get('figure')
        if figure:
            figures[figure['page']].append((group['id'], figure, group['ids']))
        for key in group['ids'] + (figure.get('labels', []) if figure else []):
            frag = trial.fragments[key]
            entries[frag['page']][key] = frag
    if not expected <= {key for page in entries.values() for key in page}:
        raise NativeLayoutError('В плане нет всех обязательных ID.')
    pages = {before: after for after, before in enumerate(trial.pages, 1)}
    verified = {link['id']: set(link['english_ids']) for link in trial.duplicates if link.get('verified') is True}
    duplicates = defaultdict(dict)
    for key, decision in decisions.items():
        if decision['action'] == 'duplicate' and trial.fragments[key]['page'] in pages:
            equivalents = verified.get(key)
            if not equivalents or equivalents != set(decision.get('equivalent_ids', ())) or not equivalents <= expected:
                raise NativeLayoutError(f'{key}: нет подтверждённой пары для исключения дубля на сохраняемой странице.')
            fragment = trial.fragments[key]
            duplicates[fragment['page']][key] = fragment
    if not pages:
        raise NativeLayoutError('В издании нет страниц.')
    fonts = {name: fitz.Font(fontfile=str(path)) for name, path in FONT_FILES.items()}
    output = Path(output)
    with Path(source).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    raster = RASTER_NOTES.get(digest, {})
    captions = CAPTION_PAIRS.get(digest, {})
    descriptions = ARTWORK_DESCRIPTIONS.get(digest, {})
    unreadable_circles = UNREADABLE_CIRCLES.get(digest, ())
    translations = dict(translations)
    for key in headings:
        if reused := trial.fragments[key].get('translation_from'):
            if reused not in expected:
                raise NativeLayoutError(f'{key}: отсутствует перевод повторяющегося заголовка.')
            translations[key] = normalize(translations[reused])
    for keys, (old, new) in WARNING_LINES.get(digest, {}).items():
        if tuple(translations.get(key) for key in keys) == old:
            translations.update(zip(keys, new))
    with _open(source) as original, fitz.open() as result, TemporaryDirectory(dir=output.parent) as temp:
        source_numbering = bool(trial.source_pages)
        links, refs = link_plan(original, pages, entries, source_numbering=source_numbering)
        regions, geometry, annotations, checks, masks = [], {}, {}, [], {}
        for before, after in pages.items():
            source_page = original[before - 1]
            if before in deferred_pages:
                insert_native_page(result, source_page)
                continue
            if source_page.rotation:
                raise NativeLayoutError(f'Стр. {before}: повёрнутая страница не поддерживается.')
            geometry[after] = tuple(source_page.rect)
            selected = {key: translations[key] for key in entries[before] if key in translations}
            saved_layout = page_cache.get(before) if page_cache is not None else None
            reused = saved_layout is not None and saved_layout[0] == selected and len(saved_layout) == 5
            if reused:
                _, planned, source_glyphs, untouched, painted = saved_layout
                with fitz.open(stream=painted, filetype='pdf') as cached_page:
                    page = insert_native_page(result, cached_page[0])
            else:
                page = insert_native_page(result, source_page)
                raster_keys = {key for key in selected if entries[before][key].get('visual') and key not in raster}
                # Keep interactive anchors separate even for links without an unambiguous fragment ID.
                page_prose = {key: prose[key] for key in selected if key in prose and not any(
                    anchor.intersects(fitz.Rect(entries[before][key]['box'])) for _, anchor, _ in links[after])}
                explained = set()
                while True:
                    try:
                        planned, source_glyphs, untouched = page_plan(
                            source_page, entries[before], selected, fonts, refs,
                            headings=headings, prose=page_prose, warnings=warnings, page_links=links[after],
                            raster_notes=raster, caption_pairs=captions, figure_labels=figure_labels,
                            unreadable_circles=unreadable_circles, duplicates=duplicates[before],
                            raster_keys=raster_keys | explained)
                        break
                    except NativeLayoutError as exc:
                        key, _, reason = str(exc).partition(': ')
                        if (key not in figure_labels or key in explained or key not in selected
                                or not any(term in reason for term in ('не помещается', 'расширение подписи затрагивает',
                                                                      'расширение строки затрагивает'))):
                            raise
                        fragment = entries[before][key]
                        wording = fragment['text'].strip()
                        area = fitz.Rect(fragment['box'])
                        if (key in raster_keys or key in refs or not 1 <= len(wording) <= 32
                                or '\n' in wording or any(anchor.intersects(area) for _, anchor, _ in links[after])):
                            raise
                        letters = [char for char in glyphs(source_page) if locate(char, area)]
                        if (not letters or not all(char.horizontal for char in letters)
                                or ''.join(char.text for char in letters) != re.sub(r'\s+', '', wording)):
                            raise
                        explained.add(key)
                if raster_keys or explained:
                    automatic = automatic_raster_captions(source_page, entries[before], {key: selected[key] for key in raster_keys})
                    automatic.update({key: (raster_caption(entries[before][key], selected[key]),
                                            fitz.Rect(entries[before][key]['box']))
                                      for key in sorted(explained)})
                    occupied = [fitz.Rect(fragment['box']) for fragment in entries[before].values()]
                    occupied.extend(char.box for char in glyphs(source_page))
                    occupied.extend(fitz.Rect(figure['box']) for _, figure, _ in figures[before])
                    occupied.extend(plan['box'] for plan in planned.values())
                    occupied.extend(anchor for _, anchor, _ in links[after])
                    caption_groups, aliases = figure_caption_groups(automatic, figures[before], entries[before],
                                                                    headings, explained)
                    warnings_near_graphics = {key: entries[before][key]['warning_graphic_box'] for key in raster_keys
                                              if entries[before][key].get('warning_graphic_box')}
                    placed, unplaced = place_raster_captions(source_page, automatic, occupied, fonts['PT'], caption_groups,
                                                            **({'nearby_warnings': warnings_near_graphics}
                                                               if warnings_near_graphics else {}))
                    if unplaced:
                        raise NativeLayoutError(f'{unplaced[0]}: для русского пояснения нет свободного места на стр. {before}.')
                    for key, (owner, anchor) in aliases.items():
                        placed[key] = {**placed[owner], 'raster_anchor': anchor, 'caption_alias': owner}
                    planned.update(placed)
            masks[after] = [c.box for group in source_glyphs.values() for c in group]
            masks[after].extend(source_leader_ink(source_page, source_glyphs))
            masks[after].extend(rect for plan in planned.values() for _, _, rect, _ in plan['rows'])
            if not reused:
                try:
                    page = draw_page(page, planned, source_glyphs, untouched)
                except NativeLayoutError as exc:
                    message = re.sub(r'^Стр\. \d+: ', '', str(exc))
                    raise NativeLayoutError(f'Стр. {before}: {message}') from exc
                if page_cache is not None:
                    with fitz.open() as checkpoint:
                        insert_native_page(checkpoint, page)
                        painted = checkpoint.tobytes(garbage=3, deflate=True)
                    page_cache[before] = (selected, planned, source_glyphs, untouched, painted)
            members = {ref: (owner, boxes, text) for owner, plan in planned.items()
                       for ref, (boxes, text) in plan.get('members', {}).items()}
            for key, frag in entries[before].items():
                plan = planned.get(key)
                if owner := frag.get('logical_owner'):
                    if owner not in planned:
                        raise NativeLayoutError(f'{key}: логическое продолжение не собрано.')
                    regions.append({'id': key, 'kind': 'text', 'source_page': before, 'output_page': after,
                                    'source_box': frag['box'], 'box': list(planned[owner]['box']), 'text': None,
                                    'logical_owner': owner, 'links': []})
                    continue
                box = plan['box'] if plan else fitz.Rect(frag['box'])
                row = {'id': key, 'kind': 'text', 'source_page': before, 'output_page': after,
                       'source_box': frag['box'], 'box': list(box), 'text': plan['text'] if plan else frag['text'], 'links': []}
                if key in descriptions and not plan and frag['text'] == descriptions[key][0]:
                    row.update(kind='graphic', text=None, artwork_description=descriptions[key][1])
                regions.append(row)
                if not plan and (callout := frag.get('preserved_figure_callout')):
                    row['preserved_figure_callout'] = callout
                    checks.append(row.copy())
                if key in members:
                    owner, member_boxes, text = members[key]
                    if key == owner:
                        checks.append({**row, 'verification_rows': planned[key]['rows']})
                    row.update(box=list(bounds(member_boxes)), text=text,
                               text_boxes=[list(box) for box in member_boxes])
                elif plan:
                    if frag.get('logical_members'):
                        row['logical_source_ids'] = frag['logical_members']
                        row['source_box'] = list(bounds(fitz.Rect(entries[before][ident]['box'])
                                                        for ident in frag['logical_members']))
                    if retained := plan.get('retained_trailing_marker'):
                        token, marker_box, marker_keys = retained
                        if not set(marker_keys) <= {char.key for char in glyphs(page)}:
                            raise NativeLayoutError(f'{key}: не сохранился маркер следующего пункта.')
                        row['retained_trailing_marker'] = {'text': token, 'box': list(marker_box)}
                    if plan.get('local_reflow'):
                        row['local_reflow'] = True
                    if 'rotation' in plan:
                        row['rotation'] = plan['rotation']
                    if 'raster_anchor' in plan:
                        row['preserved_raster_label'] = {'box': list(plan['raster_anchor']), 'text': frag['text']}
                        if frag.get('graphic_source_ranges'):
                            row['graphic_source_ranges'] = frag['graphic_source_ranges']
                        if callout := frag.get('caption_callout'):
                            row['preserved_raster_label']['callout'] = callout
                        if reference := frag.get('caption_source_reference'):
                            row['preserved_raster_label']['source_reference'] = reference
                    if 'caption_parts' in plan:
                        row.update(text_boxes=[list(rect) for _, _, rect, _ in plan['rows']], separate_captions=True)
                    if 'styled_rows' in plan:
                        row['text_boxes'] = [list(rect) for _, _, rect, _ in plan['rows']]
                    if plan.get('layout_groups'):
                        row['layout_groups'] = plan['layout_groups']
                    if plan.get('inline_graphics'):
                        row['inline_graphics'] = plan['inline_graphics']
                    if plan.get('table_cells'):
                        row['table_cells'] = plan['table_cells']
                    if plan.get('numbered_source_markers'):
                        if not set(plan['numbered_source_markers']) <= {char.key for char in glyphs(page)}:
                            raise NativeLayoutError(f'{key}: не сохранилась нумерация списка.')
                        row['numbered_source_markers'] = plan['numbered_source_markers']
                    if plan['badge'] is not None:
                        row['preserved_step'] = {'box': list(plan['badge']), 'text': plan['prefix']}
                        if 'marker_baseline' in plan:
                            row['preserved_step']['baseline'] = plan['marker_baseline']
                        row['text'] = plan['prefix'] + '\n' + row['text']
                    icons = [{'text': text, 'encoding': native[1], 'box': list(rect)}
                             for text, _, rect, native in plan['rows'] if native and native[2] is not None]
                    if icons:
                        row['source_icons'] = icons
                    checks.append({**row, 'verification_rows': plan['rows']} if 'rotation' not in plan else row.copy())
                if plan and (marker := plan.get('warning_marker') or plan.get('list_marker')):
                    row['box'] = list(fitz.Rect(row['box']) | marker.box)
                    row['text'] = marker.text + ' ' + row['text']
                    row['text_boxes'] = [list(marker.box), *row.get('text_boxes', [list(plan['box'])])]
            for key, figure, caption_ids in figures[before]:
                regions.append({'id': key, 'kind': 'figure', 'source_page': before, 'output_page': after,
                                'box': figure['box'], 'source_box': figure['box'], 'labels': figure.get('labels', []),
                                'caption_ids': caption_ids,
                                'translated_labels': [ident for ident in figure.get('translated_labels', [])
                                                      if 'raster_anchor' in planned.get(ident, {})],
                                'source_parent': figure.get('source_parent', key)})
            annotations[after] = []
            moved = set()
            for key, anchor, dest in links[after]:
                if key not in planned or 'click_boxes' not in planned[key]:
                    annotations[after].append((key, anchor, dest))
                elif key not in moved:
                    annotations[after].extend((key, box, dest) for box in planned[key]['click_boxes'])
                    moved.add(key)
        if deferred_pages:
            return None
        by_id = {row['id']: row for row in regions}
        by_output_page = {after: before for before, after in pages.items()}
        for after, records in annotations.items():
            for key, anchor, target in records:
                result[after-1].insert_link({'from': anchor, **{k: v for k, v in target.items()
                                                              if k not in ('source_page', 'page_label')}})
                if key not in by_id:
                    continue
                if target['kind'] == fitz.LINK_URI:
                    if target['uri'] not in by_id[key]['links']:
                        by_id[key]['links'].append(target['uri'])
                else:
                    destination_page = target['page'] + 1
                    source_number = by_output_page[destination_page]
                    point = target['to']

                    def distance(item):
                        rect = fitz.Rect(item[1]['box'])
                        return (max(rect.y0 - point.y, point.y - rect.y1, 0),
                                max(rect.x0 - point.x, point.x - rect.x1, 0))

                    dest = min(entries[source_number].items(), key=distance, default=None)
                    old = {'page': source_number, 'to': list(point)}
                    new = {'page': destination_page, 'to': list(point)}
                    if 'page_label' in target:
                        new['page_label'] = target['page_label']
                    if dest:
                        ident, fragment = dest
                        old.update(id=ident, text=fragment['text'])
                        new.update(id=ident, text=by_id[ident]['text'], box=by_id[ident]['box'])
                    info = by_id[key].setdefault('internal_link', {'box': list(anchor), 'boxes': [],
                                                  'source_target': old, 'output_target': new})
                    info['boxes'].append(list(anchor))
                    if 'source_page' in target:
                        by_id[key].setdefault('toc_links', []).append({'box': list(anchor),
                            'source_page': source_number, 'output_page': destination_page,
                            'page_label': target.get('page_label', destination_page)})
        toc = [[level, title, pages[number]] for level, title, number in original.get_toc() if number in pages]
        previous = 0
        for entry in toc:
            entry[0] = previous = min(entry[0], previous + 1)
        result.set_toc(toc)
        if source_numbering:
            result.set_page_labels([{'startpage': after - 1, 'style': 'D', 'firstpagenum': before}
                                    for before, after in pages.items()])
        result.set_metadata({'title': EDITION_TITLE, 'subject': trial.title})
        result.subset_fonts()
        candidate = Path(temp) / 'edition.pdf'
        # Keep image streams distinct. Stream deduplication (garbage=4) can
        # change the rendered colours of inherited artwork in the saved PDF.
        # Identical editions must keep the same QA hash across a resumed run.
        result.save(candidate, garbage=3, deflate=True, no_new_id=True)
        if candidate.stat().st_size > output_limit:
            raise NativeLayoutError('Русское издание превышает лимит отправки.')
        verify_native(candidate, geometry, toc, annotations, checks, original, pages, masks,
                      **({'source_numbering': True} if source_numbering else {}))
        candidate.replace(output)
    return regions


def assemble_native_pass(source, output, trial, translations, decisions, page_cache, *, output_limit=MAX_OUTPUT,
                         deferred_pages=()):
    """Return page plans even when a later page needs shorter text."""
    try:
        regions = render_native_edition(source, output, trial, translations, decisions, page_cache=page_cache,
                                        output_limit=output_limit, deferred_pages=deferred_pages)
    except NativeLayoutError as exc:
        return None, page_cache, str(exc)
    return regions, page_cache, None
