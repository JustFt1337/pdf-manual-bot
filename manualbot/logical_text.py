"""Logical ranges over existing PDF text, with source-bound layout and audit."""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from unicodedata import normalize as unicode_normalize

import pymupdf as fitz

from .native_edition import NativeLayoutError, bounds, draw_page, glyphs, locate, matching_glyph_outlines
from .language import RU_NEGATION
from .pdf import _rgb
from .scoped_translation import validate_translation
from .settings import MIN_FONT_SCALE
from .trial_pdf import FONT_FILES, text_lines


TITLE = re.compile(r'^\s*(?:[A-Z]\.\s+|\(\d+(?:\.\d+)+\)\s+)')
INLINE_BODY = re.compile(r'(?<=[a-z])(?=(?:This|These|When|Connect|Set|Use)\s)')
BREAKS = re.compile(r'\n[ \t]*\n')
SEGMENTATION_VERSION = 2
FORMAT_CONTROLS = dict.fromkeys(map(ord, '\u00ad\u200b\u2060\ufeff'))
LIGATURES = {ord(ch): unicode_normalize('NFKC', ch) for ch in '\ufb00\ufb01\ufb02\ufb03\ufb04\ufb05\ufb06'}
TERMS = {
    'combo input': r'комбинированн\w* вход\w*',
    'headphone output': r'выход\w* для наушников',
    'main outputs': r'основн\w* выход\w*',
    'headphone level': r'Headphone Level',
    'direct mono': r'Direct Mono',
    'direct stereo': r'Direct Stereo',
    'line': r'Line',
    'instrument': r'Instrument',
    'input 1': r'Input 1',
    'input 2': r'Input 2',
    'usb': r'USB',
}


@dataclass(frozen=True)
class Range:
    source_id: str
    start: int
    end: int


@dataclass
class Block:
    role: str
    ranges: list[Range]
    original: str
    translation: str
    glyphs: list = field(default_factory=list)
    cell: tuple | None = None

    def key(self, page, source_namespace=''):
        values = [SEGMENTATION_VERSION, source_namespace, page, [vars(r) for r in self.ranges], self.original]
        return 'logical-' + sha256(json.dumps(values, ensure_ascii=False).encode('utf-8')).hexdigest()


def translation_revision(text):
    return sha256(text.encode('utf-8')).hexdigest()


def review_patch(block, patch, *, page, source_namespace=''):
    """Validate a scoped reply against the exact text that was sent for review."""
    from .full_edition import proposed_text_patches

    key = block.key(page, source_namespace)
    if patch.get('base_revision') != translation_revision(block.translation):
        raise ValueError(f'{key}: текст изменился после отправки на корректуру.')
    content = block.translation.strip()
    if block.role == 'list_item':
        content = content.removeprefix('•').strip()
    if isinstance(patch.get('old'), str) and patch['old'].strip() == content and len(content.split()) > 4:
        raise ValueError(f'{key}: правка охватывает весь текст блока.')
    batch = [{'id': key, 'source': block.original}]
    reply = proposed_text_patches({'patches': [patch]}, batch, {key: block.translation})
    edited = validate_translation(reply, batch)[key]
    if len(RU_NEGATION.findall(edited)) != len(RU_NEGATION.findall(block.translation)):
        raise ValueError(f'{key}: изменилось число отрицаний в переводе.')
    return edited


def compact(value):
    return ''.join(unicode_normalize('NFKC', value).split())


def normalize_source(text):
    text = re.sub(r'(?<=\w)\u00ad[ \t]*\r?\n[ \t]*(?=[a-z])', '', text)
    return text.translate(FORMAT_CONTROLS).translate(LIGATURES)


NUMBERED_LINE = re.compile(r'(?m)^[ \t]*(\d{1,2}\.)[ \t]*(?=\r?$)')
LIST_PREFIX = re.compile(r'^(\d{1,2}\.|•)(?:\s+|$)')


def layout_target_parts(text):
    """Keep a paragraph's marker with its wording when PDF extraction split them."""
    target = []
    marker = ''
    for line in (line.strip() for line in text.splitlines() if line.strip()):
        if marker:
            line = f'{marker} {line}'
            marker = ''
        elif LIST_PREFIX.fullmatch(line):
            marker = line
            continue
        prefix = LIST_PREFIX.match(line)
        target.append((prefix[1] if prefix else '', line[prefix.end():] if prefix else line))
    return target if not marker else []


def numbered_ranges(text):
    markers = list(NUMBERED_LINE.finditer(text))
    if len(markers) < 2 or not text[:markers[0].start()].strip():
        return []
    scalars = [int(marker[1][:-1]) for marker in markers]
    if scalars != list(range(scalars[0], scalars[0] + len(scalars))):
        return []
    result = [('', text[:markers[0].start()].strip())]
    for index, marker in enumerate(markers):
        end = markers[index+1].start() if index+1 < len(markers) else len(text)
        result.append((marker[1], text[marker.end():end].strip()))
    return result if all(body for _, body in result) else []


def source_logical_plan(fragments, decisions, namespace):
    """Project immutable fragments onto translation units and retain every source range."""
    fragments = {key: dict(row) for key, row in fragments.items()}
    rows = [row for key, row in fragments.items() if decisions[key]['action'] == 'translate' and not row.get('visual')]
    units, consumed = {}, set()
    for head in rows:
        if head['id'] in consumed:
            continue
        chain = [head]
        while re.search(r'[^\W\d_]\u00ad\s*$', chain[-1]['text']):
            last = chain[-1]
            left = fitz.Rect(last['box'])
            matches = []
            for other in rows:
                if (other['id'] in consumed or other in chain or other['page'] != head['page']
                        or other.get('cell_box') != head.get('cell_box') or not re.match(r'[a-z]', other['text'].lstrip())):
                    continue
                right = fitz.Rect(other['box'])
                last_art = set(last.get('artwork_ids', ()))
                other_art = set(other.get('artwork_ids', ()))
                same_artwork = (last_art & other_art or not (last_art or other_art)
                                and abs(right.x0 - left.x0) <= .5 * min(left.height, right.height))
                if not same_artwork:
                    continue
                if (0 < right.y0-left.y0 <= min(left.height, right.height)*1.5
                        and min(left.x1, right.x1)-max(left.x0, right.x0) >= .7*min(left.width, right.width)):
                    matches.append(other)
            if len(matches) != 1:
                break
            chain.append(matches[0])
        ranges = [Range(row['id'], 0, len(row['text'])) for row in chain]
        logical = normalize_source('\n'.join(row['text'].rstrip() for row in chain))
        ident = Block('paragraph', ranges, logical, '').key(head['page'], namespace)
        head['logical_unit'] = ident
        if len(chain) > 1:
            head.update(logical_text=logical, logical_members=[row['id'] for row in chain])
        for row in chain[1:]:
            row['logical_owner'] = head['id']
            consumed.add(row['id'])
        units[ident] = {'owner': head['id'], 'ranges': [vars(r) for r in ranges], 'text': logical}
    return fragments, units


def spans(text, *, source):
    cuts = {0, len(text)}
    for gap in BREAKS.finditer(text):
        cuts.update((gap.start(), gap.end()))
    for start, end in zip(sorted(cuts), sorted(cuts)[1:]):
        chunk = text[start:end]
        if not TITLE.match(chunk):
            continue
        boundary = INLINE_BODY.search(chunk) if source else re.search(r'\n(?=\S)', chunk)
        if boundary:
            cuts.add(start + boundary.start())
    offsets = sorted(cuts)
    for start, end in zip(offsets, offsets[1:]):
        value = text[start:end]
        if value.strip():
            trim = len(value) - len(value.lstrip())
            stop = start + len(value.rstrip())
            start += trim
            yield start, stop, text[start:stop]


def block_role(text):
    if TITLE.match(text):
        return 'heading'
    if text.startswith('•'):
        return 'list_item'
    return 'paragraph'


def logical_blocks(fragments, paid, characters):
    blocks, coverage = [], {}
    seen = set()
    inventoried = set()
    for fragment in fragments:
        key, original = fragment['id'], fragment['text']
        if key in inventoried:
            raise NativeLayoutError(f'{key}: повторный исходный ID.')
        inventoried.add(key)
        if key not in paid:
            continue
        record = paid[key]
        if compact(original) != compact(record['source']):
            raise NativeLayoutError(f'{key}: оплаченный перевод связан с другим исходным текстом.')
        source_parts = list(spans(original, source=True))
        target_parts = list(spans(record['translation'], source=False))
        physical = [glyph for glyph in characters if locate(glyph, fitz.Rect(fragment['box']))]
        if (len(source_parts) != len(target_parts) or
                compact(original) != compact(''.join(glyph.text for glyph in physical))):
            raise NativeLayoutError(f'{key}: логические диапазоны нельзя однозначно связать с глифами.')
        cursor = 0
        covered = set()
        for (start, end, eng), (_, _, rus) in zip(source_parts, target_parts):
            role = block_role(eng)
            if block_role(rus) != role:
                raise NativeLayoutError(f'{key}: не совпал тип логического блока.')
            width = len(compact(eng))
            subset, count = [], 0
            while count < width and cursor < len(physical):
                glyph = physical[cursor]
                subset.append(glyph)
                cursor += 1
                count += len(compact(glyph.text))
            if count != width or compact(''.join(g.text for g in subset)) != compact(eng):
                raise NativeLayoutError(f'{key}: нет точной привязки диапазона {start}–{end}.')
            for glyph in subset:
                if glyph.key in seen:
                    raise NativeLayoutError(f'{key}: глиф привязан дважды.')
                seen.add(glyph.key)
            covered.update(range(start, end))
            mapping = Range(key, start, end)
            previous = blocks[-1] if blocks else None
            cell = tuple(fragment['cell_box']) if fragment.get('cell_box') else None
            continues = previous and (
                bounds(glyph.box for glyph in previous.glyphs).x0 - subset[0].size
                <= bounds(glyph.box for glyph in subset).x1
                and subset[0].origin[0] < previous.glyphs[-1].box.x1)
            if (role == 'paragraph' and previous and previous.role == role
                    and cell == previous.cell and continues
                    and eng[0].islower() and rus[0].islower()
                    and not previous.original.endswith(('.', '!', '?', ':', ';'))
                    and 0 <= subset[0].origin[1] - previous.glyphs[-1].origin[1] <= 2.5 * subset[0].size
                    and previous.ranges[-1].source_id != key):
                previous.ranges.append(mapping)
                previous.original += ' ' + eng
                previous.translation += ' ' + rus
                previous.glyphs.extend(subset)
            else:
                blocks.append(Block(role, [mapping], eng, rus, subset, cell))
        if cursor != len(physical) or any(i not in covered for i, char in enumerate(original) if not char.isspace()):
            raise NativeLayoutError(f'{key}: логические диапазоны не покрывают весь фрагмент.')
        coverage[key] = sorted(covered)
    if set(paid) != set(coverage):
        raise NativeLayoutError('У части оплаченного перевода отсутствует неизменяемый исходный ID.')
    return blocks


def source_emphasis(page, blocks):
    drawings = page.get_drawings()
    spans = matching_glyph_outlines(page, {str(n): row.glyphs for n, row in enumerate(blocks)}, drawings)
    stroke_bounds = [item['rect'] for item, _ in spans.values()]
    # Some PDFs thicken glyphs with a separate PDF text-stroke operation.
    text_strokes = {(chr(code), tuple(round(n, 2) for n in origin), span['font'])
                    for span in page.get_texttrace()
                    if span['type'] == 1 and 0 < (span.get('linewidth') or 0) <= .08 * span['size']
                    for code, _, origin, _ in span['chars'] if 0 <= code <= 0x10ffff}
    for block in blocks:
        mask = []
        for glyph in block.glyphs:
            ink = glyph.bold or (*glyph.key, glyph.font) in text_strokes or any(
                (glyph.box + (-.25, -.25, .25, .25)).contains(stroke) for stroke in stroke_bounds)
            mask.extend([ink] * len(compact(glyph.text)))
        yield mask


def emphasized_terms(block, text, ink_mask):
    marked = set()
    for english, pattern in TERMS.items():
        sources = list(re.finditer(r'(?<!\w)' + re.escape(english) + r'(?!\w)', block.original, re.I))
        destinations = list(re.finditer(r'(?<!\w)(?:' + pattern + r')(?!\w)', text, re.I))
        if not destinations or not sources:
            continue
        flags = [any(ink_mask[len(compact(block.original[:m.start()])):len(compact(block.original[:m.end()]))])
                 for m in sources]
        if len(destinations) == len(flags):
            marked.update(m.span() for m, is_bold in zip(destinations, flags) if is_bold)
        elif all(flags):
            marked.update(m.span() for m in destinations)
    return sorted(marked)


def horizontal_lanes(blocks):
    """Extend demonstrated column boundaries over vertically staggered paragraphs."""
    boxes = [bounds(g.box for g in block.glyphs) for block in blocks]
    lanes = []
    for i, box in enumerate(boxes):
        size = blocks[i].glyphs[0].size
        left, right = float('-inf'), float('inf')
        for j, neighbor in enumerate(boxes):
            heading, body = sorted((i, j))
            inline = (body == heading + 1 and blocks[heading].role == 'heading'
                      and blocks[heading].ranges[-1].source_id == blocks[body].ranges[0].source_id)
            if (i == j or inline or blocks[i].cell or blocks[j].cell
                    or min(box.y1, neighbor.y1) <= max(box.y0, neighbor.y0)):
                continue
            if neighbor.x0 - box.x1 >= size:
                right = min(right, neighbor.x0 - size / 3)
            if box.x0 - neighbor.x1 >= size:
                left = max(left, neighbor.x1 + size / 3)
        lanes.append((left, right))
    observed = tuple(lanes)
    column_groups = []
    for i in sorted(range(len(boxes)), key=lambda index: boxes[index].x0):
        if blocks[i].cell or blocks[i].role != 'paragraph':
            continue
        scale = blocks[i].glyphs[0].size
        if column_groups and boxes[i].x0 - boxes[column_groups[-1][0]].x0 <= scale * .35:
            column_groups[-1].append(i)
        else:
            column_groups.append([i])
    repeated = [(bounds(boxes[i] for i in group), group) for group in column_groups if len(group) >= 2]
    for n, (left_column, members) in enumerate(repeated):
        for right_column, _ in repeated[n + 1:]:
            if left_column.y0 >= right_column.y1 or right_column.y0 >= left_column.y1:
                continue
            scale = min(blocks[i].glyphs[0].size for i in members)
            if right_column.x0 - left_column.x1 >= scale:
                for i in members:
                    old_left, old_right = lanes[i]
                    lanes[i] = old_left, min(old_right, right_column.x0 - scale / 3)
    for i, box in enumerate(boxes):
        if blocks[i].cell:
            continue
        scale = blocks[i].glyphs[0].size
        related = [observed[j] for j, neighbor in enumerate(boxes)
                   if not blocks[j].cell and abs(neighbor.x0 - box.x0) <= scale * .35
                   and observed[j][0] < box.x0 and box.x1 <= observed[j][1]]
        if related:
            lanes[i] = (max(lanes[i][0], *(left for left, _ in related)),
                        min(lanes[i][1], *(right for _, right in related)))
    return boxes, lanes


def render_logical_page(pdf, page, blocks, characters, *, obstacles, source_page=None, source_namespace=''):
    """Lay out original logical bands and replace only their verified source glyphs."""
    fonts = {name: fitz.Font(fontfile=str(FONT_FILES[name])) for name in ('PT', 'PTBold')}
    original_drawings = len(page.get_drawings())
    ink_style = list(source_emphasis(page, blocks))
    planned, redactions, render_report = {}, {}, []
    bodies = [g for block in blocks if block.role == 'paragraph' and block.cell is None for g in block.glyphs]
    bodies = bodies or [g for block in blocks for g in block.glyphs]
    right = max(g.box.x1 for g in bodies)
    body_left = min(g.origin[0] for g in bodies)
    list_margins = sorted({round(block.glyphs[1].origin[0], 1) for block in blocks
                           if block.role == 'list_item' and len(block.glyphs) > 1})
    rectangles, lanes = horizontal_lanes(blocks)
    replaceable = {glyph.key for block in blocks for glyph in
                   (block.glyphs[1:] if block.role == 'list_item' else block.glyphs)}
    retained = [glyph.box for glyph in characters if glyph.key not in replaceable]
    placements = []
    for i, block in enumerate(blocks):
        key = block.key(source_page if source_page is not None else page.number + 1, source_namespace)
        is_list = block.role == 'list_item'
        selected = block.glyphs[1:] if is_list else block.glyphs
        if is_list and block.glyphs[0].text != '•':
            raise NativeLayoutError(f'{key}: отсутствует исходный маркер списка.')
        redactions[key] = selected
        raw = ' '.join(block.translation.split())
        text = re.sub(r'^•\s+', '', raw) if is_list else raw
        # Accept the known paid model text at the logical scope, including units and marked controls.
        check_id = {'id': key, 'source': block.original}
        validate_translation({'blocks': [{'id': key, 'translation': raw, 'status': 'translated'}]}, [check_id])
        first = selected[0]
        source_box = bounds(g.box for g in selected)
        left = first.origin[0]
        if block.role == 'paragraph' and not block.cell:
            left = max(body_left, min(g.origin[0] for g in selected))
        lane_left, lane_right = lanes[i]
        limit = min(right, lane_right)
        floor = 0
        if block.cell:
            cell = fitz.Rect(block.cell)
            left = max(left, cell.x0 + 1)
            limit, floor = cell.x1 - 1, cell.y0 + 1
        for obstacle in obstacles:
            if source_box.y0 < obstacle.y1 and first.origin[1] < obstacle.y1 and obstacle.x0 > left:
                if source_box.y1 > obstacle.y0:
                    limit = min(limit, obstacle.x0 - 4)
        successors = [(j, following) for j, following in enumerate(rectangles[i + 1:], i + 1)
                      if following.x0 < lane_right and following.x1 > lane_left
                      and following.y0 >= rectangles[i].y0 - 1
                      and (block.cell is None or block.cell == blocks[j].cell)]
        next_top = (min(following.y0 for _, following in successors) if successors
                    else source_box.y1 + 6)
        if successors and next_top < first.origin[1] + 1:
            # Inline heading and body share a source baseline. Keep the heading in that band.
            if block.role != 'heading':
                raise NativeLayoutError(f'{key}: конфликт вертикальных исходных полос.')
            next_top = first.origin[1] + 4
        if block.cell:
            next_top = min(next_top, cell.y1 - 1)
        inks = ink_style[i]
        bold_block = block.role == 'heading' or sum(inks) >= .9 * len(inks)
        emphasis = [] if bold_block else emphasized_terms(block, text, inks)

        def pieces(line, offset):
            default = 'PTBold' if bold_block else 'PT'
            cursor = 0
            for start, end in emphasis:
                start = max(start - offset, 0)
                end = min(end - offset, len(line))
                if cursor < end and start < end:
                    if cursor < start:
                        yield line[cursor:start], default
                    yield line[max(cursor, start):end], 'PTBold'
                    cursor = end
            if cursor < len(line):
                yield line[cursor:], default

        def measure(line, size):
            # Use a conservative width during wrapping when a term may be bold.
            font = 'PTBold' if bold_block or emphasis else 'PT'
            return fonts[font].text_length(line, fontsize=size)

        color = _rgb(first.color)
        minimum = first.size * MIN_FONT_SCALE
        sizes = [first.size - .25 * step for step in range(int((first.size - minimum) / .25) + 1)]
        previous_bottom = max((rect.y1 for rect in placements if rect.x1 > left and rect.x0 < limit),
                              default=floor)
        guarded = [rect for rect in (*obstacles, *retained, *placements)
                   if rect.x1 > left and rect.x0 < limit]

        def place_lines(bottom):
            for size in dict.fromkeys([*sizes, minimum]):
                top = max(first.origin[1], previous_bottom + size * .78 + .6)
                try:
                    lines = text_lines(text, lambda line: measure(line, size), limit - left - .2, key)
                except ValueError:
                    continue
                if top + (len(lines) - 1) * size * 1.18 + size * .26 <= bottom:
                    return size, top, lines
            return None

        fitted = place_lines(next_top + (0 if block.cell else .3))
        local_reflow = False
        if fitted is None and block.role in ('paragraph', 'list_item') and not block.cell:
            # Use at most one extra line in the same lane, stopping at protected ink.
            bottom = min(next_top + first.size * 1.18, page.rect.y1 - first.size,
                         *(rect.y0 - .5 for rect in guarded if rect.y0 >= next_top))
            if bottom > next_top:
                fitted = place_lines(bottom)
                local_reflow = fitted is not None
        if fitted is None:
            raise NativeLayoutError(f'{key}: текст не помещается при допустимом кегле. '
                                    'Требуется компактная редактура или локальный Reflow.')
        size, top, lines = fitted
        parts = []
        bold_count = 0
        offset = 0
        for j, line in enumerate(lines):
            baseline, x = top + j * size * 1.18, left
            for part, font in pieces(line, offset):
                if any(not fonts[font].has_glyph(ord(char)) for char in part if not char.isspace()):
                    raise NativeLayoutError(f'{key}: неподдерживаемый типографический знак.')
                w = fonts[font].text_length(part, fontsize=size)
                rect = fitz.Rect(x, baseline - size * .78, x + w, baseline + size * .26)
                if (not page.rect.contains(rect) or (block.cell and not cell.contains(rect))
                        or any(rect.intersects(row) for row in guarded)):
                    raise NativeLayoutError(f'{key}: наложение на исходную графику.')
                parts.append({'font': font, 'size': size, 'color': color, 'rows': [(part, baseline, rect, None)]})
                bold_count += font == 'PTBold'
                x += w
            offset += len(line) + 1
        rows = [part['rows'][0] for part in parts]
        placements.append(bounds(row[2] for row in rows))
        planned[key] = {'font': 'PT', 'size': size, 'rows': rows, 'caption_parts': parts}
        render_report.append({'id': key, 'display_order': i + 1, 'role': block.role,
                              'translation_revision': translation_revision(block.translation),
                              'patch_text': block.translation, 'local_reflow': local_reflow,
                              'ranges': [vars(item) for item in block.ranges],
                              'source': block.original, 'output': raw, 'left': left,
                              'font_size': size, 'source_font_size': first.size, 'right_limit': limit,
                              'list_level': list_margins.index(round(left, 1)) + 1 if is_list else None,
                              'source_box': list(source_box | block.glyphs[0].box),
                              'baselines': [top + j * size * 1.18 for j in range(len(lines))],
                              'box': list(bounds(row[2] for row in rows)), 'bold_runs': bold_count})
    replaced = {glyph.key for group in redactions.values() for glyph in group}
    unchanged = Counter(glyph.key for glyph in characters if glyph.key not in replaced)
    page = draw_page(page, planned, redactions, unchanged)
    return page, {'blocks': render_report, 'body_right': right, 'source_vector_paths': original_drawings,
                  'output_vector_paths': len(page.get_drawings())}
