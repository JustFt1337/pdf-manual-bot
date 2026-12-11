"""Conservative PDF editing: original pages remain the source of graphics."""
from pathlib import Path
from dataclasses import replace
import re
import base64

import pymupdf as f
from PIL import Image, ImageChops, ImageDraw

from . import inline_symbols, link_layout, region_layout
from .analysis import profile_page, strategy_for
from .continuation import append_preview_note, append_translations, verify_appendix
from .publishing import preview_details
from .preflight import source_issues
from .settings import ASSETS, MAX_SOURCE_BYTES, MAX_PAGES, Footer
from .types import Block, PagePlan, Issue, Report
from .language import CRITICAL, PANEL, protected
from .layout import context as layout_context, fit_suggestions, local_options


def _remove_labels(text):
    return PANEL.sub('', text)

FONT_DIR = ASSETS / 'fonts'


def _fonts():
    return {style: f.Font(fontfile=str(FONT_DIR / f'PTSans-{style}.ttf'))
            for style in ('Regular', 'Bold', 'Italic', 'BoldItalic')}


def _open(source):
    if Path(source).stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError(f'PDF превышает внутренний лимит {MAX_SOURCE_BYTES // 1_000_000} МБ.')
    with open(source, 'rb') as stream:
        if not stream.read(1024).lstrip().startswith(b'%PDF-'):
            raise ValueError('Файл не похож на PDF.')
    d = f.open(source)
    if not d.is_pdf or d.is_encrypted or not 1 <= len(d) <= MAX_PAGES or d.get_sigflags() > 0:
        d.close()
        raise ValueError(f'Нужен неподписанный PDF без пароля, до {MAX_PAGES} страниц.')
    return d


def validate_source(source):
    with open(source, 'rb') as stream:
        if not stream.read(1024).lstrip().startswith(b'%PDF-'):
            raise ValueError('Файл не похож на PDF.')
    with f.open(source) as doc:
        if not doc.is_pdf:
            raise ValueError('Не удалось открыть исходный PDF.')


def _footer(p, occupied, footer, font):
    if not footer.url or not p.number or p.rotation:
        return None, False
    existing = [f.Rect(q) for q in p.search_for(footer.label) if q.y0 > p.rect.y1 - 65]
    if existing:
        matching = [l for l in p.get_links() if f.Rect(l['from']).intersects(existing[0])]
        if len(existing) == 1 and (not matching or (len(matching) == 1 and matching[0].get('uri') == footer.url)):
            return tuple(existing[0]), True
        return None, False
    h, w = p.rect.height, p.rect.width
    if any(not font.has_glyph(ord(c)) for c in footer.label):
        return None, False
    tw = font.text_length(footer.label, fontsize=8)
    for y in (h-24, h-16, h-35, h-47):
        for x in ((w-tw)/2, 24, w-24-tw):
            r = f.Rect(x-2, y-10, x+tw+2, y+3)
            if r.x0 < 5 or r.x1 > w-5 or r.y0 < 5 or r.y1 > h-5:
                continue
            if not any(r.intersects(f.Rect(o)) for o in occupied):
                return tuple(r), False
    return None, False


LANGUAGE_TABS = frozenset('english deutsch español français italiano português nederlands polski русский 日本語 中文 简体中文 繁體中文 한국어'.split())
DOCUMENT_CODE = re.compile(r'(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]{4,}(?:-[A-Z0-9]+)+(?:\s+\d{2}/\d{2,4})?')
PANEL_ABBREVIATION = re.compile(r'\([A-Z]{1,3}\)')
MARKET_LABEL = re.compile(r'(?:USA|US|Canada|UK|EU)(?:\s*/\s*(?:USA|US|Canada|UK|EU))+')
ADDRESS = re.compile(r'(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]+')
COPYRIGHT_NOTICE = re.compile(r"©\s*\d{4}\s+(?:[A-Z][\w&.'’-]*\s+){1,8}(?:Corporation|Inc\.?|Ltd\.?|LLC|GmbH)")
UK_COMPANY_ADDRESS = re.compile(
    r'(?P<company>[\w .&’\'-]+?)\s+(?:Ltd\.?|Limited)\s*,[^\n!?;]+\b[A-Z]{1,2}\d[A-Z0-9]?\s+\d[A-Z]{2}\s*,\s*UK'
)


def _margin_language(p, line):
    if p.rotation or abs(line['dir'][1]) < .98:
        return False
    text = ' '.join(sp['text'].strip() for sp in line['spans'] if sp['text'].strip())
    if text.casefold() not in LANGUAGE_TABS:
        return False
    r = f.Rect(line['bbox'])
    margin = min(32, p.rect.width * .055)
    return r.x1 < p.rect.x0+margin or r.x0 > p.rect.x1-margin


def _separate_columns(lines):
    """Split a PDF block only when separate horizontal lines form distinct columns."""
    if len(lines) < 2 or any(line['dir'][0] < .999 or abs(line['dir'][1]) >= .01 for line in lines):
        return [lines]
    groups = []
    right = float('-inf')
    for line in sorted(lines, key=lambda item: item['bbox'][0]):
        left, _, edge, _ = line['bbox']
        height = line['bbox'][3] - line['bbox'][1]
        if left - right >= min(18, max(14, 1.4 * height)):
            groups.append([])
        groups[-1].append(line)
        right = max(right, edge)
    if len(groups) == 1:
        return [lines]
    for first, second in zip(groups, groups[1:]):
        first_top = min(line['bbox'][1] for line in first)
        first_bottom = max(line['bbox'][3] for line in first)
        second_top = min(line['bbox'][1] for line in second)
        second_bottom = max(line['bbox'][3] for line in second)
        if first_bottom <= second_top or second_bottom <= first_top:
            return [lines]
    return [sorted(group, key=lambda item: item['bbox'][1]) for group in groups]


def _visible_drawings(page):
    if page.rotation:
        return page.get_drawings()
    bounds = page.rect + (.05, .05, -.05, -.05)
    ancestors, drawings = [], []
    for drawing in page.get_drawings(extended=True):
        level = drawing['level']
        while ancestors and ancestors[-1]['level'] >= level:
            ancestors.pop()
        if drawing['type'] in ('clip', 'group'):
            ancestors.append(drawing)
            continue
        if (drawing['type'] == 'f' and drawing['fill_opacity'] == 1
                and len(drawing['items']) == 1 and drawing['items'][0][0] == 're'
                and bounds in drawing['rect']
                and all(item['type'] == 'clip' and len(item['items']) == 1 and item['items'][0][0] == 're'
                        and bounds in item['scissor'] for item in ancestors)):
            drawings.clear()
        drawings.append(drawing)
    return drawings


def _number_badge(lines):
    items = [s for line in lines for s in line['spans'] if s['text'].strip()]
    if len(items) < 2 or any(line['dir'] != (1, 0) for line in lines):
        return None
    marker, body = items[:2]
    if (marker['color'] != 0xffffff or body['color'] == marker['color']
            or not re.fullmatch(r'[0-9]{1,2}', marker['text'].strip())
            or not re.search(r'[A-Za-z]', ' '.join(span['text'] for span in items[1:]))):
        return None
    gap = body['bbox'][0] - marker['bbox'][2]
    if not 0 <= gap <= 3 * marker['size'] or abs(marker['origin'][1] - body['origin'][1]) > .35 * marker['size']:
        return None
    return marker


def _join_bullet_continuations(plan):
    merged = []
    for block in plan.blocks:
        if merged and (previous := merged[-1]).mode == block.mode == 'inline':
            # A lower-case continuation aligned with a split bullet is part of the same instruction.
            if (previous.source.startswith(('¹ ', '• ')) and not re.search(r'[.!?:;]$', previous.source)
                    and len(previous.source_boxes) >= 2 and block.source[:1].islower()
                    and previous.style == block.style and previous.color == block.color
                    and abs(previous.size-block.size) < .3
                    and abs(previous.source_boxes[1][0]-block.box[0]) < 1
                    and 0 <= block.box[1]-previous.box[3] <= previous.size*.5):
                anchor, *boxes = previous.source_boxes
                bounds = f.Rect(boxes[0])
                for box in (*boxes[1:], *block.source_boxes):
                    bounds |= f.Rect(box)
                plan.preserved_spans.setdefault('bullet', []).append(anchor)
                source = previous.source[2:] + ' ' + block.source
                merged[-1] = replace(previous, source=source, box=tuple(bounds), anchor=anchor,
                                     source_boxes=(*boxes,*block.source_boxes),
                                     critical=previous.critical or block.critical, preserve=protected(source))
                continue
        merged.append(block)
    plan.blocks = merged


def _preserve_bullet_marks(plan):
    for i, block in enumerate(plan.blocks):
        if (block.mode != 'inline' or block.anchor or len(block.source_boxes) < 2
                or not block.source.startswith(('¹ ', '• '))):
            continue
        marker, *boxes = block.source_boxes
        mark = f.Rect(marker)
        if mark.width > block.size or not 0 <= boxes[0][0] - mark.x1 <= block.size:
            continue
        bounds = f.Rect(boxes[0])
        for box in boxes[1:]:
            bounds |= f.Rect(box)
        plan.preserved_spans.setdefault('bullet', []).append(marker)
        plan.blocks[i] = replace(block, source=block.source[2:], box=tuple(bounds),
                                 source_boxes=tuple(boxes), anchor=marker)


def inspect(source, footer=Footer()):
    output = []
    font = _fonts()['Regular'] if footer.url else None
    with _open(source) as doc:
        for p in doc:
            if max(p.rect.width, p.rect.height) > 1800:
                raise ValueError('Слишком большой формат страницы для первой версии.')
            profile = profile_page(p)
            raw = p.get_text('dict', flags=f.TEXTFLAGS_DICT & ~f.TEXT_PRESERVE_IMAGES)['blocks']
            spans = [tuple(s['bbox']) for b in raw for l in b['lines'] for s in l['spans'] if s['text'].strip()]
            images = [im['bbox'] for im in p.get_image_info()]
            graphics = images[:]
            for g in _visible_drawings(p):
                r = g['rect']
                if g['type'] == 'f' and r.get_area() > p.rect.get_area() * .48:
                    continue
                pad = max(.6, (g.get('width') or 0)/2)
                graphics.append(tuple(r + (-pad,-pad,pad,pad)))
            links = [tuple(l['from']) for l in p.get_links()]
            links += [tuple(a.rect) for a in (p.annots() or ())]
            links += [tuple(a.rect) for a in (p.widgets() or ())]
            reserved, existing = _footer(p, spans + graphics + links, footer, font) if font else (None, False)
            ambiguous = any(a.type[0] == f.PDF_ANNOT_REDACT for a in (p.annots() or ()))
            safety_page = any(re.search(r'IMPORTANT\s+SAFETY|SAFETY\s+INFORMATION', ' '.join(s['text'] for s in l['spans']), re.I) for b in raw for l in b['lines'])
            page = PagePlan(p.number+1, [], graphics, links, reserved, existing, bool(spans), ambiguous,
                            source_spans=tuple(spans))
            page.layout_strategy = strategy_for(profile)
            page.complexity = profile.complexity
            page.region_count = len(profile.regions)
            merged_tables = [f.Rect(region.bbox) for region in profile.regions
                             if region.kind == 'table' and region.merged]
            companies = set()
            for block in raw:
                address = ' '.join(s['text'].strip() for line in block['lines'] for s in line['spans']
                                   if s['text'].strip())
                if match := UK_COMPANY_ADDRESS.fullmatch(address):
                    companies.add(match['company'].casefold())
            column_blocks = (
                (f'p{p.number+1:03}-b{index:03}' + (f'-c{column:02}' if column > 1 else ''), group)
                for index, block in enumerate(raw, 1)
                for column, group in enumerate(_separate_columns(block['lines']), 1)
            )
            for block_id, column_lines in column_blocks:
                lines = []
                for line in column_lines:
                    if _margin_language(p,line):
                        page.preserved_spans.setdefault('language_tab', []).extend(
                            tuple(s['bbox']) for s in line['spans'] if s['text'].strip())
                    else:
                        lines.append(line)
                if len(lines) > 1 and all(line['dir'] == (1, 0) for line in lines):
                    # PyMuPDF can group a standalone address with the prose above it.
                    last = lines[-1]
                    address_spans = [s for s in last['spans'] if s['text'].strip()]
                    if (len(address_spans) == 1 and ADDRESS.fullmatch(address_spans[0]['text'].strip())
                            and last['bbox'][1] >= max(line['bbox'][3] for line in lines[:-1])):
                        page.preserved_spans.setdefault('address', []).append(tuple(address_spans[0]['bbox']))
                        lines.pop()
                marker = _number_badge(lines) if lines else None
                anchor = tuple(marker['bbox']) if marker is not None else None
                if anchor:
                    page.preserved_spans.setdefault('step_badge', []).append(anchor)
                items = [s for l in lines for s in l['spans'] if s is not marker and s['text'].strip()]
                text = ' '.join(s['text'].strip() for s in items)
                if not items:
                    continue
                boxes = tuple(tuple(s['bbox']) for s in items)
                if not re.search(r'[A-Za-z]{2}', text):
                    page.preserved_spans.setdefault('no_latin_words', []).extend(boxes)
                    continue
                if re.search(r'[А-Яа-яЁё]', text):
                    if not re.search(r'[A-Za-z]{2}', _remove_labels(text)):
                        page.preserved_spans.setdefault('russian_with_panel_labels', []).extend(boxes)
                    # A mixed span has no reliable boundary for redaction yet.
                    continue
                box = f.Rect(boxes[0])
                for rect in boxes[1:]:
                    box |= f.Rect(rect)
                centered = (anchor is None and len(lines) == 1 and box.width < .65 * p.rect.width
                            and abs((box.x0 + box.x1 - p.rect.x0 - p.rect.x1) / 2) <= 2)
                if existing and box in f.Rect(reserved) and text == footer.label:
                    page.preserved_spans.setdefault('existing_footer', []).extend(boxes)
                    continue
                major = max(items, key=lambda s: len(s['text']))
                size = major['size']
                flags = major['flags']
                style = 'BoldItalic' if flags&16 and flags&2 else 'Bold' if flags&16 else 'Italic' if flags&2 else 'Regular'
                # Protect recognizable non-English prose, without removing it.
                spanish_prose = bool(re.search(r'^(?:[0-9]+[.)] +)?(?:Las terminales|contactos: dos polos|Este símbolo|Atención|Use únicamente|Instrucciones de seguridad)\b', text, re.I))
                labels = protected(text)
                keep_reason = ''
                if spanish_prose:
                    keep_reason = 'spanish_prose'
                elif labels and not re.search(r'[A-Za-z]', PANEL_ABBREVIATION.sub('', _remove_labels(text))):
                    keep_reason = 'panel_label'
                elif DOCUMENT_CODE.fullmatch(text):
                    keep_reason = 'document_code'
                elif UK_COMPANY_ADDRESS.fullmatch(text):
                    keep_reason = 'postal_address'
                elif text.casefold().removesuffix(' uk') in companies:
                    keep_reason = 'manufacturer'
                elif (MARKET_LABEL.fullmatch(text) and all(abs(line['dir'][1]) >= .98 for line in lines)
                      and (box.x1 < p.rect.x0 + 32 or box.x0 > p.rect.x1 - 32)):
                    keep_reason = 'market_label'
                elif ADDRESS.fullmatch(text):
                    keep_reason = 'address'
                elif COPYRIGHT_NOTICE.fullmatch(text):
                    keep_reason = 'copyright_notice'
                styles = [(s['color'], bool(s['flags'] & 16), bool(s['flags'] & 2)) for s in items]
                note_prefix = (len(items) > 1 and items[0]['text'].strip().casefold() == 'note:'
                               and styles[0][0] == styles[1][0] and len(set(styles[1:])) == 1)
                if keep_reason:
                    mode = 'keep'
                elif any(box.intersects(table) for table in merged_tables):
                    mode = 'appendix'
                elif (ambiguous or p.rotation
                      or (len(set(styles)) > 1 and not note_prefix)
                      or any(not (.999 < l['dir'][0] <= 1 and abs(l['dir'][1]) < .01) for l in lines)
                      or any(f.Rect(q).intersects(f.Rect(o)) for q in boxes for o in links)):
                    mode = 'appendix'
                else:
                    mode = 'inline'
                page.blocks.append(Block(block_id, p.number+1, text, tuple(box), boxes,
                                         size, major['color'], style, safety_page or bool(CRITICAL.search(text)),
                                         labels, mode, keep_reason, anchor, centered))
            _join_bullet_continuations(page)
            _preserve_bullet_marks(page)
            # Substitute cells only where every span of each affected block has
            # an exact owner. If a merged/crossing row is uncertain, keep the
            # original block in the plan instead of silently losing source text.
            if not ambiguous:
                try:
                    from .table_layout import cells_on
                    table_cells = cells_on(p)
                except (ReferenceError, RuntimeError):
                    table_cells = []
                if table_cells:
                    page.blocks = _replace_table_blocks(page.blocks, table_cells)
            page.merged_tables = tuple(tuple(table) for table in merged_tables
                                       if any(b.mode == 'appendix' and f.Rect(b.box).intersects(table)
                                              for b in page.blocks))
            output.append(page)
    return output


def _replace_table_blocks(blocks, cells):
    from collections import Counter

    ownership = Counter(span for block in blocks for span in block.source_boxes)
    protected_spans = {span for block in blocks if block.mode == 'keep' for span in block.source_boxes}
    critical_spans = {span for block in blocks if block.critical for span in block.source_boxes}
    counts = Counter(span for cell in cells for span in cell.spans)
    pending = [(cell, set(cell.spans)) for cell in cells
               if all(ownership[span] == counts[span] == 1 and span not in protected_spans
                      for span in cell.spans)]
    while pending:
        covered = set().union(*(spans for _, spans in pending))
        partial = {span for block in blocks if not set(block.source_boxes) <= covered
                   for span in block.source_boxes if span in covered}
        if not partial:
            break
        pending = [(cell, spans) for cell, spans in pending if spans.isdisjoint(partial)]
    if not pending:
        return blocks
    def as_block(cell):
        keep = not re.search(r'[A-Za-z]{2}', _remove_labels(cell.source)) or cell.source in protected(cell.source)
        return Block(cell.id, blocks[0].page, cell.source, cell.box, cell.spans, cell.size,
                     cell.color, cell.style, bool(CRITICAL.search(cell.source)) or
                     any(span in critical_spans for span in cell.spans), protected(cell.source),
                     'keep' if keep else 'inline', 'table_value_or_label' if keep else '')
    return sorted([b for b in blocks if not set(b.source_boxes) <= covered] +
                  [as_block(cell) for cell, _ in pending], key=lambda b: (b.box[1], b.box[0]))


def _wrap(text, font, size, width):
    lines = []
    for para in text.splitlines():
        line = ''
        for word in re.findall(r'[^ \t]+', para):
            new = (line+' '+word).strip()
            if font.text_length(new, fontsize=size) <= width:
                line = new
            elif line and font.text_length(word, fontsize=size) <= width:
                lines.append(line); line = word
            else:
                return None
        if line: lines.append(line)
    return lines or None


def _fit(block, text, font, p, occupied, footer, *, widen=False):
    if any(not font.has_glyph(ord(c)) for c in text if not c.isspace()):
        return None
    b = f.Rect(block.box); mid = p.rect.width/2
    edge = mid-10 if p.rect.width > p.rect.height*1.25 and b.x1 < mid-10 else p.rect.width-20
    if b.x1 <= mid < b.x0 + 30: edge = b.x1
    extra = max(100 if block.size >= 13 else 45, b.width*.26)
    if widen:
        extra = max(extra, 150)
    right = max(b.x1, min(edge, b.x1+extra))
    bottom = min(p.rect.y1-10, b.y1+max(6, block.size*.8))
    working = f.Rect(b.x0,b.y0,right,bottom)
    for o in occupied:
        if not working.intersects(o): continue
        if o.y0 >= b.y1-.8: bottom=min(bottom,o.y0-.7)
        elif o.x0 >= b.x1-.8: right=min(right,o.x0-.7)
    if right <= b.x0 or bottom <= b.y0: return None
    center = (b.x0 + b.x1) / 2 if block.centered else None
    left = max(p.rect.x0 + 20, 2*center - right) if center is not None else b.x0
    if center is not None:
        right = min(right, 2*center - left)
    working=f.Rect(left,b.y0,right,bottom)
    low=min(block.size,max(6.8,block.size*.8))
    sizes=sorted({low,block.size,*(max(low,block.size-i*.25) for i in range(1,30))},reverse=True)
    for s in sizes:
        lines=_wrap(text,font,s,working.width-.8)
        if not lines: continue
        ascent,descent=s*font.ascender,-s*font.descender; step=s*1.18
        used=[]
        for i, line in enumerate(lines):
            width = font.text_length(line, fontsize=s)
            x = center - width / 2 if center is not None else working.x0
            y = working.y0 + i*step
            used.append((line, y+ascent, f.Rect(x, y, x+width, y+ascent+descent)))
        if used[-1][2].y1>working.y1+.05 or any(r.intersects(o) for _,_,r in used for o in occupied): continue
        return s,used
    return None


def _rgb(color): return tuple(((color>>shift)&255)/255 for shift in (16,8,0))

def _erase_text(p, blocks):
    blocks = tuple(blocks)
    native_refs = inline_symbols.source_font_refs(p, blocks)
    for block in blocks:
        for box in block.source_boxes: p.add_redact_annot(f.Rect(box),fill=False,cross_out=False)
    p.apply_redactions(images=0,graphics=0,text=0)
    if native_refs:
        doc = p.parent
        for name,xref in native_refs.items():
            doc.xref_set_key(p.xref, 'Resources/Font/'+name, f'{xref} 0 R')
        p = doc.reload_page(p)
    return p


def _draw_text(p, placements):
    native = []
    for block,size,rows in placements:
        if block.native_glyph:
            native.extend((block.native_glyph,size,_rgb(block.color),y,r) for _,y,r in rows)
            continue
        name='Manual'+block.style; p.insert_font(fontname=name,fontfile=str(FONT_DIR/f'PTSans-{block.style}.ttf'))
        for line,y,r in rows: p.insert_text((r.x0,y),line,fontsize=size,fontname=name,color=_rgb(block.color))
    return inline_symbols.draw_native(p,native) if native else p


def _apply(p, placements):
    if placements:
        p = _erase_text(p, (block for block, _, _ in placements))
        return _draw_text(p, placements)
    return p


def _fits_drawn_background(original, page_number, placement):
    """Allow a graphic's bounding box only where the new text sits on flat paint."""
    block, _, rows = placement
    try:
        with f.open() as scratch:
            scratch.insert_pdf(original, from_page=page_number, to_page=page_number, links=False)
            page = scratch[0]
            _erase_text(page, [block])
            clips = [f.Rect(rect) + (-1, -1, 1, 1) for _, _, rect in rows]
            before = [_render(page, scale=3, clip=clip) for clip in clips]
            _draw_text(page, [placement])
            for clip, background in zip(clips, before, strict=True):
                added = ImageChops.difference(background, _render(page, scale=3, clip=clip)).getbbox()
                if added is None:
                    return False
                x0, y0, x1, y1 = added
                # Include the spaces between glyphs and one pixel around their ink.
                under_ink = background.crop((max(0, x0-1), max(0, y0-1),
                                             min(background.width, x1+1), min(background.height, y1+1)))
                if any(low != high for low, high in under_ink.getextrema()):
                    return False
    except (RuntimeError, ValueError):
        return False
    return True


def _filled_label_candidates(block, text, font, fills, occupied):
    """Set a light label inside an existing solid backing."""
    if block.color != 0xffffff or len(block.source_boxes) != 1 or '\n' in text:
        return
    source = f.Rect(block.box)
    badge = block.source.strip() in ('MEMO', 'NOTE')
    short = {'памятка': 'Пам.', 'примечание': 'Прим.'}.get(text.strip().casefold()) if badge else None
    for fill in fills:
        if source not in fill or fill.height > source.height * 2:
            continue
        area = fill + (2, .35, -2, -.35)
        for wording in (text, short):
            if not wording or any(not font.has_glyph(ord(c)) for c in wording if not c.isspace()):
                continue
            width = font.text_length(wording, fontsize=1)
            if width <= 0:
                continue
            height = font.ascender - font.descender
            left = area.x0 if badge else max(area.x0, source.x0)
            size = min(block.size, area.height / height, (area.x1-left) / width)
            if size < min(block.size, max(6.8, .85 * block.size)):
                continue
            x = (area.x0 + area.x1 - size * width) / 2 if badge else left
            y = (area.y0 + area.y1 - size * height) / 2
            r = f.Rect(x, y, x + size * width, y + size * height)
            if not any(r.intersects(rect) for rect in occupied):
                yield size, [(wording, y + font.ascender * size, r)]

def _add_footer(p,plan,footer):
    r=f.Rect(plan.footer)
    if not plan.footer_existing:
        p.insert_font(fontname='ManualFooter',fontfile=str(FONT_DIR/'PTSans-Regular.ttf'))
        p.insert_text((r.x0+2,r.y1-3),footer.label,fontsize=8,fontname='ManualFooter',color=(.5,.5,.5))
    if not any(l.get('uri')==footer.url and f.Rect(l['from']).intersects(r) for l in p.get_links()): p.insert_link({'kind':f.LINK_URI,'from':r,'uri':footer.url})


def _render(p,scale=1.25,clip=None):
    pix=p.get_pixmap(matrix=f.Matrix(scale,scale),colorspace=f.csRGB,alpha=False,clip=clip)
    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)


def _unchanged(a,b,masks,scale=1.25):
    if a.size!=b.size:return False
    diff=ImageChops.difference(a,b); draw=ImageDraw.Draw(diff)
    for r in masks: draw.rectangle(tuple(round(x*scale) for x in (f.Rect(r)+(-1.6,-1.6,1.6,1.6))),fill=(0,0,0))
    if diff.getbbox() is None:return True
    if any(high>12 for _,high in diff.getextrema()):return False
    affected=ImageChops.lighter(ImageChops.lighter(*diff.split()[:2]),diff.split()[2])
    return sum(affected.histogram()[1:])<=min(200,int(diff.width*diff.height*.0005))


def _verify_rows(page,placements):
    if not placements:return None
    tp=page.get_textpage()
    native = [span for span in page.get_texttrace() if span['type'] in (0, 1) and span['opacity'] > 0] if any(
        b.native_glyph for b, _, _ in placements) else []
    for block,_,rows in placements:
        for text,baseline,rect in rows:
            if block.native_glyph:
                name, char, _ = block.native_glyph
                if sum(code == ord(char) and glyph > 0 and abs(x - rect.x0) <= 1 and abs(y - baseline) <= 1
                       for span in native if inline_symbols.font_name(span['font']) == inline_symbols.font_name(name)
                       for code, glyph, (x, y), _ in span['chars']) != 1:
                    return block.id
            needle=' '.join(text.split()); hits=[r for r in page.search_for(needle,textpage=tp) if r in f.Rect(rect)+(-1,-1,1,1)]
            if len(hits)!=1:return block.id
    return None


def _screen_edits(original,page_no,placements,*,atomic=False):
    if not placements:return placements
    before=_render(original[page_no])
    def safe(rows):
        try:
            with f.open() as scratch:
                scratch.insert_pdf(original,from_page=page_no,to_page=page_no,links=False); page=scratch[0]; masks=[]
                for block,_,lines in rows:masks.extend(block.source_boxes);masks.extend(r for _,_,r in lines)
                page = _apply(page, rows) or page
                return not _verify_rows(page,rows) and _unchanged(before,_render(page),masks)
        except (RuntimeError, ValueError):
            return False
    if safe(placements):return placements
    if atomic:return []
    accepted=[]
    for item in placements:
        if safe(accepted+[item]): accepted.append(item)
    return accepted


def _neighbors(block, spans):
    own = list(block.source_boxes)
    neighbors = []
    for rect in spans:
        if rect in own:
            own.remove(rect)
        else:
            neighbors.append(f.Rect(rect))
    return neighbors


def _occupied(neighbors, fixed, placements):
    return neighbors + fixed + [r for _, _, rows in placements for _, _, r in rows]


def _screen_reflow(original, page, placed, block, text, font, occupied, options, *, check_background=False):
    for candidate in fit_suggestions(page, block, text, font, occupied, options):
        if check_background and not _fits_drawn_background(original, page.number, (block, *candidate)):
            continue
        screened = _screen_edits(original, page.number, placed + [(block, *candidate)], atomic=True)
        if screened:
            return screened
    return None


def append_review_copy(source, output, plans, report, *, include_translations=True):
    """Append preview notes and verified overflow to an already checked PDF."""
    tmp = output.with_name(output.name + '.tmp')
    fonts = _fonts()
    blocks = [block for plan in plans for block in plan.blocks
              if include_translations and block.id in report.overflow]
    selected_blocks = sum(block.mode != 'keep' for plan in plans for block in plan.blocks)
    try:
        with f.open(source) as doc:
            locations, checks = {}, []
            if blocks:
                locations, checks = append_translations(
                    doc, [(block, report.overflow[block.id]) for block in blocks], fonts, FONT_DIR
                )
            result = replace(report, supplement_locations=locations, supplement_pages=len(checks) + 1,
                             supplement_source_chars=sum(len(b.source) for b in blocks if b.id in locations))
            n, expected = append_preview_note(doc, preview_details(result, selected_blocks), fonts, FONT_DIR)
            doc.save(tmp, garbage=3, deflate=True)
        with f.open(source) as original, f.open(tmp) as saved:
            if len(saved) != len(original) + result.supplement_pages:
                raise ValueError('Неверное число страниц в PDF для просмотра.')
            verify_appendix(saved, checks)
            if any(line not in saved[n].get_text() for line in expected):
                raise ValueError('Не удалось проверить страницу с пометкой о неполном переводе.')
            for i, old in enumerate(original):
                new = saved[i]
                signature = lambda page: [{k:v for k,v in item.items() if k not in ('xref', 'id')}
                                          for item in page.get_links()]
                if (old.rect != new.rect or old.rotation != new.rotation or
                        signature(old) != signature(new) or _render(old).tobytes() != _render(new).tobytes()):
                    raise ValueError('Приложение изменило исходные страницы PDF для просмотра.')
        tmp.replace(output)
        return result
    finally:
        tmp.unlink(missing_ok=True)


def compose(source,output,plans,translations,footer=Footer(),issues=(),include_appendix=False,
            layout_plans=None,collect_layout=False,region_plans=None,*,local_reflow=False):
    if Path(source).resolve()==Path(output).resolve():raise ValueError('Результат должен быть отдельным файлом.')
    report=Report(pages=len(plans),issues=list(issues)); report.selected_source_chars=sum(len(b.source) for q in plans for b in q.blocks if b.mode!='keep'); fonts=_fonts(); appendix=[]; page_masks=[]; expected_footers=[]; page_rows=[]; page_link_moves=[]; tmp=Path(output).with_name(Path(output).name+'.tmp')
    try:
        with _open(source) as doc,_open(source) as original:
            for p,plan in zip(doc,plans,strict=True):
                raw=p.get_text('dict',flags=f.TEXTFLAGS_DICT & ~f.TEXT_PRESERVE_IMAGES)['blocks']; all_spans=[tuple(s['bbox']) for b in raw for l in b['lines'] for s in l['spans'] if s['text'].strip()]; placed=[]
                graphics = [f.Rect(r) for r in plan.graphics]
                protected_areas = [f.Rect(r) for r in plan.links]
                table_cells = []
                if any('-t' in b.id for b in plan.blocks):
                    from .table_layout import cells_on
                    table_cells = cells_on(p)
                if plan.footer:
                    protected_areas.append(f.Rect(plan.footer))
                obstacles = graphics + protected_areas
                if not plan.selected:
                    page_rows.append([])
                    page_masks.append([])
                    page_link_moves.append({})
                    continue
                model_placed = set()
                unresolved = {}
                page_regions = []
                reflow_blocks = {}
                fixed = obstacles.copy()
                for b in plan.blocks:
                    text=translations.get(b.id)
                    if b.mode=='keep' or not text:continue
                    neighbors = _neighbors(b, all_spans)
                    danger=any(f.Rect(q).intersects(n) for q in b.source_boxes for n in neighbors)
                    candidate = None
                    if b.mode == 'inline' and not danger:
                        if '-t' in b.id:
                            from .table_layout import _placement
                            table_font = fonts[b.style]
                            cell = next((c for c in table_cells if c.id == b.id), None)
                            candidate = _placement(cell, p.number + 1, text, table_font) if cell else None
                        else:
                            candidate = _fit(b,text,fonts[b.style],p,neighbors+obstacles,plan.footer)
                            if local_reflow or collect_layout or layout_plans:
                                reflow_blocks[b.id] = b
                    if not candidate:
                        unresolved[b.id] = 'сложная структура блока' if b.mode != 'inline' else 'не помещается без наложений или отсутствует символ шрифта'
                        continue
                    if len(candidate) == 3 and hasattr(candidate[0], 'id'):
                        _, size, rows = candidate
                    else:
                        size, rows = candidate
                    obstacles.extend(r for _,_,r in rows); placed.append((b,size,rows))
                report.issues.extend(source_issues(plan, all_spans))
                accepted=_screen_edits(original,p.number,placed)
                accepted_ids = {b.id for b,_,_ in accepted}
                for b,_,_ in placed:
                    if b.id not in accepted_ids:
                        unresolved[b.id] = 'проверка вставки не прошла'
                if local_reflow:
                    fills = None
                    for bid in tuple(unresolved):
                        b = reflow_blocks.get(bid)
                        if not b:
                            continue
                        neighbors = _neighbors(b, all_spans)
                        occupied = _occupied(neighbors, fixed, accepted)
                        source_box = f.Rect(b.box)
                        if b.color == 0xffffff:
                            if fills is None:
                                fills = [d['rect'] for d in _visible_drawings(p)
                                         if d['type'] == 'f' and d['fill_opacity'] == 1
                                         and d['fill'] and max(d['fill']) < .8]
                            for candidate in _filled_label_candidates(
                                    b, translations[bid], fonts[b.style], fills,
                                    _occupied(neighbors, protected_areas, accepted)):
                                placement = b, *candidate
                                if not _fits_drawn_background(original, p.number, placement):
                                    continue
                                screened = _screen_edits(original, p.number, accepted + [placement], atomic=True)
                                if screened:
                                    accepted = screened
                                    del unresolved[bid]
                                    report.local_layout_blocks += 1
                                    break
                            if bid not in unresolved:
                                continue
                        if any(source_box.intersects(rect) for rect in graphics):
                            nearby_edges = [rect for rect in graphics if not source_box.intersects(rect)]
                            relaxed = _occupied(neighbors, nearby_edges + protected_areas, accepted)
                            candidate = _fit(b, translations[bid], fonts[b.style], p, relaxed, plan.footer)
                            screened = None
                            if candidate and _fits_drawn_background(original, p.number, (b, *candidate)):
                                screened = _screen_edits(original, p.number, accepted + [(b, *candidate)], atomic=True)
                            if not screened and (info := layout_context(p, b, translations[bid], relaxed)):
                                screened = _screen_reflow(original, p, accepted, b, translations[bid],
                                                          fonts[b.style], relaxed, local_options(p, b, info['limits']),
                                                          check_background=True)
                            if screened:
                                accepted = screened
                                del unresolved[bid]
                                report.local_layout_blocks += 1
                                continue
                        if b.color != 0xffffff and len(b.source_boxes) == 1:
                            candidate = _fit(b, translations[bid], fonts[b.style], p, occupied, plan.footer,
                                             widen=True)
                            if candidate:
                                screened = _screen_edits(original, p.number, accepted + [(b, *candidate)],
                                                         atomic=True)
                                if screened:
                                    accepted = screened
                                    del unresolved[bid]
                                    report.local_layout_blocks += 1
                                    continue
                        info = layout_context(p, b, translations[bid], occupied)
                        if not info:
                            continue
                        options = local_options(p, b, info['limits'])
                        screened = _screen_reflow(original, p, accepted, b, translations[bid],
                                                  fonts[b.style], occupied, options)
                        if screened:
                            accepted = screened
                            del unresolved[bid]
                            report.local_layout_blocks += 1
                if unresolved and (collect_layout or region_plans):
                    geometry = {}
                    for raw_block in raw:
                        for line in raw_block['lines']:
                            for span in line['spans']:
                                geometry.setdefault(tuple(span['bbox']), set()).add((tuple(line['dir']) == (1,0), span['color']))
                    eligible = [b for b in plan.blocks if translations.get(b.id)
                                and all(fonts[b.style].has_glyph(ord(c))
                                        for c in translations[b.id] if not c.isspace())
                                and region_layout.eligible(plan,p,b,geometry)]
                    graphics = [f.Rect(r) for r in plan.graphics]
                    for info, members, occupied in region_layout.regions(p,eligible,translations,all_spans,graphics,fixed):
                        ids = {b.id for b in members}
                        failed = ids & unresolved.keys()
                        if not failed:
                            continue
                        options = (region_plans or {}).get(info['id'])
                        feedback = []
                        if options:
                            keep = [item for item in accepted if item[0].id not in ids]
                            blocked = occupied + [r for _,_,rows in keep for _,_,r in rows]
                            for group in region_layout.candidates(info, members, blocked, fonts, options, feedback):
                                proposed = keep + group
                                screened = _screen_edits(original, p.number, proposed, atomic=True)
                                if screened:
                                    accepted = screened
                                    model_placed.update(ids)
                                    for bid in failed:
                                        del unresolved[bid]
                                    report.model_layout_regions += 1
                                    break
                                feedback.append({'reason': 'render_validation_failed'})
                            if not ids & unresolved.keys():
                                continue
                        if (collect_layout and (region_plans is None or feedback)
                                and len(report.region_requests) < region_layout.MAX_REGIONS):
                            lone = members[0]
                            if (feedback or len(members) > 1 or lone.id not in reflow_blocks
                                    or len(report.layout_requests) >= 24
                                    or not layout_context(p, lone, translations[lone.id],
                                                          _occupied(_neighbors(lone, all_spans), fixed, accepted))):
                                png = region_layout.crop_png(original[p.number],info['image_bounds'])
                                request = {**info, 'unresolved': sorted(failed),
                                           'image': base64.b64encode(png).decode('ascii')}
                                if feedback:
                                    request['previous_options'] = options
                                    request['validation_feedback'] = feedback
                                report.region_requests.append(request)
                                page_regions.append(request)
                for bid in tuple(unresolved):
                    b = reflow_blocks.get(bid)
                    if not b or any(not fonts[b.style].has_glyph(ord(c))
                                    for c in translations[bid] if not c.isspace()):
                        continue
                    occupied = _occupied(_neighbors(b, all_spans), fixed, accepted)
                    options = (layout_plans or {}).get(bid)
                    if options:
                        screened = _screen_reflow(original, p, accepted, b, translations[bid],
                                                  fonts[b.style], occupied, options)
                        if screened:
                            accepted = screened
                            model_placed.add(bid)
                            del unresolved[bid]
                            continue
                    if collect_layout and len(report.layout_requests) < 24:
                        request = layout_context(p, b, translations[bid], occupied)
                        if request:
                            report.layout_requests.append({'page': plan.page, **request})
                link_moves = {}
                linked_blocks = []
                symbol_blocks = []
                native_spans = None
                for b in plan.blocks:
                    if (b.id not in unresolved or plan.ambiguous
                            or not any(ord(c)>127 and not fonts[b.style].has_glyph(ord(c))
                                       or c in ('Ġ','ň') for c in translations[b.id])):
                        continue
                    if any(f.Rect(b.box).intersects(f.Rect(table)) for table in plan.merged_tables):
                        continue
                    neighbors = _neighbors(b, all_spans)
                    if any(f.Rect(box).intersects(other) for box in b.source_boxes for other in neighbors+protected_areas):
                        continue
                    if native_spans is None:
                        native_spans = {}
                        raw_chars = p.get_text('rawdict',flags=f.TEXTFLAGS_RAWDICT & ~f.TEXT_PRESERVE_IMAGES)
                        for entry in raw_chars['blocks']:
                            for line in entry['lines']:
                                if line['dir'] != (1, 0):
                                    continue
                                for span in line['spans']:
                                    native_spans.setdefault(tuple(span['bbox']),[]).append(span)
                    for pieces in inline_symbols.placements(
                            p, b, translations[b.id], fonts[b.style], native_spans,
                            _occupied(neighbors, fixed, accepted), _wrap):
                        screened = _screen_edits(original,p.number,accepted+pieces,atomic=True)
                        if screened:
                            accepted = screened
                            del unresolved[b.id]
                            symbol_blocks.append(b)
                            break
                source_links = original[p.number].get_links()
                if source_links and not plan.ambiguous:
                    spans_by_rect = {tuple(s['bbox']): s for entry in raw for line in entry['lines']
                                     for s in line['spans'] if s['text'].strip()}
                    other_areas = graphics + [f.Rect(a.rect) for a in (p.annots() or ())]
                    other_areas += [f.Rect(w.rect) for w in (p.widgets() or ())]
                    if plan.footer:
                        other_areas.append(f.Rect(plan.footer))
                    for b in plan.blocks:
                        if b.mode != 'appendix' or b.id not in unresolved:
                            continue
                        if any(f.Rect(b.box).intersects(f.Rect(table)) for table in plan.merged_tables):
                            continue
                        neighbors = _neighbors(b, all_spans)
                        if any(f.Rect(box).intersects(other) for box in b.source_boxes for other in neighbors):
                            continue
                        candidate = link_layout.reference_placement(
                            p, b, translations[b.id], fonts[b.style], spans_by_rect, source_links,
                            _occupied(neighbors, other_areas + list(link_moves.values()), accepted))
                        if not candidate:
                            continue
                        pieces, moves = candidate
                        if moves.keys() & link_moves.keys():
                            continue
                        screened = _screen_edits(original, p.number, accepted + pieces, atomic=True)
                        if screened:
                            accepted = screened
                            link_moves.update(moves)
                            linked_blocks.append(b)
                            del unresolved[b.id]
                for b in plan.blocks:
                    if b.id in unresolved:
                        appendix.append((b,translations[b.id]))
                        report.issues.append(Issue(b.page,b.id,unresolved[b.id]+'; оригинал сохранён'))
                masks=[]
                for b,_,rows in accepted:masks.extend(b.source_boxes);masks.extend(r for _,_,r in rows)
                report.model_layout_blocks += sum(b.id in model_placed for b,_,_ in accepted)
                if link_moves:
                    p = link_layout.apply_with_references(p, accepted, link_moves, _erase_text, _draw_text)
                    expected = [link | {'from': link_moves.get(link['xref'], link['from'])} for link in source_links]
                    if link_layout.matching_links(expected, p.get_links()):
                        raise ValueError(f'Страница {plan.page}: появились лишние ссылки.')
                else:
                    p = _apply(p,accepted) or p
                    if p.get_links()!=source_links:raise ValueError(f'Страница {plan.page}: изменились исходные ссылки.')
                page_rows.append(accepted)
                page_link_moves.append(link_moves)
                placed_blocks = {b.id: b for b,_,_ in accepted}
                report.inline += len(placed_blocks)
                report.placed_source_chars += sum(len(b.source) for b in placed_blocks.values())
                report.local_layout_blocks += len(linked_blocks) + len(symbol_blocks)
                if plan.footer:_add_footer(p,plan,footer);masks.append(plan.footer);expected_footers.append((p.number,plan.footer))
                elif footer.url:report.issues.append(Issue(plan.page,'','футер не установлен: нет безопасного места или конфликт ссылки'))
                for request in page_regions:
                    preview = region_layout.crop_png(p, request['image_bounds'])
                    request['preview_image'] = base64.b64encode(preview).decode('ascii')
                page_masks.append(masks)
            report.appendix=len(appendix);report.overflow={b.id:text for b,text in appendix};report.footer_pages=len(expected_footers);extra_checks=[]
            if include_appendix:
                report.supplement_locations,extra_checks=append_translations(doc,appendix,fonts,FONT_DIR);report.supplement_pages=len(extra_checks);report.supplement_source_chars=sum(len(b.source) for b,_ in appendix if b.id in report.supplement_locations);report.issues.extend(Issue(b.page,b.id,'не удалось набрать текст приложения; перевод в JSON','review') for b,_ in appendix if b.id not in report.supplement_locations)
            report.missing_blocks=sum(b.mode!='keep' and not translations.get(b.id) for p in plans for b in p.blocks);doc.save(tmp,garbage=3,deflate=True)
            with f.open(tmp) as check:
                if len(check)!=report.pages+report.supplement_pages:raise ValueError('Неверное число страниц после сохранения PDF.')
                verify_appendix(check,extra_checks)
                for i,(old,masks) in enumerate(zip(original,page_masks,strict=True)):
                    saved=check[i]
                    if _verify_rows(saved,page_rows[i]):raise ValueError(f'Страница {i+1}: перевод не найден на месте после сохранения.')
                    link_sig = lambda page: [{k:v for k,v in link.items() if k not in ('xref','id')} for link in page.get_links()]
                    moves = page_link_moves[i]
                    originals = [link | {'from': moves.get(link['xref'], link['from'])} for link in old.get_links()]
                    actual = link_layout.matching_links(originals, link_sig(saved))
                    added_footer = any(idx == i and not any(link.get('uri') == footer.url
                                       and f.Rect(link['from']).intersects(f.Rect(r)) for link in originals)
                                       for idx, r in expected_footers)
                    if len(actual) != int(added_footer):
                        raise ValueError(f'Страница {i+1}: неожиданное изменение ссылок после сохранения.')
                    if saved.rect!=old.rect or saved.rotation!=old.rotation or not _unchanged(_render(old),_render(saved),masks):raise ValueError(f'Страница {i+1}: итоговый PDF не прошёл проверку оформления.')
                for i,r in expected_footers:
                    if len([l for l in check[i].get_links() if l.get('uri')==footer.url and f.Rect(l['from']).intersects(f.Rect(r))])!=1:raise ValueError(f'Страница {i+1}: ссылка футера не прошла проверку.')
        tmp.replace(output);return report
    finally:tmp.unlink(missing_ok=True)
