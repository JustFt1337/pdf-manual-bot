"""Region-level layout for dense safety spreads.

This renderer is intentionally narrow: it is enabled only for a landscape page
whose extracted text identifies a safety section.  The original page remains the
background; only the original text spans belonging to translated blocks are
redacted.  Icons, rules, diagrams, and links are never painted over.
"""
from dataclasses import dataclass
import re
import pymupdf as f

from .types import Block
from .pdf import _fonts, _wrap, _rgb, FONT_DIR


@dataclass(frozen=True)
class SafetyResult:
    placements: tuple
    masks: tuple
    skipped: dict


def _column_bounds(page, blocks):
    """Return the four stable text regions used by the XR safety spread.

    The source spread has a deliberate 4-column rhythm.  Inferring columns from
    block centers is unsafe here because legal text and the Spanish duplicate
    create false gaps, so the profile is anchored to the original page geometry.
    """
    if page.rect.width > page.rect.height * 1.2 and page.rect.width >= 780:
        bands = [(28, 145), (147, 264), (266, 382), (425, 540), (545, 657), (663, 780)]
    else:
        mid = page.rect.width / 2
        bands = [(28, mid-12), (mid+12, page.rect.width-28)]
    result=[]
    for x0,x1 in bands:
        members=[b for b in blocks if (b.box[0]+b.box[2])/2 >= x0 and (b.box[0]+b.box[2])/2 < x1]
        if members:
            start = 88 if x0 < 140 else 29
            result.append((x0,x1,members,start))
    assigned={id(b) for _,_,members,_ in result for b in members}
    if len(assigned) < len(blocks) and result:
        fallback=result[0][2]
        fallback.extend(b for b in blocks if id(b) not in assigned)
    return result


def _lines(block, text, font, size, width):
    lines = _wrap(text, font, size, width)
    if not lines:
        return None
    ascent, descent = size*font.ascender, -size*font.descender
    step = size*1.12
    return lines, ascent, descent, step


def _layout_column(x0, x1, members, start_y, page_height, fonts, translations):
    """Lay out one complete column as a single flow.

    The old implementation accepted blocks one at a time.  That left holes when
    an early paragraph used a little too much height.  Here all blocks in the
    region are measured together and the same bounded scale is tried for the
    whole group, so vertical space is redistributed instead of abandoning later
    warnings.
    """
    width = x1 - x0 - 8
    bottom = page_height - 18
    for scale in [1.0 - i * .025 for i in range(15)]:
        prepared = []
        total = 0.0
        failed = None
        for block in sorted(members, key=lambda b: (b.box[1], b.box[0])):
            text = translations[block.id]
            font = fonts[block.style]
            size = max(6.4, min(block.size, block.size * scale))
            wrapped = _lines(block, text, font, size, width)
            if not wrapped:
                failed = block.id
                break
            lines, ascent, descent, step = wrapped
            height = ascent + descent + (len(lines) - 1) * step
            gap = max(2.5, min(7.0, size * .48))
            prepared.append((block, font, size, lines, ascent, descent, step, height, gap))
            total += height + gap
        if failed or start_y + total > bottom:
            continue
        placements = []
        y = start_y
        for block, font, size, lines, ascent, descent, step, height, gap in prepared:
            rows = []
            for n, line in enumerate(lines):
                baseline = y + ascent + n * step
                rect = f.Rect(x0 + 4, baseline - ascent,
                              x0 + 4 + font.text_length(line, fontsize=size),
                              baseline + descent)
                rows.append((line, baseline, rect))
            placements.append((Block(block.id, block.page, block.source,
                                     block.box, block.source_boxes, size,
                                     block.color, block.style, block.critical,
                                     block.preserve), size, rows))
            y += height + gap
        return placements
    return None


def build_safety_placements(page, blocks, translations):
    fonts = _fonts()
    active = [b for b in blocks if b.mode != 'keep']
    translated = [b for b in active if translations.get(b.id)]
    missing = {b.id: 'нет подтверждённого перевода' for b in active if not translations.get(b.id)}
    columns = _column_bounds(page, translated)
    if translated and not columns:
        columns = [(28, max(29, page.rect.width - 28), translated, 29)]
    placements, masks = [], []
    for x0, x1, members, start_y in columns:
        result = _layout_column(x0, x1, members, start_y, page.rect.y1,
                                fonts, translations)
        if result is None:
            # Retry each member independently only to produce a precise report;
            # no member is accepted from this fallback because the group must be
            # publication-safe as a whole.
            for block in members:
                missing[block.id] = 'полная группа не помещается в колонке'
            continue
        placements.extend(result)
        for block, _, _ in result:
            masks.extend(block.source_boxes)
    return SafetyResult(tuple(placements), tuple(masks), missing)


def apply_safety_page(page, result):
    for box in result.masks:
        page.add_redact_annot(f.Rect(box),fill=False,cross_out=False)
    if result.masks:
        page.apply_redactions(images=0,graphics=0,text=0)
    for block,size,rows in result.placements:
        name='Safety'+block.style
        page.insert_font(fontname=name,fontfile=str(FONT_DIR/f'PTSans-{block.style}.ttf'))
        for line,y,rect in rows:
            page.insert_text((rect.x0,y),line,
                             fontsize=size,fontname=name,color=_rgb(block.color))
