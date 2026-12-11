"""Keep internal page references clickable when a translated line is replaced."""

from dataclasses import replace
import re

import pymupdf as f


def _annots(page):
    kind, value = page.parent.xref_get_key(page.xref, 'Annots')
    if kind == 'array' and re.fullmatch(r'\[(?:\s*\d+\s+0\s+R)*\s*\]', value):
        return [int(xref) for xref in re.findall(r'(\d+)\s+0\s+R', value)]
    return None


def _destination(link):
    return tuple(link.get(key) for key in ('kind', 'page', 'to', 'zoom', 'nameddest'))


def _split_reference(text, printed_page):
    """Find the final parenthetical reference by the page number inside it."""
    page = re.search(r'\(\s*(?:стр\.?|с\.?|страница)\s+' + printed_page + r'\s*\)', text, re.I)
    if not page:
        return None
    stack = []
    for index, char in enumerate(text):
        if char == '(':
            stack.append(index)
        elif char == ')' and stack:
            start = stack.pop()
            if start < page.start() and page.end() <= index and not stack:
                tail = text[index:]
                if re.fullmatch(r'[\s).!?]*', tail):
                    start += 1
                    while text[start] in ' «“"':
                        start += 1
                    end = index
                    while text[end-1] in ' »”"':
                        end -= 1
                    return text[:start], text[start:end], text[end:]
    return None


def reference_placement(page, block, text, font, spans, links, occupied):
    """Fit a single line containing one visibly distinct internal reference."""
    if len(block.source_boxes) != 3 or page.rotation:
        return None
    first, middle, _ = map(f.Rect, block.source_boxes)
    linked = [link for link in links if middle.intersects(link['from'])]
    if not linked or not all(link.get('page', -1) >= 0 and link['kind'] in (f.LINK_GOTO, f.LINK_NAMED)
                             and _destination(link) == _destination(linked[0]) for link in linked):
        return None
    ids = {link['xref'] for link in linked}
    if len(ids) != len(linked) or not ids <= set(_annots(page) or ()):
        return None
    cover = f.Rect(linked[0]['from'])
    for link in linked[1:]:
        cover |= link['from']
    if abs(cover.x0-middle.x0) > 1 or abs(cover.x1-middle.x1) > 1 or middle not in cover + (-1,-1,1,1):
        return None
    linked_span = spans.get(tuple(middle))
    first_span = spans.get(tuple(first))
    if not first_span or not linked_span or not (printed := re.search(r'\b(?:p\.|page)\s*(\d+)\b', linked_span['text'], re.I)):
        return None
    if linked_span['color'] == first_span['color'] or not (parts := _split_reference(text, printed[1])):
        return None
    if any(not font.has_glyph(ord(char)) for char in text if not char.isspace()):
        return None
    source = f.Rect(block.box)
    if any(abs(box[1] - middle.y0) > 1 for box in block.source_boxes):
        return None
    protected = occupied + [link['from'] for link in links if link['xref'] not in ids]
    minimum = min(block.size, max(6.8, .8 * block.size))
    height = font.ascender - font.descender
    margin = max(12, min(source.x0 - page.rect.x0, page.rect.width * .08))
    right_limit = max(source.x1, page.rect.x1 - margin)
    for size in sorted({block.size, minimum, *(max(minimum, block.size-i*.25) for i in range(1, 9))},
                       reverse=True):
        top = source.y0 + (source.height - height*size) / 2
        baseline = top + font.ascender*size
        x = source.x0
        placements = []
        for i, part in enumerate(parts):
            leading = len(part) - len(part.lstrip())
            left = x + font.text_length(part[:leading], fontsize=size)
            wording = part.strip()
            rect = f.Rect(left, top, left + font.text_length(wording, fontsize=size), top + height*size)
            piece = replace(block, source_boxes=block.source_boxes if i == 0 else (),
                            color=linked_span['color'] if i == 1 else first_span['color'])
            placements.append((piece, size, [(wording, baseline, rect)]))
            x += font.text_length(part, fontsize=size)
        if x > right_limit:
            continue
        if any(rect not in page.rect or any(rect.intersects(other) for other in protected)
               for _,_,rows in placements for _,_,rect in rows):
            continue
        active = placements[1][2][0][2]
        widths = sum(link['from'].width for link in linked)
        if widths <= 0 or active.is_empty:
            continue
        moves = {}
        left = active.x0
        for link in sorted(linked, key=lambda item: item['from'].x0):
            right = left + active.width * link['from'].width / widths
            moves[link['xref']] = f.Rect(left, active.y0, right, active.y1)
            left = right
        return placements, moves
    return None


def apply_with_references(page, placements, moves, erase, draw):
    """Detach only edited links before redaction, then restore their raw destinations."""
    doc = page.parent
    refs = _annots(page)
    if refs is None or not moves.keys() <= set(refs):
        raise ValueError('Не удалось проверить ссылки перед редактированием.')
    page_xref = page.xref
    def write_refs(values):
        doc.xref_set_key(page_xref, 'Annots', '[' + ' '.join(f'{xref} 0 R' for xref in values) + ']')
    write_refs(xref for xref in refs if xref not in moves)
    page = doc.reload_page(page)
    page = erase(page, (block for block, _, _ in placements)) or page
    page = draw(page, placements) or page
    for xref, bounds in moves.items():
        pdf_bounds = bounds * ~page.transformation_matrix
        doc.xref_set_key(xref, 'Rect', '[' + ' '.join(f'{v:.5f}' for v in pdf_bounds) + ']')
        doc.xref_set_key(xref, 'QuadPoints', 'null')
    write_refs(refs)
    return doc.reload_page(page)


def matching_links(expected, actual):
    remaining = list(actual)
    for link in expected:
        metadata = {key:value for key,value in link.items() if key not in ('xref','id','from')}
        for i, other in enumerate(remaining):
            if (metadata == {key:value for key,value in other.items() if key not in ('xref','id','from')}
                    and max(abs(a-b) for a,b in zip(link['from'],other['from'],strict=True)) < .015):
                remaining.pop(i)
                break
        else:
            raise ValueError('Исходная ссылка изменилась после сохранения.')
    return remaining
