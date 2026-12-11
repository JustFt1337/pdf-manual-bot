"""Reuse verified PDF font glyphs in translated lines."""
from collections import Counter
from dataclasses import replace
import re

import pymupdf as f


def font_name(name):
    return re.sub(r'[\s-]+', '', name.split('+')[-1])


def _codes(cmap, char):
    """Find two-byte Identity-H codes, including range-based ToUnicode maps."""
    wanted = char.encode('utf-16-be').hex().upper().encode('ascii')
    for segment in re.findall(rb'beginbfchar(.*?)endbfchar', cmap, re.S):
        for code, dest in re.findall(rb'<([0-9A-Fa-f]{4})>\s*<([0-9A-Fa-f]+)>', segment):
            if dest.upper() == wanted:
                yield code.decode('ascii').upper()
    for segment in re.findall(rb'beginbfrange(.*?)endbfrange', cmap, re.S):
        for first, last, base, array in re.findall(
                rb'<([0-9A-Fa-f]{4})>\s*<([0-9A-Fa-f]{4})>\s*(?:<([0-9A-Fa-f]+)>|\[([^\]]*)\])',
                segment):
            lo, hi = int(first, 16), int(last, 16)
            if base and len(base) == len(wanted):
                code = lo + int(wanted, 16) - int(base, 16)
                if lo <= code <= hi:
                    yield f'{code:04X}'
            elif array:
                for code, dest in enumerate(re.findall(rb'<([0-9A-Fa-f]+)>', array), lo):
                    if code <= hi and dest.upper() == wanted:
                        yield f'{code:04X}'


def _cid(page, font, char):
    doc = page.parent
    exact, truncated = [], []
    normalized = font_name(font)
    for xref, _, _, name, resource, encoding, referencer in page.get_fonts(full=True):
        if referencer or encoding != 'Identity-H' or not re.fullmatch(r'[A-Za-z0-9_.-]+', resource):
            continue
        candidate = font_name(name)
        if candidate == normalized:
            matches = exact
        elif len(font) == 24 and candidate.startswith(normalized):
            # MuPDF truncates some embedded font names to 24 characters.
            matches = truncated
        else:
            continue
        kind, target = doc.xref_get_key(xref, 'ToUnicode')
        if kind != 'xref':
            continue
        cmap = doc.xref_stream(int(target.split()[0]))
        if not cmap:
            continue
        matches.extend((resource, code, xref) for code in _codes(cmap, char))
    matches = exact or truncated
    return matches[0] if len(matches) == 1 else None


def placements(page, block, text, font, raw_spans, occupied, wrap):
    if page.rotation or len(text) > 2500:
        return
    glyphs = {}
    occurrences = Counter()
    for rect in block.source_boxes:
        for span in raw_spans.get(rect, ()):
            name = span['font']
            for char in span['chars']:
                c = char['c']
                if c.isspace() or (font.has_glyph(ord(c)) and not (
                        name.startswith('RolandOwnersManual') and c in ('Ġ', 'ň'))):
                    continue
                if c not in text:
                    return
                r = f.Rect(char['bbox'])
                size = span['size']
                if size <= 0:
                    return
                dims = (r.width / size, (r.y0-char['origin'][1]) / size,
                        (r.y1-char['origin'][1]) / size)
                ident = (name, c)
                value = (ident, dims)
                if c in glyphs and (glyphs[c][0] != ident or any(
                        abs(a-b) > .05 for a,b in zip(glyphs[c][1], dims, strict=True))):
                    return
                glyphs[c] = value
                occurrences[c] += 1
    if not glyphs or any(text.count(c) != n for c,n in occurrences.items()):
        return
    for c,(ident,dims) in list(glyphs.items()):
        mapping = _cid(page, *ident)
        if not mapping:
            return
        glyphs[c] = ((*ident, mapping[1]), dims)
    if any(not font.has_glyph(ord(c)) for c in text if not c.isspace() and c not in glyphs):
        return

    pattern = re.compile('([' + re.escape(''.join(glyphs)) + '])')

    class Metrics:
        @staticmethod
        def text_length(value, fontsize):
            return sum(glyphs[part][1][0]*fontsize if part in glyphs
                       else font.text_length(part,fontsize=fontsize) for part in pattern.split(value))

    r = f.Rect(block.box)
    width = page.rect.x1 - max(24, min(page.rect.width * .07, r.x0)) - r.x0
    low = min(block.size, max(6.8, .8 * block.size))
    for available in (width, min(width, r.width + 55), min(width, r.width + 20)):
        if available <= 0:
            continue
        for size in sorted({block.size, low, *(max(low, block.size-.35*i) for i in range(1,8))}, reverse=True):
            rows = wrap(text, Metrics, size, available)
            if not rows:
                continue
            pieces = []
            for i, line in enumerate(rows):
                x = r.x0
                baseline = r.y0 + size*(font.ascender + i*1.16)
                for part in pattern.split(line):
                    width_part = Metrics.text_length(part,size)
                    if part in glyphs:
                        glyph, (_, top, bottom) = glyphs[part]
                        box = f.Rect(x, baseline+top*size, x+width_part, baseline+bottom*size)
                        wording = part
                    else:
                        glyph = None
                        wording = part.strip()
                        left = x + font.text_length(part[:len(part)-len(part.lstrip())],fontsize=size)
                        box = f.Rect(left,baseline-font.ascender*size,
                                     left+font.text_length(wording,fontsize=size),baseline-font.descender*size)
                    x += width_part
                    if wording:
                        piece = replace(block, source_boxes=block.source_boxes if not pieces else (),
                                        native_glyph=glyph)
                        pieces.append((piece,size,[(wording,baseline,box)]))
            if not any(box not in page.rect or box.y1 > r.y1 + max(14, block.size * 2)
                       or any(box.intersects(other) for other in occupied)
                       for _,_,lines in pieces for _,_,box in lines):
                yield pieces


def draw_native(page, native):
    doc = page.parent
    commands = []
    for (font, char, cid), size, rgb, baseline, rect in native:
        resource = _cid(page,font,char)
        if resource is None or resource[1] != cid:
            raise ValueError('Шрифт исходной пиктограммы изменился.')
        x, y = f.Point(rect.x0, baseline) * ~page.transformation_matrix
        red, green, blue = rgb
        commands.append(f'q {red:.6f} {green:.6f} {blue:.6f} rg BT /{resource[0]} '
                        f'{size:.6f} Tf 1 0 0 1 {x:.6f} {y:.6f} Tm <{cid}> Tj ET Q')
    page.wrap_contents()
    contents = page.get_contents()
    xref = doc.get_new_xref()
    doc.update_object(xref, '<<>>')
    doc.update_stream(xref, ('\n'+'\n'.join(commands)+'\n').encode('ascii'))
    doc.xref_set_key(page.xref, 'Contents', '['+' '.join(f'{ref} 0 R' for ref in [*contents,xref])+']')
    return doc.reload_page(page)


def source_font_refs(page, blocks):
    refs = {}
    for block in blocks:
        if not block.native_glyph:
            continue
        name, char, cid = block.native_glyph
        match = _cid(page, name, char)
        if match is None or match[1] != cid:
            raise ValueError('Не найден шрифт исходной пиктограммы.')
        refs[match[0]] = match[2]
    return refs
