"""Readable, paginated translations for blocks that cannot replace source text."""
import re
from itertools import groupby

import pymupdf as f

WIDTH, HEIGHT, PAD = 595, 842, 54
BODY, LEADING = 11, 16
INK = (.1, .16, .23)
ACCENT = (.09, .32, .49)
BG = (.93, .96, .98)


def _lines(text, font, width):
    def fits(s):
        return font.text_length(s, fontsize=BODY) <= width

    for para in text.splitlines():
        line = ''
        for word in para.split():
            if fits(f'{line} {word}'.strip()):
                line = f'{line} {word}'.strip()
                continue
            if line:
                yield line
                line = ''
            for ch in word:
                if line and not fits(line + ch):
                    yield line
                    line = ''
                line += ch
        yield line


def append_preview_note(doc, details, fonts, font_dir):
    page = doc.new_page(width=WIDTH, height=HEIGHT)
    for style in ('Regular', 'Bold'):
        page.insert_font(fontname=style, fontfile=str(font_dir / f'PTSans-{style}.ttf'))
    page.draw_rect(f.Rect(0, 0, WIDTH, 110), color=None, fill=BG)
    page.insert_text((PAD, 70), 'Перевод для просмотра', fontsize=23, fontname='Bold', color=INK)
    expected = []
    y = 144
    for paragraph in details:
        for line in _lines(paragraph, fonts['Regular'], WIDTH - 2*PAD):
            if not line:
                continue
            page.insert_text((PAD, y), line, fontsize=BODY, fontname='Regular', color=INK)
            expected.append(line)
            y += LEADING
        y += 8
    return page.number, expected


def append_translations(doc, blocks, fonts, font_dir):
    """Append in source page order. Return page/line checks and block destinations."""
    destinations, checks = {}, []
    toc = doc.get_toc(simple=False)
    chapters = []
    for source, group in groupby(sorted(blocks, key=lambda pair: (pair[0].page, pair[0].id)),
                                 key=lambda pair: pair[0].page):
        part = 0

        def new_page():
            nonlocal part
            part += 1
            p = doc.new_page(width=WIDTH, height=HEIGHT)
            for style in ('Regular', 'Bold'):
                p.insert_font(fontname=style, fontfile=str(font_dir / f'PTSans-{style}.ttf'))
            p.draw_rect(f.Rect(0, 0, WIDTH, 105), color=None, fill=BG)
            p.insert_text((PAD, 44), 'ПЕРЕВОД ВНЕ ИСХОДНОГО МАКЕТА', fontsize=10, fontname='Bold', color=ACCENT)
            p.insert_text((PAD, 77), f'Страница оригинала {source}' + (f' · часть {part}' if part > 1 else ''),
                          fontsize=23, fontname='Bold', color=INK)
            p.draw_line((PAD, 789), (WIDTH-PAD, 789), color=BG, width=1)
            p.insert_text((PAD, 810), f'К странице {source} оригинала', fontsize=10, fontname='Regular', color=ACCENT)
            p.insert_link({'kind': f.LINK_GOTO, 'from': f.Rect(PAD, 796, PAD+180, 815),
                           'page': source-1, 'to': f.Point(0, 0)})
            p.insert_text((WIDTH-PAD-36, 810), str(p.number+1), fontsize=10, fontname='Regular', color=INK)
            checks.append((p.number, source-1, []))
            if part == 1:
                chapters.append([2, f'Перевод страницы {source}', p.number+1])
            return p, 130

        p = None
        for block, text in group:
            # Fail explicitly rather than drawing missing-glyph boxes or silently omitting content.
            if any(not fonts['Regular'].has_glyph(ord(c)) for c in text if not c.isspace()):
                continue
            lines = list(_lines(text, fonts['Regular'], WIDTH-2*PAD-18))
            if not any(lines):
                continue
            if p is None or y + LEADING*min(2, len(lines)) + 26 > 770:
                p, y = new_page()
            destinations[block.id] = p.number+1

            def label(continued=False):
                p.insert_text((PAD, y), block.id + (' · продолжение' if continued else ''),
                              fontsize=9, fontname='Bold', color=ACCENT)

            label()
            y += 20
            for line in lines:
                if y > 770:
                    p, y = new_page()
                    label(True)
                    y += 20
                if line:
                    p.insert_text((PAD+9, y), line, fontsize=BODY, fontname='Regular', color=INK)
                    checks[-1][2].append((line, y))
                y += LEADING
            y += 12
    if chapters:
        doc.set_toc([*toc, [1, 'Перевод вне исходного макета', chapters[0][2]], *chapters])
    return destinations, checks


def verify_appendix(doc, checks):
    normalize = lambda text: re.sub(r'\s+', ' ', text).strip()
    for n, source, rows in checks:
        p = doc[n]
        if not any(link['kind'] == f.LINK_GOTO and link.get('page') == source for link in p.get_links()):
            raise ValueError(f'Страница {n+1}: не найдена ссылка на оригинал.')
        spans = {}
        for b in p.get_text('dict')['blocks']:
            for line in b.get('lines', ()):
                for sp in line['spans']:
                    x, y = sp['origin']
                    if abs(x-PAD-9) < .1 and not (f.Rect(sp['bbox']) in p.rect):
                        raise ValueError(f'Страница {n+1}: текст не помещается в область страницы.')
                    if abs(x-PAD-9) < .1:
                        spans.setdefault(round(y, 1), []).append(normalize(sp['text']))
        if any(spans.get(round(y, 1)) != [normalize(text)] for text, y in rows):
            raise ValueError(f'Страница {n+1}: не весь перевод найден в сохранённом PDF.')
