"""Conservative replacements in cells with proven boundaries."""
from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf as f

from .language import concerns
from .pdf import _apply, _fonts, _open, _render, _unchanged, _verify_rows, _wrap
from .types import Block, Box


def normalized(s):
    return ' '.join(s.split())


@dataclass(frozen=True)
class Cell:
    id: str
    box: Box
    source: str
    spans: tuple[Box, ...]
    size: float
    color: int
    style: str


def cells_on(page):
    if page.rotation:
        return []
    spans = [(f.Rect(s['bbox']), tuple(line['dir']), s)
             for block in page.get_text('dict', flags=f.TEXTFLAGS_DICT & ~f.TEXT_PRESERVE_IMAGES)['blocks']
             for line in block['lines'] for s in line['spans'] if s['text'].strip()]
    protected = [f.Rect(link['from']) for link in page.get_links()]
    protected += [f.Rect(info['bbox']) for info in page.get_image_info()]
    tables = sorted(page.find_tables().tables, key=lambda t: (t.bbox[1], t.bbox[0]))
    cells = []
    for t, table in enumerate(tables, 1):
        if table.col_count < 2:
            continue
        merged = any(box is None for entry in table.rows for box in entry.cells)
        if merged:
            # A merged cell remains a usable rectangle only when all detected
            # rectangles form a complete and nonoverlapping table grid.
            bounds = f.Rect(table.bbox)
            physical = [f.Rect(box) for entry in table.rows for box in entry.cells if box is not None]
            if (any(len(entry.cells) != table.col_count for entry in table.rows)
                    or any(box.is_empty or box not in bounds for box in physical)
                    or any(a.intersects(b) for i, a in enumerate(physical) for b in physical[i+1:])
                    or abs(sum(box.get_area() for box in physical) - bounds.get_area()) > .5):
                continue
        for row, entry in enumerate(table.rows, 1):
            cells_in_row = [(col, f.Rect(box)) for col, box in enumerate(entry.cells, 1) if box is not None]
            if not merged:
                boxes = [box for _, box in cells_in_row]
                if (len(boxes) != table.col_count
                        or max(b.y0 for b in boxes)-min(b.y0 for b in boxes) > .2
                        or max(b.y1 for b in boxes)-min(b.y1 for b in boxes) > .2
                        or any(abs(a.x1-b.x0) > .2 for a,b in zip(boxes,boxes[1:]))):
                    continue
            for col, box in cells_in_row:
                if any(box.intersects(p) for p in protected):
                    continue
                inside = box + (1, .3, -1, -.3)
                hit = [(r,d,s) for r,d,s in spans if r.intersects(box)]
                if not hit or any(r not in inside or d != (1,0) for r,d,_ in hit):
                    continue
                styles = {(round(s['size'],1), s['color'], bool(s['flags'] & f.TEXT_FONT_BOLD),
                           bool(s['flags'] & f.TEXT_FONT_ITALIC)) for _,_,s in hit}
                if len(styles) != 1:
                    continue
                size, color, bold, italic = styles.pop()
                source = normalized(page.get_text('text', clip=inside, sort=True))
                if not source:
                    continue
                style = ('Bold' if bold else '') + ('Italic' if italic else '') or 'Regular'
                cells.append(Cell(f'p{page.number+1:03}-t{t:02}-r{row:02}-c{col:02}', tuple(box), source,
                                  tuple(tuple(r) for r,_,_ in hit), size, color, style))
    return cells


def _placement(cell, page_no, text, font):
    if not re.search('[А-Яа-яЁё]', text) or concerns(cell.source, text, ()):
        return None
    if any(not font.has_glyph(ord(c)) for c in text if not c.isspace()):
        return None
    box = f.Rect(cell.box) + (3, .5, -3, -.5)
    size = cell.size  # First strategy: keep the original grid and type size.
    lines = _wrap(text, font, size, box.width)
    if not lines:
        return None
    ascent, descent = font.ascender*size, -font.descender*size
    step = size*1.18
    height = ascent + descent + (len(lines)-1)*step
    if height > box.height:
        return None
    rows = []
    for i, line in enumerate(lines):
        y = box.y0 + (box.height-height)/2 + ascent + i*step
        width = font.text_length(line, fontsize=size)
        x = box.x0 if cell.id.endswith('-c01') else (box.x0 + box.x1 - width)/2
        rows.append((line,y,f.Rect(x,y-ascent,x+width,y+descent)))
    return Block(cell.id,page_no,cell.source,cell.box,cell.spans,size,cell.color,cell.style,False,()), size, rows


def compose_table_proof(source, output, page_no, translations):
    """Replace only explicit source-matched cells; no mutation on failed validation."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError('Результат должен быть отдельным файлом.')
    if not translations or not isinstance(translations, dict):
        raise ValueError('Нужен словарь переводов по ID ячейки.')
    fonts = _fonts()
    temp = output.with_name(output.name+'.table.tmp')
    try:
        with _open(source) as doc, _open(source) as original:
            if not 1 <= page_no <= len(doc):
                raise ValueError('Страница вне PDF.')
            p = doc[page_no-1]
            cells = cells_on(p)
            by_id = {c.id:c for c in cells}
            placements, skipped = [], {}
            for cid, entry in translations.items():
                cell = by_id.get(cid)
                if not cell or not isinstance(entry,dict) or entry.get('source') != cell.source:
                    skipped[cid] = 'нет подтверждённого совпадения с ячейкой оригинала'
                    continue
                text = entry.get('translation')
                cand = _placement(cell,page_no,text,fonts[cell.style]) if isinstance(text,str) else None
                if not cand:
                    skipped[cid] = 'перевод не прошёл проверку текста или геометрии'
                    continue
                placements.append(cand)
            if not placements:
                raise ValueError('Нет ячеек, пригодных для безопасной замены.')
            _apply(p,placements)
            doc.save(temp,garbage=3,deflate=True)
            with f.open(temp) as saved:
                if len(saved) != len(original):
                    raise ValueError('Изменилось число страниц.')
                changed = {b.id for b,_,_ in placements}
                masks = [r for b,_,rows in placements for r in (*b.source_boxes, *(r for _,_,r in rows))]
                for i, old in enumerate(original):
                    new = saved[i]
                    def links(page):
                        return [{k:v for k,v in l.items() if k not in ('xref','id')} for l in page.get_links()]
                    if old.rect != new.rect or old.rotation != new.rotation or links(old) != links(new):
                        raise ValueError(f'Изменилась геометрия или ссылки страницы {i+1}.')
                    if not _unchanged(_render(old),_render(new),masks if i == page_no-1 else []):
                        raise ValueError(f'Изменился рендер вне разрешённых областей: страница {i+1}.')
                new = saved[page_no-1]
                if _verify_rows(new, placements):
                    raise ValueError('Перевод отсутствует в нужной позиции сохранённого PDF.')
                for cell in cells:
                    clip = f.Rect(cell.box) + (1,.3,-1,-.3)
                    expected = translations[cell.id]['translation'] if cell.id in changed else cell.source
                    if normalized(new.get_text('text',clip=clip,sort=True)) != normalized(expected):
                        raise ValueError(f'Не совпало содержимое ячейки {cell.id}.')
        temp.replace(output)
        return {'placed': sorted(changed), 'skipped': skipped, 'unchanged_cells_checked': len(cells)-len(changed)}
    finally:
        temp.unlink(missing_ok=True)
