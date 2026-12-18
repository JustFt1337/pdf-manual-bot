"""Build source-preserving Russian editions from archive page checkpoints."""
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf as pdf

from .settings import ASSETS
from .archive import directory
from .archive_review import numbers, suspect

FONTS = [pdf.Font(fontfile=str(ASSETS/'fonts'/f'PTSans-{style}.ttf')) for style in ('Regular', 'Bold')]
INK = (0.08, .16, .24)
BLUE = (.03, .34, .48)


SYMBOLS = str.maketrans({'\u200c':' ', '\u200b':' ', '\ufeff':'','\x01':' ','◀':'<','▶':'>','ϕ':'Ø','φ':'Ø','⌀':'Ø','Ω':'Ω','⁄':'/','×':'×','■':'•','➔':'->','→':'->','←':'<-','↔':'<->','″':'"','′':"'",'♯':'#','♭':'b','≥':'>=','≤':'<=','≈':'~','✓':'+','−':'-','►':'->','●':'•','⁃':'-','ﬁ':'fi','ﬂ':'fl',
                        '※':'*','':' ','':'•','❶':'1','❷':'2','❸':'3','❹':'4'})


def wrap(text, font, size, width, indent=0):
    text = text.translate(SYMBOLS)
    lines = []
    for para in text.splitlines():
        line = ''
        for word in para.split():
            available = width if lines else width-indent
            if font.text_length(word, fontsize=size) > available and not line:
                return None
            test = (line + ' ' + word).strip()
            if font.text_length(test, fontsize=size) > available:
                if font.text_length(word, fontsize=size) > width:
                    return None
                lines.append(line)
                line = word
            else:
                line = test
        if line:
            lines.append(line)
    return lines


def fit(item, text, box):
    font = FONTS[item['bold']]
    for ratio in (1, .96, .91, .86, .81, .76, .71):
        size = min(item['size'], box.height / 1.14) * ratio
        if size < 6.4:
            break
        lines = wrap(text, font, size, box.width, item.get('indent',0))
        if lines and len(lines)*size*1.14 <= box.height + .01:
            return lines, size
    return None


def draw(page, x, y, text, size, bold=False, color=INK, native=False, *, rotate=0):
    font = FONTS[bold]
    name = ('Native' if native else 'Panel') + ('Bold' if bold else 'Regular')
    if not hasattr(page, '_archive_fonts'):
        page._archive_fonts = set()
    if name not in page._archive_fonts:
        page.insert_font(fontname=name, fontbuffer=font.buffer)
        page._archive_fonts.add(name)
    page.insert_text((x,y), text, fontsize=size, fontname=name, color=color, rotate=rotate)


def pixels(page, raster):
    if not raster:
        from PIL import Image
        pix = page.get_pixmap(colorspace=pdf.csGRAY)
        raster.append(Image.frombytes('L', (pix.width, pix.height), pix.samples))
    return raster[0]


def grow_down(page, box, boxes, raster):
    stop = min(page.rect.y1 - 8, box.y1 + min(46, box.height*1.6))
    for other in boxes:
        if other.y0 >= box.y1 and other.x0 < box.x1 and other.x1 > box.x0:
            stop = min(stop, other.y0 - 2)
    if stop < box.y1 + 6:
        return box
    strip = pixels(page, raster).crop((int(box.x0), int(box.y1)+1, int(box.x1)+1, int(stop)))
    occupied = strip.point(lambda v: 255 if v < 242 else 0).getbbox()
    if occupied:
        stop = min(stop, int(box.y1)+occupied[1]-1)
    return pdf.Rect(box.x0, box.y0, box.x1, max(stop,box.y1))


def extend(page, box, boxes, raster):
    """Expand only into empty white space, stopping at text, rules and artwork."""
    stop = min(page.rect.x1 - 8, box.x1 + min(160, box.width*1.1))
    for other in boxes:
        if other.x0 >= box.x1 and other.y0 < box.y1 and other.y1 > box.y0:
            stop = min(stop, other.x0 - 2)
    if stop < box.x1 + 4:
        return box
    strip = pixels(page, raster).crop((int(box.x1)+1, int(box.y0), int(stop), int(box.y1)+1))
    occupied = strip.point(lambda v: 255 if v < 242 else 0).getbbox()
    if occupied:
        stop = min(stop, int(box.x1)+occupied[0]-1)
    return pdf.Rect(box.x0, box.y0, max(box.x1,stop), box.y1)


def overlay(page, data, issues):
    if data['scan']:
        if not data.get('rows'):
            issues.append('Проверить страницу без распознанного текста')
        return [], [('', row) for row in data.get('rows', [])]
    placed, notes, raster = [], [], []
    if data.get('caption'):
        notes.append(('',data['caption']))
    boxes = [pdf.Rect(item['box']) for item in data['items']]
    # A paragraph may start after a warning icon and continue below it.
    starts = {}
    for block in page.get_text('dict',flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines',[]):
            if any(s['text'].strip() for s in line['spans']):
                starts.setdefault(round(line['bbox'][1],1),[]).append(line['bbox'][0])
    for key, src in data['source'].items():
        value = data.get('ru', {}).get(key)
        if not value:
            issues.append(f'Нет перевода блока {key}')
            continue
        if src in {'English','EN','IT','DE','FR','ES','USA','UK'}:
            continue
        if numbers(src) != numbers(value):
            issues.append(f'Сверить числа в блоке {key}: {src[:70]} → {value[:70]}')
        elif suspect(src, value):
            issues.append(f'Сверить полноту перевода блока {key}')
        if key in data.get('reviewed', {}) and numbers(src) - numbers(data['reviewed'][key]):
            issues.append(f'Повторный перевод блока {key} после расхождения в числах. Сверить оригинал.')
        if value == src:
            if len(src.split()) > 6:
                issues.append(f'Сверить исходный текст {key}: {src[:80]}')
            continue
        index = int(key)
        item = data['items'][index]
        box = boxes[index]
        first = min((x for x in starts.get(round(box.y0,1),[]) if box.x0-.1 <= x < box.x1),default=box.x0)
        if first-box.x0 > 3:
            item['indent'] = first-box.x0
        safe = (item['horizontal'] and page.rect.contains(box) and
                not any((box & other).get_area() > .06*min(box.get_area(),other.get_area())
                        for j,other in enumerate(boxes) if index != j))
        layout = fit(item, value, box) if safe else None
        if safe and (not layout or layout[1] < item['size']*.9):
            wider = extend(page, box, boxes, raster)
            candidate = fit(item, value, wider)
            if candidate and (not layout or candidate[1] > layout[1]):
                layout = candidate
                boxes[index] = wider
            if not layout:
                taller = grow_down(page, wider, boxes, raster)
                layout = fit(item, value, taller)
                if layout:
                    boxes[index] = taller
        if not layout:
            notes.append((src[:58] + ('…' if len(src)>58 else ''), value))
            continue
        lines, size = layout
        height = max(box.height, len(lines)*size*1.14)
        placed.append((item, pdf.Rect(box.x0,box.y0,boxes[index].x1,box.y0+height), layout))
        inset = min(box.height*.17, item['size']*.2)
        page.add_redact_annot(box + (.1,inset,-.1,-inset), fill=False, cross_out=False)
    if placed:
        page.apply_redactions(images=0, graphics=0)
        for item, box, (lines, size) in placed:
            color = pdf.sRGB_to_pdf(item['color'])
            y = box.y0 + (box.height-len(lines)*size*1.14)/2 + size*.87
            for n,line in enumerate(lines):
                x = box.x0 if n else box.x0+item.get('indent',0)
                draw(page, x, y, line, size, item['bold'], color, True)
                y += size*1.14
    return placed, notes


def panel(notes, width, size):
    rows = []
    y = 44
    for src, ru in notes:
        for text, bold, scale in ((src, True, .86), (ru, False, 1)):
            if not text:
                continue
            fs = size*scale
            lines = wrap(text, FONTS[bold], fs, width-40)
            if not lines:
                lines = []
                for word in text.split():
                    while len(word)>1 and FONTS[bold].text_length(word,fontsize=fs)>width-40:
                        n = max(1, int((width-40)/fs*.75))
                        lines.append(word[:n])
                        word = word[n:]
                    lines.append(word)
            for line in lines:
                y += fs*1.27
                rows.append((y,line,fs,bold))
        y += size*.68
    return rows, y+16


def build(src, cache, out, *, draft=False):
    folder = directory(src, cache)
    report = []
    with pdf.open(src) as doc, pdf.open() as result:
        links = [p.get_links() for p in doc]
        toc = doc.get_toc()
        prepared = []
        for i, page in enumerate(doc, 1):
            data = json.loads((folder/f'{i:04}.json').read_text(encoding='utf8'))
            issues = []
            if not data.get('done'):
                if not draft:
                    raise ValueError(f'Untranslated page {i}')
                issues.append('Перевод не завершён')
            placed, notes = overlay(page, data, issues)
            prepared.append((data, issues, placed, notes))
        for i, (data, issues, placed, notes) in enumerate(prepared, 1):
            page = doc[i-1]
            w, h = page.rect.width, page.rect.height
            side = w < h*1.3
            width = max(280, w*.52) if side else w
            size = max(10, min(16, w/55))
            columns = 1
            if not side and width >= 800 and len(notes) > 10:
                columns = 3 if width >= 1100 and len(notes) >= 45 else 2
                size = min(size, 11)
            if side and len(notes) >= 12:
                width = max(width, min(w, 460))
            if len(notes) > 30:
                size = min(size, 10)
            col_width = width/columns
            groups = [[] for _ in range(columns)]
            heights = [0]*columns
            weights = [panel([note], col_width, size)[1]-60 for note in notes]
            col = 0
            for note, weight in zip(notes, weights):
                if col+1 < columns and heights[col] and heights[col]+weight/2 > sum(weights)/columns:
                    col += 1
                groups[col].append(note)
                heights[col] += weight
            panels = [panel(group, col_width, size) for group in groups]
            height = max(hh for _,hh in panels)
            if not notes:
                width = height = 0
            target = result.new_page(width=w+width if side else w,
                                     height=max(h,height) if side else h+height)
            if page.get_contents():
                target.show_pdf_page(page.rect, doc, i-1)
            if notes:
                x, y = (w, 0) if side else (0, h)
                target.draw_rect((x,y,x+width,target.rect.height), color=None, fill=(.945,.969,.976))
                draw(target,x+20,y+26,f'ПЕРЕВОД   /   {i:02}',12,True,BLUE)
                for col, (rows, _) in enumerate(panels):
                    left = x + col*col_width
                    if col:
                        target.draw_line((left,y+42),(left,y+height-12),color=(.76,.85,.89),width=.6)
                    for dy, text, fs, bold in rows:
                        draw(target,left+20,y+dy,text,fs,bold,BLUE if bold else INK)
            report.append(dict(page=i, inline=len(placed), notes=len(notes), vision=data['scan'],
                               done=bool(data.get('done')), issues=issues))
        for i, group in enumerate(links):
            for link in group:
                if link['kind'] == pdf.LINK_NAMED and 0 <= link.get('page', -1) < len(doc):
                    point = link.get('to', pdf.Point(0,0))
                    dest = doc[link['page']]
                    point = point * dest.transformation_matrix if point.y else pdf.Point(0,0)
                    link = dict(kind=pdf.LINK_GOTO, page=link['page'], to=point, **{'from':link['from']})
                if link['kind'] in (pdf.LINK_GOTO, pdf.LINK_URI):
                    result[i].insert_link(link)
                else:
                    report[i]['issues'].append('Проверить нестандартную ссылку')
        if toc:
            result.set_toc(toc)
        # Keep full PT Sans glyph maps for mixed-script annotations.
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.part.pdf')
        result.save(tmp, garbage=3, deflate=True)
    with pdf.open(tmp) as check:
        if len(check) != len(report):
            raise ValueError('page count')
        for page, row in zip(check, report):
            page.get_pixmap(matrix=pdf.Matrix(.25,.25))
            extracted = page.get_text()
            if '\x00' in extracted:
                row['issues'].append('Проверить кодировку текста')
            if (row['inline'] or row['notes']) and not re.search('[А-Яа-я]', extracted):
                row['issues'].append('Не найден русский текст')
            def targets(group):
                return Counter((link.get('page'),link.get('uri')) for link in group)
            if targets(page.get_links()) != targets(links[page.number]):
                row['issues'].append('Сверить назначения ссылок')
    tmp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report
