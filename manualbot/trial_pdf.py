"""Render the confirmed trial as a new PDF and verify the saved result."""
from collections import Counter, defaultdict
from itertools import groupby
import re
from urllib.parse import urlsplit

import pymupdf as fitz

from .pdf import _open
from .settings import ASSETS, MAX_OUTPUT
from .trial_plan import LIST_START, cell_fragments
from .vision_png import MAX_IMAGE_BYTES, page_image

URL = re.compile(r"https?://[^\s<>]+|(?:[\w-]+\.)+(?:com|org|net|edu)(?:/[^\s<>]*)?", re.I)
PAGE = fitz.Rect(0, 0, 595, 842)
MARGIN = 45
BOTTOM = 786
LEADING = 16
FONT_DIR = ASSETS / 'fonts'
FONT_FILES = {'PT': FONT_DIR / 'PTSans-Regular.ttf', 'PTBold': FONT_DIR / 'PTSans-Bold.ttf'}
TITLE = 'Пробный перевод раздела'
EDITION_TITLE = 'Русское издание'
LABEL_BACKGROUNDS = {'white': 1, 'light_gray': .83, 'dark_gray': .30}


def is_unicolor(pixmap):
    samples = pixmap.samples
    return bool(samples) and samples == samples[:pixmap.n] * (pixmap.width * pixmap.height)


def urls(text):
    return list(dict.fromkeys(match.group().rstrip('.,;:!?)]') for match in URL.finditer(text)))


def safe_uri(value):
    try:
        uri = urlsplit(value)
        if uri.scheme in ('http', 'https') and uri.hostname and not uri.username and not uri.password:
            return value
    except ValueError:
        pass
    raise ValueError('В пробе поддерживаются только внешние ссылки HTTP и HTTPS.')


def source_links(doc, trial, *, internal=None):
    assigned = defaultdict(list)
    named = None
    for number in trial.pages:
        page = doc[number - 1]
        if page.rotation:
            raise ValueError(f'Стр. {number}. В пробе не поддерживается повёрнутая страница.')
        members = [ident for group in trial.groups for ident in group['ids'] if trial.fragments[ident]['page'] == number]
        cuts = [fitz.Rect(group['figure']['box']) for group in trial.groups
                if group.get('figure', {}).get('page') == number]
        for link in page.get_links():
            anchor = link['from']
            hits = [key for key, fragment in trial.fragments.items()
                    if fragment['page'] == number and anchor.intersects(fitz.Rect(fragment['box']))]
            matching = [key for key in hits if key in members]
            if any(anchor.intersects(cut) for cut in cuts):
                raise ValueError(f'Стр. {number}. Ссылка внутри схемы требует отдельной проверки.')
            if not matching and hits:
                continue  # Anchor is entirely in accounted-for material outside the edition.
            if len(matching) != 1 or len(hits) != 1:
                raise ValueError(f'Стр. {number}. Неподдерживаемая или непривязанная ссылка. Сверьте исходную аннотацию.')
            key = matching[0]
            if link['kind'] == fitz.LINK_URI:
                assigned[key].append(safe_uri(link.get('uri', '')))
            elif internal is not None and link['kind'] in (fitz.LINK_GOTO, fitz.LINK_NAMED):
                if link['kind'] == fitz.LINK_NAMED:
                    if named is None:
                        named = doc.resolve_names()
                    dest = named.get(link.get('nameddest'), {})
                    target = dest.get('page', -1) + 1
                    raw_point = dest.get('to')
                    point = (fitz.Point(raw_point) * doc[target - 1].transformation_matrix
                             if 1 <= target <= len(doc) and raw_point is not None else None)
                else:
                    target = link.get('page', -1) + 1
                    point = link.get('to')
                if (not (1 <= target <= len(doc) and isinstance(point, fitz.Point))
                        or (key in internal and internal[key] != (target, point))):
                    raise ValueError(f'{key}. Неоднозначная внутренняя ссылка.')
                internal[key] = (target, point)
            else:
                raise ValueError(f'{key}. Неподдерживаемый тип ссылки.')
    return dict(assigned)


def preflight_pdf(source, trial, *, full=False):
    with _open(source) as doc:
        if full:
            for group in trial.groups:
                figure = group.get('figure')
                if figure and figure.get('separate_native'):
                    labels = [fitz.Rect(trial.fragments[key]['box'])
                              for key in [*figure['labels'], *figure.get('translated_labels', [])]]
                    pixmap = figure_pixmap(doc, figure['page'], fitz.Rect(figure['box']), labels,
                                           overlays=figure.get('overlays', ()), scale=1)
                    if is_unicolor(pixmap):
                        raise ValueError(f'{group["id"]}: вырезка схемы пуста после отделения текста.')
        return source_links(doc, trial, internal={} if full else None)


def normalize(text):
    return ' '.join(text.split())


def text_lines(text, measure, width, ident):
    result = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        line = ''
        for word in words:
            candidate = f'{line} {word}' if line else word
            if measure(candidate) > width:
                if not line or measure(word) > width:
                    raise ValueError(f'{ident}. Слово или ссылка не помещается по ширине страницы.')
                result.append(line)
                line = word
            else:
                line = candidate
        if line:
            result.append(line)
    if not result:
        raise ValueError(f'{ident}. Пустой текст.')
    return result


class TrialRenderer:
    def __init__(self, output, source, trial, translations, links, edition_start, title, *,
                 internal=None, reference_pages=None):
        self.output = output
        self.source = source
        self.trial = trial
        self.translations = translations
        self.links = links
        self.internal = internal or {}
        self.reference_pages = reference_pages or {}
        self.printed_references = {}
        self.fonts = {name: fitz.Font(fontfile=str(path)) for name, path in FONT_FILES.items()}
        self.fonts['TrialFallback'] = fitz.Font('helv')
        self.fonts['TrialCJK'] = fitz.Font('cjk')
        self.bluetooth = self.source_bluetooth() if any('Ġ' in value for value in translations.values()) else None
        self.regions = []
        self.page = None
        self.y = None
        self.edition_start = edition_start
        self.title = title

    def source_bluetooth(self):
        for page in self.source:
            for block in page.get_text('rawdict', flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
                for line in block.get('lines', ()):
                    for span in line['spans']:
                        if not span['font'].startswith('RolandOwnersManual') or span['size'] <= 0:
                            continue
                        for char in span['chars']:
                            if char['c'] == 'Ġ':
                                clip = fitz.Rect(char['bbox'])
                                pixmap = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=clip,
                                                         alpha=True, annots=False)
                                return pixmap, clip, char['origin'][1], span['size']

    def new_page(self):
        self.page = self.output.new_page(width=PAGE.width, height=PAGE.height)
        for name, path in FONT_FILES.items():
            self.page.insert_font(fontname=name, fontfile=str(path))
        self.page.insert_font(fontname='TrialFallback', fontbuffer=self.fonts['TrialFallback'].buffer)
        self.page.insert_text((MARGIN, 33), self.title, fontname='PT', fontsize=10, color=(.26, .32, .36))
        self.page.insert_text((MARGIN, 816), str((self.edition_start or 0) + len(self.output)), fontname='PT', fontsize=10)
        self.y = 57

    def runs(self, text, name, size):
        def family(char):
            if char == 'Ġ' and self.bluetooth:
                return 'SourceBluetooth'
            return next(font for font in (name, 'TrialFallback', 'TrialCJK') if self.fonts[font].has_glyph(ord(char)))

        for font_name, segment in groupby(text, family):
            line = ''.join(segment)
            if font_name == 'SourceBluetooth':
                yield font_name, line, len(line) * self.bluetooth[1].width * size / self.bluetooth[3]
            else:
                yield font_name, line, self.fonts[font_name].text_length(line, fontsize=size)

    def content(self, ident, kind, width, *, quote_source=False):
        frag = self.trial.fragments[ident]
        text = self.translations.get(ident, frag['text'])
        if ident in self.internal:
            source_page, _ = self.internal[ident]
            number = self.reference_pages.get(ident, source_page)
            text, count = re.subn(rf'\([ \t]*(?:стр\.|p\.)[ \t]*{source_page}[ \t]*(?:оригинала[ \t]*)?\)',
                                  f'(стр. {number})', text, flags=re.IGNORECASE)
            if count:
                self.printed_references[ident] = number
        if marker := frag.get('diagram_marker'):
            text = f'[{marker}] {text}'
        if quote_source:
            text = f'«{normalize(frag["text"])}» — {text}'
        name, size = ('PTBold', 15) if kind == 'heading' else ('PT', 11)
        external = list(self.links.get(ident, []))
        for value in urls(normalize(frag['text'])):
            uri = safe_uri(value if '://' in value else 'https://' + value)
            if uri not in external:
                external.append(uri)
        # A standalone URL is drawn once as the clickable line below.
        text = '\n'.join(line for line in text.splitlines() if line.strip() not in external)
        for char in set(text + ''.join(external)):
            if not char.isspace() and not any(self.fonts[font].has_glyph(ord(char))
                                             for font in (name, 'TrialFallback', 'TrialCJK')):
                raise ValueError(f'{ident}. В шрифтах нет символа U+{ord(char):04X}.')

        def measure(value):
            return sum(advance for _, _, advance in self.runs(value, name, size))

        lines = text_lines(text, measure, width, ident) if text.strip() or not external else []
        # Link annotations in PDF can use arbitrary anchor text. Keep their destinations visible and clickable.
        for uri in external:
            if len(text_lines(uri, measure, width, ident)) != 1:
                raise ValueError(f'{ident}. Ссылка не помещается в колонку.')
        return name, size, lines, external

    def draw(self, ident, kind, x, y, width, content, *, bottom=None):
        name, size, lines, external = content
        end = y + LEADING * (len(lines) + len(external))
        if end > BOTTOM or (bottom is not None and end > bottom):
            raise ValueError(f'{ident}. Не хватает места для текста.')
        dest = fitz.Rect(x, y, x + width, end)
        if kind == 'warning':
            self.page.draw_rect(fitz.Rect(x - 7, y, x + width + 7, end), color=(.66, .43, .18),
                                fill=(1, .98, .93), width=.65)
        icons = []
        for n, line in enumerate(lines + external):
            baseline = y + 12 + n * LEADING
            is_link = n >= len(lines)
            position = x
            for font_name, segment, advance in self.runs(line, name, size):
                if font_name == 'SourceBluetooth':
                    pixmap, clip, original_baseline, original_size = self.bluetooth
                    scale = size / original_size
                    top = baseline + (clip.y0 - original_baseline) * scale
                    for _ in segment:
                        box = fitz.Rect(position, top, position + clip.width * scale, top + clip.height * scale)
                        self.page.insert_image(box, pixmap=pixmap, keep_proportion=False)
                        # Keep the source PDF's text mapping in the searchable text layer.
                        text_font = name if self.fonts[name].has_glyph(ord('Ġ')) else 'TrialFallback'
                        self.page.insert_text((position, baseline), 'Ġ', fontname=text_font, fontsize=size, render_mode=3)
                        icons.append({'id': 'Bluetooth', 'source_char': 'Ġ', 'box': list(box)})
                        position = box.x1
                    continue
                if font_name == 'TrialCJK':
                    self.page.insert_font(fontname=font_name, fontbuffer=self.fonts[font_name].buffer)
                self.page.insert_text((position, baseline), segment, fontname=font_name, fontsize=size,
                                      color=(.1, .29, .49) if is_link else (.1, .13, .16))
                position += advance
            if is_link:
                self.page.insert_link({'kind': fitz.LINK_URI, 'from': fitz.Rect(x, baseline - 11,
                                       position, baseline + 3), 'uri': line})
        self.regions.append({'id': ident, 'kind': kind, 'source_page': self.trial.fragments[ident]['page'],
                             'output_page': len(self.output), 'box': list(dest),
                             'text': ' '.join(lines + external), 'links': external,
                             **({'source_icons': icons} if icons else {})})
        return end

    def add_text(self, ident, kind):
        width = PAGE.width - 2 * MARGIN
        name, size, lines, external = self.content(ident, kind, width)
        if kind in ('warning', 'heading') and LEADING * (len(lines) + len(external)) > BOTTOM - 57:
            raise ValueError(f'{ident}. Блок предупреждения или заголовок не помещается целиком.')
        while lines or external:
            capacity = int((BOTTOM - self.y) // LEADING)
            total = len(lines) + len(external)
            if capacity < min(2, total) or (kind in ('warning', 'heading') and total > capacity):
                self.new_page()
                capacity = int((BOTTOM - self.y) // LEADING)
            if total > capacity and lines and LIST_START.match(lines[0]):
                boundary = max((n for n, line in enumerate(lines) if 0 < n <= capacity and LIST_START.match(line)),
                               default=0)
                if not boundary and self.y > 57:
                    self.new_page()
                    continue
                if not boundary:
                    raise ValueError(f'{ident}. Нумерованный пункт не помещается целиком на страницу.')
                capacity = boundary
            chunk, lines = lines[:capacity], lines[capacity:]
            count = capacity - len(chunk)
            link_chunk, external = external[:count], external[count:]
            self.y = self.draw(ident, kind, MARGIN, self.y, width, (name, size, chunk, link_chunk)) + 8

    def add_figure(self, group):
        data = group['figure']
        rect = fitz.Rect(data['box'])
        width = PAGE.width - 2 * MARGIN
        legend_ids = {row['id'] for row in data.get('overlays', [])}
        quoted = set(data.get('translated_labels', []))
        captions = [(ident, self.content(ident, 'caption', width, quote_source=ident in quoted))
                    for ident in group['ids'] if ident not in legend_ids]
        caption_height = sum(LEADING * (len(lines) + len(links)) + 4 for _, (_, _, lines, links) in captions)
        scale = min(width / rect.width, (BOTTOM - 57 - caption_height - 15) / rect.height,
                    460 / rect.height, 1.5)
        if scale < .65:
            raise ValueError(f"{group['id']}. Схема или подписи слишком велики для читаемой сборки.")
        height = scale * rect.height
        if self.y + height + caption_height + 10 > BOTTOM:
            self.new_page()
        left = (PAGE.width - rect.width * scale) / 2
        box = fitz.Rect(left, self.y, left + rect.width * scale, self.y + height)
        if data.get('separate_native'):
            labels = [fitz.Rect(self.trial.fragments[key]['box'])
                      for key in [*data['labels'], *data.get('translated_labels', [])]]
            image = figure_pixmap(self.source, data['page'], rect, labels, overlays=data.get('overlays', ()))
        else:
            image = self.source[data['page'] - 1].get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect,
                                                             colorspace=fitz.csRGB, alpha=False, annots=False)
        same_pixels = (data.get('pixel_evidence_note') and not data.get('overlays') and image.digest ==
                       self.source[data['page'] - 1].get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect,
                                                                colorspace=fitz.csRGB, alpha=False,
                                                                annots=False).digest)
        self.page.insert_image(box, pixmap=image, keep_proportion=False)
        self.regions.append({'id': group['id'], 'kind': 'figure', 'source_page': data['page'],
                             'source_box': list(rect), 'labels': data['labels'], 'caption_ids': group['ids'],
                             'overlays': data.get('overlays', []),
                             'translated_labels': data.get('translated_labels', []),
                             'source_parent': data.get('source_parent', group['id']),
                             'clear_of_text': data.get('clear_of_text', {}),
                             'artwork_markings': data.get('artwork_markings', []),
                             'output_page': len(self.output), 'box': list(box),
                             **({'source_artwork_identical': True, 'source_artwork_note': data['pixel_evidence_note']}
                                if same_pixels else {}),
                             'image_digest': image.digest.hex()})
        self.y = box.y1 + 8
        for ident, content in captions:
            self.y = self.draw(ident, 'caption', MARGIN, self.y, width, content) + 4
        for ident in group['ids']:
            if ident in legend_ids:
                self.add_text(ident, 'caption')
        self.y += 10

    def add_table(self, group):
        rows = [[cell_fragments(cell) for cell in row] for row in group['rows']]
        columns = list(zip(*rows))
        available = PAGE.width - 2 * MARGIN
        widths = [available / len(columns)] * len(columns)
        if len(columns) > 4:
            # Use the native space occupied by each column to distribute the extra width.
            weights = [max((fitz.Rect(self.trial.fragments[ident]['box']).width
                            for cell in column for ident in cell), default=1) for column in columns]
            minimum = 60
            extra = available - len(columns) * minimum
            widths = [minimum + extra * weight / sum(weights) for weight in weights]
        items = [[[self.content(ident, 'table', width - 12) for ident in cell]
                  for cell, width in zip(row, widths)] for row in rows]
        heights = [max(sum(LEADING * (len(lines) + len(links)) for _, _, lines, links in cell)
                       for cell in row) + 10 for row in items]
        if any(height > BOTTOM - 57 for height in heights):
            raise ValueError(f"{group['id']}. Строка таблицы не помещается целиком на странице.")
        total_height = sum(heights)
        first_chunk = total_height if total_height <= BOTTOM - 57 else sum(heights[:2])
        if self.y + first_chunk > BOTTOM:
            self.new_page()
        for row_number, (row, cells, height) in enumerate(zip(rows, items, heights)):
            if self.y + height > BOTTOM:
                self.new_page()
            x = MARGIN
            for ids, cell, width in zip(row, cells, widths):
                border = fitz.Rect(x, self.y, x + width, self.y + height)
                self.page.draw_rect(border, color=(.73, .77, .8),
                                    fill=(.93, .96, .98) if row_number == 0 else None, width=.55)
                y = self.y + 5
                for ident, content in zip(ids, cell):
                    y = self.draw(ident, 'table', x + 6, y, width - 12, content, bottom=border.y1)
                x += width
            self.y += height
        self.y += 10

    def render(self, breaks):
        self.new_page()
        for group in self.trial.groups:
            if group['id'] in breaks and self.y > 57:
                self.new_page()
            kind = group['kind']
            if kind == 'figure':
                self.add_figure(group)
            elif kind == 'table':
                self.add_table(group)
            else:
                if kind == 'heading' and self.y + 72 > BOTTOM:
                    self.new_page()
                for ident in group['ids']:
                    self.add_text(ident, kind)
        return self.regions


def connect_internal(output, trial, regions, internal):
    first, by_page = {}, defaultdict(list)
    for region in regions:
        key = region['id']
        if key not in first:
            first[key] = region
            by_page[region['source_page']].append(key)
    equivalents = {row['id']: row['english_ids'] for row in trial.duplicates if row.get('verified')}
    for key, (source_page, point) in internal.items():
        candidates = list(by_page[source_page])
        candidates += [k for k in equivalents if trial.fragments[k]['page'] == source_page]
        if key not in first or not candidates:
            raise ValueError(f'{key}. В издании нет проверенной цели внутренней ссылки.')

        def distance(ident):
            box = fitz.Rect(trial.fragments[ident]['box'])
            return (max(box.y0 - point.y, point.y - box.y1, 0), max(box.x0 - point.x, point.x - box.x1, 0))

        target = min(candidates, key=distance)
        source_target = target
        if target in equivalents:
            links = equivalents[target]
            if len(links) != 1 or links[0] not in first:
                raise ValueError(f'{key}. Исходная ссылка указывает на дубль без однозначной цели.')
            target = links[0]
        origin, dest = first[key], first[target]
        box = fitz.Rect(origin['box'])
        out_number = dest['output_page'] - 1
        out_point = fitz.Rect(dest['box']).tl
        note = {'page': out_number, 'to': tuple(out_point), 'box': list(box),
                'source_target': {'page': source_page, 'id': source_target,
                                  'text': trial.fragments[source_target]['text']},
                'output_target': {'page': dest['output_page'], 'id': target, 'text': dest.get('text'),
                                  'box': dest['box']}}
        output[origin['output_page'] - 1].insert_link({'kind': fitz.LINK_GOTO, 'from': box,
                                                        'page': out_number, 'to': out_point})
        origin['internal_link'] = note


def verify_saved(path, regions):
    with fitz.open(path) as doc:
        by_page = defaultdict(list)
        for region in regions:
            by_page[region['output_page']].append(region)
        if set(by_page) != set(range(1, len(doc) + 1)):
            raise ValueError('В сохранённом PDF есть пустая страница.')
        for number, expected in by_page.items():
            page = doc[number - 1]
            placed = []
            expected_links = Counter()
            images = page.get_image_info(hashes=True)
            actual = page.get_links()
            expected_internal = 0
            for region in expected:
                box, ident = fitz.Rect(region['box']), region['id']
                if not PAGE.contains(box) or any(box.intersects(prior) for prior in placed):
                    raise ValueError(f'{ident}. Области PDF пересекаются или выходят за страницу.')
                placed.append(box)
                if region['kind'] == 'figure':
                    if not any(info['digest'].hex() == region['image_digest']
                               and max(abs(a - b) for a, b in zip(info['bbox'], box)) < 1 for info in images):
                        raise ValueError(f'{ident}. Сохранённая схема отсутствует или изменилась.')
                    continue
                if normalize(page.get_textbox(box)) != normalize(region['text']):
                    raise ValueError(f'{ident}. Текст в сохранённом PDF не совпадает с проверенным переводом.')
                for icon in region.get('source_icons', []):
                    if not any(max(abs(a - b) for a, b in zip(info['bbox'], icon['box'])) < .2
                               for info in images):
                        raise ValueError(f'{ident}. В сохранённом PDF отсутствует пиктограмма {icon["id"]}.')
                links = Counter(link.get('uri') for link in actual if link['kind'] == fitz.LINK_URI and box.contains(link['from']))
                if links != Counter(region['links']):
                    raise ValueError(f'{ident}. Ссылки в сохранённом PDF отличаются от проверенных.')
                expected_links.update(region['links'])
                if note := region.get('internal_link'):
                    expected_internal += 1
                    hits = [l for l in actual if l['kind'] == fitz.LINK_GOTO and l['page'] == note['page']
                            and max(abs(a - b) for a, b in zip(l['from'], note['box'])) < .2
                            and max(abs(a - b) for a, b in zip(l['to'], note['to'])) < .2]
                    if len(hits) != 1:
                        raise ValueError(f'{ident}. Внутренняя ссылка не сохранилась.')
            if (Counter(l.get('uri') for l in actual if l['kind'] == fitz.LINK_URI) != expected_links
                    or len(actual) != sum(expected_links.values()) + expected_internal):
                raise ValueError(f'Стр. {number}. В PDF остались непривязанные ссылки.')


def figure_pixmap(source, number, rect, labels, *, overlays=(), scale=2):
    """Render artwork from a temporary page, preserving images and vector paths."""
    with fitz.open() as temporary:
        temporary.insert_pdf(source, from_page=number - 1, to_page=number - 1,
                             links=False, annots=False)
        page = temporary[0]

        def glyphs(*, complete_lines=False):
            data = page.get_text('rawdict', flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
            return [(char['c'], tuple(char['bbox'])) for block in data['blocks']
                    for line in block.get('lines', []) if rect.intersects(fitz.Rect(line['bbox']))
                    for span in line['spans'] for char in span['chars']
                    if char['c'].strip() and (complete_lines or rect.intersects(fitz.Rect(char['bbox'])))]

        before = glyphs(complete_lines=True)
        keep = {char for char in before if any(box.intersects(fitz.Rect(char[1])) for box in labels)}
        # A PDF text run can reposition following glyphs when partially rewritten.
        # Clear each affected line through its end on this disposable page.
        for char in before:
            if char in keep:
                continue
            box = fitz.Rect(char[1])
            center = (box.tl + box.br) / 2
            point = fitz.Rect(center.x - .1, center.y - .1, center.x + .1, center.y + .1)
            page.add_redact_annot(point, fill=False, cross_out=False)
        if len(keep) != len(before):
            page.apply_redactions(images=0, graphics=0, text=0)
            after = glyphs()
            expected = [char for char in before if char in keep and rect.intersects(fitz.Rect(char[1]))]
            if expected != after:
                raise ValueError(f'Стр. {number}: не удалось отделить текст схемы без потери её обозначений.')
        for row in overlays:
            box = fitz.Rect(row['box'])
            marker_box = fitz.Rect(row.get('marker_box', row['box']))
            marker = f"[{row['marker']}]"
            size = 8
            width = fitz.get_text_length(marker, fontname='hebo', fontsize=size)
            if (not rect.contains(box) or not rect.contains(marker_box)
                    or marker_box.width < width + 1 or marker_box.height < size + 1):
                raise ValueError(f'{row["id"]}: в области схемы не помещается читаемое обозначение.')
            shade = LABEL_BACKGROUNDS[row['background']]
            background = (shade,) * 3
            foreground = ((1 if shade < .5 else 0),) * 3
            page.draw_rect(box, color=None, fill=background)
            page.insert_text((marker_box.x0 + (marker_box.width - width) / 2,
                              marker_box.y0 + (marker_box.height + size * .65) / 2),
                             marker, fontname='hebo', fontsize=size, color=foreground)
        return page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=rect, colorspace=fitz.csRGB,
                               alpha=False, annots=False)


def render_trial(source, output, trial, translations, breaks, *, edition_start=None, edition_title=None, full=False):
    expected = {unit['fragment_id'] for batch in trial.batches for unit in batch}
    if translations.keys() != expected:
        raise ValueError('Набор переводов не совпадает с обязательными ID.')
    with _open(source) as original:
        title = edition_title or (TITLE if edition_start is None else EDITION_TITLE)
        internal = {} if full else None
        external = source_links(original, trial, internal=internal)
        required = {ident for group in trial.groups for ident in
                    group['ids'] + group.get('figure', {}).get('labels', [])}
        reference_pages = {}
        # Printed references can change line wrapping, so verify the final pagination.
        for _ in range(4):
            with fitz.open() as result:
                renderer = TrialRenderer(result, original, trial, translations, external, edition_start, title,
                                         internal=internal, reference_pages=reference_pages)
                regions = renderer.render(breaks)
                if internal:
                    connect_internal(result, trial, regions, internal)
                actual = {row['id']: row['internal_link']['output_target']['page'] + (edition_start or 0)
                          for row in regions if row.get('internal_link')
                          and row['id'] in renderer.printed_references}
                if actual != renderer.printed_references:
                    reference_pages = actual
                    continue
                placed = {ident for row in regions for ident in
                          (row['labels'] if row['kind'] == 'figure' else [row['id']])}
                if placed != required:
                    raise ValueError('В вёрстке отсутствуют обязательные фрагменты.')
                result.set_metadata({'title': title, 'subject': trial.title})
                result.subset_fonts()
                result.save(output, garbage=4, deflate=True)
                break
        else:
            raise ValueError('Номера страниц внутренних ссылок не стабилизировались при вёрстке.')
    if output.stat().st_size > MAX_OUTPUT:
        raise ValueError('Пробный PDF превышает лимит отправки.')
    verify_saved(output, regions)
    return regions


def visual_pairs(source, output, regions, trial, *, crop=False, figure_parts=None, compact=False, overview=False):
    manifest, images, size = [], [], 0
    by_pair = defaultdict(list)
    artwork_descriptions = {row['id']: row['artwork_description'] for row in regions if row.get('artwork_description')}
    for row in regions:
        by_pair[row['source_page'], row['output_page']].append(row)
    with _open(source) as original, fitz.open(output) as result:
        image_numbers = {}
        for (before, after), rows in by_pair.items():
            pair = {'source_page': before, 'output_page': after, 'regions': []}
            for side, doc, page_number in [('original', original, before), ('result', result, after)]:
                page = doc[page_number - 1]
                pair[side + '_size_points'] = [page.rect.width, page.rect.height]
                clip = None
                if crop:
                    boxes = [row['box'] for row in rows] if side == 'result' else [
                        row.get('source_box') or trial.fragments[row['id']]['box'] for row in rows]
                    clip = fitz.Rect()
                    for box in boxes:
                        clip |= fitz.Rect(box)
                    clip = (clip + (-10, -10, 10, 10)) & page.rect
                    pair[side + '_image_clip'] = list(clip)
                key = side, page_number, tuple(clip) if clip is not None else None
                if key not in image_numbers:
                    encoded = page_image(page, clip, max_side=640) if compact else page_image(page, clip)
                    size += len(encoded)
                    if size > MAX_IMAGE_BYTES:
                        raise ValueError('Изображения для визуальной проверки превышают лимит.')
                    images.append(encoded)
                    image_numbers[key] = len(images)
                pair[side + '_image'] = image_numbers[key]
            if overview:
                for side, doc, number in [('original', original, before), ('result', result, after)]:
                    encoded = page_image(doc[number - 1], max_side=260)
                    size += len(encoded)
                    if size > MAX_IMAGE_BYTES:
                        raise ValueError('Изображения для визуальной проверки превышают лимит.')
                    images.append(encoded)
                    pair[side + '_overview'] = len(images)
            for row in rows:
                frag = trial.fragments.get(row['id'], {})
                link = row.get('internal_link')
                internal = ({'verified_destination': link['output_target'], 'source_destination': link['source_target'],
                             'click_box': link['box'], 'click_boxes': link.get('boxes', [link['box']])} if link and 'output_target' in link else link)
                region = {'id': row['id'], 'kind': row['kind'], 'output_box': row['box'],
                                        'source_box': row.get('source_box', frag.get('box')),
                                        'source_text': None if row['id'] in artwork_descriptions else frag.get('logical_text', frag.get('text')),
                                        'output_text': row.get('text'), 'links': row.get('links', []),
                                        'internal_link': internal,
                          'caption_ids': row.get('caption_ids', []),
                          'diagram_labels': {key: trial.fragments[key]['text'] for key in row.get('labels', [])
                                             if key not in artwork_descriptions}}
                if row['id'] in artwork_descriptions:
                    region['artwork_description'] = artwork_descriptions[row['id']]
                described = {key: artwork_descriptions[key] for key in row.get('labels', [])
                             if key in artwork_descriptions}
                if described:
                    region['diagram_pictograms'] = described
                if row.get('clear_of_text'):
                    region['clear_of_text'] = {key: {'expected_outside_crop': reason,
                                                     'source_text': trial.fragments[key]['text']}
                                               for key, reason in row['clear_of_text'].items()}
                if row.get('artwork_markings'):
                    region['artwork_markings'] = row['artwork_markings']
                if row.get('source_artwork_identical'):
                    region['source_artwork_identical'] = True
                    region['source_artwork_note'] = row['source_artwork_note']
                if row.get('text_boxes'):
                    region['output_text_boxes'] = row['text_boxes']
                if row.get('toc_links'):
                    region['toc_links'] = row['toc_links']
                if row.get('preserved_raster_label'):
                    region['preserved_raster_label'] = row['preserved_raster_label']
                if row.get('preserved_figure_callout'):
                    region['preserved_figure_callout'] = row['preserved_figure_callout']
                if row.get('preserved_step'):
                    region['preserved_step'] = row['preserved_step']
                if row.get('source_icons'):
                    region['inline_source_icons'] = row['source_icons']
                if figure_parts and row.get('source_parent') in figure_parts:
                    other = [part for part in figure_parts[row['source_parent']] if part['id'] != row['id']]
                    if other:
                        region['other_parts_of_source_figure'] = other
                if row.get('overlays'):
                    region['legend'] = [{**mark, 'source_text': trial.fragments[mark['id']]['text']}
                                        for mark in row['overlays']]
                if row.get('translated_labels'):
                    region['panel_labels_with_russian_caption'] = {
                        key: trial.fragments[key]['text'] for key in row['translated_labels']}
                if frag.get('diagram_marker'):
                    region['diagram_marker'] = frag['diagram_marker']
                    region['graphic_id'] = frag['graphic_id']
                pair['regions'].append(region)
            manifest.append(pair)
    return manifest, images
