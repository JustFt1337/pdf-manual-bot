"""Build a source-bound plan without asking a model to recreate the page."""
from collections import defaultdict
from itertools import groupby
import json
from math import isfinite
import re
from statistics import median
from unicodedata import normalize

import pymupdf as fitz

from .document_plan import source_text, split_fragments
from .full_api import ReplyError, digest
from .language import FRACTION_VALUE, protected
from .native_edition import bounds, fragment_glyphs, glyphs, locate
from .pdf import _open
from .scoped_translation import source_signature
from .source_duplicates import plan_duplicates, review_automatic_duplicates
from .section_trial import write_local_report
from .vision_png import MAX_IMAGE_BYTES, page_image


RASTER_REVIEW = '''Inspect only the source crop. Keep original screenshots, equipment markings, logos
and artwork when the crop contains no untranslated prose or descriptive captions missing from
the native text. Native overlapping text is listed by source ID and handled separately.
Return {"id":"exact input id","kind":"screenshot|diagram|logo|image|embedded_text|unresolved",
"observation":"specific evidence from the crop","regions":[{"role":"marking|interface|diagram|table|warning|prose",
"text":"verbatim source text","box":[0.1,0.2,0.8,0.3]}]}. Bounds are fractions of the crop.
For embedded_text, enumerate every visible text region not already in native_text. Marking is only
literal model names or actual equipment labels. For unreadable or uncertain content use unresolved.
Never resegment native objects or invent their IDs.'''

RASTER_REGION_FORMAT = '''
If the crop contains only brand artwork, a stylized logo, or a background, choose logo or image
as appropriate and return "regions": []. A brand wordmark printed as part of the logo is not a
separate text region. Preserve it as artwork. For every kind except embedded_text, regions must
be the empty JSON array []. For embedded_text, provide an array of region objects for every
non-native text region. If you cannot reliably complete that array, choose unresolved and [].
Do not return null, an object, or an explanatory string in the regions field.'''

LABEL = re.compile(
    r'(?:SIG|PEAK|CLIP|MIC|LINE|GAIN|PAN|BAL|MUTE|SOLO|AUX|FX|REV|SENS|TUNE|'
    r'AFL|PFL|EQ|POWER|INPUT|OUTPUT|OFF|ON|USB|MIDI|XLR|PHONES|L|R|L/R|'
    r'(?:SUB|MAIN|AUX|PHONES|LINE) [A-Z0-9 /-]{1,14} (?:IN|OUT))'
)
AMBIGUOUS_HEADINGS = {'LINE', 'GAIN', 'POWER', 'INPUT', 'OUTPUT'}
VALUE = re.compile(r'[+−-]?(?:\d+(?:[.,]\d+)*\.?|\.\d+)(?:\s*(?:Hz|kHz|dB|V|A|W|Ω|kg|mm|ms|%))?')
NUMBERS = re.compile(r'[+−-]?\d+(?:[.,]\d+)*(?:(?:\s*[/–-]\s*|\s+)[+−-]?\d+(?:[.,]\d+)*)+')
WARNING = re.compile(r'(?i)\b(?:warning|caution|danger|do not|never|risk of|авария|опасно|запрещено)\b')
MODEL = re.compile(r'(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z][A-Z0-9]*-[A-Z0-9-]+')
CONNECTOR_STANDARD = re.compile(r'USB(?:-[A-C]| [1-4](?:\.\d+)?)')
PRINT_REFERENCE = re.compile(r'\d{5,}[A-Z]+(?:-[A-Z0-9]+)+[ \t]+(?:0[1-9]|1[0-2])/\d{2}')
MARGIN_LANGUAGES = {'english', 'español', 'français', 'deutsch', 'italiano', '日本語', '中文', 'русский'}
EFFECT_TABLE_VALUE = re.compile(r'[+−-]?\d+(?:[.,]\d+)?\s*\(\s*[+−-]?\d+(?:[.,]\d+)?\s*(?:%|BPM)\s*\)')
SWITCH_TABLE_VALUE = re.compile(r'(?:OFF|ON)\s*\(\s*\d+(?:[.,]\d+)?\s*%\s*\)')
EFFECT_MIX_VALUE = re.compile(r'[+−-]?\d+\s*\(\s*\d+\s*%\s*DLY,\s*\d+\s*%\s*REV\s*\)')
EXACT_SPEC_VALUE = re.compile(r'(?:[<>≤≥]\s*[+−-]?\d+(?:[.,]\d+)?\s*%|T\d+(?:[.,]\d+)?\s*A\s+[HL]\s*\d+\s*V)')
EFFECT_TABLE_HEADERS = (
    {'N.', 'Effect', 'PROGRAM', 'Min. Value', 'Max. Value', 'TAP'},
    {'N.', 'Effetto', 'PROGRAM', 'Valore', 'TAP'},
)
EFFECT_NAMES = {
    'HALL': 'ЗАЛ', 'ROOM': 'КОМНАТА', 'PLATE': 'ПЛАСТИНА', 'GATED': 'С ГЕЙТОМ', 'REVERSE': 'РЕВЕРС',
    'EARLY REFL.': 'РАННИЕ ОТРАЖЕНИЯ', 'EARLY REFLECTIONS': 'РАННИЕ ОТРАЖЕНИЯ', 'AMBIENCE': 'АТМОСФЕРА',
    'DELAY': 'ЗАДЕРЖКА', 'ECHO': 'ЭХО', 'CHORUS': 'ХОРУС', 'FLANGER': 'ФЛЭНЖЕР', 'PHASER': 'ФЕЙЗЕР',
    'DETUNE': 'РАССТРОЙКА', 'PITCH SHIFTER': 'СДВИГ ТОНА', 'PITCH SHIFT': 'СДВИГ ТОНА',
    'DELAY+REV': 'ЗАДЕРЖКА + РЕВЕРБЕРАЦИЯ', 'CHORUS+REV': 'ХОРУС + РЕВЕРБЕРАЦИЯ',
}


def manufacturer_credit(value, box, fragments):
    legal_name = re.sub(r'[\s\x00-\x1f]+', ' ', value).strip()
    if re.fullmatch(r'[A-Z][A-Z&. -]{5,} CO\.,? LTD\.?', legal_name):
        return any(0 <= row['box'][1] - box.y1 <= 5 and abs(box.x0 - row['box'][0]) <= 4
                   and ',' in row['text'] and re.search(r'\b\d{4,6}\b', row['text'])
                   for row in fragments)
    company = value.removesuffix(' UK')
    if company == value or not re.fullmatch(r'[A-Z][A-Za-z&.-]+(?: [A-Z][A-Za-z&.-]+)+', company):
        return False
    return (any(row['text'].strip().startswith(company + ' Ltd,') for row in fragments)
            and any(re.fullmatch(r'Designed and Engineered by', row['text'].strip(), re.I)
                    and 0 <= box.y0 - row['box'][3] <= 4 and abs(box.x1 - row['box'][2]) <= 2
                    for row in fragments))


def panel_model_names(fragments):
    references = defaultdict(set)
    for row in fragments:
        heading = re.fullmatch(r'([A-Z][A-Z -]+) (\d{1,4})\s*&\s*(\d{1,4}) (Front|Rear) Panel', row['text'].strip())
        if heading and protected(heading[1]) == (heading[1],):
            references[heading[1], heading[2], heading[3]].add(heading[4])
    return {f'{family} {number}' for (family, first, second), sides in references.items()
            if sides == {'Front', 'Rear'} for number in (first, second)}


def effect_table_headers(native, decisions, objects=()):
    tables = set()
    for key, fragment in native.items():
        value = fragment['text']
        if value not in ('N.', 'TAP') or not fragment['artwork_ids']:
            continue
        box = fitz.Rect(fragment['box'])
        neighbors = {normalize('NFKC', ' '.join(row['text'].split())) for row in native.values()
                     if set(row['artwork_ids']) & set(fragment['artwork_ids'])
                     and abs(fitz.Rect(row['box']).y0 - box.y0) <= 6}
        if not any(headers <= neighbors for headers in EFFECT_TABLE_HEADERS):
            continue
        tables.update(fragment['artwork_ids'])
        if value == 'N.':
            fragment['localized_table_symbol'] = '№'
        else:
            decisions[key].update(action='preserve', reason='effect_tap_control')
    for key, fragment in native.items():
        if tables.intersection(fragment['artwork_ids']) and (
                EFFECT_TABLE_VALUE.fullmatch(fragment['text']) or SWITCH_TABLE_VALUE.fullmatch(fragment['text'])
                or EFFECT_MIX_VALUE.fullmatch(fragment['text']) or fragment['text'] == '(BPM)'):
            decisions[key].update(action='preserve', reason='effect_table_value')
        elif tables.intersection(fragment['artwork_ids']):
            name = re.sub(r'\s*\+\s*', '+', ' '.join(fragment['text'].split()))
            if name in EFFECT_NAMES:
                fragment['localized_table_symbol'] = EFFECT_NAMES[name]
    for obj in objects:
        names = {}
        for key in obj['native_ids']:
            if item := re.fullmatch(r'(\d{1,2})\s+([A-Z][A-Z .+]+)', native[key]['text']):
                name = re.sub(r'\s*\+\s*', '+', item[2])
                if name in EFFECT_NAMES:
                    names[key] = (item[1], name)
        if len(names) < 8 or not {'HALL', 'ROOM', 'PLATE', 'DELAY'} <= {name for _, name in names.values()}:
            continue
        graphic = fitz.Rect(obj['box'])
        boxes = {key: fitz.Rect(native[key]['box']) for key in names}
        for key, (number, name) in names.items():
            box = boxes[key]
            column = [other for other in boxes.values() if abs(other.x0-box.x0) < 2]
            above = max((other for other in column if other.y0 < box.y0-.5), key=lambda rect: rect.y0, default=None)
            below = min((other for other in column if other.y0 > box.y0+.5), key=lambda rect: rect.y0, default=None)
            right = min((other.x0 for other in boxes.values() if other.x0 > box.x0+15), default=graphic.x1-2)
            top = (above.y0+above.y1+box.y0+box.y1)/4 if above else graphic.y0+1
            bottom = (below.y0+below.y1+box.y0+box.y1)/4 if below else graphic.y1-1
            native[key].update(localized_table_symbol=f'{number} {EFFECT_NAMES[name]}',
                               preset_slot=[box.x0, top, right-1, bottom])


def technical_row_labels(native, decisions):
    siblings = defaultdict(list)
    for row in native.values():
        if row.get('parent_id') and row.get('artwork_ids'):
            siblings[row['parent_id']].append(row)
    for items in siblings.values():
        for row in items:
            if decisions[row['id']]['action'] != 'translate':
                continue
            same_line = {item['text'] for item in items if abs(item['box'][1]-row['box'][1]) <= 1
                         and set(item['artwork_ids']) & set(row['artwork_ids'])}
            conductors = {'N': {'Neutral', 'Neutro'}, 'L': {'Live', 'Fase'}, 'E': {'Earth', 'Terra'}}
            if (conductors.get(row['text'], set()) & same_line or
                    'Bluetooth' in same_line and any(re.fullmatch(r'V\s+\d+\.\d+', s) for s in same_line)
                    and (row['text'] == 'Bluetooth' or re.fullmatch(r'V\s+\d+\.\d+', row['text']))):
                decisions[row['id']].update(action='preserve', reason='verified_technical_table_label')


def musical_pitch_labels(objects, native, decisions):
    pitch = re.compile(r'[A-G](?:[♯#♭b](?:/[A-G][♯#♭b])?)?')
    for obj in objects:
        if obj['kind'] != 'vector':
            continue
        texts = {key: re.sub(r'[\s\x00-\x1f]+', ' ', native[key]['text']).strip()
                 for key in obj['native_ids']}
        notes = {key: value for key, value in texts.items() if pitch.fullmatch(value)}
        if (not set('ABCDEFG') <= set(notes.values())
                or not any('scale' in value.casefold() for value in texts.values())
                or not any('harmony' in value.casefold() for value in texts.values())):
            continue
        for key in notes:
            decisions[key].update(action='preserve', reason='musical_pitch_in_harmony_table')


def cover_series_brand(value, box, fragments, page_bounds, size):
    if (size < 22 or not re.fullmatch(r'[A-Z][A-Za-z]*[A-Z][A-Za-z]+ (?:Pro|Plus|Max)', value)
            or abs((box.x0 + box.x1) / 2 - page_bounds.width / 2) > 4 or box.y0 > page_bounds.height * .4):
        return False
    return any(row['text'].strip() == 'Series' and abs(box.y1 - row['box'][1]) < size
               and abs((row['box'][0] + row['box'][2]) / 2 - (box.x0 + box.x1) / 2) < 4
               for row in fragments)


def table_fragments(page, row, handwriting):
    cells = [fitz.Rect(cell) for table in page.find_tables(strategy='lines_strict').tables
             if table.col_count > 1 for cell in table.cells if cell is not None]

    def matching_cell(box):
        target = fitz.Rect(box)
        matches = [cell for cell in cells if cell.contains(target)]
        return matches[0] if len(matches) == 1 else None

    def centred_in_cell(box):
        target = fitz.Rect(box)
        matches = [cell for cell in cells if cell.x0 <= target.x0 and target.x1 <= cell.x1
                   and cell.y0 < (target.y0 + target.y1) / 2 < cell.y1
                   and target.y0 >= cell.y0 - 5 and target.y1 <= cell.y1 + 5]
        return matches[0] if len(matches) == 1 else None

    splits = []
    for frag in row['fragments']:
        lines = [fitz.Rect(line['box']) for line in frag.get('source_lines', ())]
        bindings = [matching_cell(line) for line in lines]
        inks = [{glyph.color for glyph in handwriting if locate(glyph, line)} for line in lines]
        ends = {i for i, (left, right) in enumerate(zip(lines, lines[1:]), 1)
                if (left.y0 < right.y1 and right.y0 < left.y1)
                and max(left.x0, right.x0) - min(left.x1, right.x1) > max(left.height, right.height)}
        ends.update(i for i, (first, second) in enumerate(zip(inks, inks[1:]), 1)
                    if first and second and ((first == {0xffffff} and 0xffffff not in second)
                                             or (second == {0xffffff} and 0xffffff not in first)))
        if len(bindings) > 1 and all(cell is not None for cell in bindings):
            offset = 0
            for _, run in groupby(bindings):
                offset += len(list(run))
                ends.add(offset)
        if ends - {len(lines)}:
            splits.append({'id': frag['id'], 'ends': sorted(ends | {len(lines)})})
    resolved = split_fragments({'pages': [row]}, splits)['pages'][0]
    result = []
    for frag in resolved['fragments']:
        if cell := matching_cell(frag['box']):
            result.append({**frag, 'cell_box': list(cell)})
            continue
        assigned = []
        line_boxes = [fitz.Rect(line['box']) for line in frag.get('source_lines', ())]
        if not line_boxes and '\n' in frag['text'] and cells:
            group = fragment_glyphs(handwriting, frag)
            line_texts = [re.sub(r'\s+', '', line) for line in frag['text'].splitlines() if line.strip()]
            if ''.join(line_texts) == ''.join(char.text for char in group):
                offset = 0
                for line in line_texts:
                    line_boxes.append(bounds(char.box for char in group[offset:offset+len(line)]))
                    offset += len(line)
        for box in line_boxes:
            match = centred_in_cell(box)
            if match is None:
                assigned = []
                break
            cell = list(match)
            if cell not in assigned:
                assigned.append(cell)
        if len(assigned) > 1 and len({(box[1], box[3]) for box in assigned}) == 1:
            frag = {**frag, 'independent_cells': assigned}
        elif cell := centred_in_cell(frag['box']):
            # Keep the original fragment and cache key. This affects placement only.
            frag = {**frag, 'layout_cell': list(cell)}
        result.append(frag)
    return result


PANEL_PROSE = re.compile(
    r"(?i)\b(?:and|the|of|to|with|for|from|when|please|set|use|read|connect|press|ensure|check|before|after)\b")


def printed_style(matching):
    return tuple(sorted({(char.font, round(char.size * 4) / 4, char.color, char.bold,
                          tuple(round(n, 2) for n in char.direction)) for char in matching}))


def panel_markings(objects, native, styles, decisions):
    """Inherit a label decision within one physically evidenced control drawing."""
    for obj in objects:
        if obj['kind'] != 'vector':
            continue
        bounds = fitz.Rect(obj['box'])
        callouts = {native[key]['text']: (fitz.Rect(native[key]['box']).tl + fitz.Rect(native[key]['box']).br) / 2
                    for key in obj['native_ids'] if re.fullmatch(r'[1-9]\d?', native[key]['text'])}
        if (len(callouts) >= 6 and len({point.y < (bounds.y0 + bounds.y1) / 2 for point in callouts.values()}) == 2):
            for key in obj['native_ids']:
                row = native[key]
                rect = fitz.Rect(row['box'])
                if (decisions[key]['action'] == 'translate' and not row.get('cell_box') and bounds.contains(rect)
                        and protected(row['text']) == (row['text'],)):
                    with_same_column = [ref for ref, point in callouts.items()
                                        if abs(point.x - (rect.x0 + rect.x1) / 2) <= 10]
                    if with_same_column:
                        row['marking_evidence'] = {'graphic_id': obj['id'], 'callout_column': with_same_column}
                        decisions[key].update(action='preserve', reason='panel_callout_column')
        exterior = [size for key, (size, _) in styles.items() if size
                    and key in native and key not in obj['native_ids']
                    and len(native[key]['text'].split()) >= 5]
        # A heading on a coloured rectangle is not a device panel. Require a
        # population of tiny labels corroborated by the surrounding controls.
        maximum = min(6, median(exterior) * .58) if exterior else 4.5
        families = defaultdict(list)
        seeds = []
        for key in obj['native_ids']:
            row = native[key]
            size, style = styles[key]
            text = row['text']
            if (not style or size > maximum or row.get('cell_box') or not bounds.contains(fitz.Rect(row['box']))
                    or not 1 <= len(text) <= 48 or len(text.split()) > 5
                    or WARNING.search(text) or PANEL_PROSE.search(text) or '?' in text or ':' in text):
                continue
            signature = ' '.join(normalize('NFKC', text).casefold().split())
            families[signature, style].append(key)
            if decisions[key]['reason'] == 'marking':
                seeds.append((key, signature))
        repeat_count = sum(len(members) > 1 for members in families.values())
        if len(seeds) < 12 or len({signature for _, signature in seeds}) < 4 or repeat_count < 3:
            continue
        for (signature, style), members in families.items():
            approved = []
            for key in members:
                row = native[key]
                rect = fitz.Rect(row['box'])
                center = (rect.tl + rect.br) / 2
                nearby = [
                    ref for ref, _ in seeds if ref != key
                    and abs(center - (fitz.Rect(native[ref]['box']).tl + fitz.Rect(native[ref]['box']).br) / 2) <= 55
                ]
                if nearby:
                    approved.append((key, nearby[0]))
            if not approved:
                continue
            representative = approved[0][0]
            for key, neighbor in approved:
                if decisions[key]['action'] != 'translate':
                    continue
                inherited = key != representative
                native[key]['marking_evidence'] = {
                    'graphic_id': obj['id'], 'neighbor': neighbor, 'normalized': signature,
                    'style': style, 'representative': representative,
                }
                decisions[key].update(action='preserve', reason='panel_repeat' if inherited else 'panel_context')


def corroborated_control_labels(objects, native, styles, decisions):
    words = {key: ' '.join(row['text'].split()) for key, row in native.items()}
    vectors = [obj for obj in objects if obj['kind'] == 'vector']
    rasters = {obj['id']: fitz.Rect(obj['box']) for obj in objects if obj['kind'] == 'raster'}
    connector_labels = defaultdict(dict)
    for key, word in words.items():
        row = native[key]
        if word in ('INPUT', 'OUTPUT') and row.get('parent_id') and 0 < styles[key][0] <= 9:
            connector_labels[row['parent_id']][word] = key
    for pair in connector_labels.values():
        if pair.keys() != {'INPUT', 'OUTPUT'}:
            continue
        associated = {}
        for word, key in pair.items():
            row = native[key]
            rect = fitz.Rect(row['box'])
            candidates = [ident for ident in row['artwork_ids'] if ident in rasters
                          and rasters[ident].contains(rect)
                          and rect.y0 >= rasters[ident].y0 + .75 * rasters[ident].height]
            if len(candidates) == 1:
                associated[word] = candidates[0]
        ids = set(associated.values())
        if len(ids) != 2 or not any(re.search(r'\bXLR\b', row['text']) and ids <= set(row['artwork_ids'])
                                    and row['box'][1] < min(rasters[ident].y0 for ident in ids)
                                    for row in native.values()):
            continue
        for word, key in pair.items():
            native[key]['marking_evidence'] = {'graphic_id': associated[word], 'marking': word}
            decisions[key].update(action='preserve', reason='corroborated_connector_marking')
    for key, text in words.items():
        row = native[key]
        size = styles[key][0]
        if row.get('cell_box') or not 0 < size <= 9:
            continue
        box = fitz.Rect(row['box'])
        for obj in vectors:
            rect = fitz.Rect(obj['box'])
            labels = {words[ident] for ident in obj['native_ids']}
            attached = False
            if text == 'TAP TEMPO':
                attached = (14 <= rect.width <= 60 and 8 <= rect.height <= 48
                            and 0 <= box.y0-rect.y1 <= 16 and abs((box.x0+box.x1-rect.x0-rect.x1)/2) <= 8
                            and any(re.search(r'\bTAP TEMPO\b.{0,30}\bbutton\b|\bpulsante\s+TAP TEMPO\b',
                                              value, re.I) for value in words.values()))
            elif text in {'USB AUDIO INTERFACE', 'PC INTERFACE'}:
                attached = (rect.width >= 100 and rect.contains(box)
                            and {'USB AUDIO INTERFACE', 'PC INTERFACE'} <= labels)
            elif text == 'AC INPUT':
                attached = (rect.contains(box) and 'POWER' in labels
                            and any(re.search(r'\d+\s*V.*\d+\s*Hz', value, re.I) for value in labels))
            if attached:
                row['marking_evidence'] = {'graphic_id': obj['id'], 'marking': text}
                decisions[key].update(action='preserve', reason='corroborated_control_label')
                break


def connector_diagram_annotations(objects, native, styles):
    terms = {'tip', 'ring', 'sleeve', 'calza', 'anello', 'centrale', 'segnale'}
    for obj in objects:
        if obj['kind'] != 'vector':
            continue
        labels = {key: native[key]['text'].strip().casefold() for key in obj['native_ids']}
        if len(set(labels.values()) & terms) < 2 or not any('schermatura' in text or 'shield' in text or '(- ve)' in text
                                                            for text in labels.values()):
            continue
        for key, text in labels.items():
            if text in terms and 0 < styles[key][0] <= 7 and not native[key].get('cell_box'):
                native[key]['connector_diagram'] = obj['id']


def paragraph_columns(fragment):
    lines = fragment.get('source_lines', ())
    if len(lines) < 2:
        return None
    rectangles = [fitz.Rect(line['box']) for line in lines]
    left = min(rect.x0 for rect in rectangles)
    if all(abs(rect.x0 - left) <= 1.5 for rect in rectangles) and all(
            old.y0 < new.y0 and old.x0 < new.x1 for old, new in zip(rectangles, rectangles[1:])):
        return [left, max(rect.x1 for rect in rectangles)]
    return None


def diagram_callouts(objects, native, decisions):
    """Keep diagram letters that bind to the page's numbered explanation list."""
    for obj in objects:
        if obj['kind'] != 'vector':
            continue
        bounds = fitz.Rect(obj['box'])
        legends = {
            match.group(1)
            for row in native.values()
            for line in row.get('source_lines', [row])
            if not bounds.intersects(fitz.Rect(line['box']))
            and (match := re.match(r'^\s*([A-Z])\.\s+\w', line['text']))
        }
        if len(legends) < 3:
            continue
        candidates = {}
        for key in obj['native_ids']:
            row = native[key]
            box = fitz.Rect(row['box'])
            letters = row['text'].split()
            if (decisions[key]['action'] == 'translate' and letters and set(letters) <= legends
                    and bounds.contains((box.tl + box.br) / 2)):
                candidates[key] = letters
        distinct = {letter for letters in candidates.values() for letter in letters}
        parents = {native[key].get('parent_id') for key in candidates}
        paired_callouts = (len(distinct) == 2 and len(candidates) == len(obj['native_ids'])
                           and len(parents) == 1 and None not in parents)
        if len(distinct) < 3 and not paired_callouts:
            continue
        for key, letters in candidates.items():
            native[key]['marking_evidence'] = {'graphic_id': obj['id'], 'legend_letters': letters}
            decisions[key].update(action='preserve', reason='diagram_callout')


def boxed_outline_text(box, drawings):
    if not (20 <= box.height <= 70 and 2 <= box.width / box.height <= 10):
        return False
    enclosing = any(row['type'] in ('s', 'fs') and len(row['items']) == 1 and row['items'][0][0] == 're'
                    and max(abs(left-right) for left, right in zip(row['rect'], box)) <= 1
                    for row in drawings)
    return enclosing and any(row['type'] == 'f' and len(row['items']) >= 200
                             and box.contains(row['rect']) and row['rect'].width >= .35 * box.width
                             for row in drawings)


def source_objects(source, inventory):
    objects, fragments, groups, decisions = {}, {}, [], {}
    with _open(source) as pdf:
        cover = pdf[0]
        cover_rows = [{'text': ''.join(span['text'] for span in line['spans']).strip(),
                       'box': line['bbox'], 'size': max(span['size'] for span in line['spans'])}
                      for block in cover.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']
                      for line in block.get('lines', ()) if line['spans']]
        families = {row['text'].rsplit(' ', 1)[0].casefold(): row['text'].rsplit(' ', 1)[1].casefold()
                    for row in cover_rows if cover_series_brand(row['text'], fitz.Rect(row['box']), cover_rows,
                                                               cover.rect, row['size'])}
        for row in inventory['pages']:
            number = row['page']
            page = pdf[number - 1]
            handwriting = glyphs(page)
            drawings = [box & page.rect for box in page.cluster_drawings() if not (box & page.rect).is_empty]
            records = [('vector', box, None, None) for box in drawings]
            for image in page.get_image_info(hashes=True):
                box = fitz.Rect(image['bbox']) & page.rect
                if not box.is_empty:
                    records.append(('raster', box, image['digest'].hex(), [image['width'], image['height']]))
            for kind, box, image_hash, pixel_size in records:
                # The ID does not depend on model replies or on the order in which
                # unrelated objects are reviewed.
                key = f'p{number:03}-{kind}-{digest([list(box), image_hash])[:20]}'
                objects[key] = {'id': key, 'page': number, 'box': list(box), 'kind': kind,
                                'image_digest': image_hash, 'native_ids': []}
                if pixel_size is not None:
                    objects[key]['pixel_size'] = pixel_size
            page_objects = [obj for obj in objects.values() if obj['page'] == number]
            native = table_fragments(page, row, handwriting) if drawings else row['fragments']
            confirmed_models = panel_model_names(native)
            paths = page.get_drawings() if drawings else []
            fills = [draw['rect'] for draw in paths if draw.get('fill')]
            language_tabs = [rect for rect in fills if rect.y0 >= 0 and rect.y1 <= page.rect.height * .075
                             and 0 < rect.width <= page.rect.width * .4
                             and (rect.x0 <= page.rect.x0 + 2 or rect.x1 >= page.rect.x1 - 2)]
            margin_tabs = [rect + (-.15, -.15, .15, .15) for rect in fills
                           if 12 <= rect.width <= 38 and 35 <= rect.height <= 100
                           and (rect.x0 <= page.rect.x0 + 1 or rect.x1 >= page.rect.x1 - 1)]
            styles, current = {}, {}
            for original in native:
                key, value = original['id'], source_text(original['text'], number, inventory).strip()
                box = fitz.Rect(original['box'])
                bound = []
                in_drawing = False
                for obj in page_objects:
                    area = fitz.Rect(obj['box'])
                    if area.intersects(box):
                        obj['native_ids'].append(key)
                        bound.append(obj['id'])
                    if obj['kind'] == 'vector' and area.contains(box):
                        in_drawing = True
                matching = [glyph for glyph in handwriting if locate(glyph, box)]
                styles[key] = (max((char.size for char in matching), default=0), printed_style(matching))
                symbols = matching and all(glyph.font.startswith(('Wingdings', 'Webdings', 'ZapfDingbats'))
                                           for glyph in matching)
                kind = 'text'
                if (symbols or not any(c.isalnum() for c in value) or VALUE.fullmatch(value)
                        or EXACT_SPEC_VALUE.fullmatch(value)
                        or NUMBERS.fullmatch(value) or FRACTION_VALUE.fullmatch(value)
                        or in_drawing and re.fullmatch(
                            r'L[:：][+−-]\d+(?:st|nd|rd|th)[\s\x01]+R[:：][+−-]\d+(?:st|nd|rd|th)', value)):
                    kind = 'literal'
                elif in_drawing and LABEL.fullmatch(value) and value not in AMBIGUOUS_HEADINGS:
                    kind = 'marking'
                elif value in confirmed_models or in_drawing and MODEL.fullmatch(value):
                    kind = 'model'
                elif ((model := re.fullmatch(r'([A-Za-z]+) \d{1,5} ([A-Za-z]+)', value))
                      and families.get(model[1].casefold()) == model[2].casefold()):
                    kind = 'document_series_model'
                elif number == 1 and cover_series_brand(value, box, native, page.rect, styles[key][0]):
                    kind = 'cover_series_brand'
                elif original.get('cell_box') and CONNECTOR_STANDARD.fullmatch(value):
                    kind = 'standard'
                elif matching and all(not glyph.horizontal for glyph in matching) and PRINT_REFERENCE.fullmatch(value):
                    kind = 'print_reference'
                elif (matching and all(not glyph.horizontal for glyph in matching) and margin_tabs
                      and all(line['text'].strip().casefold() in MARGIN_LANGUAGES
                              and any(tab.contains(fitz.Rect(line['box'])) for tab in margin_tabs)
                              for line in original.get('source_lines') or [{'text': value, 'box': box}])):
                    kind = 'margin_navigation'
                elif manufacturer_credit(value, box, native):
                    kind = 'manufacturer_credit'
                elif re.search(r'[А-Яа-яЁё]', value) and not re.search(r'[A-Za-z]', value):
                    kind = 'russian'
                fragments[key] = {**original, 'text': value, 'page': number, 'source_kind': kind, 'artwork_ids': bound, 'allow_local_reflow': kind == 'text'}
                if (value in {'ENGLISH', 'ITALIANO', 'DEUTSCH', 'FRANÇAIS', 'ESPAÑOL'}
                        and matching and all(glyph.color == 0xffffff for glyph in matching)
                        and any((tab + (-.3, -.3, .3, .3)).contains(box) for tab in language_tabs)):
                    fragments[key]['edition_language_label'] = True
                if kind == 'text' and not bound and not original.get('cell_box'):
                    if columns := paragraph_columns(original):
                        fragments[key]['source_columns'] = columns
                current[key] = fragments[key]
                decisions[key] = {'id': key, 'action': 'translate' if kind == 'text' else 'preserve',
                                  'reason': kind, 'equivalent_ids': []}
                heading = (kind == 'text' and '\n' not in value and len(value) <= 95
                           and re.match(r'^\(\d+(?:\.\d+)+\)\s+\S', value)
                           and matching and all(glyph.color == 0xffffff for glyph in matching))
                if heading:
                    fragments[key]['source_banner_heading'] = True
                groups.append({'id': key, 'kind': 'body', 'ids': [key]})
            for obj in page_objects:
                if obj['kind'] == 'vector' and not obj['native_ids'] and boxed_outline_text(fitz.Rect(obj['box']), paths):
                    obj['outlined_text_candidate'] = True
            panel_markings(page_objects, current, styles, decisions)
            corroborated_control_labels(page_objects, current, styles, decisions)
            connector_diagram_annotations(page_objects, current, styles)
            diagram_callouts(page_objects, current, decisions)
            effect_table_headers(current, decisions, page_objects)
            technical_row_labels(current, decisions)
            musical_pitch_labels(page_objects, current, decisions)
    return objects, fragments, groups, decisions


def review_artwork(reply, key, *, artwork=None, fragments=None):
    if not isinstance(reply, dict) or reply.get('id') != key:
        raise ReplyError(f'{key}: ответ привязан к другому объекту.')
    kind, observation = reply.get('kind'), reply.get('observation')
    if kind not in ('screenshot', 'diagram', 'logo', 'image', 'embedded_text', 'unresolved'):
        raise ReplyError(f'{key}: не подтверждён тип изображения.')
    if not isinstance(observation, str) or not observation.strip() or len(observation) > 1600:
        raise ReplyError(f'{key}: нет наблюдения по исходной области.')
    regions = reply.get('regions', [])
    if not isinstance(regions, list) or len(regions) > 96 or (regions and kind != 'embedded_text'):
        raise ReplyError(f'{key}: неверный список областей встроенного текста.')
    result = {'id': key, 'kind': kind, 'observation': observation.strip(), 'regions': []}
    for row in regions:
        role, text, box = (row.get(field) for field in ('role', 'text', 'box')) if isinstance(row, dict) else (None, None, None)
        if (role not in ('marking', 'interface', 'diagram', 'table', 'warning', 'prose')
                or not isinstance(text, str) or not 1 <= len(text.strip()) <= 1600
                or not isinstance(box, list) or len(box) != 4
                or any(type(n) not in (int, float) or not isfinite(n) or not 0 <= n <= 1 for n in box)
                or not (box[0] < box[2] and box[1] < box[3])):
            raise ReplyError(f'{key}: неверный тип, текст или границы растровой области.')
        text = text.strip()
        if role == 'marking' and not (LABEL.fullmatch(text) or MODEL.fullmatch(text)
                                      or VALUE.fullmatch(text) or NUMBERS.fullmatch(text)):
            raise ReplyError(f'{key}: маркировка не подтверждена словарём или форматом значения.')
        if role != 'warning' and WARNING.search(text):
            raise ReplyError(f'{key}: текст предупреждения должен получить тип warning.')
        if artwork:
            scope = fitz.Rect(artwork['box'])
            absolute = list(fitz.Rect(scope.x0 + scope.width * box[0], scope.y0 + scope.height * box[1],
                                       scope.x0 + scope.width * box[2], scope.y0 + scope.height * box[3]))
            prior = [fitz.Rect(item['box']) for item in result['regions']]
            prior.extend(fitz.Rect(fragments[ref]['box']) for ref in artwork['native_ids'])
            if any(fitz.Rect(absolute).intersects(item) for item in prior):
                raise ReplyError(f'{key}: растровый текст накладывается на другой исходный фрагмент.')
            box = absolute
        result['regions'].append({'role': role, 'text': text, 'box': box})
    return result


def apply_reviewed_markings(path, signature, fragments, decisions):
    if not path.is_file():
        return []
    packet = json.loads(path.read_text(encoding='utf-8'))
    if packet.get('source_sha256') != signature:
        return []
    if not isinstance(packet.get('markings'), list):
        raise ReplyError('Некорректный список подтверждённых маркировок.')
    reviewed = []
    for row in packet['markings']:
        key = row.get('id') if isinstance(row, dict) else None
        fragment = fragments.get(key) if isinstance(key, str) else None
        if (not fragment or row.get('text') != fragment['text'] or row.get('box') != fragment['box']
                or not isinstance(row.get('evidence'), str) or not row['evidence'].strip()
                or not fragment['artwork_ids'] or WARNING.search(fragment['text'])
                or len(fragment['text']) > 80 or key in reviewed):
            raise ReplyError(f'{key}: подтверждение маркировки не совпадает с исходником.')
        decisions[key].update(action='preserve', reason='reviewed_marking')
        reviewed.append(key)
    return reviewed


RASTER_BATCH = RASTER_REVIEW + RASTER_REGION_FORMAT + """
The input now contains several independent crops. Match each item to its one-based image
position and crop_ref. Return {"reviews":[one review object per input item]} with its original
id, image and crop_ref. Never combine findings from different crops. Review every item
exactly once, including uncertain items. Keep words and numbers attached to their own crop."""


def batch_packet(batch):
    return {'items': [{**obj, 'image': number, 'crop_ref': stamp[:20]}
                      for number, (obj, _, stamp) in enumerate(batch, 1)]}


def validate_review_batch(reply, pending, fragments, *, partial=False):
    results = reply.get('reviews') if isinstance(reply, dict) else None
    expected = {obj['id']: (obj, number, stamp[:20])
                for number, (obj, _, stamp) in enumerate(pending, 1)}
    if not isinstance(results, list) or len(results) != len(expected):
        raise ReplyError('Пакет анализа не покрывает все исходные ID.')
    accepted, problems, seen = {}, {}, set()
    for raw in results:
        key = raw.get('id') if isinstance(raw, dict) else None
        if not isinstance(key, str) or key not in expected or key in seen:
            raise ReplyError('Повторный или неизвестный ID в пакете растрового анализа.')
        obj, number, crop_ref = expected[key]
        seen.add(key)
        try:
            if type(raw.get('image')) is not int or raw['image'] != number or raw.get('crop_ref') != crop_ref:
                raise ReplyError(f'{key}: ответ относится к другому изображению.')
            accepted[key] = review_artwork(raw, key, artwork=obj, fragments=fragments), raw
        except ReplyError as exc:
            if not partial:
                raise
            problems[key] = str(exc)
    return (accepted, problems) if partial else accepted


def raster_batches(pending, profile, *, target_size=8):
    if type(target_size) is not int or not 1 <= target_size <= 8:
        raise ValueError('Размер пакета должен быть от 1 до 8.')
    output_per_item = 4096
    limit = min(target_size, profile.images, max(1, profile.reply_limit // output_per_item))
    batch = []
    for item in pending:
        proposed = [*batch, item]
        packet = batch_packet(proposed)
        fits = len(proposed) <= limit and sum(len(image) for _, image, _ in proposed) <= MAX_IMAGE_BYTES
        if fits and len(proposed) > 1:
            try:
                profile.reservation(RASTER_BATCH, packet, len(proposed), output_per_item * len(proposed))
            except ValueError:
                fits = False
        if batch and not fits:
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def render_region(source, obj):
    with _open(source) as pdf:
        return page_image(pdf[obj['page'] - 1], obj['box'])


async def native_plan(api, source, inventory, run_pdf, update):
    objects, fragments, groups, decisions = await run_pdf(source_objects, source, inventory)
    if not objects and not fragments:
        raise ReplyError('В PDF не найдено содержимое для проверки.')
    path = api.checkpoints / 'native-analysis.json'
    signature = await run_pdf(source_signature, source)
    preserved = apply_reviewed_markings(api.checkpoints / 'native-markings.json', signature, fragments, decisions)
    reviews, unresolved = {}, {}
    cache_hits = 0
    old = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    confirmed = old.get('confirmed', {}) if old.get('source_sha256') == signature else {}
    previous_unresolved = old.get('unresolved', {}) if old.get('source_sha256') == signature else {}

    def save():
        write_local_report(path, {'objects': objects, 'fragments': fragments, 'reviews': reviews,
                                  'unresolved': unresolved, 'source_sha256': signature, 'confirmed': confirmed,
                                  'reviewed_markings': preserved, 'cached_reviews': cache_hits})

    save()
    native_pages = {fragment['page'] for fragment in fragments.values()}
    raster_pages = {obj['page'] for obj in objects.values() if obj['kind'] == 'raster'}
    for row in inventory['pages']:
        if row['page'] not in native_pages | raster_pages:
            with _open(source) as pdf:
                page = pdf[row['page'] - 1]
                if page.get_bboxlog():
                    unresolved[f'p{row["page"]:03}'] = 'Графическая страница без нативного текста требует проверки.'
    pending = []

    def apply_result(key, obj, result):
        reviews[key] = result
        if result['kind'] == 'unresolved' or result['kind'] == 'embedded_text' and not result['regions']:
            unresolved[key] = result['observation']
        regions = result['regions']
        if obj.get('outlined_text_candidate') and len(regions) > 1 and all(row['role'] == 'warning' for row in regions):
            ordered = sorted(regions, key=lambda row: (row['box'][1], row['box'][0]))
            union = fitz.Rect()
            ranges, offset = [], 0
            for row in ordered:
                union |= fitz.Rect(row['box'])
                ranges.append({'source_id': f"{key}-text-{digest([row['box'],row['text']])[:20]}",
                               'start': offset, 'end': offset + len(row['text'])})
                offset += len(row['text']) + 1
            regions = [{'role': 'warning', 'text': '\n'.join(row['text'] for row in ordered), 'box': list(union),
                        'graphic_source_ranges': ranges}]
        for region in regions:
            child = f"{key}-text-{digest([region['box'], region['text']])[:20]}"
            area = fitz.Rect(region['box'])
            if child in fragments or any(row.get('visual') and row['page'] == obj['page']
                                         and area.intersects(fitz.Rect(row['box'])) for row in fragments.values()):
                raise ReplyError(f'{child}: повторная область растрового текста.')
            fragments[child] = {**region, 'id': child, 'page': obj['page'], 'visual': True,
                                'source_kind': region['role'], 'artwork_ids': [key],
                                'outlined_warning': bool(obj.get('outlined_text_candidate') and region['role'] == 'warning')}
            if fragments[child]['outlined_warning']:
                fragments[child]['warning_graphic_box'] = obj['box']
            pin_number = region['role'] == 'diagram' and re.fullmatch(r'\d{1,3}', region['text'])
            decisions[child] = {'id': child, 'action': 'preserve' if region['role'] == 'marking' or pin_number else 'translate',
                                'reason': region['role'], 'equivalent_ids': []}
            groups.append({'id': child, 'kind': 'warning' if region['role'] == 'warning' else 'body', 'ids': [child]})

    async def review_batch(batch):
        update(f'Проверяю {len(batch)} исходных растровых областей.')
        try:
            if len(batch) == 1:
                packet, image, _ = batch[0]
                ident = packet['id']
                schema_error = f'{ident}: неверный список областей встроенного текста.'

                async def ask_single(task, **kwargs):
                    return await api.ask(
                        '1. Анализ', task, packet,
                        lambda reply: (review_artwork(reply, ident, artwork=packet, fragments=fragments), reply),
                        images=(image,), role='vision', output=4096, **kwargs)

                corrected = previous_unresolved.get(ident) == schema_error
                try:
                    if corrected:
                        result, raw = await ask_single(RASTER_REVIEW + RASTER_REGION_FORMAT,
                                                       corrected_for=(RASTER_REVIEW, packet))
                    else:
                        result, raw = await ask_single(RASTER_REVIEW)
                except ReplyError as exc:
                    if corrected or str(exc) != schema_error:
                        raise
                    result, raw = await ask_single(RASTER_REVIEW + RASTER_REGION_FORMAT,
                                                   corrected_for=(RASTER_REVIEW, packet))
                reviewed = {ident: (result, raw)}
            else:
                payload = batch_packet(batch)
                reviewed, problems = await api.ask(
                    '1. Анализ', RASTER_BATCH, payload, lambda reply: validate_review_batch(reply, batch, fragments, partial=True),
                    images=tuple(image for _, image, _ in batch), role='vision', output=4096 * len(batch))
                for packet, _, stamp in batch:
                    ident = packet['id']
                    if ident in reviewed:
                        valid, raw = reviewed[ident]
                        apply_result(ident, packet, valid)
                        if ident not in unresolved:
                            confirmed[stamp] = raw
                save()
                for packet, image, stamp in batch:
                    ident = packet['id']
                    if ident not in problems:
                        continue
                    task = RASTER_REVIEW + RASTER_REGION_FORMAT + '\nCorrect the identified schema error for this crop only.'
                    fixed = await api.ask('1. Анализ', task, {**packet, 'validation_feedback': problems[ident]},
                        lambda reply: (review_artwork(reply, ident, artwork=packet, fragments=fragments), reply),
                        images=(image,), role='vision', output=4096)
                    reviewed[ident] = fixed
                    apply_result(ident, packet, fixed[0])
                    if ident not in unresolved:
                        confirmed[stamp] = fixed[1]
                    save()
            for packet, _, stamp in batch:
                ident = packet['id']
                result, raw = reviewed[ident]
                if ident not in reviews:
                    apply_result(ident, packet, result)
                if ident not in unresolved:
                    confirmed[stamp] = raw
                save()
        except ValueError as exc:
            for packet, _, stamp in batch:
                if stamp not in confirmed:
                    unresolved.setdefault(packet['id'], str(exc))
            save()
            raise

    panels = {row['marking_evidence']['graphic_id'] for row in fragments.values()
              if decisions[row['id']]['reason'] in ('panel_context', 'panel_repeat')}
    original_cache_profile = (getattr(api, 'role_profiles', None) or {}).get('vision_legacy', api.profile)
    for key, obj in objects.items():
        if obj['kind'] != 'raster' and not obj.get('outlined_text_candidate'):
            continue
        packet = {**{field: value for field, value in obj.items() if field != 'pixel_size'},
                  'native_text': {ref: fragments[ref]['text'] for ref in obj['native_ids']}}
        image = await run_pdf(render_region, source, obj)
        stamp = digest(['raster-regions-v1', RASTER_REVIEW, str(original_cache_profile.model), packet, image])
        if stamp in confirmed:
            apply_result(key, packet, review_artwork(confirmed[stamp], key, artwork=packet, fragments=fragments))
            cache_hits += 1
        elif (obj.get('pixel_size') and max(obj['pixel_size']) <= 4
              and max(fitz.Rect(obj['box']).width, fitz.Rect(obj['box']).height) <= 5
              and any(fitz.Rect(objects[panel]['box']).contains(fitz.Rect(obj['box'])) for panel in panels)):
            # At native resolution a tile of at most 4 × 4 pixels in a verified
            # panel is artwork. Any overlapping text is still audited by native ID.
            apply_result(key, packet, {'id': key, 'kind': 'image', 'regions': [],
                                       'observation': 'Микрорастровая деталь подтверждённой панели, ≤ 4 × 4 пикселей.'})
        else:
            ready = list(raster_batches([*pending, (packet, image, stamp)], api.profile,
                                        target_size=getattr(api, 'raster_batch_target', 8)))
            if len(ready) == 2:
                await review_batch(ready[0])
            pending = ready[-1]
    if pending:
        await review_batch(pending)
    save()

    if unresolved:
        raise ReplyError(f'{next(iter(unresolved))}: осталось неподтверждённое исходное содержимое.')
    source_ids = {row['id'] for page in inventory['pages'] for row in page['fragments']}
    if ({row.get('parent_id', key) for key, row in fragments.items() if not row.get('visual')} != source_ids
            or set(decisions) != {key for group in groups for key in group['ids']}):
        raise ReplyError('План не покрывает все исходные ID.')
    links = plan_duplicates(api.checkpoints / 'native-duplicates.json', signature, fragments, decisions, inventory)
    links.extend(await review_automatic_duplicates(api, fragments, decisions, inventory))
    excluded = {link['id'] for link in links}
    return fragments, [group for group in groups if group['id'] not in excluded], decisions, links
