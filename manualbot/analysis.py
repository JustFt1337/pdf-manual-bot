"""Cheap, deterministic page profiling and bounded layout routing."""
from dataclasses import dataclass, asdict
import re
import pymupdf as fitz


@dataclass(frozen=True)
class RegionProfile:
    id: str
    kind: str
    bbox: tuple[float, float, float, float]
    confidence: float
    text_blocks: int = 0
    vector_objects: int = 0
    merged: bool = False


@dataclass(frozen=True)
class PageProfile:
    page: int
    width: float
    height: float
    text_blocks: int
    images: int
    drawings: int
    columns: int
    tables: int
    mixed_language: bool
    density: float
    complexity: float
    regions: tuple[RegionProfile, ...]

    def json(self):
        return asdict(self)


def _text_blocks(page):
    raw = page.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']
    blocks, languages = [], set()
    for b in raw:
        lines = b.get('lines', ())
        text = ' '.join(s['text'] for l in lines for s in l['spans']).strip()
        if not text:
            continue
        rect = fitz.Rect(b['bbox'])
        blocks.append((rect, text))
        if re.search(r'[A-Za-z]{2}', text): languages.add('latin')
        if re.search(r'[А-Яа-яЁё]{2}', text): languages.add('cyrillic')
    return blocks, languages


def _column_count(blocks, width):
    if len(blocks) < 4:
        return 1
    centers = sorted((r.x0 + r.x1) / 2 for r, _ in blocks)
    return min(4, 1 + sum(b-a > width * .16 for a, b in zip(centers, centers[1:])))


def profile_page(page, page_number=None):
    blocks, languages = _text_blocks(page)
    drawings = page.get_drawings()
    try:
        tables = list(page.find_tables().tables) if not page.rotation else []
    except (ReferenceError, RuntimeError):
        tables = []
    number = page.number + 1 if page_number is None else page_number
    regions = []
    for i, table in enumerate(sorted(tables, key=lambda t: (t.bbox[1], t.bbox[0])), 1):
        rect = fitz.Rect(table.bbox)
        regions.append(RegionProfile(f'p{number:03}-t{i:02}', 'table', tuple(rect), .9,
                                      table.row_count * table.col_count,
                                      sum(d['rect'].intersects(rect) for d in drawings),
                                      any(c is None for row in table.rows for c in row.cells)))
    for i, (rect, _) in enumerate(blocks, 1):
        if any(rect.intersects(fitz.Rect(t.bbox)) for t in tables):
            continue
        regions.append(RegionProfile(f'p{number:03}-b{i:03}', 'text', tuple(rect), .65))
    area = page.rect.get_area() or 1
    density = min(1.0, sum(min(r.get_area(), area) for r, _ in blocks) / area)
    columns = _column_count(blocks, page.rect.width)
    complexity = min(1.0, .25*density + .25*min(1, len(drawings)/250) +
                     .25*min(1, len(tables)/4) + .15*min(1, len(blocks)/80) +
                     .10*(columns-1)/3)
    return PageProfile(number, page.rect.width, page.rect.height, len(blocks), len(page.get_images()),
                       len(drawings), columns, len(tables), len(languages) > 1, density,
                       complexity, tuple(regions))


def profile_document(source):
    from .pdf import _open
    with _open(source) as doc:
        return [profile_page(p) for p in doc]


def strategy_for(profile, region=None):
    if region and region.kind == 'table':
        return 'table_cells' if region.confidence >= .85 else 'manual_review'
    if profile.complexity < .35 and profile.columns == 1 and not profile.mixed_language:
        return 'exact_overlay'
    if profile.complexity < .62:
        return 'exact_reflow'
    if profile.mixed_language or profile.columns > 2:
        return 'region_reflow'
    return 'manual_review'
