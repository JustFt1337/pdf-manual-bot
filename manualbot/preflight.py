import re
from collections import Counter
from dataclasses import replace
from itertools import chain

from .types import Issue

def source_issues(plan, observed_spans=None):
    if not plan.selected:
        return []
    if not plan.has_text:
        return [Issue(plan.page, '', 'нет текстового слоя, требуется OCR', 'review')]
    source_spans = plan.source_spans if observed_spans is None else observed_spans
    if source_spans is None:
        return []
    expected = Counter(source_spans)
    assigned = Counter(chain.from_iterable(
        block.source_boxes for block in plan.blocks if block.mode != 'keep' or block.keep_reason
    ))
    assigned.update(chain.from_iterable(plan.preserved_spans.values()))
    missing = sum((expected - assigned).values())
    extra = sum((assigned - expected).values())
    issues = []
    if missing:
        issues.append(Issue(plan.page, '',
                            f'исходные фрагменты без решения о переводе или сохранении: {missing}',
                            'review'))
    if extra:
        issues.append(Issue(plan.page, '',
                            f'назначения без соответствующего исходного фрагмента: {extra}',
                            'review'))
    if plan.merged_tables:
        issues.append(Issue(plan.page, '', 'таблица с объединёнными ячейками требует ручной вёрстки', 'review'))
    return issues


def select(plans, arg):
    if arg in ('all', 'inline'):
        selected = set(range(1, len(plans)+1))
    else:
        if not re.fullmatch(r'\d{1,3}(?:-\d{1,3})?(?:\s*,\s*\d{1,3}(?:-\d{1,3})?)*', arg):
            raise ValueError('Укажите all, inline или страницы, например 1–7,10–12 (дефис тоже можно).')
        selected = set()
        for chunk in arg.split(','):
            endpoints = [int(x) for x in chunk.split('-')]
            a,b = endpoints[0],endpoints[-1]
            if not 1 <= a <= b <= len(plans):
                raise ValueError(f'Номера страниц должны быть от 1 до {len(plans)}.')
            selected.update(range(a,b+1))
    result, issues = [], []
    for p in plans:
        blocks = []
        skipped = 0
        for b in p.blocks:
            skip = b.mode != 'keep' and (p.page not in selected or (arg == 'inline' and b.mode == 'appendix' and not b.critical))
            blocks.append(replace(b, mode='keep', keep_reason='user_scope') if skip else b)
            skipped += skip
        if skipped:
            issues.append(Issue(p.page,'',f'По выбору пользователя оставлено без перевода: {skipped} блоков','scope' if arg == 'inline' else 'selected_scope'))
        result.append(replace(p,blocks=blocks,selected=p.page in selected))
    return result, issues
