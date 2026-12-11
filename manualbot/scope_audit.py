"""Offline checks on proposed duplicate links. A clean audit does not prove equivalence."""
import re

from .document_plan import split_fragments, validate_scope

ITEM = re.compile(r'^\s*(?:\((\d{1,3})\)|(\d{1,3})[.)])(?:\s|$)', re.MULTILINE)


def item_numbers(text):
    return [int(parenthesized or plain) for parenthesized, plain in ITEM.findall(text)]


def audit_scope(packet, scope):
    scope = validate_scope(scope, packet)
    packet = split_fragments(packet, scope.get('splits', []))
    fragments = {frag['id']: frag['text'] for page in packet['pages'] for frag in page['fragments']}
    items = {ident: set(item_numbers(text)) for ident, text in fragments.items()}
    findings = []
    for decision in scope['decisions']:
        ident, refs = decision['id'], decision['equivalent_ids']
        if decision['action'] == 'review':
            findings.append({'id': ident, 'reason': decision['reason'], 'source': fragments[ident], 'references': []})
        elif decision['action'] == 'duplicate':
            missing = sorted(items[ident] - set().union(*(items[ref] for ref in refs)))
            if missing:
                findings.append({'id': ident, 'reason': 'Нет совпадающих номеров пунктов в указанных блоках: '
                                 + ', '.join(map(str, missing)), 'source': fragments[ident],
                                 'references': [{'id': ref, 'source': fragments[ref]} for ref in refs],
                                 'missing_items': missing})
    return findings


def format_audit(findings):
    lines = ['Сверка плана PDF', '', 'Проверка номеров не доказывает эквивалентность текста.',
             f'Фрагментов к сверке: {len(findings)}. Ничего не удалено.']
    for row in findings:
        lines += ['', '────────────────', f"{row['id']} — {row['reason']}", '', row['source']]
        for ref in row['references']:
            lines += ['', f"Английская ссылка: {ref['id']}", ref['source']]
    return '\n'.join(lines) + '\n'
