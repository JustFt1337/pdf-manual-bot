"""Analyze every proposed section and publish one PDF only with verified document coverage."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import NamedTemporaryFile
from time import monotonic

import pymupdf as fitz

from .document_overview import REFERENCE_PROMPT, page_spec
from .document_plan import MAX_PREVIEWS, check_budget, collect, scope_model_packet, split_fragments
from .scoped_translation import source_signature
from .section_trial import build_section, write_local_report
from .settings import MAX_OUTPUT
from .translation import ApiError
from .trial_pdf import EDITION_TITLE, preflight_pdf, verify_saved
from .trial_plan import (MAX_IMAGE_BYTES, artwork_inventory, checked_duplicates, fragment_index, message,
                         prepare_trial, source_artwork)

EDITION_PLAN_SCHEMA = 'edition-plan-v3'


def repeated_furniture(inventory):
    signatures = {}
    for page in inventory['pages']:
        height = page['size'][1]
        for frag in page['fragments']:
            _, top, _, bottom = frag['box']
            if bottom > height * .06 and top < height * .94:
                continue
            lines = [line.strip() for line in frag['text'].splitlines() if line.strip()]
            words = tuple(line for line in lines if not re.fullmatch(r'\d+', line))
            if not words or len(words) == len(lines):
                continue
            signatures.setdefault((top < height * .5, words), {})[page['page']] = frag['id']
    return {ident for group in signatures.values() if len(group) >= 3 for ident in group.values()}


def add_running_text(packet, running):
    packet['running_text_ids'] = [frag['id'] for page in packet['pages'] for frag in page['fragments']
                                  if frag['id'] in running]


def prepare_edition(source, overview, inventory):
    """Construct model packets without spending a request or trusting page roles as exclusions."""
    if source_signature(source) != overview['source_sha256']:
        raise ValueError('Исходный PDF не совпадает с обзором.')
    packets = []
    issues = [{'pages': [row['page']], 'reason': row['reason']}
              for row in overview.get('reference_assignments', []) if row['section'] is None]
    running = repeated_furniture(inventory)
    notes = {row['page']: row['note'] for row in overview.get('pages', [])}
    for candidate in sorted(overview['sections'], key=lambda row: row['pages'][0]):
        pages = candidate['pages']
        try:
            if len(pages) > MAX_PREVIEWS:
                raise ValueError(f'В английской части {len(pages)} страниц. Нужны границы самостоятельных подразделов.')
            spec = page_spec(pages)
            packet, images = collect(source, spec, spec, trial=True, structured=True)
            packet['artwork_boxes'] = artwork_inventory(source, pages)
            add_running_text(packet, running)
            packet['selection_hint'] = (
                f"Plan just the section {candidate['title']} on PDF pages {candidate['pages']}. "
                'Foreign versions will be compared in separate requests. '
                'Verify any continuation. Explicitly specify unrelated material as outside.'
            )
            neighbors = sorted({page for n in pages for page in (n - 1, n + 1) if page in notes and page not in pages})
            packet['edition_context'] = {'boundary': candidate.get('boundary', ''),
                                         'reference_pages': candidate.get('reference_pages', []),
                                         'adjacent_pages': [{'page': n, 'note': notes[n]} for n in neighbors]}
            check_budget(packet)
            if sum(map(len, images)) > MAX_IMAGE_BYTES:
                raise ValueError('Превью раздела превышают допустимый размер одного запроса.')
        except ValueError as exc:
            issues.append({'section': candidate['title'], 'pages': pages, 'reason': str(exc)})
            continue
        references = []
        reference_pages = candidate.get('reference_pages', [])
        for start in range(0, len(reference_pages), 4):
            batch = reference_pages[start:start + 4]
            try:
                ref_packet, ref_images = collect(source, page_spec(batch), page_spec(batch), trial=True, structured=True)
                add_running_text(ref_packet, running)
                check_budget(ref_packet)
                if sum(map(len, ref_images)) > MAX_IMAGE_BYTES:
                    raise ValueError('Превью языковых версий превышают размер запроса.')
                references.append((ref_packet, ref_images))
            except ValueError as exc:
                issues.append({'section': candidate['title'], 'pages': batch, 'reason': str(exc)})
        packets.append((candidate, packet, images, references))
    return packets, issues


def edition_coverage(inventory, sections, reference_links=(), reference_splits=(), reference_furniture=()):
    selected, excluded, covered_pages = Counter(), Counter(), set()
    base = fragment_index(inventory)
    reference_index = fragment_index(split_fragments(inventory, list(reference_splits)))

    def positions(fragments, ident):
        fragment = fragments[ident]
        parent = fragment.get('parent_id', ident)
        start, end = fragment.get('source_line_range', (1, len(base[parent].get('source_lines', [])) or 1))
        return ((parent, n) for n in range(start, end + 1))

    for report, trial in sections:
        for group in trial.groups:
            for ident in group['ids'] + group.get('figure', {}).get('labels', []):
                selected.update(positions(trial.fragments, ident))
        for row in trial.duplicates:
            excluded.update(positions(trial.fragments, row['id']))
        verified_running = set(report['inventory'].get('running_text_ids', []))
        for row in trial.outside:
            if row['id'] in verified_running:
                excluded.update(positions(base, row['id']))
        covered_pages.update(trial.pages)
    for row in reference_links:
        excluded.update(positions(reference_index, row['id']))
    for ident in reference_furniture:
        excluded.update(positions(base, ident))
    issues = []
    conflict = ({position for marks in (selected, excluded) for position, count in marks.items() if count > 1}
                | (selected.keys() & excluded.keys()))
    if conflict:
        affected = sorted({ident for ident, _ in conflict})
        issues.append({'conflict': True,
                       'reason': 'Фрагменты повторены в разделах или одновременно исключены: ' + ', '.join(affected)})
    for page in inventory['pages']:
        missing = [row['id'] for row in page['fragments'] if any(
            key not in selected and key not in excluded for key in positions(base, row['id']))]
        if missing or (not page['fragments'] and page['page'] not in covered_pages):
            issues.append({'coverage': True, 'pages': [page['page']], 'unresolved_ids': missing,
                           'reason': 'Нет подтверждённой привязки материала к разделу или английской паре.'})
    return issues


def reopen_edition_plan(source, inventory, path):
    report = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(report, dict) or report.get('schema') != EDITION_PLAN_SCHEMA
            or report.get('source_sha256') != source_signature(source)
            or report.get('page_count') != inventory['page_count']):
        raise ValueError('Сохранённый план относится к другому PDF.')
    plans = []
    actual = {page['page']: page for page in inventory['pages']}
    running = repeated_furniture(inventory)
    english = {}
    recovered = set()
    for record in report['sections']:
        plan = record['plan']
        if 'proposed_scope' not in plan:
            continue
        packet, scope = plan['inventory'], plan['proposed_scope']
        if (plan['source_sha256'] != report['source_sha256']
                or any(actual.get(page['page']) != page for page in packet['pages'])
                or not set(packet.get('running_text_ids', [])) <= running):
            raise ValueError('Фрагменты сохранённого плана изменились.')
        packet['space_alias_pages'] = [page['page'] for page in packet['pages']
                                       if page['page'] in inventory.get('space_alias_pages', ())]
        try:
            trial = prepare_trial(packet, scope, artwork=source_artwork(source, packet, scope), allow_preserve_only=True)
            preflight_pdf(source, trial)
        except ValueError:
            if not record['blocked']:
                raise
            continue
        if record['blocked']:
            recovered.add(record['candidate']['title'])
            record['blocked'] = False
            record['build_requests'] = trial.request_count
        plans.append((plan, trial))
        english.update({unit['fragment_id']: trial.fragments[unit['fragment_id']]
                        for batch in trial.batches for unit in batch})
    links = report['reference_links']
    decision_rows = [{'id': row['id'], 'action': 'duplicate', 'equivalent_ids': row['english_ids']} for row in links]
    splits = report['reference_splits']
    furniture = report['reference_furniture']
    if not set(furniture) <= running:
        raise ValueError('Сохранённый план исключает непроверенный колонтитул.')
    checked_duplicates(links, {'decisions': decision_rows}, english.keys(),
                       {**fragment_index(split_fragments(inventory, splits)), **english})
    coverage = edition_coverage(inventory, plans, links, splits, furniture)
    report['blockers'] = [row for row in report['blockers']
                          if not row.get('coverage') and not row.get('conflict')
                          and not row['reason'].startswith('Нет подтверждённой привязки материала')
                          and row.get('section') not in recovered] + coverage
    report['build_requests'] = sum(trial.request_count for _, trial in plans) if not report['blockers'] else None
    return plans, report


def validate_reference(reply, packet, english):
    splits = reply.get('splits', []) if isinstance(reply, dict) else []
    fragments = fragment_index(split_fragments(packet, splits))
    rows = reply.get('decisions') if isinstance(reply, dict) else None
    if not isinstance(rows, list):
        raise ValueError('Модель не вернула решения по языковым версиям.')
    seen, duplicates, issues, furniture = set(), [], [], []
    for row in rows:
        ident = row.get('id') if isinstance(row, dict) else None
        if (not isinstance(ident, str) or ident in seen or ident not in fragments or not message(row.get('reason'))
                or row.get('action') not in ('duplicate', 'outside', 'review')):
            raise ValueError('Некорректное или повторное решение по языковой версии.')
        seen.add(ident)
        if row['action'] == 'duplicate':
            refs = row.get('equivalent_ids')
            if (not isinstance(refs, list) or not refs
                    or any(not isinstance(ref, str) or ref not in english for ref in refs)
                    or len(set(refs)) != len(refs)):
                raise ValueError(f'{ident}. Нет английской пары в подтверждённом составе.')
            duplicates.append(row)
        elif row['action'] == 'review':
            issues.append({'pages': [fragments[ident]['page']], 'unresolved_ids': [ident], 'reason': row['reason']})
        elif row.get('equivalent_ids', []):
            raise ValueError(f'{ident}. Для материала вне раздела нельзя указать ссылку на дубль.')
        elif ident in packet.get('running_text_ids', []):
            furniture.append(ident)
        else:
            issues.append({'pages': [fragments[ident]['page']], 'unresolved_ids': [ident],
                           'reason': f'Материал отнесён к другому разделу. {row["reason"]}'})
    if seen != fragments.keys():
        raise ValueError('Модель пропустила фрагменты языковых версий.')
    links = checked_duplicates(reply.get('duplicate_links'), {'decisions': duplicates}, english.keys(),
                               {**fragments, **english})
    return links, issues, splits, furniture


def recall_references(packet, english, previous):
    """Reuse a batch only when the stored proof still covers every source fragment."""
    if previous is None:
        return None
    parents = fragment_index(packet)
    splits = [row for row in previous['reference_splits'] if row['id'] in parents]
    fragments = fragment_index(split_fragments(packet, splits))
    links = [row for row in previous['reference_links'] if row['id'] in fragments]
    furniture = set(previous['reference_furniture']) & set(packet.get('running_text_ids', ()))
    if not fragments or fragments.keys() != furniture | {row['id'] for row in links}:
        return None
    decisions = [{'id': row['id'], 'action': 'duplicate', 'reason': row['evidence'],
                  'equivalent_ids': row['english_ids']} for row in links]
    decisions.extend({'id': ident, 'action': 'outside', 'reason': 'Подтверждённый колонтитул.'}
                     for ident in sorted(furniture))
    try:
        return validate_reference({'decisions': decisions, 'duplicate_links': links, 'splits': splits},
                                  packet, english)
    except ValueError:
        return None


def proven_reference_lines(packet, checked):
    links, _, splits, furniture = checked
    fragments = fragment_index(split_fragments(packet, splits))
    proven = set(furniture) | {row['id'] for row in links}
    lines = set()
    for ident in proven:
        fragment = fragments[ident]
        parent = fragment.get('parent_id', ident)
        start, end = fragment.get('source_line_range', (1, len(fragment.get('source_lines', [])) or 1))
        lines.update((parent, index) for index in range(start, end + 1))
    return lines


async def analyze_edition(source, overview, inventory, packets, issues, translator, run_pdf, on_section,
                          *, cached_scope=None, reference_cache=None, previous_blockers=(), repair=False):
    plans, records = [], []
    references = []
    reference_splits, reference_furniture = [], []
    issues = list(issues)
    for index, (candidate, packet, images, reference_packets) in enumerate(packets, 1):
        on_section(index, len(packets), candidate['title'])
        report = {'schema': 'document-plan-v1', 'source_sha256': overview['source_sha256'],
                  'inventory': packet}
        async def check_scope(scope):
            report['proposed_scope'] = scope
            artwork = await run_pdf(source_artwork, source, packet, scope)
            trial = prepare_trial(packet, scope, artwork=artwork, allow_preserve_only=True)
            await run_pdf(preflight_pdf, source, trial)
            return trial

        try:
            try:
                saved = await cached_scope(packet['preview_pages']) if cached_scope else None
                prior = [row['reason'][:400] for row in previous_blockers
                         if row.get('section') == candidate['title']][:3]
                request = {**packet, 'check_feedback': prior} if prior else packet
                scope = saved[1] if saved else await translator.plan_document(request, images=images)
                trial = await check_scope(scope)
            except ValueError as exc:
                if not repair:
                    raise
                on_section(index, len(packets), f'{candidate["title"]} · исправление карты')
                updated = {**packet, 'check_feedback': {'blocker': str(exc)[:1000]}}
                trial = await check_scope(await translator.plan_document(updated, images=images))
        except (ValueError, ApiError) as exc:
            record = {'section': candidate['title'], 'pages': packet['preview_pages'], 'reason': str(exc)}
            issues.append(record)
            records.append({'candidate': candidate, 'plan': report, 'blocked': True})
            continue
        plans.append((report, trial))
        record = {'candidate': candidate, 'plan': report, 'blocked': False,
                  'build_requests': trial.request_count, 'reference_links': []}
        records.append(record)
        english = {key: trial.fragments[key] for key in
                   {unit['fragment_id'] for batch in trial.batches for unit in batch}}
        for ref_packet, ref_images in reference_packets:
            on_section(index, len(packets), f'{candidate["title"]} · сверка стр. {page_spec(ref_packet["preview_pages"])}')
            try:
                checked = recall_references(ref_packet, english, reference_cache)
                if checked is None:
                    payload = {'reference_pages': scope_model_packet(ref_packet),
                               'english_fragments': {key: frag['text'] for key, frag in english.items()}}
                    model = translator.s.layout_model or translator.s.model
                    response = await translator.trial_request(REFERENCE_PROMPT, payload, model, images=ref_images)
                    feedback = None
                    try:
                        checked = validate_reference(response, ref_packet, english)
                    except ValueError as exc:
                        if not repair:
                            raise
                        feedback = str(exc)[:1000]
                    if repair and checked and checked[1]:
                        feedback = checked[1][:12]
                    if feedback is not None:
                        on_section(index, len(packets), f'{candidate["title"]} · уточнение языковых связей')
                        payload['check_feedback'] = feedback
                        try:
                            response = await translator.trial_request(REFERENCE_PROMPT, payload, model, images=ref_images)
                            revised = validate_reference(response, ref_packet, english)
                        except (ValueError, ApiError):
                            if checked is None:
                                raise
                        else:
                            if (checked is None or proven_reference_lines(ref_packet, checked)
                                    < proven_reference_lines(ref_packet, revised)):
                                checked = revised
                links, unsettled, splits, furniture = checked
                split_fragments(inventory, reference_splits + splits)
                reference_splits.extend(splits)
                reference_furniture.extend(furniture)
                references.extend(links)
                record['reference_links'].extend(links)
                issues.extend(unsettled)
            except (ValueError, ApiError) as exc:
                issues.append({'section': candidate['title'], 'pages': ref_packet['preview_pages'], 'reason': str(exc)})
    issues.extend(edition_coverage(inventory, plans, references, reference_splits, reference_furniture))
    if not plans and not issues:
        issues.append({'reason': 'Нет разделов, готовых к переводу.'})
    return plans, {'schema': EDITION_PLAN_SCHEMA, 'source_sha256': overview['source_sha256'],
                   'page_count': inventory['page_count'], 'sections': records, 'blockers': issues,
                   'reference_links': references,
                   'reference_splits': reference_splits, 'reference_furniture': reference_furniture,
                   'build_requests': sum(trial.request_count for _, trial in plans) if not issues else None}


def join_edition(output, parts, title):
    regions = []
    with fitz.open() as combined:
        for path, result in parts:
            offset = len(combined)
            with fitz.open(path) as document:
                combined.insert_pdf(document, links=True)
            for row in result['regions']:
                regions.append({**row, 'output_page': row['output_page'] + offset,
                                'section': result['title']})
        combined.set_metadata({'title': title})
        combined.save(output, deflate=True, garbage=4)
    if output.stat().st_size > MAX_OUTPUT:
        raise ValueError('Русское издание превышает допустимый размер отправки.')
    verify_saved(output, regions)
    return regions


def part_key(report, trial, translator, offset, title):
    settings = translator.s
    payload = [EDITION_PLAN_SCHEMA, 'edition-part-v1', report['source_sha256'], report['proposed_scope'], trial.groups,
               settings.base_url, settings.model, settings.layout_model, offset, title]
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def load_part(path, manifest):
    if not manifest.is_file() or not path.is_file():
        return None
    try:
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        result = saved['result']
        if result['critical'] or saved['sha256'] != digest:
            return None
        verify_saved(path, result['regions'])
        return result
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return None


def save_part(piece, path, manifest, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
    try:
        copyfile(piece, staging)
        with staging.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        staging.replace(path)
        write_local_report(manifest, {'sha256': digest, 'result': result})
    finally:
        staging.unlink(missing_ok=True)


async def build_edition(source, output, plans, inventory, translator, run_pdf, on_stage, *,
                        reference_links=(), reference_splits=(), reference_furniture=(), blockers=None,
                        checkpoint_dir=None):
    partial = bool(blockers)
    coverage = edition_coverage(inventory, plans, reference_links, reference_splits, reference_furniture)
    if not plans or any(row.get('conflict') for row in coverage) or (coverage and not partial):
        raise ValueError('Сначала закройте спорные фрагменты в плане всего документа.')
    if checkpoint_dir and await run_pdf(source_signature, source) != plans[0][0]['source_sha256']:
        raise ValueError('Исходный PDF изменился после разбора.')
    title = 'Перевод части документа' if partial else EDITION_TITLE
    budget = sum(trial.request_count for _, trial in plans)
    started = monotonic()
    parts, page_offset = [], 0
    for index, (report, trial) in enumerate(plans, 1):
        piece = Path(output).with_name(f'edition-part-{index}.pdf')
        checkpoint = (checkpoint_dir / f'{part_key(report, trial, translator, page_offset, title)}.pdf'
                      if checkpoint_dir else None)
        manifest = checkpoint.with_suffix('.json') if checkpoint is not None else None
        result = await run_pdf(load_part, checkpoint, manifest) if checkpoint is not None else None
        if result is None:
            result = await build_section(source, piece, report, translator, run_pdf, max_requests=trial.request_count,
                                         edition_start=page_offset, edition_title=title,
                                         progress=lambda name: on_stage(index, len(plans), trial.title, name))
            result['output_page_offset'] = page_offset
            if checkpoint is not None and not result['critical']:
                await run_pdf(save_part, piece, checkpoint, manifest, result)
        else:
            piece = checkpoint
            result['reused_checkpoint'] = True
            on_stage(index, len(plans), trial.title, 'Проверенный раздел из сохранённой сборки')
        if result['critical']:
            return {'critical': True, 'sections': [row for _, row in parts] + [result], 'request_budget': budget,
                    'requests': translator.requests, 'elapsed_seconds': round(monotonic() - started, 2)}
        page_offset += max(row['output_page'] for row in result['regions'])
        parts.append((piece, result))
    regions = await run_pdf(join_edition, output, parts, title)
    return {'schema': 'edition-build-v1', 'critical': False, 'source_sha256': plans[0][0]['source_sha256'],
            'sections': [result for _, result in parts], 'regions': regions, 'request_budget': budget,
            'reference_links': reference_links,
            'reference_splits': reference_splits, 'reference_furniture': reference_furniture,
            'partial': partial, 'blockers': blockers or [], 'title': title,
            'requests': translator.requests, 'elapsed_seconds': round(monotonic() - started, 2)}
