"""Run the authorized trial through planning, translation, rendering and review."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import monotonic
import unicodedata

from .document_plan import TELEGRAM_SAMPLE_PAGES, check_budget, collect, page_numbers, validate_scope
from .language import EN_PROHIBITION, RU_NEGATION, protected
from .pdf import _open
from .scope_audit import item_numbers
from .scoped_translation import SCOPED_TRANSLATE_PROMPT, source_signature, validate_translation
from .trial_pdf import preflight_pdf, render_trial, urls, visual_pairs
from .trial_plan import (LAYOUT_PROMPT, MAX_IMAGE_BYTES, TEMPLATES,
                         VISUAL_PROMPT, message, prepare_trial, source_artwork, validate_layout)

TRANSLATION_PROMPT = SCOPED_TRANSLATE_PROMPT + '''
IDs with a suffix are separate required instructions, sentences, headings or cells. Use fragment_id, group
and adjacent units as context. Translate each whole unit under its own ID, without moving information into
a neighboring unit. Preserve explicit negations independently, and keep identifying codes, units, URLs and
panel markings. Copy every string in the provided preserve field verbatim into the translation.
Keep inch marks and list numbers at the start of their original entries. The section title provides context
only. Use natural Russian and no Markdown.'''
MODELS = re.compile(r'\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\b')
PANEL_MARKS = re.compile(r'\b(?:ETHERNET|REMOTE|RESET|MIDI IN/OUT|XLR COMBO|AUX SEND|MAIN L/R|'
                         r'HEADPHONE|PHONES LEVEL|TRS|USB|XLR)\b')
EXTRA_NEGATION = re.compile(r'\b(?:no|without|not)\b', re.I)
EXTRA_RUSSIAN_NEGATION = re.compile(r'\b(?:без|отсутств\w*|нет)\b', re.I)
INCH = re.compile(r'(?<=\d)["″]')


def required_markers(source):
    return sorted(set(MODELS.findall(source) + PANEL_MARKS.findall(source) + urls(source)) | set(protected(source)))


def validate_batch(reply, batch):
    translated = validate_translation(reply, batch)
    for unit in batch:
        key, source = unit['id'], unit['source']
        target = translated[key]
        markers = required_markers(source)
        if any(marker not in target for marker in markers) or len(INCH.findall(source)) != len(INCH.findall(target)):
            raise ValueError(f'{key}. Проверьте модели, маркировки, ссылки и знаки единиц.')
        if item_numbers(source) != item_numbers(target):
            raise ValueError(f'{key}. Нумерация инструкции изменилась.')
        expected = Counter(char for char in source if unicodedata.category(char) in ('So', 'Sm', 'Co')
                           or char in 'Ġň〇©®™°')
        if expected - Counter(target):
            raise ValueError(f'{key}. Пропущен исходный символ.')
        # Count independently named prohibitions per unit. Semantic equivalence still needs human review.
        count = len(EXTRA_NEGATION.findall(EN_PROHIBITION.sub('', source))) + len(EN_PROHIBITION.findall(source))
        if count > len(RU_NEGATION.findall(target)) + len(EXTRA_RUSSIAN_NEGATION.findall(target)):
            raise ValueError(f'{key}. Возможно потеряно отрицание или ограничение.')
    return translated


def validate_visual(reply, manifest):
    expected = {(region['id'], pair['source_page'], pair['output_page'])
                for pair in manifest for region in pair['regions']}
    if (not isinstance(reply, dict) or not isinstance(reply.get('checks'), list)
            or not isinstance(reply.get('findings'), list)):
        raise ValueError('Нет структурированных результатов визуальной проверки.')
    for field, body in [('checks', 'observation'), ('findings', 'issue')]:
        seen = set()
        for row in reply[field]:
            if (not isinstance(row, dict) or not isinstance(row.get('id'), str)
                    or any(type(row.get(key)) is not int for key in ('source_page', 'output_page'))
                    or not message(row.get(body), 1000)):
                raise ValueError('Визуальная проверка вернула некорректное замечание.')
            key = row['id'], row['source_page'], row['output_page']
            if key not in expected or (field == 'checks' and key in seen):
                raise ValueError('Визуальная проверка неверно указала ID или страницы.')
            if field == 'findings' and row.get('severity') not in ('note', 'critical'):
                raise ValueError('В визуальном замечании нет корректной оценки критичности.')
            seen.add(key)
        if field == 'checks' and seen != expected:
            raise ValueError('Визуальная проверка пропустила обязательные области.')
    return reply


def trial_summary(trial):
    selected = {unit['fragment_id'] for batch in trial.batches for unit in batch}
    translation_calls = len(trial.batches)
    return (f'{trial.title}\nИсходные страницы раздела: {", ".join(map(str, trial.pages))}.\n'
            f'{trial.boundary}\n'
            f'Перевести: {len(selected)} · сохранить: '
            f'{sum(len(group["ids"]) + len(group.get("figure", {}).get("labels", [])) for group in trial.groups) - len(selected)} '
            f'· языковые дубли: {len(trial.duplicates)} · вне раздела: {len(trial.outside)}.\n'
            f'Запросов на сборку: до {translation_calls + 2} '
            f'(план — 1, перевод — {translation_calls}, визуальная проверка — 1).')


def reopen_scope_report(source, report_path):
    """Re-use an earlier model response only after matching it to the uploaded PDF."""
    report = json.loads(report_path.read_text(encoding='utf-8'))
    signature = source_signature(source)
    if (not isinstance(report, dict) or report.get('schema') != 'document-plan-v1'
            or report.get('source_sha256') != signature):
        raise ValueError('Карта относится к другому PDF. Ответьте на карту этого файла или повторите разбор.')
    inventory = report.get('inventory')
    pages = inventory.get('pages') if isinstance(inventory, dict) else None
    if (not isinstance(pages, list) or not 1 <= len(pages) <= TELEGRAM_SAMPLE_PAGES
            or any(not isinstance(row, dict) or type(row.get('page')) is not int for row in pages)):
        raise ValueError('В сохранённой карте нет корректного диапазона страниц.')
    spec = ','.join(str(row['page']) for row in pages)
    structured = inventory.get('section_trial') is True or any(
        'source_lines' in fragment for page in pages if isinstance(page.get('fragments'), list)
        for fragment in page['fragments'] if isinstance(fragment, dict))
    packet, _ = collect(source, spec, trial=True, structured=structured)
    if any(packet[key] != inventory.get(key) for key in ('pages', 'page_count')):
        raise ValueError('Фрагменты сохранённой карты не совпадают с PDF.')
    packet['section_trial'] = inventory.get('section_trial') is True
    return packet, validate_scope(report.get('proposed_scope'), packet), signature


def scope_cache_path(directory, signature, pages):
    return directory / f'{signature}-{"-".join(map(str, pages))}.json'


def remember_scope(directory, report):
    """Keep the checked proposal so the same user can explicitly request it again."""
    directory.mkdir(parents=True, exist_ok=True)
    pages = [row['page'] for row in report['inventory']['pages']]
    path = scope_cache_path(directory, report['source_sha256'], pages)
    private_packet = {key: report['inventory'][key] for key in ('pages', 'page_count')}
    private_packet['section_trial'] = report['inventory'].get('section_trial') is True
    saved = {**report, 'inventory': private_packet}
    write_local_report(path, saved)


def write_local_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def recall_scope(source, directory, selection, *, required=True):
    with _open(source) as doc:
        pages = page_numbers(selection, len(doc))
    if len(pages) > TELEGRAM_SAMPLE_PAGES:
        raise ValueError('Для сохранённой карты укажите до шести страниц.')
    path = scope_cache_path(directory, source_signature(source), pages)
    if not path.is_file():
        if not required:
            return None
        raise ValueError('Сохранённая карта для этого PDF и диапазона не найдена. Проверьте файл и страницы.')
    return reopen_scope_report(source, path)


async def build_section(source, output, report, translator, run_pdf, *,
                        max_requests=None, progress=None, stats=None,
                        edition_start=None, edition_title=None):
    """Refuse changed input or over-budget plans before any build-side call."""
    stats = {} if stats is None else stats

    async def stage(name, run):
        started = monotonic()
        before = (translator.requests, translator.prompt_tokens, translator.completion_tokens,
                  translator.reasoning_tokens, translator.usage_responses, translator.reasoning_responses)
        if progress:
            progress(name)
        try:
            return await run()
        finally:
            requests, prompt, completion, reasoning, usage, reasoning_usage = (
                value - prior for value, prior in zip((translator.requests, translator.prompt_tokens,
                translator.completion_tokens, translator.reasoning_tokens, translator.usage_responses,
                translator.reasoning_responses), before))
            stats[name] = {'requests': requests, 'elapsed_seconds': round(monotonic() - started, 2)}
            if usage:
                stats[name].update(prompt_tokens=prompt, completion_tokens=completion, usage_responses=usage)
            if reasoning_usage:
                stats[name]['reasoning_tokens'] = reasoning

    async def preflight():
        if await run_pdf(source_signature, source) != report['source_sha256']:
            raise ValueError('Исходный PDF изменился. Отправьте PDF и повторите разбор.')
        inventory = report['inventory']
        page_spec = ','.join(str(page['page']) for page in inventory['pages'])
        structured = any('source_lines' in frag for page in inventory['pages'] for frag in page['fragments'])
        packet, _ = await run_pdf(collect, source, page_spec, trial=True, structured=structured)
        if any(packet[key] != inventory[key] for key in ('pages', 'page_count')):
            raise ValueError('Карта фрагментов изменилась. Повторите разбор PDF.')
        scope = report['proposed_scope']
        packet['section_trial'] = inventory.get('section_trial') is True
        artwork = await run_pdf(source_artwork, source, packet, scope) if edition_start is not None else None
        trial = prepare_trial(packet, scope, max_requests=max_requests,
                              artwork=artwork, allow_preserve_only=edition_start is not None)
        selected_pages = ','.join(map(str, trial.pages))
        chosen, images = await run_pdf(collect, source, selected_pages, selected_pages, trial=True)
        check_budget(chosen)
        if sum(map(len, images)) > MAX_IMAGE_BYTES:
            raise ValueError('Превью раздела превышают лимит. Выберите более короткий полный раздел.')
        await run_pdf(preflight_pdf, source, trial)
        return trial, images

    trial, previews = await stage('Подготовка', preflight)
    model = translator.s.layout_model or translator.s.model

    async def planning():
        material = {ident: trial.fragments[ident] for group in trial.groups for ident in
                    group['ids'] + group.get('figure', {}).get('labels', [])}
        payload = {'section': trial.title, 'preview_pages': trial.pages, 'groups': [
            {**group, 'template': TEMPLATES[group['kind']]} for group in trial.groups], 'fragments': material}
        return validate_layout(await translator.trial_request(LAYOUT_PROMPT, payload, model, images=previews), trial)

    breaks = await stage('План сборки', planning)

    async def translate():
        parts = defaultdict(list)
        for batch in trial.batches:
            blocks = [{**unit, 'preserve': required_markers(unit['source'])} for unit in batch]
            reply = await translator.trial_request(TRANSLATION_PROMPT, {'section': trial.title, 'blocks': blocks},
                                                   translator.s.model)
            texts = validate_batch(reply, batch)
            for unit in batch:
                parts[unit['fragment_id']].append(texts[unit['id']])
        return {key: '\n'.join(values) for key, values in parts.items()}

    translations = await stage('Перевод', translate)
    regions = await stage('Сборка и проверка PDF', lambda: run_pdf(
        render_trial, source, output, trial, translations, breaks,
        edition_start=edition_start, edition_title=edition_title))

    async def visual():
        manifest, images = await run_pdf(visual_pairs, source, output, regions, trial)
        if len(json.dumps(manifest, ensure_ascii=False).encode('utf-8')) > 150_000:
            raise ValueError('Отчёт для визуальной проверки превышает лимит.')
        return validate_visual(await translator.trial_request(VISUAL_PROMPT, {'pairs': manifest}, model,
                                                              images=images), manifest)

    review = await stage('Визуальная проверка', visual)
    return {'schema': 'section-trial-v1', 'title': trial.title, 'source_sha256': report['source_sha256'],
            'source_pages': trial.pages, 'boundary': trial.boundary, 'groups': trial.groups,
            'page_break_before': sorted(breaks), 'excluded_outside': trial.outside,
            'duplicates': trial.duplicates, 'regions': regions, 'visual': review, 'api': stats,
            'translation_source': 'model',
            'critical': any(row['severity'] == 'critical' for row in review['findings']),
            'human_review': 'Сверьте действия, условия и отрицания в предупреждениях, числа и единицы, ссылки и схемы.'}
