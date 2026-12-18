import argparse
import asyncio
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from logging.handlers import RotatingFileHandler

from dotenv import load_dotenv

from .pdf import compose, inspect
from .settings import Footer, ROOT, bot_data_dir
from .preflight import select


def _polling_error_summary(error: Exception) -> str:
    name = type(error).__name__
    if name == 'TelegramConflictError':
        message = error.message.lower()
        if 'webhook' in message:
            return 'Telegram сообщает об активном webhook'
        if 'other getupdates' in message:
            return 'Telegram сообщает о другом запросе getUpdates'
    return name


def _sanitize_polling_log(record: logging.LogRecord) -> bool:
    if isinstance(record.args, tuple):
        record.args = tuple(
            _polling_error_summary(arg) if isinstance(arg, Exception) else arg
            for arg in record.args
        )
    return True


def _run_logged_bot():
    from .bot import run

    load_dotenv(ROOT / '.env')
    data = bot_data_dir(ROOT)
    # This is the process entry point. Jobs, logs and checkpoints can contain
    # private document data, even when the host uses a shared data volume.
    with ExitStack() as cleanup:
        previous_mask = os.umask(0o077)
        os.umask(previous_mask | 0o077)
        cleanup.callback(os.umask, previous_mask)
        data.mkdir(parents=True, exist_ok=True, mode=0o700)
        logger = logging.getLogger('manualbot')
        polling_logger = logging.getLogger('aiogram.dispatcher')
        for target in (logger, polling_logger):
            cleanup.callback(target.setLevel, target.level)
            target.setLevel(logging.INFO)
        cleanup.callback(setattr, polling_logger, 'propagate', polling_logger.propagate)
        polling_logger.propagate = False
        if _sanitize_polling_log not in polling_logger.filters:
            polling_logger.addFilter(_sanitize_polling_log)
            cleanup.callback(polling_logger.removeFilter, _sanitize_polling_log)
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
        for handler in (logging.StreamHandler(), RotatingFileHandler(
                data / 'bot.log', maxBytes=1_000_000, backupCount=2, encoding='utf-8')):
            cleanup.callback(handler.close)
            handler.setFormatter(formatter)
            for target in (logger, polling_logger):
                target.addHandler(handler)
                cleanup.callback(target.removeHandler, handler)
        asyncio.run(run())


async def _run_api(operation):
    from time import monotonic
    import httpx
    from .settings import ApiSettings
    from .translation import ApiError, Translator

    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=15), follow_redirects=False) as http:
        translator = Translator(ApiSettings.load(), http)
        start = monotonic()
        try:
            result = await operation(translator)
        except ApiError as exc:
            raise ValueError(str(exc)) from exc
        return result, {'requests': translator.requests, 'prompt_tokens': translator.prompt_tokens,
                       'completion_tokens': translator.completion_tokens, 'reasoning_tokens': translator.reasoning_tokens,
                       'elapsed_seconds': round(monotonic() - start, 2)}


def _translate_edition(source, output, ask_model, *, from_plan=None):
    from tempfile import TemporaryDirectory
    from .document_edition import analyze_edition, build_edition, prepare_edition, reopen_edition_plan
    from .document_overview import analyze_document, pack_overview
    from .document_plan import collect
    from .pdf import validate_source
    from .scoped_translation import source_signature
    from .section_trial import write_local_report

    validate_source(source)
    signature = source_signature(source)
    inventory, _ = collect(source, 'all', trial=True, structured=True)
    saved = reopen_edition_plan(source, inventory, from_plan) if from_plan else None
    retry = saved is not None and bool(saved[1]['blockers'])
    batches = () if saved else pack_overview(source, '')
    overview_limit = 0 if saved else len(batches) + 2
    print(f'Страниц в PDF: {inventory["page_count"]}. Запросов на обзор: до {overview_limit}.', flush=True)
    if saved:
        print(f'Карта проверена по PDF. Готовых разделов: {len(saved[0])}; замечаний: {len(saved[1]["blockers"])}.',
              flush=True)
    if retry:
        print('Будет повторно проверен спорный состав по сохранённому списку разделов.', flush=True)
    if not ask_model:
        return
    plan_path = output.with_suffix('.edition-plan.json')
    review_path = output.with_suffix('.visual-report.json')
    checkpoint_plan = from_plan if saved and not retry else plan_path
    checkpoint_dir = checkpoint_plan.with_suffix('.parts')
    targets = (output, review_path) if saved and not retry else (output, plan_path, review_path)
    if (output.suffix.lower() != '.pdf' or not output.parent.is_dir()
            or any(path.exists() or path.is_symlink() for path in targets)):
        raise ValueError('Укажите новое имя PDF в существующей папке.')

    async def local(function, *args, **kwargs):
        return function(*args, **kwargs)

    async def analyze(translator):
        reusable = {}
        original_issues = []
        if retry:
            previous = saved[1]
            records = previous['sections']
            candidates = [row['candidate'] for row in records]
            overview = previous.get('overview')
            if overview is None:
                overview = {'source_sha256': signature, 'sections': candidates}
                known = {row['title'] for row in candidates}
                original_issues = [issue for issue in previous['blockers']
                                   if issue.get('section') and issue['section'] not in known]
            page_sets = [tuple(row['candidate']['pages']) for row in records]
            reusable = {pages: row['plan']['proposed_scope'] for pages, row in zip(page_sets, records)
                        if not row['blocked'] and page_sets.count(pages) == 1}
        else:
            overview = await analyze_document(translator, batches, '', lambda i, n, pages: print(
                f'Обзор {i}/{n} · {pages or "структура разделов"}', flush=True))
            overview['source_sha256'] = signature
        packets, issues = prepare_edition(source, overview, inventory)
        limit = 2 * sum(1 + len(references) for _, _, _, references in packets)
        print(f'Детальный разбор: до {limit} запросов, включая исправления карт.', flush=True)

        async def cached_scope(pages):
            scope = reusable.get(tuple(pages))
            return (None, scope, signature) if scope else None

        plans, report = await analyze_edition(
            source, overview, inventory, packets, issues + original_issues, translator, local,
            lambda i, n, title: print(f'Разбор {i}/{n} · {title}', flush=True),
            cached_scope=cached_scope, reference_cache=saved[1] if retry else None,
            previous_blockers=saved[1]['blockers'] if retry else (), repair=True)
        report['overview'] = overview
        report['analysis_requests'] = translator.requests
        write_local_report(plan_path, report)
        return plans, report

    async def run(translator):
        plans, report = saved if saved and not retry else await analyze(translator)
        if report['blockers']:
            for row in report['blockers'][:8]:
                print(f'{row.get("section") or row.get("pages") or "Покрытие"} · {row["reason"]}', flush=True)
            raise ValueError(f'Проверка всего документа оставила {len(report["blockers"])} замечаний. '
                             f'Карта: {plan_path}')
        print(f'Перевод, сборка и визуальная сверка: до {report["build_requests"]} запросов.', flush=True)
        with TemporaryDirectory(dir=output.parent) as folder:
            draft = Path(folder) / 'edition.pdf'
            result = await build_edition(
                source, draft, plans, inventory, translator, local,
                lambda i, n, title, stage: print(f'Сборка {i}/{n} · {title} · {stage}', flush=True),
                reference_links=report['reference_links'], reference_splits=report['reference_splits'],
                reference_furniture=report['reference_furniture'], checkpoint_dir=checkpoint_dir)
            write_local_report(review_path, result)
            if result['critical']:
                raise ValueError(f'Визуальная проверка нашла критическое замечание. Отчёт: {review_path}')
            draft.rename(output)
        return output

    path, usage = asyncio.run(_run_api(run))
    print(f'{path} · {usage["requests"]} запросов · {usage["elapsed_seconds"]:.2f} с')


def main():
    parser = argparse.ArgumentParser(description='Локальный переводчик PDF-инструкций')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('bot', help='Запуск Telegram long polling')
    edition = sub.add_parser('edition', help='Разобрать и собрать русский PDF по всему документу')
    edition.add_argument('source', type=Path)
    edition.add_argument('output', type=Path)
    edition.add_argument('--ask-model', action='store_true', help='Разрешить живой анализ, перевод и визуальную сверку')
    edition.add_argument('--from-plan', type=Path, help='Продолжить по сохранённой карте без нового обзора страниц')
    scan = sub.add_parser('inspect', help='Извлечь план блоков без сети')
    scan.add_argument('source', type=Path)
    scan.add_argument('output', type=Path)
    plan = sub.add_parser('document-plan', help='Инвентаризация PDF до перевода; без сети по умолчанию')
    plan.add_argument('source', type=Path)
    plan.add_argument('output', type=Path)
    plan.add_argument('--pages', default='all')
    plan.add_argument('--image-pages', help='Номера страниц, изображения которых будут отправлены вместе с текстом')
    plan.add_argument('--ask-model', action='store_true', help='Отправить выбранное содержимое на разбор (один запрос)')
    scoped = sub.add_parser('translate-plan', help='Оценить или перевести фрагменты из сверенного плана')
    scoped.add_argument('source', type=Path)
    scoped.add_argument('plan', type=Path)
    scoped.add_argument('--output', type=Path, help='Новый JSON с черновиком перевода')
    scoped.add_argument('--ask-model', action='store_true', help='Подтверждаю, что сверил план; отправить только выбранный текст')
    scoped.add_argument('--max-requests', type=int, default=1)
    render = sub.add_parser('compose', help='Собрать PDF с готовым словарём переводов по ID')
    render.add_argument('source', type=Path)
    render.add_argument('output', type=Path)
    inputs = render.add_mutually_exclusive_group()
    inputs.add_argument('--translations', type=Path)
    inputs.add_argument('--from-report', type=Path, help='Использовать только overflow из отчёта того же исходного PDF')
    render.add_argument('--include-appendix', action='store_true', help='Включить не вошедшие в макет переводы в PDF')
    render.add_argument('--local-reflow', action='store_true', help='Проверить локальные варианты набора без API')
    render.add_argument('--pages', default='all')
    render.add_argument('--url', default='')
    render.add_argument('--label', default='')
    table = sub.add_parser('table-proof', help='Локальный прототип: извлечь или заменить проверенные ячейки')
    table.add_argument('source', type=Path)
    table.add_argument('page', type=int)
    table.add_argument('--output', type=Path)
    table.add_argument('--translations', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'bot':
            _run_logged_bot()
        elif args.action == 'edition':
            _translate_edition(args.source, args.output, args.ask_model, from_plan=args.from_plan)
        elif args.action == 'table-proof':
            from .pdf import _open
            from .table_layout import cells_on, compose_table_proof
            if bool(args.output) != bool(args.translations):
                raise ValueError('Укажите --output и --translations вместе или не указывайте ни одного.')
            if args.output:
                data = json.loads(args.translations.read_text(encoding='utf-8-sig'))
                result = compose_table_proof(args.source,args.output,args.page,data)
            else:
                with _open(args.source) as doc:
                    if not 1 <= args.page <= len(doc):
                        raise ValueError('Страница вне PDF.')
                    page = doc[args.page-1]
                    result = [asdict(cell) for cell in cells_on(page)]
            print(json.dumps(result,ensure_ascii=True,indent=2))
        elif args.action == 'document-plan':
            from .document_plan import check_budget, collect
            from .scoped_translation import source_signature
            if args.output.exists() or args.output.is_symlink():
                raise ValueError('Файл отчёта уже существует. Выберите новое имя.')
            if args.output.suffix.lower() != '.json' or not args.output.parent.is_dir():
                raise ValueError('Выберите новый файл .json в существующей папке.')
            if args.image_pages and not args.ask_model:
                raise ValueError('--image-pages используется только вместе с --ask-model.')
            signature = source_signature(args.source)
            packet, images = collect(args.source, args.pages, args.image_pages)
            if source_signature(args.source) != signature:
                raise ValueError('Исходный PDF изменился при разборе.')
            report = {'schema': 'document-plan-v1', 'source_sha256': signature, 'inventory': packet}
            if args.ask_model:
                check_budget(packet)
                report['proposed_scope'], report['api'] = asyncio.run(
                    _run_api(lambda translator: translator.plan_document(packet, images=images)))
            with args.output.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
        elif args.action == 'translate-plan':
            from .scoped_translation import MAX_BATCHES, approved_scope, translation_batches
            if not 1 <= args.max_requests <= MAX_BATCHES:
                raise ValueError(f'--max-requests должен быть от 1 до {MAX_BATCHES}.')
            if args.ask_model:
                if not args.output or args.output.suffix.lower() != '.json' or not args.output.parent.is_dir():
                    raise ValueError('С --ask-model укажите --output: новый .json в существующей папке.')
                if args.output.exists() or args.output.is_symlink():
                    raise ValueError('Файл отчёта уже существует. Выберите новое имя.')
            elif args.output:
                raise ValueError('--output используется только вместе с --ask-model.')
            plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
            scope, blocks = approved_scope(args.source, plan)
            budget = {'counts': scope['counts'], 'fragments': len(blocks),
                      'source_chars': sum(len(block['source']) for block in blocks),
                      'planned_requests': len(translation_batches(blocks)), 'max_requests': args.max_requests,
                      'pages_needing_visual_review': scope['pages_needing_visual_review'],
                      'page_notes': scope['page_notes']}
            if not args.ask_model:
                print(json.dumps(budget, ensure_ascii=True, indent=2))
            else:
                if budget['planned_requests'] > args.max_requests:
                    raise ValueError(f'Нужно запросов: {budget["planned_requests"]}; лимит: {args.max_requests}.')
                translations, api = asyncio.run(_run_api(
                    lambda translator: translator.translate_scope(blocks, max_requests=args.max_requests)))
                report = {'schema': 'scoped-translation-draft-v1', 'source_sha256': plan['source_sha256'],
                          'budget': budget, 'translations': translations, 'api': api}
                with args.output.open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2)
        elif args.action == 'inspect':
            if args.source.resolve() == args.output.resolve():
                raise ValueError('Выберите отдельное имя для плана.')
            args.output.write_text(json.dumps([asdict(p) for p in inspect(args.source)], ensure_ascii=False, indent=2),encoding='utf-8')
        else:
            branding = Footer(args.url,args.label)
            plans = inspect(args.source,branding)
            plans, scope = select(plans,args.pages.replace('–','-'))
            if args.from_report:
                old = json.loads(args.from_report.read_text(encoding='utf-8-sig'))
                text = old.get('overflow') if isinstance(old,dict) else None
            else:
                text = json.loads(args.translations.read_text(encoding='utf-8-sig')) if args.translations else {}
            if not isinstance(text,dict) or not all(isinstance(v,str) for v in text.values()):
                raise ValueError('Ожидается JSON-объект с текстом по ID.')
            report = compose(args.source, args.output, plans, text, branding, scope, args.include_appendix,
                             local_reflow=args.local_reflow)
            print(json.dumps(asdict(report),ensure_ascii=True,indent=2))
    except (ValueError,OSError) as exc:
        parser.exit(2,f'Ошибка: {exc}\n')
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
