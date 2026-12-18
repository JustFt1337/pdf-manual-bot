import asyncio
from time import monotonic
import logging
import os
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from aiohttp import ClientError, ClientSession, TCPConnector
from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramNetworkError
from aiogram.filters import Command
from aiogram.filters.command import CommandObject
from aiogram.types import CallbackQuery, FSInputFile, LinkPreviewOptions, Message
from dotenv import load_dotenv

from .full_api import FullAPI, SourceFirstPaused, SourceFirstTransport, VisionProfile
from .full_edition import estimate_preflight, execute, prepare_source
from .scoped_translation import source_signature
from .telegram_ui import confirmation_keyboard, edition_confirmation, stage_metrics
from .progress import Progress
from .preferences import PreferenceStore, footer_command
from .settings import ApiSettings, Footer, LOCAL_EDITION_OUTPUT_BYTES, MAX_OUTPUT, MAX_SOURCE_BYTES, ROOT, TELEGRAM_CLOUD_DOWNLOAD_BYTES, bot_data_dir


class TelegramDownloadError(ValueError):
    """The source could not be downloaded after bounded retries."""


class HttpProxySession(AiohttpSession):
    def __init__(self, proxy_url):
        super().__init__()
        self.proxy_url = proxy_url

    async def create_session(self):
        if self._session is None or self._session.closed:
            self._session = ClientSession(proxy=self.proxy_url, connector=TCPConnector(**self._connector_init))
        return self._session


def copy_local_download(file_path, destination, expected_bytes, max_bytes=MAX_SOURCE_BYTES):
    """Copy the local Bot API file into the job while enforcing its announced size."""
    origin = Path(file_path)
    if not origin.is_absolute() or not 0 < expected_bytes <= max_bytes:
        raise ValueError('Некорректный локальный путь или размер PDF.')
    temporary = destination.with_suffix('.partial')
    try:
        with origin.open('rb') as source, temporary.open('wb') as target:
            remaining = expected_bytes
            while remaining:
                data = source.read(min(1024 * 1024, remaining))
                if not data:
                    raise ValueError('Скачанный PDF короче размера, объявленного Telegram.')
                target.write(data)
                remaining -= len(data)
            if source.read(1):
                raise ValueError('Скачанный PDF превышает размер, объявленный Telegram.')
        temporary.replace(destination)
    except OSError as exc:
        raise ValueError('Локальный файл Telegram недоступен на этом компьютере.') from exc
    finally:
        temporary.unlink(missing_ok=True)


def _local_telegram_api(base: str) -> TelegramAPIServer:
    try:
        url = urlsplit(base)
        if (url.scheme not in {'http', 'https'} or url.hostname not in {'localhost', '127.0.0.1', '::1'}
                or not url.port or url.username is not None or url.password is not None
                or url.path not in {'', '/'} or '?' in base or '#' in base
                or any(c.isspace() or not c.isprintable() or c == chr(92) for c in base)):
            raise ValueError
    except ValueError:
        raise ValueError('TELEGRAM_LOCAL_API_URL: укажите URL локального Bot API с явным портом.') from None
    return TelegramAPIServer.from_base(base, is_local=True)


def _create_bot(token: str, proxy_url: str, *, local_api=None) -> Bot:
    if local_api is not None:
        if proxy_url:
            raise ValueError('Нельзя одновременно настроить локальный Bot API и Telegram-прокси.')
        return Bot(token, session=AiohttpSession(api=local_api))
    if not proxy_url:
        return Bot(token)

    invalid_url = 'В TELEGRAM_PROXY_URL укажите URL прокси http, socks4 или socks5 с хостом и портом.'
    try:
        url = urlsplit(proxy_url)
        if (url.scheme not in {'http', 'socks4', 'socks5'} or not url.hostname
                or not url.port or url.path not in {'', '/'} or url.query or url.fragment
                or any(char.isspace() or not char.isprintable() or char == '\\' for char in proxy_url)):
            raise ValueError(invalid_url)
        session = HttpProxySession(proxy_url) if url.scheme == 'http' else AiohttpSession(proxy=proxy_url)
    except ValueError:
        raise ValueError(invalid_url) from None
    except RuntimeError as exc:
        if isinstance(exc.__cause__, ImportError):
            raise ValueError('Для TELEGRAM_PROXY_URL установите aiohttp-socks в среде бота.') from None
        raise ValueError('Не удалось настроить сессию с TELEGRAM_PROXY_URL.') from None
    return Bot(token, session=session)


async def _compose_with_layout(compose_pdf, translator, progress, *, compact_pdf=None):
    report = await compose_pdf(collect_layout=True, local_reflow=True)
    if compact_pdf is not None and report.overflow:
        report = await compact_pdf(report)
    if not report.overflow:
        return report

    async def attempt(**kwargs):
        try:
            return await compose_pdf(**kwargs)
        except (ValueError, RuntimeError):
            logging.getLogger('manualbot').info('optional layout pass rejected')
            return None

    regions = {}
    layout_plans = {}
    if report.region_requests:
        candidates = sorted(report.region_requests, key=lambda region: -len(region['unresolved']))
        progress.set(89, 'Уточняю вёрстку областей', f'Областей для проверки: {len(candidates)}.')
        regions = await translator.plan_regions(candidates)
        if regions:
            candidate = await attempt(region_plans=regions, collect_layout=True, local_reflow=True)
            if candidate and candidate.inline >= report.inline:
                report = candidate
            else:
                regions = {}

    requests = [item for item in report.layout_requests if item['id'] in report.overflow]
    if requests:
        progress.set(91, 'Уточняю вёрстку оставшихся блоков')
        layout_plans = await translator.plan_layout(requests)
        if layout_plans:
            progress.set(93, 'Проверяю варианты вёрстки')
            candidate = await attempt(region_plans=regions, layout_plans=layout_plans,
                                      collect_layout=bool(regions), local_reflow=True)
            if candidate and candidate.inline >= report.inline:
                report = candidate
            else:
                layout_plans = {}

    retry = [region for region in report.region_requests
             if region.get('validation_feedback')
             and not any(item['reason'] == 'missing_font_glyph' for item in region['validation_feedback'])
             and any(bid in report.overflow for bid in region['unresolved'])]
    if retry:
        progress.set(94, 'Исправляю отклонённую вёрстку')
        revised = await translator.plan_regions(retry[:2])
        if revised:
            regions |= revised
            candidate = await attempt(region_plans=regions, layout_plans=layout_plans, local_reflow=True)
            if candidate:
                report = candidate
    return report


def production_bot_token():
    return os.getenv('TELEGRAM_BOT_TOKEN', '').strip() or os.getenv('BOT_TOKEN', '').strip()


async def run():
    load_dotenv(ROOT / '.env')
    isolated_test = os.getenv('MANUALBOT_TEST_TELEGRAM', '').strip() == '1'
    production_token = production_bot_token()
    token = os.getenv('TELEGRAM_TEST_BOT_TOKEN', '').strip() if isolated_test else production_token
    data_override = os.getenv('MANUALBOT_DATA_DIR', '').strip()
    if isolated_test and (not token or token == production_token or not data_override):
        raise ValueError('Тестовому Telegram нужны отдельный TELEGRAM_TEST_BOT_TOKEN и MANUALBOT_DATA_DIR.')
    allowed = {int(t.strip()) for t in os.getenv('TELEGRAM_ALLOWED_IDS','').split(',') if t.strip()}
    if not token or not allowed:
        raise ValueError('Укажите токен (TELEGRAM_BOT_TOKEN или BOT_TOKEN) и TELEGRAM_ALLOWED_IDS.')
    automatic = not isolated_test and os.getenv('MANUALBOT_AUTO', '').strip() == '1'
    from .auto_budget import optional_limit
    max_pages = optional_limit('MANUALBOT_AUTO_MAX_PAGES') if automatic else None
    max_requests = optional_limit('MANUALBOT_AUTO_MAX_REQUESTS') if automatic else None
    api = None if automatic else ApiSettings.load()
    funpay_key = os.getenv('FUNPAY_API_KEY', '').strip()
    if automatic and not funpay_key:
        raise ValueError('Укажите FUNPAY_API_KEY.')
    sol_key = funpay_key or os.getenv('SOL_API_KEY', '').strip()
    opus_key = funpay_key or os.getenv('CLAUDE_OPUS_API_KEY', '').strip()
    data_dir = bot_data_dir(ROOT)
    work = data_dir / 'jobs'
    work.mkdir(parents=True, exist_ok=True)
    preferences = None

    def preference_store():
        nonlocal preferences
        if preferences is None:
            preferences = PreferenceStore(data_dir / 'preferences.sqlite3')
        return preferences

    dp = Dispatcher()
    local_base = os.getenv('TELEGRAM_LOCAL_API_URL', '').strip()
    local_api = _local_telegram_api(local_base) if local_base else None
    bot = _create_bot(token, os.getenv('TELEGRAM_PROXY_URL', '').strip(), local_api=local_api)
    download_limit = MAX_SOURCE_BYTES if local_api else min(MAX_SOURCE_BYTES, TELEGRAM_CLOUD_DOWNLOAD_BYTES)
    from .transfers import Transfers
    from .release_ui import menu
    transfer = Transfers(token) if automatic and not local_api else None
    large = bool(transfer and transfer.enabled)
    if automatic and (large or local_api):
        download_limit = int(os.getenv('MANUALBOT_MAX_MB', '250')) * 1_000_000
        if not 1_000_000 <= download_limit <= 2_000_000_000:
            raise ValueError('MANUALBOT_MAX_MB must be between 1 and 2000.')
    failed_jobs = {}
    # Only private chats of the local allowlist reach the handlers.
    dp.message.filter(F.chat.type == 'private', F.from_user.id.in_(allowed))
    decisions = {}
    jobs = set()
    pending = {}
    translation_slot = asyncio.Lock()
    v2_budget = os.getenv('MANUALBOT_V2_PACKAGE_UNITS', '').strip()
    v2_max_charge = os.getenv('MANUALBOT_V2_MAX_REQUEST_UNITS', '').strip()
    v2_transport = None
    if isolated_test:
        v2_transport = SourceFirstTransport(data_dir / 'funpay-provider-state.json', budget=None, maximum_charge=None)
    elif all(value.isascii() and value.isdecimal() and len(value) <= 12 for value in (v2_budget, v2_max_charge)):
        if 0 < int(v2_max_charge) <= int(v2_budget):
            v2_transport = SourceFirstTransport(data_dir / 'v2-package-budget.json',
                                                budget=int(v2_budget), maximum_charge=int(v2_max_charge))
    stopping = False
    pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'))
    loop = asyncio.get_running_loop()

    async def run_pdf(function, *args, **kwargs):
        future = loop.run_in_executor(pool, partial(function, *args, **kwargs))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Let the child process release its file handles before removing the job directory.
            await asyncio.gather(future, return_exceptions=True)
            raise

    @dp.message(Command('start', 'help'))
    async def start(m: Message):
        if automatic:
            page_limit = f', до {max_pages} стр.' if max_pages is not None else ''
            await m.answer('📖 <b>Перевод инструкций</b>\n\nОтправьте PDF на английском. Верну русский файл '
                           f'с исходной вёрсткой. До {download_limit // 1_000_000} МБ{page_limit}.\n\n'
                           'Перевод начинается сразу: текст и часть изображений сканов передаются '
                           'во внешний сервис AI FunPay. Запросы могут списывать средства с баланса.\n\n'
                           'Настроить подпись со ссылкой: /footer',
                           parse_mode='HTML',reply_markup=menu())
            return
        await m.answer('Пришлите PDF как документ (до 20 МБ). Бот проверит его на месте и попросит '
                       'один раз подтвердить обработку всего файла выбранным сервисом. После перевода '
                       'и визуальной сверки вы получите один русский PDF или причину остановки. '
                       'Настроить подпись со ссылкой: /footer')

    @dp.message(Command('footer'))
    async def set_footer(m: Message, command: CommandObject):
        try:
            footer = footer_command(preference_store(), m.from_user.id, command.args).active_footer
        except ValueError as exc:
            answer = str(exc)
        except sqlite3.Error as exc:
            logging.getLogger('manualbot').warning('footer preferences unavailable: %s', type(exc).__name__)
            answer = 'Не удалось прочитать или сохранить футер. Попробуйте позже.'
        else:
            answer = f'Футер: {footer.label} → {footer.url}' if footer.url else 'Футер выключен.'
            if not (command.args or '').strip():
                answer += ('\n\n/footer https://example.org Подпись — сохранить и включить\n'
                           '/footer saved — включить сохранённый\n'
                           '/footer example — включить пример\n'
                           '/footer off — выключить')
        await m.answer(answer, link_preview_options=LinkPreviewOptions(is_disabled=True))

    @dp.callback_query(F.data.startswith('pdf:'))
    async def approve(callback: CallbackQuery):
        uid = callback.from_user.id
        if (uid not in allowed or not isinstance(callback.message, Message)
                or callback.message.chat.type != 'private' or callback.message.chat.id != uid):
            await callback.answer('Заявка недоступна.', show_alert=True)
            return
        data = re.fullmatch(r'pdf:(edition|sol|opus|v2|close):([0-9a-f]{32})', callback.data or '')
        job = decisions.get(uid)
        if not data or job is None or data[2] != job[0] or job[1].done() or data[1] not in job[2]:
            await callback.answer('Кнопка уже использована или устарела.', show_alert=True)
            return
        job[1].set_result(data[1])  # No await between the ownership check and consuming the decision.
        await callback.answer('Перевод подтверждён' if data[1] != 'close' else 'Перевод отменён')

    @dp.callback_query(F.data.startswith('ui:'))
    async def navigate(callback: CallbackQuery):
        uid = callback.from_user.id
        if (not automatic or uid not in allowed or not isinstance(callback.message, Message)
                or callback.message.chat.type != 'private' or callback.message.chat.id != uid):
            await callback.answer('Недоступно')
            return
        action = callback.data[3:]
        if action == 'status':
            item = pending.get(uid)
            await callback.answer(f'{item.percent}% · {item.stage} {item.detail}'[:180] if item else 'Нет активного перевода')
            return
        if action.startswith('retry:'):
            saved = failed_jobs.get(uid)
            if not saved or saved[0] != action[6:] or uid in pending:
                await callback.answer('Отправьте файл ещё раз или дождитесь текущего перевода.')
                return
            # A full queue or a failed callback acknowledgement must not discard
            # this retry. Admission consumes it synchronously only if accepted.
            admitted = await receive(saved[1])
            await callback.answer('Повторяю' if admitted else 'Не удалось поставить в очередь')
            return
        await callback.answer()
        info = ('Прикрепите PDF как документ. Перевод начнётся автоматически. '
                'При сбоях повторю перевод пропущенных фрагментов автоматически. '
                'Текст и изображения страниц обрабатываются внешним сервисом.'
                if action == 'help' else 'Нажмите на скрепку и выберите «Файл» → PDF.')
        await callback.message.answer(info + f' До {download_limit // 1_000_000} МБ.', reply_markup=menu())

    @dp.message(F.document)
    async def receive(m: Message):
        if stopping:
            return
        d = m.document
        if not (d.mime_type == 'application/pdf' or (d.file_name or '').lower().endswith('.pdf')):
            await m.answer('Нужен PDF-файл.')
            return
        if not isinstance(d.file_size, int) or not 0 < d.file_size <= download_limit:
            if automatic:
                await m.answer(f'Пришлите PDF до {download_limit // 1_000_000} МБ.', reply_markup=menu())
                return
            reason = 'внутренний лимит' if local_api else 'лимит скачивания через облачный Telegram Bot API'
            await m.answer(f'Укажите PDF с известным размером до {download_limit // 1_000_000} МБ ({reason}).')
            return
        uid = m.from_user.id
        if uid in pending:
            current = pending[uid]
            if automatic:
                await m.answer(current.render(),parse_mode='HTML',**current.markup())
                return
            await m.answer(f'Файл уже принят. Задача {current.job_id}\n{current.stage}\n{current.detail}')
            return
        if len(pending) >= 3:
            await m.answer('Все места в очереди заняты. Попробуйте позже.')
            return
        try:
            footer = preference_store().get(uid).active_footer
        except (sqlite3.Error, ValueError) as exc:
            logging.getLogger('manualbot').warning('footer preferences unavailable: %s', type(exc).__name__)
            footer = Footer()
        progress = Progress(d.file_name or 'Инструкция.pdf', uuid4().hex[:8])
        progress.simple = automatic
        if automatic:
            progress.set(0,'Получаю файл')
        else:
            progress.set(0, 'Скачиваю PDF из Telegram', 'Пока ничего не отправляю в API.')
        failed_jobs.pop(uid, None)
        pending[uid] = progress
        task = asyncio.create_task(run_job(m, progress, footer))
        jobs.add(task)
        task.add_done_callback(jobs.discard)
        return True

    async def send_status(m, progress):
        try:
            try:
                return await asyncio.wait_for(m.answer(progress.render(), parse_mode='HTML', **progress.markup()), timeout=8)
            except TelegramBadRequest:
                progress.premium_icons = False
                return await asyncio.wait_for(m.answer(progress.render(), parse_mode='HTML', **progress.markup()), timeout=8)
        except (TelegramAPIError, TimeoutError) as exc:
            logging.getLogger('manualbot').warning('job=%s could not send status: %s',
                                                   progress.job_id, type(exc).__name__)
            return None

    async def publish_job(m, progress, confirmation_status):
        status = await send_status(m, progress)
        if status is None:
            status = await confirmation_status
            if status is None:
                if automatic:
                    status = await send_status(m, progress)
                if status is None:
                    return False
        return await progress.publish(status) is not False

    async def download_meter(destination, total, progress):
        while True:
            await asyncio.sleep(1)
            try:
                current = destination.stat().st_size
            except OSError:
                continue
            if current:
                progress.set(min(9, 9*current//total), 'Получаю файл', f'{current/1e6:.1f} из {total/1e6:.1f} МБ')

    async def download_to(file_id, destination, progress, *, expected_bytes):
        for attempt, delay in enumerate((0, 2, 5)):
            if delay:
                progress.set(progress.percent, 'Получаю файл', f'Повтор {attempt} из 2 через {delay} с.')
                await asyncio.sleep(delay)
            phase = 'getFile'
            try:
                if large and expected_bytes > TELEGRAM_CLOUD_DOWNLOAD_BYTES:
                    await asyncio.wait_for(transfer.download(file_id,destination,expected_bytes,progress),timeout=1800)
                    return
                file = await asyncio.wait_for(bot.get_file(file_id), timeout=45)
                if not file.file_path or getattr(file, 'file_size', expected_bytes) not in (None, expected_bytes):
                    raise OSError('Incomplete or inconsistent Telegram file receipt')
                phase = 'download'
                if local_api:
                    copy = asyncio.create_task(asyncio.to_thread(
                        copy_local_download, file.file_path, destination, expected_bytes, download_limit))
                    try:
                        await asyncio.shield(copy)
                    except asyncio.CancelledError:
                        # Keep the job directory alive until the copying thread closes it.
                        await asyncio.gather(copy, return_exceptions=True)
                        raise
                else:
                    await asyncio.wait_for(bot.download_file(file.file_path, destination=destination, timeout=120), timeout=125)
                    if destination.stat().st_size != expected_bytes:
                        raise OSError('Incomplete Telegram download')
                return
            except (TelegramNetworkError, ClientError, TimeoutError, OSError) as exc:
                destination.unlink(missing_ok=True)
                logging.getLogger('manualbot').warning('job=%s telegram %s attempt=%s error=%s',
                    progress.job_id, phase, attempt + 1, type(exc).__name__)
            except TelegramAPIError:
                if attempt==2:break
                destination.unlink(missing_ok=True)
        raise TelegramDownloadError('Telegram не завершил скачивание PDF. Можно отправить файл ещё раз.')

    async def confirm(m, choices, body):
        uid = m.from_user.id
        job_id, decision = uuid4().hex, loop.create_future()
        decisions[uid] = (job_id, decision, {*choices, 'close'})
        card = None
        try:
            try:
                card = await asyncio.wait_for(
                    m.answer(body, reply_markup=confirmation_keyboard(job_id, choices)), timeout=15)
            except (TelegramAPIError, TimeoutError):
                raise ValueError('Telegram не доставил карточку подтверждения. Можно отправить файл ещё раз.') from None
            try:
                return await asyncio.wait_for(decision, timeout=300), card
            except TimeoutError:
                return 'close', card
        finally:
            decisions.pop(uid, None)
            if card is not None:
                try:
                    await asyncio.wait_for(card.edit_reply_markup(reply_markup=None), timeout=3)
                except (TelegramAPIError, TimeoutError):
                    pass

    async def process(m, progress, confirmation_status, footer):
        with TemporaryDirectory(dir=work) as directory:
            directory = Path(directory)
            source, output = directory / 'input.pdf', directory / 'edition.pdf'
            watch = asyncio.create_task(download_meter(source, m.document.file_size, progress)) if automatic and not large else None
            try:
                await download_to(m.document.file_id, source, progress, expected_bytes=m.document.file_size)
            finally:
                if watch:
                    watch.cancel()
                    await asyncio.gather(watch, return_exceptions=True)
            if source.stat().st_size != m.document.file_size:
                raise ValueError('Размер скачанного PDF не совпадает с данными Telegram.')
            if automatic:
                from .auto_bot import deliver_auto
                confirmation_status.set_result(None)
                progress.set(10, 'В очереди')
                async with translation_slot:
                    retryable = await deliver_auto(m, progress, run_pdf, source, output,
                                       data_dir / 'auto-telegram' / str(m.from_user.id), funpay_key,
                                       2_000_000_000 if local_api or large else MAX_OUTPUT, transfer if large else None,
                                       max_pages=max_pages, max_requests=max_requests, footer=footer)
                    if retryable:
                        failed_jobs[m.from_user.id] = (progress.job_id, m)
                    else:
                        failed_jobs.pop(m.from_user.id, None)
                return
            signature = await run_pdf(source_signature, source)
            progress.set(4, 'Локальная проверка всех страниц и шрифтов')
            inventory, image_bytes = await run_pdf(prepare_source, source, directory)
            parent = data_dir / 'full-editions' / str(m.from_user.id) / signature
            providers = [('edition', 'Перевести весь PDF', lambda: VisionProfile.load(api), api.key, '_RU.pdf')]
            if sol_key:
                providers.append(('sol', '🧪 Эксперимент: gpt-6-2-sol', VisionProfile.experimental_sol,
                                  sol_key, '_RU_SOL.pdf'))
            if opus_key:
                providers.append(('opus', '🧪 Эксперимент: claude-opus-5-5', VisionProfile.experimental_opus,
                                  opus_key, '_RU_OPUS.pdf'))
            v2_profiles = VisionProfile.experimental_v2(sol_visual=isolated_test) if (
                funpay_key and os.getenv('MANUALBOT_EXPERIMENTAL_V2', '').strip() == '1') else {}
            if v2_profiles:
                label = 'Source-first (бета)' if isolated_test else '🧪 Эксперимент: ТЗ v2'
                providers.append(('v2', label, lambda: v2_profiles['vision'],
                                  funpay_key, '_RU_V2.pdf'))
            choices, routes, cards, unavailable = {}, {}, [], []
            for action, label, get_profile, key, suffix in providers:
                try:
                    profile = get_profile()
                    size = estimate_preflight(inventory, image_bytes, profile, source_first=action == 'v2')
                except ValueError as exc:
                    unavailable.append(f'{label}: {exc}')
                    continue
                # Same route, but separate responses and budget for each deployment.
                cache_profile = v2_profiles.get('vision_legacy', profile) if action == 'v2' else profile
                store = cache_profile.checkpoint_directory(parent if action == 'edition' else parent / f'experimental-{action}')
                meter = FullAPI(profile, key, http, store, role_profiles=v2_profiles if action == 'v2' else None,
                                source_first=action == 'v2', transport=v2_transport if action == 'v2' else None,
                                on_retry=lambda detail: progress.set(progress.percent, progress.stage, detail))
                if local_api and action == 'v2':
                    meter.output_limit = LOCAL_EDITION_OUTPUT_BYTES
                choices[action] = label
                routes[action] = (meter, size, suffix)
                cards.append(edition_confirmation(profile, size, meter.ledger,
                                                  package_limit_required=not isolated_test))
            if not choices:
                raise ValueError(chr(10).join(unavailable))
            progress.set(8, 'Жду подтверждения', 'Обработка всего файла, включая изображения страниц.')
            selected, card = await confirm(m, choices, (chr(10)*2).join(cards + unavailable))
            if selected == 'close':
                progress.set(100, 'Перевод не запущен', 'Файл не отправлялся в API.', outcome='success')
                confirmation_status.set_result(card)
                return
            meter, size, suffix = routes[selected]
            progress.set(10, 'В очереди', f'Выбран {meter.profile.service_name}. Жду обработчик.')
            confirmation_status.set_result(card)

            def stage(number, title, detail):
                progress.set((14, 42, 57, 75, 86)[number - 1], f'{number}/5 · {title}', detail)

            async with translation_slot:
                started = monotonic()
                try:
                    result = await execute(meter, source, output, directory, inventory, run_pdf, stage)
                finally:
                    progress.counts = stage_metrics(meter.stats)
            stem = re.sub(r'[^\w .-]', '_', Path(m.document.file_name or 'manual.pdf').stem)[:87].strip(' .') or 'manual'
            progress.set(97, 'Отправляю проверенный PDF')
            detail = (f'Учтено страниц: {size["pages"]} · переведено фрагментов: {result["fragments"]} · '
                      f'подтверждённых дублей исключено: {result["duplicates"]} · '
                      f'некритических замечаний: {result["notes"]}.')
            if footer.url:
                from .footer_pdf import apply_footer

                stamped = await run_pdf(apply_footer, output, footer, getattr(meter, 'output_limit', MAX_OUTPUT))
                detail += '\n' + stamped.note
            caption = 'Русское издание'
            if selected != 'edition':
                caption += f' · эксперимент {meter.profile.model}'
            await m.answer_document(FSInputFile(output, filename=stem + suffix), caption=caption + chr(10) + detail)
            progress.set(100, 'Русское издание готово', detail + f' Обработка: {monotonic() - started:.1f} с.',
                         outcome='success')

    async def run_job(m, progress, footer):
        confirmation_status = loop.create_future()
        publisher = asyncio.create_task(publish_job(m, progress, confirmation_status))
        uid = m.from_user.id
        try:
            await process(m, progress, confirmation_status, footer)
        except Exception as exc:
            text = (str(exc)[:500] if isinstance(exc, ValueError) else
                    'Сбой обработки или отправки. Проверенный PDF не выдан.')
            outcome = 'error'
            if automatic:
                from .auto_bot import UploadRejected
                if isinstance(exc, UploadRejected) or (
                        isinstance(exc, ValueError) and str(exc).startswith('Изменились ссылки')):
                    outcome, text = 'invalid', str(exc)
                else:
                    failed_jobs[uid] = (progress.job_id, m)
                    if isinstance(exc, TelegramDownloadError):
                        text = str(exc)
                    elif isinstance(exc, ValueError) and str(exc).startswith(
                            ('Получившийся', 'Не удалось разместить', 'Повреждён текст документа')):
                        text = str(exc)
                    else:
                        text = 'Попробуйте ещё раз. Уже обработанные страницы не придётся переводить заново.'
            failed = progress.stage
            title = 'Обработка приостановлена' if isinstance(exc, SourceFirstPaused) else 'Не удалось завершить'
            progress.set(progress.percent, title, text if automatic else f'{failed}: {text}', outcome=outcome)
            logging.getLogger('manualbot').warning('job=%s failed stage=%s error=%s',
                                                   progress.job_id, failed, type(exc).__name__)
        finally:
            pending.pop(uid, None)
            if not confirmation_status.done():
                confirmation_status.set_result(None)
            try:
                if progress.final:
                    try:
                        published = await asyncio.wait_for(publisher, timeout=12)
                    except TimeoutError:
                        published = False
                    if not published:
                        await send_status(m, progress)
            except (TelegramAPIError, TimeoutError):
                pass
            finally:
                publisher.cancel()
                await asyncio.gather(publisher, return_exceptions=True)

    async with httpx.AsyncClient(timeout=httpx.Timeout(90,connect=15),follow_redirects=False) as http:
        try:
            await dp.start_polling(bot, close_bot_session=False)
        except TelegramAPIError as exc:
            message = f'Сбой запуска Telegram polling ({type(exc).__name__}).'
            logging.getLogger('manualbot').error(message)
            raise ValueError(message) from None
        finally:
            stopping = True
            active = tuple(jobs)
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            pool.shutdown(wait=True,cancel_futures=True)
            try:
                await bot.session.close()
            finally:
                if transfer:
                    await transfer.close()
