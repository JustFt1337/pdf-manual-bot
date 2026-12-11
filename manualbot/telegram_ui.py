"""Compact Telegram formatting and job-bound keyboard callbacks."""
from html import escape

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

# UnigramIcons by @SOUICdsgn.
ICONS = {
    'file': ('5873153278023307367', '📄'),
    'confirm': ('5870633910337015697', '✅'),
    'cancel': ('5870657884844462243', '❌'),
    'wait': ('5870729937215819584', '⏰️'),
    'error': ('5870931487146119264', '❗️'),
}


def icon(name, premium):
    emoji_id, fallback = ICONS[name]
    return f'<tg-emoji emoji-id="{emoji_id}">{fallback}</tg-emoji>' if premium else fallback


def legacy_keyboard(job_id):
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text='Перевести', callback_data=f'pdf:accept:{job_id}')],
        [InlineKeyboardButton(text='Отмена', callback_data=f'pdf:reject:{job_id}')],
    ])


def confirmation_keyboard(job_id, choices):
    return InlineKeyboardMarkup(inline_keyboard=[
        *([InlineKeyboardButton(text=label, callback_data=f'pdf:{action}:{job_id}')]
          for action, label in choices.items()),
        [InlineKeyboardButton(text='Отмена', callback_data=f'pdf:close:{job_id}')],
    ])


def stage_metrics(stats):
    lines = []
    for stage, row in stats.items():
        requests = row['requests']
        api_elapsed = row['elapsed_seconds']
        elapsed = row.get('wall_seconds', api_elapsed)
        parts = [stage, f'{elapsed:.2f} с всего']
        if requests:
            http_time = f' за {api_elapsed:.2f} с' if 'wall_seconds' in row else ''
            parts.append(f'API: {requests} попыток{http_time}')
            if 'usage_responses' in row:
                if row['usage_responses']:
                    tokens = f'токены API: {row["prompt_tokens"]} вх. / {row["completion_tokens"]} вых.'
                    if row['usage_responses'] < requests:
                        tokens += f' (данные по {row["usage_responses"]}/{requests})'
                    parts.append(tokens)
                else:
                    parts.append('шлюз не сообщил расход токенов')
            if 'reasoning_tokens' in row:
                parts.append(f'рассуждение: {row["reasoning_tokens"]}')
            if row.get('visual_requests'):
                parts.append(f'API с изображениями: {row["visual_requests"]}')
        else:
            parts.append('без запросов к API')
        if row.get('cached'):
            cache = f'локальный кэш: {row["cached"]}'
            if row.get('cached_visual'):
                cache += f' (с изображениями: {row["cached_visual"]})'
            parts.append(cache)
        if row.get('network_retries'):
            parts.append(f'повторы связи: {row["network_retries"]}')
            if row.get('vision_fallbacks'):
                parts.append(f'переключения визуальной модели: {row["vision_fallbacks"]}')
        lines.append(' · '.join(parts))
    return '\n'.join(lines)


def edition_confirmation(profile, size, ledger, *, package_limit_required=True):
    from .full_api import MAX_REQUESTS, MAX_TOKENS

    if 'analysis_input' not in size:
        return '\n'.join([
            f'Обработать PDF ({size["pages"]} стр.) в режиме Source-first?',
            'Текст и макет извлекаются локально. В API уходят спорные области, '
            'текст для перевода и материалы для итоговой сверки.',
            f'Исходный текст: {size["chars"]:,} симв. Подтверждённые фрагменты берутся из кэша.',
            *(['Сетевые запросы возможны только при настроенном лимите в единицах пакета.']
              if package_limit_required else []),
        ])
    return '\n'.join([
        f'Обработать весь PDF ({size["pages"]} стр.) через {profile.service_name}?',
        f'Модель: {profile.model} · {profile.base_url}/chat/completions',
        'В API уйдут текст и изображения всех страниц, затем материалы для перевода и визуальной сверки.',
        f'Исходный текст: {size["chars"]:,} симв. · изображения: {size["image_bytes"] / 1_000_000:.1f} МБ в запросах анализа.',
        f'Первичный анализ без учёта кэша: до {size["pages"]} запросов и '
        f'{size["analysis_input"]:,} входных токенов по оценке.',
        f'Потолок задачи с учётом уточнений, исправлений и сетевых повторов: {MAX_REQUESTS} запросов / {MAX_TOKENS:,} токенов (вход + выход).',
        f'Остаток лимита: {max(0, MAX_REQUESTS - ledger["requests"])} запросов / '
        f'{max(0, MAX_TOKENS - ledger["reserved"]):,} резервируемых токенов. Готовые пакеты берутся из кэша.',
    ])
