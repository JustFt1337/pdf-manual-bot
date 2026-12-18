"""Telegram job status: one message, concrete milestones, no secrets."""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from html import escape

from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from .telegram_ui import icon

log = logging.getLogger('manualbot')
STAGE_LABELS = {'scope': 'разбор', 'translate': 'перевод', 'review': 'проверка', 'repair': 'исправления', 'layout': 'вёрстка'}


@dataclass
class Progress:
    filename: str
    job_id: str
    percent: int = 0
    stage: str = 'В очереди'
    detail: str = 'Жду свободного обработчика.'
    api_detail: str = ''
    counts: str = ''
    start: float = field(default_factory=time.monotonic)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    final: bool = False
    outcome: str = ''
    stats: dict = field(default_factory=dict)
    premium_icons: bool = True
    simple: bool = False

    def set(self, percent, stage, detail='', *, outcome=''):
        self.percent = max(self.percent, percent)
        self.stage, self.detail, self.api_detail = stage, detail, ''
        self.final = bool(outcome)
        self.outcome = outcome
        log.info('job=%s progress=%s stage=%s %s',self.job_id,self.percent,self.stage,self.counts)
        self.changed.set()

    def api_event(self, event, **data):
        for key in ('request','prompt_tokens','completion_tokens','usage_known','http','elapsed',
                    'cache_hits','reasoning_tokens','requests_by_stage'):
            if key in data:
                self.stats[key] = data[key]
        n = data.get('request', 0)
        if event == 'request':
            self.api_detail = f'Запрос №{n}: жду ответа API.'
        elif event == 'response':
            self.api_detail = f'Запрос №{n}: HTTP {data["http"]} · {data["elapsed"]:.1f} с.'
        elif event == 'retry':
            self.api_detail = f'{data["reason"]}. Повтор через {data["wait"]:.0f} с.'
        elif event == 'cache':
            self.api_detail = 'Пакет взят из локального кэша.'
        elif event == 'split':
            self.api_detail = 'Некорректный ответ: делю пакет на меньшие.'
        log.info('job=%s api=%s %s',self.job_id,event,data)
        self.changed.set()

    def markup(self):
        if not self.simple:
            return {}
        from .release_ui import keyboard
        return {'reply_markup': keyboard(self)}

    def render(self):
        if self.simple:
            from .release_ui import render
            return render(self)
        filled = self.percent // 10
        elapsed = int(time.monotonic()-self.start)
        used = f'{elapsed//60} мин {elapsed%60:02d} с' if elapsed >= 60 else f'{elapsed} с'
        state = {'success': 'confirm', 'preview': 'file', 'error': 'error'}.get(self.outcome, 'wait')
        body = [f'{icon(state, self.premium_icons)} <b>{escape(self.stage)}</b>',
                f'<blockquote>{escape(self.filename[:110])}</blockquote>']
        if not self.final:
            body.append(f'<code>{"█"*filled}{"░"*(10-filled)}</code>  <b>{self.percent}%</b>')
        if self.counts:
            body.append(escape(self.counts))
        for line in (self.detail,self.api_detail):
            if line:
                body.append(escape(line))
        details = []
        if self.stats.get('request'):
            stats = f'API: {self.stats["request"]} зап.'
            if self.stats.get('usage_known'):
                stats += f' · токены: {self.stats["prompt_tokens"]} вх. / {self.stats["completion_tokens"]} вых.'
            if 'reasoning_tokens' in self.stats:
                stats += f' (из них рассуждения: {self.stats["reasoning_tokens"]})'
            details.append(stats)
            stages = self.stats.get('requests_by_stage', {})
            if stages:
                details.append(' · '.join(f'{label} {stages.get(stage, 0)}' for stage, label in STAGE_LABELS.items()))
        if self.stats.get('cache_hits'):
            details.append(f'Из кэша: {self.stats["cache_hits"]} пак.')
        if details:
            body.append('<blockquote expandable>' + escape('\n'.join(details)) + '</blockquote>')
        body += ['',f'<i>{used} · задача {escape(self.job_id)}</i>']
        return '\n'.join(body)

    async def publish(self, message):
        last_text = ''
        last_at = time.monotonic()
        retry_at = last_at
        while True:
            self.changed.clear()
            delay = max(0, last_at+(1.5 if self.simple else 2)-time.monotonic(), retry_at-time.monotonic())
            if delay:
                await asyncio.sleep(delay)
            text = self.render()
            done = self.final
            delivered = True
            try:
                if text != last_text:
                    await asyncio.wait_for(message.edit_text(text, parse_mode='HTML', **self.markup()), timeout=8)
                    last_text = text
                    last_at = time.monotonic()
            except TelegramRetryAfter as e:
                retry_at = time.monotonic()+max(2,e.retry_after)
                continue
            except (TelegramAPIError, TimeoutError) as e:
                # A deleted status message or network error must not stop the translation.
                log.warning('job=%s status edit failed: %s',self.job_id,type(e).__name__)
                last_at = time.monotonic()
                delivered = False
            if done:
                return delivered
            try:
                await asyncio.wait_for(self.changed.wait(),timeout=12)
            except TimeoutError:
                pass
