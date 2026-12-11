"""Completeness checks and labels for delivered PDF previews."""
from collections import Counter
from dataclasses import dataclass

from .types import Report


@dataclass(frozen=True)
class PublicationFailure(Exception):
    reason: str

    def __str__(self):
        return self.reason


def require_finished(report: Report, selected_blocks: int) -> None:
    """Raise when a PDF cannot be described as a finished in-place translation."""
    failures = []
    if report.inline != selected_blocks:
        failures.append(f'в исходной вёрстке размещено {report.inline} из {selected_blocks} блоков')
    if report.missing_blocks:
        failures.append(f'без подтверждённого перевода осталось блоков: {report.missing_blocks}')
    if report.appendix:
        failures.append(f'переведено, но не размещено в макете: {report.appendix}')
    if report.supplement_pages:
        failures.append(f'добавлено страниц приложения: {report.supplement_pages}')
    uncertain = [issue for issue in report.issues
                 if issue.block or issue.level in ('review', 'scope')]
    details = []
    if uncertain:
        for issue in (next((item for item in uncertain if item.level == 'review'), None),
                      next((item for item in uncertain if item.block in report.overflow), None)):
            if issue and issue not in details:
                details.append(issue)
        if not details:
            details.append(uncertain[0])
    if failures or details:
        headline = 'Готовый PDF не сформирован'
        if failures:
            headline += ': ' + '; '.join(failures)
        messages = [headline]
        layout_pages = sorted(Counter(issue.page for issue in report.issues if issue.block in report.overflow).items())
        if len(layout_pages) > 1:
            pages = ', '.join(f'{page} ({count})' for page, count in layout_pages[:8])
            if len(layout_pages) > 8:
                pages += f', ещё страниц: {len(layout_pages)-8}'
            messages.append(f'Неразмещённые блоки по страницам: {pages}')
        messages.extend(f'Стр. {issue.page}: {issue.reason}' for issue in details)
        raise PublicationFailure('. '.join(messages) + '.')


def preview_details(report: Report, selected_blocks: int) -> list[str]:
    details = [f'В исходной вёрстке: {report.inline} из {selected_blocks} блоков.']
    if report.supplement_locations:
        details.append(f'Подтверждённый перевод в приложении: {len(report.supplement_locations)} блоков.')
    remaining = len(report.overflow.keys() - report.supplement_locations.keys())
    if remaining:
        details.append(f'Перевод не удалось разместить: {remaining} блоков.')
    if report.missing_blocks:
        details.append(f'Без подтверждённого перевода: {report.missing_blocks} блоков. Читайте оригинал.')
    pages = sorted({issue.page for issue in report.issues
                    if issue.page > 0 and (issue.block or issue.level in ('review', 'scope'))})
    if pages:
        page_numbers = ', '.join(map(str, pages[:12]))
        if len(pages) > 12:
            page_numbers += f' и ещё {len(pages)-12}'
        details.append(f'Страницы с замечаниями: {page_numbers}.')
    first_review = next((issue for issue in report.issues if issue.level == 'review'), None)
    if first_review:
        details.append(f'Стр. {first_review.page}: {first_review.reason.rstrip(".")}.')
    return details
