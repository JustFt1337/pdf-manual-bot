from html import escape

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup


def buttons(*actions):
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=text, callback_data="ui:" + action)
                for text, action in actions
            ]
        ]
    )


def menu():
    return buttons(("📄 Перевести PDF", "new"), ("Как это работает", "help"))


def keyboard(status):
    if status.outcome == "partial":
        return buttons(
            ("Продолжить перевод", "retry:" + status.job_id), ("Помощь", "help")
        )
    if status.outcome == "error":
        return buttons(("↻ Повторить", "retry:" + status.job_id), ("Помощь", "help"))
    if status.final:
        return menu()
    return buttons(("Мой прогресс", "status"), ("Помощь", "help"))


def render(status):
    title = escape(status.stage)
    name = escape(status.filename[:74])
    if status.final:
        return (
            "✅ " if status.outcome == "success" else "⚠️ "
        ) + f"<b>{title}</b>\n{name}\n{escape(status.detail)}"
    filled = status.percent // 10
    bar = "▰" * filled + "▱" * (10 - filled)
    detail = f"\n{escape(status.detail)}" if status.detail else ""
    return f"<b>{title}</b>\n{name}\n\n{bar}  <b>{status.percent}%</b>{detail}"
