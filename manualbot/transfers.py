"""On-demand bot-only Telegram file transport. aiogram remains the sole update consumer."""

import asyncio
import os
from pathlib import Path


class Transfers:
    def __init__(self, token):
        self.token = token
        self.api_id = os.getenv("TELEGRAM_API_ID", "").strip()
        self.api_hash = os.getenv("TELEGRAM_API_HASH", "").strip()
        if bool(self.api_id) != bool(self.api_hash) or (
            self.api_id and not self.api_id.isdecimal()
        ):
            raise ValueError("Проверьте TELEGRAM_API_ID и TELEGRAM_API_HASH.")
        self.enabled = bool(self.api_id)
        self.client = None
        self.lock = asyncio.Lock()

    async def open(self):
        async with self.lock:
            if self.client is None:
                from pyrogram import Client

                client = Client(
                    "file-transfer",
                    api_id=int(self.api_id),
                    api_hash=self.api_hash,
                    bot_token=self.token,
                    no_updates=True,
                    in_memory=True,
                )
                await asyncio.wait_for(client.start(), 90)
                self.client = client
            return self.client

    async def close(self):
        if self.client:
            await self.client.stop()

    async def download(self, file_id, destination, size, progress):
        client = await self.open()

        async def update(current, total):
            progress.set(
                min(9, 9 * current // size),
                "Получаю файл",
                f"{current / 1e6:.1f} из {size / 1e6:.1f} МБ",
            )

        path = await client.download_media(
            file_id, file_name=str(destination.resolve()), progress=update
        )
        if (
            not path
            or Path(path).resolve() != destination.resolve()
            or destination.stat().st_size != size
        ):
            raise OSError("Incomplete download")

    async def send(self, uid, output, name, caption, progress):
        client = await self.open()

        async def update(current, total):
            progress.set(min(99, 95 + 4 * current // max(1, total)), "Отправляю PDF")

        sent = await client.send_document(
            uid,
            str(output),
            file_name=name,
            caption=caption,
            force_document=True,
            progress=update,
        )
        if not sent:
            raise OSError("Incomplete upload")
