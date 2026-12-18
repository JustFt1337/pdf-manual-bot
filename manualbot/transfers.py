"""On-demand bot-only Telegram file transport. aiogram remains the sole update consumer."""

import asyncio
import os
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SizedMedia:
    # Kurigram's downloadable protocol recognizes a file_id and uses the
    # advertised size to bound chunk fetching and report accurate progress.
    file_id: str
    file_size: int


class Transfers:
    def __init__(self, token):
        self.token = token
        self.api_id = os.getenv("TELEGRAM_API_ID", "").strip()
        self.api_hash = os.getenv("TELEGRAM_API_HASH", "").strip()
        if bool(self.api_id) != bool(self.api_hash) or (
            self.api_id and not (
                self.api_id.isascii() and self.api_id.isdecimal() and len(self.api_id) <= 10
                and 0 < int(self.api_id) <= 2_147_483_647
            )
        ):
            raise ValueError("Проверьте TELEGRAM_API_ID и TELEGRAM_API_HASH.")
        self.enabled = bool(self.api_id)
        self.client = None
        self.lock = asyncio.Lock()

    async def open(self):
        async with self.lock:
            if self.client is None:
                if not self.enabled:
                    raise ValueError("Прямая передача Telegram не настроена.")
                from pyrogram import Client

                client = Client(
                    "file-transfer",
                    api_id=int(self.api_id),
                    api_hash=self.api_hash,
                    bot_token=self.token,
                    no_updates=True,
                    in_memory=True,
                )
                try:
                    await asyncio.wait_for(client.start(), 90)
                except (Exception, asyncio.CancelledError):
                    # A cancelled start can leave an authorized connection before
                    # Kurigram marks it initialized. Don't leak or reuse it.
                    with suppress(Exception):
                        if client.is_initialized:
                            await asyncio.wait_for(client.stop(), 10)
                        elif client.is_connected:
                            await asyncio.wait_for(client.disconnect(), 10)
                        else:
                            await asyncio.wait_for(client.storage.close(), 10)
                    raise
                self.client = client
            return self.client

    async def close(self):
        async with self.lock:
            client, self.client = self.client, None
            if client is not None:
                await asyncio.wait_for(client.stop(), 15)

    async def download(self, file_id, destination, size, progress):
        if size <= 0:
            raise OSError("Invalid Telegram file size")
        client = await self.open()

        async def update(current, total):
            progress.set(
                min(9, 9 * current // size),
                "Получаю файл",
                f"{current / 1e6:.1f} из {size / 1e6:.1f} МБ",
            )

        path = await client.download_media(
            SizedMedia(file_id, size), file_name=str(destination.resolve()), progress=update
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

        # Do not automatically retry an uncertain upload: it could duplicate
        # a PDF Telegram delivered before the client lost the acknowledgement.
        sent = await asyncio.wait_for(
            client.send_document(
                uid, str(output), file_name=name, caption=caption,
                force_document=True, progress=update,
            ), timeout=1800,
        )
        if not sent:
            raise OSError("Incomplete upload")
