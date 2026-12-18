import unittest

from manualbot.recovery import translation_issue


class TagWordingTests(unittest.TestCase):
    # Synthetic controller text: two compound tag names, repeated without quotes,
    # followed by a descriptive negation using quoted routing IDs.
    english = ('The “AUX ON” tag enables a route. The “AUX SOLO” tag enables monitoring. '
               'Choose “AUX A” or “AUX B” with the matching AUX A or AUX B button. '
               'The tags “AUX” that do not specify “A” or “B” match both buttons.')
    russian = ('Тег «AUX ON» включает маршрут. Тег «AUX SOLO» включает мониторинг. '
               'Выберите «AUX A» или «AUX B» соответствующей кнопкой AUX A или AUX B. '
               'Теги «AUX» без указания «A» или «B» соответствуют обеим кнопкам.')

    def test_scoped_absence_and_exact_tag_family(self):
        self.assertIsNone(translation_issue(self.english, self.russian))
        self.assertIsNone(translation_issue(self.english, self.russian.replace('«AUX ON»', 'AUX ON')))
        for before, after in (
            ('без указания', 'с указанием'),
            ('«A» или «B»', '«A» или «C»'),
            ('«AUX ON»', '«AUX OFF»'),
            ('«AUX SOLO»', '«AUX ON»'),
            ('AUX A или AUX B', 'AUX B или AUX A'),
            ('«AUX» без', '«AUX X» без'),
        ):
            with self.subTest(before=before):
                self.assertEqual(translation_issue(self.english, self.russian.replace(before, after)),
                                 "critical-wording")

    def test_descriptive_exception_does_not_cancel_an_instruction(self):
        for en, ru in (
            (self.english + ' Do not disconnect the cable.', self.russian + ' Отсоедините кабель.'),
            (self.english + ' You may not disconnect it.', self.russian + ' Отсоедините его.'),
            ('Do not specify “A” or “B”.', 'Теги «AUX» без указания «A» или «B».'),
            ('Never operate without a fuse.', 'Включайте без предохранителя.'),
        ):
            with self.subTest(en=en):
                self.assertEqual(translation_issue(en, ru), "critical-wording")

    def test_explicit_tag_clause_cannot_mask_an_altered_id_or_a_lost_warning(self):
        explicit = self.russian.replace(" без указания", ", которые не указывают", 1)
        self.assertIsNone(translation_issue(self.english, explicit))
        self.assertEqual(translation_issue(self.english, explicit.replace("«A» или «B»", "«C» или «D»")),
                         "critical-wording")
        src = self.english + " Do not remove the fuse."
        self.assertEqual(translation_issue(src, explicit + " Извлеките предохранитель."), "critical-wording")
        self.assertIsNone(translation_issue(src, explicit + " Не извлекайте предохранитель."))

class TelegramTagDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_descriptive_absence_reaches_the_delivered_pdf(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        import pymupdf as pdf
        from manualbot.auto_bot import deliver_auto
        from manualbot.progress import Progress

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root / "manual.pdf", root / "result.pdf"
            with pdf.open() as doc:
                page = doc.new_page(width=920, height=400)
                page.insert_text((32, 90), 'The tags "AUX" that do not specify "A" or "B" select both outputs.')
                doc.save(src)
            ru = 'Теги «AUX» без указания «A» или «B» выбирают оба выхода.'

            async def local(fn, *args):
                return fn(*args)

            message = SimpleNamespace(document=SimpleNamespace(file_name=src.name),
                                      answer_document=AsyncMock())
            progress = Progress(src.name, "tag-check")
            with (patch("manualbot.auto_bot.httpx.Client"),
                  patch("manualbot.archive_packets.ask", return_value=({"0": ru}, {})) as ask):
                retry = await deliver_auto(message, progress, local, src, out, root / "cache", "offline")
            self.assertFalse(retry)
            self.assertEqual(progress.outcome, "success")
            self.assertEqual(ask.call_count, 1)
            message.answer_document.assert_awaited_once()
            with pdf.open(out) as rendered:
                self.assertIn("без указания", rendered[0].get_text())
                self.assertNotIn("do not specify", rendered[0].get_text())
