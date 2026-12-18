import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from manualbot.archive import write
from manualbot.auto_bot import translate_upload
from manualbot.auto_budget import RequestLimitReached


class EditorStageTests(unittest.TestCase):
    def test_partial_progress_is_published_before_editor_runs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "0001.json"
            write(page, {"source": {"0": "Keep", "1": "Text"}, "ru": {"0": "Оставить"},
                         "done": False, "scan": False})
            events = []

            def read_card(*_, **__):
                events.append(json.loads((root / "progress.json").read_text(encoding="utf8")))

            with (
                patch("manualbot.auto_bot._translation_client", return_value=(MagicMock(), None)),
                patch("manualbot.archive_packets.ask", return_value=({}, {})),
                patch("manualbot.recovery.review", side_effect=read_card),
                patch("manualbot.auto_bot.segments", side_effect=read_card),
            ):
                self.assertEqual(translate_upload(root / "manual.pdf", root, [page], "unused").reason, "")
            self.assertEqual(events[0], [67, "Сверяю перевод", "Принято фрагментов · 1 из 2"])
            self.assertGreater(events[1][0], events[0][0])

    def test_request_limit_does_not_claim_review(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "0001.json"
            write(page, {"source": {"0": "Text"}, "ru": {}, "done": False, "scan": False})
            with (
                patch("manualbot.auto_bot._translation_client", return_value=(MagicMock(), None)),
                patch("manualbot.archive_packets.ask", side_effect=RequestLimitReached),
                patch("manualbot.recovery.review", side_effect=AssertionError("unexpected review")),
                patch("manualbot.auto_bot.segments", side_effect=AssertionError("unexpected scan stage")),
            ):
                result = translate_upload(root / "manual.pdf", root, [page], "unused")
            self.assertEqual(result.reason, "request-limit")
            card = json.loads((root / "progress.json").read_text(encoding="utf8"))
            self.assertEqual(card[1], "Перевожу текст")
