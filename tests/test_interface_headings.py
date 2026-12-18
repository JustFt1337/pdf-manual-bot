import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from manualbot.archive import write
from manualbot.archive_review import suspect
from manualbot.auto_bot import translate_upload
from manualbot.auto_layout import translations
from manualbot.recovery import translation_issue


class InterfaceHeadingTests(unittest.TestCase):
    heading = "Ethernet / AES50 / Control / StageConnect / AES/EBU"

    def test_exact_heading_and_toc_do_not_retry_or_redraw(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "0001.json"
            source = {"0": self.heading, "1": self.heading + "  ...  "}
            write(page, {"source": source, "ru": {}, "done": False, "scan": False})
            with (
                patch("manualbot.auto_bot._translation_client", return_value=(MagicMock(), None)),
                patch("manualbot.archive_packets.ask", side_effect=lambda _, __, body, ___: (json.loads(body), {})) as ask,
                patch("manualbot.archive_review.ask", side_effect=AssertionError("unexpected review")),
                patch("manualbot.auto_bot.segments"),
            ):
                result = translate_upload(root / "manual.pdf", root, [page], "unused")
            self.assertEqual(result.reason, "")
            ask.assert_called_once()
            row = json.loads(page.read_text(encoding="utf8"))
            self.assertTrue(row["done"])
            self.assertEqual(row["ru"], {k: v.strip() for k, v in source.items()})
            self.assertFalse(row.get("translation_checks"))
            self.assertEqual(translations(row), {})

    def test_label_changes_and_prose_are_not_exempt(self):
        label = self.heading
        for src, target in (
            (label, label.replace("Ethernet", "MIDI")),
            (label, label.replace("Ethernet", "Сеть")),
            (label, label.replace(" / AES/EBU", "")),
            (label, label.replace("Control / StageConnect", "StageConnect / Control")),
            ("Disconnect / the / control / cable / before using Ethernet",
             "Disconnect / the / control / cable / before using Ethernet"),
            ("Do not connect USB / MIDI / Ethernet", "Do not connect USB / MIDI / Ethernet"),
        ):
            with self.subTest(target=target):
                self.assertIsNotNone(translation_issue(src, target))
        self.assertTrue(suspect(label, label.replace("Ethernet", "MIDI")))
