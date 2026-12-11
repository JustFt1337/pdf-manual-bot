from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf as f

from manualbot.pdf import FONT_DIR, compose, inspect
from manualbot.preflight import select, source_issues
from manualbot.publishing import PublicationFailure, require_finished
from manualbot.types import Issue, Report


class PublishingGateTest(unittest.TestCase):
    def test_partial_report_is_rejected(self):
        report = Report(pages=1, inline=1, appendix=1, supplement_pages=1,
                        missing_blocks=0, issues=[Issue(1, 'p001-b002', 'overflow')])
        with self.assertRaises(PublicationFailure):
            require_finished(report, 2)

    def test_complete_report_is_allowed(self):
        report = Report(pages=1, inline=2, selected_source_chars=10,
                        placed_source_chars=10)
        require_finished(report, 2)

    def test_refusal_distinguishes_translation_from_placement(self):
        report = Report(pages=2, inline=1, appendix=1, missing_blocks=1, overflow={'layout': 'Примечание.'},
                        issues=[Issue(1, 'text', 'нет русского текста', 'review'),
                                Issue(2, 'layout', 'не помещается')])
        with self.assertRaises(PublicationFailure) as raised:
            require_finished(report, 3)
        reason = str(raised.exception)
        self.assertIn('без подтверждённого перевода осталось блоков: 1', reason)
        self.assertIn('переведено, но не размещено в макете: 1', reason)
        self.assertIn('Стр. 1: нет русского текста', reason)
        self.assertIn('Стр. 2: не помещается', reason)

    def test_mixed_language_warning_blocks_only_selected_pages(self):
        warning = 'Never touch the plug (Опасно).'
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            output = Path(directory) / 'translated.pdf'
            with f.open() as doc:
                simple = doc.new_page(width=600, height=400)
                simple.insert_text((40, 60), 'Read the guide.', fontsize=12)
                mixed = doc.new_page(width=600, height=400)
                mixed.insert_text((40, 60), 'Other notes.', fontsize=12)
                mixed.insert_text((40, 140), warning, fontsize=12, fontname='Fixture',
                                  fontfile=str(FONT_DIR / 'PTSans-Regular.ttf'))
                doc.save(source)

            plans = inspect(source)
            self.assertFalse(source_issues(plans[0]))
            self.assertEqual([issue.page for issue in source_issues(plans[1])], [2])
            translations = {plans[0].blocks[0].id: 'Читайте инструкцию.',
                            plans[1].blocks[0].id: 'Примечания.'}
            report = compose(source, output, plans, translations)
            self.assertEqual(report.inline, 2)
            with self.assertRaises(PublicationFailure):
                require_finished(report, 2)

            selected, scope = select(plans, '1')
            self.assertFalse(source_issues(selected[1]))
            report = compose(source, output, selected, translations, issues=scope)
            require_finished(report, 1)
            with f.open(source) as original, f.open(output) as result:
                self.assertIn('Читайте инструкцию.', result[0].get_text())
                self.assertIn(warning, result[1].get_text())
                self.assertEqual(original[1].get_pixmap().samples, result[1].get_pixmap().samples)

    def test_compose_detects_block_dropped_after_inspection(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source.pdf'
            output = Path(directory) / 'translated.pdf'
            with f.open() as doc:
                page = doc.new_page(width=600, height=400)
                page.insert_text((40, 60), 'Introduction', fontsize=12)
                page.insert_text((40, 140), 'Keep this manual.', fontsize=12)
                doc.save(source)
            plans = inspect(source)
            plans[0].blocks.pop()
            report = compose(source, output, plans, {plans[0].blocks[0].id: 'Введение'})
            self.assertEqual(report.inline, 1)
            with self.assertRaises(PublicationFailure):
                require_finished(report, 1)
