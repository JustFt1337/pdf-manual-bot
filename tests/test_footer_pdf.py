from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf as pdf

from manualbot.auto_layout import destinations
from manualbot.footer_pdf import apply_footer
from manualbot.preferences import EXAMPLE, PreferenceStore, footer_command
from manualbot.settings import Footer


class FooterPDFTests(unittest.TestCase):
    def test_isolated_preferences_restore_exact_saved_url(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "preferences.sqlite3"
            link = 'https://example.org/manual/?topic=audio#spec'
            store = PreferenceStore(path)
            self.assertFalse(footer_command(store, 11, '').active_footer.url)
            self.assertEqual(footer_command(store, 11, f'{link} Поддержка').active_footer,
                             Footer(link, 'Поддержка'))
            self.assertFalse(footer_command(store, 11, 'off').active_footer.url)
            self.assertEqual(footer_command(store, 11, 'example').active_footer, EXAMPLE)
            self.assertEqual(footer_command(PreferenceStore(path), 11, 'saved').active_footer,
                             Footer(link, 'Поддержка'))
            self.assertFalse(footer_command(store, 12, '').active_footer.url)
            with self.assertRaises(ValueError):
                footer_command(store, 12, 'saved')
            with self.assertRaises(ValueError):
                footer_command(store, 11, 'http://example.org Извне')
            self.assertEqual(footer_command(store, 11, '').active_footer.url, link)

    def test_cover_is_clean_other_links_stay_and_repeating_does_not_add_links(self):
        with TemporaryDirectory() as work, pdf.open() as doc:
            path = Path(work) / 'edition.pdf'
            doc.new_page(width=280, height=280).insert_text((25, 50), 'Cover')
            page = doc.new_page(width=280, height=280)
            page.insert_text((25, 50), 'Read the setup guide.')
            page.insert_link({'kind': pdf.LINK_GOTO, 'from': pdf.Rect(20, 35, 155, 55),
                              'page': 0, 'to': pdf.Point(35, 55)})
            doc.save(path)
            with pdf.open(path) as before:
                old_links = destinations(before[1])
                untouched = bytes(before[1].get_pixmap(clip=pdf.Rect(0, 0, 280, 190)).samples)
            footer = Footer('https://example.org/store/', 'Сайт магазина')
            result = apply_footer(path, footer, 5_000_000)
            self.assertEqual((result.pages, result.eligible), (1, 1))
            stamped = path.read_bytes()
            self.assertEqual(apply_footer(path, footer, 5_000_000).pages, 1)
            self.assertEqual(path.read_bytes(), stamped)
            with pdf.open(path) as output:
                self.assertNotIn(footer.label, output[0].get_text())
                self.assertIn(footer.label, output[1].get_text())
                self.assertEqual([link['uri'] for link in output[1].get_links() if 'uri' in link],
                                 [footer.url])
                self.assertFalse(old_links - destinations(output[1]))
                self.assertEqual(untouched, bytes(output[1].get_pixmap(clip=pdf.Rect(0, 0, 280, 190)).samples))

    def test_scanned_single_page_and_busy_margin(self):
        with TemporaryDirectory() as work, pdf.open() as source:
            path = Path(work) / 'scan.pdf'
            foil = source.new_page(width=200, height=200)
            foil.draw_rect((25, 25, 175, 120), color=None, fill=(0, 0, 0))
            with pdf.open() as scan:
                p = scan.new_page(width=200, height=200)
                p.insert_image(p.rect, pixmap=foil.get_pixmap())
                scan.save(path)
            footer = Footer('https://example.org/', 'Справка')
            self.assertEqual(apply_footer(path, footer, 5_000_000).pages, 1)
            with pdf.open(path) as stamped:
                self.assertEqual(stamped[0].get_links()[0]['uri'], footer.url)

            blocked = Path(work) / 'blocked.pdf'
            with pdf.open() as doc:
                page = doc.new_page(width=200, height=200)
                page.draw_rect((5, 140, 195, 199), color=None, fill=(0.3, 0.3, 0.3))
                doc.save(blocked)
            original = blocked.read_bytes()
            self.assertEqual(apply_footer(blocked, footer, 5_000_000).pages, 0)
            self.assertEqual(blocked.read_bytes(), original)

    def test_respects_size_and_does_not_replace_conflicting_footer_link(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'edition.pdf'
            footer = Footer('https://example.org/new', 'Original link')
            with pdf.open() as doc:
                page = doc.new_page(width=200, height=200)
                page.insert_text((25, 55), 'Body')
                doc.save(path)
            original = path.read_bytes()
            result = apply_footer(path, footer, len(original))
            self.assertIn('лимит', result.note)
            self.assertEqual(path.read_bytes(), original)

            conflict = Path(work) / 'conflict.pdf'
            with pdf.open() as doc:
                page = doc.new_page(width=200, height=200)
                page.insert_text((25, 182), footer.label)
                page.insert_link({'kind': pdf.LINK_URI, 'from': pdf.Rect(20, 170, 95, 188),
                                  'uri': 'https://example.org/old'})
                doc.save(conflict)
            original = conflict.read_bytes()
            self.assertEqual(apply_footer(conflict, footer, 5_000_000).pages, 0)
            self.assertEqual(conflict.read_bytes(), original)
