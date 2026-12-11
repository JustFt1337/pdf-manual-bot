from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pymupdf as f

from manualbot import inline_symbols, pdf
from manualbot.publishing import require_finished


class NativeGlyphTest(TestCase):
    def test_range_mapping_and_round_trip(self):
        self.assertEqual(list(inline_symbols._codes(
            b'1 beginbfrange <000A> <000C> [<0041> <3007> <0043>] endbfrange', '〇')), ['000B'])
        with TemporaryDirectory() as td:
            source, output = (Path(td) / name for name in ('en.pdf', 'ru.pdf'))
            with f.open() as doc:
                page = doc.new_page(width=480, height=200)
                font_path = str(pdf.FONT_DIR / 'PTSans-Regular.ttf')
                font = f.Font(fontfile=font_path)
                cid = font.has_glyph(ord('X'))
                xref = page.insert_font(fontname='OriginalIcon', fontfile=font_path)
                page.insert_text((40, 80), 'Reset with [X].', fontname='OriginalIcon', fontsize=12)
                cmap_xref = int(doc.xref_get_key(xref, 'ToUnicode')[1].split()[0])
                # Remap the drawn X to an unsupported symbol without changing its shape.
                cmap = b'1 begincodespacerange <0000> <FFFF> endcodespacerange\n'
                ascii_map = ''.join(f'<{font.has_glyph(i):04X}> <{i:04X}>\n' for i in range(32, 127) if i != ord('X'))
                cmap += b'94 beginbfchar\n' + ascii_map.encode('ascii') + b'endbfchar\n'
                cmap += f'1 beginbfrange <{cid:04X}> <{cid:04X}> <3007> endbfrange\n'.encode('ascii')
                doc.update_stream(cmap_xref, cmap)
                doc.save(source)
            plans = pdf.inspect(source)
            block, = plans[0].blocks
            self.assertIn('〇', block.source)
            report = pdf.compose(source, output, plans, {block.id: 'Сброс: [〇].'})
            require_finished(report, 1)
            with f.open(output) as doc:
                text = doc[0].get_text()
                self.assertNotIn('Reset', text)
                self.assertIn('Сброс', text)
                icons = [(span['font'], glyph) for span in doc[0].get_texttrace()
                         for code, glyph, _, _ in span['chars'] if code == ord('〇')]
                self.assertEqual(icons, [('PTSans-Regular', cid)])
