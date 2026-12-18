from pathlib import Path
import tempfile
import unittest

import pymupdf as pdf
from PIL import Image,ImageDraw

from manualbot.archive import directory, prepare, write
from manualbot.fixed_layout import place,build_fixed


class FixedPages(unittest.TestCase):
    def test_graphic_inside_text_box(self):
        image=Image.new('L',(300,150),255)
        icon=pdf.Rect(17,15,85,40)
        ImageDraw.Draw(image).rectangle(tuple(icon),fill=5)
        item={'bold':False,'color':0,'size':13}
        layout=place(0,item,'Регулятор громкости и чувствительности микрофона',
                     [pdf.Rect(16,14,230,60)],pdf.Rect(0,0,300,150),image,0)
        self.assertIsNotNone(layout)
        for rect,_ in layout[1]:
            self.assertFalse(rect.intersects(icon))

    def test_no_overflow_panel_and_link_survives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/'manual.pdf'
            out=root/'fixed.pdf'
            with pdf.open() as doc:
                page=doc.new_page(width=400,height=600)
                page.insert_text((20,40),'Turn the volume control clockwise to increase volume.')
                page.insert_link(dict(kind=pdf.LINK_URI,uri='https://example.com/',**{'from':pdf.Rect(20,25,100,42)}))
                doc.save(src)
            folder=directory(src,root)
            prepare(src,folder)
            import json
            p=folder/'0001.json'
            d=json.loads(p.read_text(encoding='utf8'))
            d.update(scan=False,done=True,ru={'0':'Увеличьте громкость вращением регулятора вправо.'})
            write(p,d)
            result=build_fixed(src,root,out)
            self.assertFalse(result[0]['miss'])
            with pdf.open(out) as doc:
                self.assertEqual(doc[0].rect,pdf.Rect(0,0,400,600))
                self.assertEqual(len(doc[0].get_links()),1)
                self.assertIn('громкость',doc[0].get_text())
