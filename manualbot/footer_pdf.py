"""Add the selected clickable footer without reflowing or fetching anything."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import pymupdf as pdf

from .archive_layout import FONTS
from .auto_layout import destinations


class FooterResult(NamedTuple):
    pages: int
    eligible: int
    error: str = ""

    @property
    def note(self):
        if self.error:
            return self.error
        if self.pages == self.eligible:
            return f"Футер: {self.pages} стр."
        return f"Футер: {self.pages} из {self.eligible} стр.; на остальных нет безопасного места."


def _text_lines(page):
    flags = pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES
    return [
        (pdf.Rect(line["bbox"]), "".join(span["text"] for span in line["spans"]).strip())
        for block in page.get_text("dict", flags=flags)["blocks"]
        for line in block.get("lines", ())
    ]


def _location(page, footer, font):
    if page.rotation:
        return None
    page_bounds = page.rect
    lines = _text_lines(page)
    links = page.get_links()
    annotations = [a.rect for a in (page.annots() or ())]
    annotations.extend(widget.rect for widget in (page.widgets() or ()))
    matches = [r for r, text in lines if text == footer.label and r.y0 >= page_bounds.y1 - 65]
    if matches:
        if len(matches) != 1:
            return None
        r = matches[0]
        nearby = [link for link in links if link["from"].intersects(r)]
        if len(nearby) == 1 and nearby[0].get("uri") == footer.url:
            return r, None, False
        if nearby or any(r.intersects(a) for a in annotations):
            return None
        return r, None, True

    width = font.text_length(footer.label, fontsize=8)
    occupied = [r for r, _ in lines] + annotations + [link["from"] for link in links]
    for y in (page_bounds.y1 - 24, page_bounds.y1 - 16, page_bounds.y1 - 35, page_bounds.y1 - 47):
        for x in ((page_bounds.x0 + page_bounds.x1 - width) / 2,
                  page_bounds.x0 + 24, page_bounds.x1 - 24 - width):
            r = pdf.Rect(x - 2, y - 10, x + width + 2, y + 3)
            if not (page_bounds + (5, 5, -5, -5)).contains(r):
                continue
            if any(r.intersects(obstacle) for obstacle in occupied):
                continue
            sample = page.get_pixmap(matrix=pdf.Matrix(2, 2), clip=r, annots=False)
            # A raster page can still have a blank margin. Check visible pixels
            # rather than treating every full-page scan as a blocked rectangle.
            if sample.width and sample.height and min(sample.samples) >= 239:
                return r, (x, y), True
    return None


def apply_footer(path: Path, footer, max_bytes: int) -> FooterResult:
    """Modify only a generated PDF, never its original or translation cache."""
    eligible = 0
    try:
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "footer.pdf"
            with pdf.open(path) as output:
                eligible = len(output) if len(output) <= 1 else len(output) - 1
                font = FONTS[False]
                if any(not font.has_glyph(ord(c)) for c in footer.label):
                    return FooterResult(0, eligible, "Футер не добавлен: шрифт не поддерживает подпись.")
                expected = {}
                for page in output:
                    if len(output) > 1 and not page.number:
                        continue  # Preserve the existing convention: no stamp on the cover.
                    placement = _location(page, footer, font)
                    if placement is None:
                        continue
                    rect, origin, add_link = placement
                    if origin is not None:
                        name = 'ManualBotFooter'
                        page.insert_font(fontname=name, fontbuffer=font.buffer)
                        page.insert_text(origin, footer.label, fontsize=8, fontname=name, color=(0.5, 0.5, 0.5))
                    if add_link:
                        page.insert_link({"kind": pdf.LINK_URI, "from": rect, "uri": footer.url})
                    expected[page.number] = (rect, add_link)
                if not any(add for _, add in expected.values()):
                    return FooterResult(len(expected), eligible)
                output.save(staged, garbage=3, deflate=True)
            if staged.stat().st_size > max_bytes:
                return FooterResult(0, eligible, "Футер не добавлен: PDF превысил бы лимит отправки.")
            with pdf.open(path) as original, pdf.open(staged) as check:
                for before, after in zip(original, check, strict=True):
                    old_links, new_links = destinations(before), destinations(after)
                    target = expected.get(before.number)
                    added = int(bool(target and target[1]))
                    if (before.rect != after.rect or before.rotation != after.rotation
                            or old_links - new_links or new_links.total() != old_links.total() + added):
                        raise ValueError("Footer changed an existing page or link")
                    if target and not any(link.get("uri") == footer.url and link["from"].intersects(target[0])
                                          for link in after.get_links()):
                        raise ValueError("Footer link is missing")
                    if target and not any(text == footer.label and r.intersects(target[0])
                                          for r, text in _text_lines(after)):
                        raise ValueError("Footer label is missing")
            staged.replace(path)
            return FooterResult(len(expected), eligible)
    except (OSError, ValueError, RuntimeError):
        # A failed optional stamp must not discard the already-verified PDF.
        return FooterResult(0, eligible, "Футер не добавлен: не удалось проверить итоговый PDF.")
