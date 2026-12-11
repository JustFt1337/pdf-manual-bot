"""Lossless, bounded PNGs for the full-edition visual pipeline."""
import base64
from io import BytesIO
import math
import struct

from PIL import Image
import pymupdf as fitz

MAX_PNG_SIDE = 1500
MAX_IMAGE_BYTES = 8_000_000  # local cap on combined Base64 bytes per request
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
PNG_END = b'\x00\x00\x00\x00IEND\xaeB`\x82'


def page_image(page, rect=None, *, max_side=MAX_PNG_SIDE):
    """Render the whole page or exact visible crop; never JPEG or transparent PNG."""
    bounds = page.rect if rect is None else fitz.Rect(rect)
    if (not all(math.isfinite(n) for n in bounds) or bounds.is_empty
            or not page.rect.contains(bounds)):
        raise ValueError('Некорректная область страницы для PNG.')
    # Keep two pixels for rounding at a non-zero crop origin. Give small labels
    # more pixels than a whole-page render without downsampling the whole page.
    scale = min(2 if rect is None else 4, (max_side - 2) / max(bounds.width, bounds.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=bounds, colorspace=fitz.csRGB,
                          alpha=False, annots=False)
    return base64.b64encode(pix.tobytes('png')).decode('ascii')


def png_dimensions(image):
    """Check that the attachment is bounded PNG data, not just a PNG MIME label."""
    try:
        raw = base64.b64decode(image, validate=True)
        if (not raw.startswith(PNG_SIGNATURE + b'\x00\x00\x00\x0dIHDR')
                or len(raw) < 57 or not raw.endswith(PNG_END)):
            raise ValueError
        width, height = struct.unpack_from('>II', raw, 16)
        if not (1 <= width <= MAX_PNG_SIDE and 1 <= height <= MAX_PNG_SIDE):
            raise ValueError
        with Image.open(BytesIO(raw), formats=('PNG',)) as png:
            png.verify()
    except (ValueError, TypeError, OSError, SyntaxError, struct.error):
        raise ValueError('Для визуального запроса нужен корректный PNG до 1500 px по каждой стороне.') from None
    return width, height
