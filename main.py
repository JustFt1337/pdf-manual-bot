"""BotHost process entry point. Never run polling in multiprocessing children."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv()
    os.environ.setdefault("MANUALBOT_AUTO", "1")
    os.environ.setdefault(
        "MANUALBOT_OCR_DIR", str(Path(__file__).resolve().parent / "assets" / "ocr")
    )
    from manualbot.__main__ import main

    sys.argv = [sys.argv[0], "bot"]
    main()
