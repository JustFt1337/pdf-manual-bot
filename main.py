"""BotHost process entry point. Never run polling in multiprocessing children."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def load_runtime_entry(root):
    entry = root / "manualbot" / "__main__.py"
    if not entry.is_file() or not (entry.parent / "__init__.py").is_file():
        raise SystemExit(
            "Не найден manualbot/__main__.py рядом с main.py. "
            "Разверните весь репозиторий; на BotHost выберите стек Dockerfile."
        )
    from manualbot import __main__ as cli

    if not cli.__file__ or Path(cli.__file__).resolve() != entry.resolve():
        raise SystemExit("Загружен посторонний пакет manualbot вместо файлов текущего проекта.")
    return cli.main


def configure_runtime(root):
    load_dotenv(root / ".env")
    old_root = os.getenv("MANUALBOT_LEGACY_APP_DIR", "").strip()
    if old_root:
        legacy = Path(old_root)
        # A custom Bothost image now runs outside its /app mount. Keep an
        # existing configured environment and the previous writable cache.
        load_dotenv(legacy / ".env")
        old_data = legacy / "local"
        if (
            not os.getenv("MANUALBOT_DATA_DIR", "").strip()
            and os.getenv("MANUALBOT_TEST_TELEGRAM", "").strip() != "1"
            and old_data.is_dir()
            and os.access(old_data, os.W_OK | os.X_OK)
        ):
            os.environ["MANUALBOT_DATA_DIR"] = str(old_data)
    os.environ.setdefault("MANUALBOT_AUTO", "1")
    os.environ.setdefault(
        "MANUALBOT_OCR_DIR", str(root / "assets" / "ocr")
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--check-runtime"]:
        load_runtime_entry(root)
        required = ("fonts/PTSans-Regular.ttf", "fonts/PTSans-Bold.ttf", "ocr/eng.traineddata")
        missing = [part for part in required if not (root / "assets" / part).is_file()]
        if missing:
            raise SystemExit(f"Не найдены ресурсы сборки: {', '.join(missing)}")
        print("PDF Manual Bot runtime OK")
        sys.exit(0)
    configure_runtime(root)
    entrypoint = load_runtime_entry(root)
    sys.argv = [sys.argv[0], "bot"]
    entrypoint()
