from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'assets'
MAX_SOURCE_BYTES = 50_000_000
TELEGRAM_CLOUD_DOWNLOAD_BYTES = 20_000_000
MAX_OUTPUT = 50_000_000
MIN_FONT_SCALE = 0.85
LOCAL_EDITION_OUTPUT_BYTES = 100_000_000
MAX_PAGES = 80


def bot_data_dir(root: Path) -> Path:
    """Resolve the same storage root before opening logs or starting the bot."""
    default = (root / 'local').resolve()
    override = os.getenv('MANUALBOT_DATA_DIR', '').strip()
    selected = Path(override).expanduser().resolve() if override else default
    if os.getenv('MANUALBOT_TEST_TELEGRAM', '').strip() == '1' and selected == default:
        raise ValueError('Каталог данных тестового Telegram должен отличаться от рабочего.')
    return selected


def https_url(value: str) -> str:
    if not value or len(value) > 1000 or any(c.isspace() or not c.isprintable() or c == chr(92) for c in value):
        raise ValueError('Укажите корректную ссылку https://…')
    try:
        u = urlsplit(value)
        if u.scheme == 'https' and u.hostname and not u.username and not u.password and '@' not in u.netloc:
            _ = u.port
            return value
    except ValueError:
        pass
    raise ValueError('Нужна HTTPS-ссылка без логина и пароля.')


@dataclass(frozen=True)
class Footer:
    url: str = ''
    label: str = ''

    def __post_init__(self):
        if self.url:
            https_url(self.url)
            label = self.label.strip() or urlsplit(self.url).hostname or ''
            if len(label) > 70 or not all(c.isprintable() for c in label):
                raise ValueError('Подпись должна содержать не более 70 печатных символов.')
            object.__setattr__(self, 'label', label)
        elif self.label:
            raise ValueError('Для подписи нужна ссылка.')


@dataclass(frozen=True)
class ApiSettings:
    base_url: str
    model: str
    review_model: str
    key: str
    layout_model: str = ''

    @classmethod
    def load(cls):
        load_dotenv(ROOT / '.env')
        base = os.getenv('TRANSLATION_BASE_URL', '').strip().rstrip('/')
        key = os.getenv('TRANSLATION_API_KEY', '').strip()
        model = os.getenv('TRANSLATION_MODEL', '').strip()
        if not (base and key and model):
            raise ValueError('Заполните TRANSLATION_BASE_URL, TRANSLATION_API_KEY и TRANSLATION_MODEL в .env.')
        https_url(base)
        if urlsplit(base).query or urlsplit(base).fragment:
            raise ValueError('Базовый URL не должен содержать query или fragment.')
        return cls(base, model, os.getenv('REVIEW_MODEL', '').strip() or model, key, os.getenv('LAYOUT_VISION_MODEL', '').strip())
