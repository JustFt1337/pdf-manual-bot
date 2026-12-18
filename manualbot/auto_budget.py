"""Optional request limits for the automatic Telegram mode."""
import os
from threading import Lock


class RequestLimitReached(Exception):
    """The local limit denied a request before any bytes were sent."""


class RequestBudget:
    def __init__(self, maximum):
        self.maximum = maximum
        self.attempts = 0
        self.exhausted = False
        self._lock = Lock()

    def before_request(self, _request):
        with self._lock:
            if self.attempts >= self.maximum:
                self.exhausted = True
                raise RequestLimitReached
            # A request that times out or returns HTTP 429 can still be billed.
            # Count attempts before handing them to the transport.
            self.attempts += 1


def optional_limit(name):
    value = os.getenv(name, '').strip()
    if not value:
        return None
    if not (value.isascii() and value.isdecimal() and len(value) <= 6 and 1 <= int(value) <= 100_000):
        raise ValueError(f'{name}: укажите целое число от 1 до 100000 или оставьте поле пустым.')
    return int(value)
