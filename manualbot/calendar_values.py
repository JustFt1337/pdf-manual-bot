"""Calendar dates and decade cues that must not be interpreted as units."""

import re
from datetime import date

_ENGLISH = "january february march april may june july august september october november december".split()
_RUSSIAN = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_MONTH = {name: index for names in (_ENGLISH, _RUSSIAN) for index, name in enumerate(names, 1)}
_H = r"[^\S\r\n]"
_DAY = r"(?P<day>[0-9]{1,2})"
_YEAR = r"(?P<year>[12][0-9]{3})"
_DATES = (
    re.compile(rf"(?<!\w)(?P<month>{'|'.join(_ENGLISH)}){_H}+{_DAY},{_H}*{_YEAR}(?!\w)", re.I),
    re.compile(
        rf"(?<!\w){_DAY}{_H}+(?P<month>{'|'.join(_RUSSIAN)}){_H}+{_YEAR}(?!\w)"
        rf"(?:{_H}+(?:года|год|г\.)(?!\w))?", re.I,
    ),
)


def named_dates(text):
    """Map the first numeric offset to the validated Gregorian date and its end."""
    found = {}
    for pattern in _DATES:
        for match in pattern.finditer(text):
            try:
                iso = date(int(match["year"]), _MONTH[match["month"].lower()], int(match["day"])).isoformat()
            except ValueError:
                # Leave malformed dates to the raw numeric guard.
                continue
            found[match.start("day")] = (iso, match.end())
    return found
