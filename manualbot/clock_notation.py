"""Recognize explicit choices of clock formats and literal date layouts."""
import re

_H = r"[^\S\r\n]"
_DASH = r"[-‐‑]"
_HOUR_EN = r"hours?"
_HOUR_RU = r"часов(?:ой|ого|ому|ом|ым|ые|ых|ыми|ая|ую|ое)"
_FORMAT = rf"(?:time{_H}+)?formats?|clocks?|формат(?:а|у|е|ом|ы|ов|ам|ах|ами)?"
_CLOCK_CHOICE = re.compile(
    rf"(?<![\w.,])(?:(12|24){_DASH}(?:{_HOUR_EN}|{_HOUR_RU})?"
    rf"({_H}+(?:и|или|and|or){_H}+))?"
    rf"(12|24){_DASH}(?:{_HOUR_EN}|{_HOUR_RU})(?={_H}+(?:{_FORMAT})(?!\w))", re.I
)
_CLOCK_BETWEEN = re.compile(
    rf"(?<!\w)between{_H}+(?=(?:12|24){_H}+hours?{_H}+(?:and|or){_H}+"
    rf"(?:12|24){_H}+hours?{_H}+(?:time{_H}+)?formats?\b)", re.I
)


def expand_clock_hours(text):
    """Expand only written adjective suffixes with a clock/format noun."""
    def expanded(m):
        first = m[1] + " hours" + m[2] if m[1] else ""
        return first + m[3] + " hours"
    # "Between 12 hours and 24 hours format" names two modes, not a duration range.
    return _CLOCK_BETWEEN.sub("", _CLOCK_CHOICE.sub(expanded, text))


_FIELD = r"(?:Y{4}|Y{2}|Г{4}|Г{2}|MM|ММ|DD|ДД)"
_DATE = re.compile(rf"(?<!\w)({_FIELD})([-./])({_FIELD})\2({_FIELD})(?!\w)", re.I)
_FIELDS = str.maketrans("ГМД", "YMD")


def date_layouts(text):
    """Keep ordered literal date fields (and their actual punctuation)."""
    found = []
    for m in _DATE.finditer(text):
        fields = tuple(m[i].upper().translate(_FIELDS) for i in (1, 3, 4))
        if {field[0] for field in fields} == {"Y", "M", "D"}:
            found.append((fields, m[2]))
    return found
