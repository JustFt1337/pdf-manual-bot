"""Normalize unambiguous typesetting without rescaling technical quantities."""

import re
import unicodedata

FRACTION_GLYPHS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
_VULGAR_FRACTION = re.compile(f"[{FRACTION_GLYPHS}]")
_DIGIT_SPACE = "\u00a0\u2007\u2009\u202f"
_GROUPED_INTEGER = re.compile(
    rf"(?<![\w.,])[1-9][0-9]{{0,2}}(?:[{_DIGIT_SPACE}][0-9]{{3}})+"
    rf"(?![0-9]|[{_DIGIT_SPACE}][0-9])"
)
_REMOVE_GROUP_SPACES = str.maketrans("", "", _DIGIT_SPACE)
_PLAIN_GROUP_CANDIDATE = re.compile(r"(?<![\w.,])[1-9][0-9]{0,2} [0-9]{3}(?![0-9])")


def compact_digit_groups(text):
    """Allow explicit type spaces; don't guess where plain columns or commas split."""
    return _GROUPED_INTEGER.sub(lambda m: m[0].translate(_REMOVE_GROUP_SPACES), text)


def had_possible_lost_grouping(text):
    # Selection for re-extraction only. Never accept this ambiguous space as
    # a group marker unless the original PDF text exposes the exact separator.
    return isinstance(text, str) and bool(_PLAIN_GROUP_CANDIDATE.search(text))


def normalize_numeric_notation(text):
    text = compact_digit_groups(text)

    def spell_fraction(match):
        # A mixed fraction such as 1½ is 1 1/2, not 11/2.
        separated = match.start() > 0 and text[match.start() - 1].isdigit()
        return (" " if separated else "") + unicodedata.normalize("NFKC", match[0])

    return _VULGAR_FRACTION.sub(spell_fraction, text)
