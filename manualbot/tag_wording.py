"""Literal tag names and a narrow relative-clause equivalence for manuals."""

import re

# Only source text that explicitly calls a quoted, uppercase string a tag/label
# enables literal comparisons. Do not treat all capitalized prose as hardware.
_ID = r"[A-Z][A-Z0-9]*(?:[ \t]+[A-Z0-9]+){0,3}"
_Q = r"""["“«‘'](""" + _ID + r""")["”»’']"""
_QUOTED = re.compile(_Q)
_NAMED = re.compile(r"\b(?i:tags?|labels?)\s+" + _Q + "|" + _Q + r"\s+(?i:tags?|labels?)\b")
_SOURCE_ABSENT = re.compile(
    r"\b(?i:tags?|labels?)\s+" + _Q
    + r"\s+(?i:(?:that|which)\s+do\s+not\s+specify)\s+" + _Q
    + r"\s+(?i:or)\s+" + _Q
)
_TARGET_ABSENT = re.compile(
    r"\b(?i:теги|метки|ярлыки)\s+" + _Q
    + r"(?:\s+(?i:без\s+указания)|,\s*(?i:которые\s+не\s+(?:указывают|содержат)"
      r"|не\s+(?:указывающие|содержащие)))\s+" + _Q + r"\s+(?i:или)\s+" + _Q
)


def _name(value):
    return " ".join(value.split())


def split_descriptive_absence(source, target):
    """Keep tag conditions exact; check other negations on the remaining prose."""
    expected = [_matches(m) for m in _SOURCE_ABSENT.finditer(source)]
    if not expected:
        return source, target
    actual = [_matches(m) for m in _TARGET_ABSENT.finditer(target)]
    if expected != actual:
        return None
    return _SOURCE_ABSENT.sub(" ", source), _TARGET_ABSENT.sub(" ", target)


def _matches(match):
    return tuple(_name(value) for value in match.groups())


def named_tags_preserved(source, target):
    # A paragraph may first define a tag ("TALK ON" tag) and later mention the
    # same family with or without quotes. Distinguish the full labels and order,
    # but not typography. Ignore unrelated abbreviations and other families.
    families = {value.split()[0] for m in _NAMED.finditer(source)
                for value in m.groups() if value and len(value.split()[0]) > 1}
    if not families:
        return True
    names = {_name(m[1]) for m in _QUOTED.finditer(source) if m[1].split()[0] in families}
    plain = re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(s).replace(r"\ ", r"[ \t]+") for s in sorted(names, key=lambda s: (-len(s), s))
    ) + r")(?!\w)")

    def labels(text):
        start = 0
        for quoted in _QUOTED.finditer(text):
            yield from (_name(m[0]) for m in plain.finditer(text, start, quoted.start()))
            name = _name(quoted[1])
            if name.split()[0] in families:
                yield name
            start = quoted.end()
        yield from (_name(m[0]) for m in plain.finditer(text, start))

    return list(labels(source)) == list(labels(target))
