"""Conservative numeric and unit comparison for proposed manual translations.

Compare source notation, not arbitrary mathematical equivalence. In particular,
changing SI prefixes or units is not allowed, even if the new value is equal.
Only recognized units/operators are checked; this is not a semantic review.
"""

import re

from .calendar_values import named_dates
from .clock_notation import date_layouts, expand_clock_hours
from .technical_notation import normalize_numeric_notation

# These are case-sensitive symbols. Case distinguishes SI prefixes, and lower-
# case Cyrillic 'в' and English 'a' often begin a sentence, not a unit.
_SYMBOL_ALIASES = {
    "V": ("V", "В"),
    "mV": ("mV", "мВ"),
    "kV": ("kV", "кВ"),
    "VAC": ("VAC", "Vac", "V AC", "В AC", "V~", "В~", "В перем. тока", "В переменного тока"),
    "VDC": ("VDC", "Vdc", "V DC", "В DC", "V⎓", "В⎓", "В пост. тока", "В постоянного тока"),
    "A": ("A", "А"),
    "mA": ("mA", "мА"),
    "uA": ("µA", "μA", "uA", "мкА"),
    "mAh": ("mAh", "мА·ч", "мАч", "мА⋅ч"),
    "Ah": ("Ah", "А·ч", "Ач", "А⋅ч"),
    "W": ("W", "Вт"),
    "mW": ("mW", "мВт"),
    "kW": ("kW", "кВт"),
    "VA": ("VA", "В·А", "В⋅А"),
    "Hz": ("Hz", "Гц"),
    "kHz": ("kHz", "кГц"),
    "MHz": ("MHz", "МГц"),
    "GHz": ("GHz", "ГГц"),
    # B (byte) and b (bit) are distinct, as are decimal and binary prefixes.
    # Don't guess ambiguous spellings such as Cyrillic "Мб".
    "kB": ("kB", "кБ", "КБ"),
    "KB": ("KB",),
    "MB": ("MB", "МБ"),
    "GB": ("GB", "ГБ"),
    "TB": ("TB", "ТБ"),
    "KiB": ("KiB", "КиБ"),
    "MiB": ("MiB", "МиБ"),
    "GiB": ("GiB", "ГиБ"),
    "TiB": ("TiB", "ТиБ"),
    "kb": ("kb", "kbit", "кбит"),
    "Mb": ("Mb", "Mbit", "Мбит"),
    "Gb": ("Gb", "Gbit", "Гбит"),
    "Tb": ("Tb", "Tbit", "Тбит"),
    "dB": ("dB", "дБ"),
    "dBA": ("dBA", "dB(A)", "дБА", "дБ(А)", "дБ(A)"),
    "dBu": ("dBu", "дБу"),
    "dBV": ("dBV", "дБВ"),
    "dBm": ("dBm", "дБм"),
    "ohm": ("Ω", "Ω", "Ом", "ом"),
    "mohm": ("mΩ", "mΩ", "мОм"),
    "kohm": ("kΩ", "kΩ", "кОм", "кΩ", "кΩ"),
    "Mohm": ("MΩ", "MΩ", "МОм"),
    "F": ("F", "Ф"),
    "uF": ("µF", "μF", "uF", "мкФ"),
    "nF": ("nF", "нФ"),
    "pF": ("pF", "пФ"),
    "kg": ("kg", "кг"),
    "g": ("g", "г"),
    "mg": ("mg", "мг"),
    "mm": ("mm", "мм"),
    "cm": ("cm", "см"),
    "m": ("m", "м"),
    "km": ("km", "км"),
    "in": ('"', "″", "”", "дюйм.", "in."),
    "mL": ("mL", "ml", "мл"),
    "L": ("L", "л"),
    "s": ("s", "с", "сек"),
    "ms": ("ms", "мс"),
    "us": ("µs", "μs", "us", "мкс"),
    "min": ("min", "мин"),
    "h": ("h", "ч"),
    "%": ("%",),
    "degree": ("°",),
    "degC": ("°C", "° C", "°С", "° С", "℃"),
    "degF": ("°F", "° F", "℉"),
    "K": ("K", "К"),
}

_WORD_ALIASES = {
    "V": "volt volts вольт вольта вольтов",
    "mV": "millivolt millivolts милливольт милливольта милливольтов",
    "kV": "kilovolt kilovolts киловольт киловольта киловольтов",
    "A": "amp amps ampere amperes ампер ампера амперов",
    "mA": "milliamp milliamps milliampere milliamperes миллиампер миллиампера миллиамперов",
    "uA": "microamp microamps microampere microamperes микроампер микроампера микроамперов",
    "W": "watt watts ватт ватта ваттов",
    "mW": "milliwatt milliwatts милливатт милливатта милливаттов",
    "kW": "kilowatt kilowatts киловатт киловатта киловаттов",
    "Hz": "hertz герц герца герцев",
    "kHz": "kilohertz килогерц килогерца килогерцев",
    "MHz": "megahertz мегагерц мегагерца мегагерцев",
    "kB": "kilobyte kilobytes килобайт килобайта килобайтов",
    "MB": "megabyte megabytes мегабайт мегабайта мегабайтов",
    "GB": "gigabyte gigabytes гигабайт гигабайта гигабайтов",
    "TB": "terabyte terabytes терабайт терабайта терабайтов",
    "kb": "kilobit kilobits килобит килобита килобитов",
    "Mb": "megabit megabits мегабит мегабита мегабитов",
    "Gb": "gigabit gigabits гигабит гигабита гигабитов",
    "Tb": "terabit terabits терабит терабита терабитов",
    "dB": "decibel decibels децибел децибела децибелов",
    "ohm": "ohm ohms ом ома омов",
    "kohm": "kilohm kilohms килоом килоома килоомов",
    "Mohm": "megohm megohms мегаом мегаома мегаомов",
    "kg": "kilogram kilograms килограмм килограмма килограммов",
    "g": "gram grams грамм грамма граммов",
    "mm": "millimeter millimeters millimetre millimetres миллиметр миллиметра миллиметров",
    "cm": "centimeter centimeters centimetre centimetres сантиметр сантиметра сантиметров",
    "m": "meter meters metre metres метр метра метров",
    "in": "inch inches дюйм дюйма дюймов",
    "s": "second seconds секунда секунду секунды секунд",
    "ms": "millisecond milliseconds миллисекунда миллисекунду миллисекунды миллисекунд",
    "min": "minute minutes минута минуту минуты минут",
    "h": "hour hours час часа часов",
    "%": "percent percentage процент процента процентов",
}

_HSPACE = r"[^\S\r\n]"
_SYMBOLS = {symbol: unit for unit, names in _SYMBOL_ALIASES.items() for symbol in names}
_WORDS = {word: unit for unit, names in _WORD_ALIASES.items() for word in names.split()}


def _alternatives(values):
    return "|".join(re.escape(s).replace(r"\ ", _HSPACE + "+")
                    for s in sorted(values, key=lambda s: (-len(s), s)))


_UNIT = re.compile(
    rf"{_HSPACE}*(?:(?P<symbol>{_alternatives(_SYMBOLS)})|"
    rf"(?P<word>(?i:{_alternatives(_WORDS)})))(?![^\W²³])"
)
_VOLTAGE_PREFIX = re.compile(rf"(?<!\w)(AC|DC){_HSPACE}*$", re.I)
_VOLTAGE_SUFFIXES = {
    "AC": ("AC", "перем. тока", "переменного тока"),
    "DC": ("DC", "пост. тока", "постоянного тока"),
}
_VOLTAGE_MODES = {mode.lower(): k for k, names in _VOLTAGE_SUFFIXES.items() for mode in names}
_VOLTAGE_SUFFIX = re.compile(rf"{_HSPACE}+({_alternatives(_VOLTAGE_MODES)})(?!\w)", re.I)
_NUMBER_LABEL = re.compile(
    rf"(?<!\w)(?:step|figure|fig\.?|section|channel|pin|"
    rf"шаг[ае]?|рисунок|рис\.?|раздел[ае]?|канал[ае]?|контакт[ае]?)"
    rf"{_HSPACE}*(?:[№#]{_HSPACE}*)?$", re.I
)
# Unspaced, explicit identifiers where a following Russian "с" means "with".
_NUMBERED_ID = re.compile(r"(?<!\w)(?:FAT(?:12|16|32)|MAIN[1-4])(?!\w)")
_WITH_PREPOSITION = re.compile(rf"{_HSPACE}+с{_HSPACE}+(?=[А-Яа-яЁё])")
_UNIT_CHAIN = re.compile(rf"{_HSPACE}*([/·⋅])")
_UNIT_POWER = re.compile(r"(\^[23]|[²³])(?!\w)")
_SUPERSCRIPTS = {"²": "2", "³": "3"}
_PRINTED_NUMBERS = str.maketrans("❶❷❸❹", "1234")
_FRACTIONS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
_NUMBER = re.compile(
    rf"(?P<mantissa>\d*[{_FRACTIONS}]|(?<![\w.,])[.,]\d+|\d+(?:[.,]\d+)*)"
    r"(?:[eE](?P<exponent>[+−-]?\d+)(?!\w))?"
)
_SIGN = re.compile(rf"(?<![\w.])([-−+±]){_HSPACE}*$")
_COMPARISON = re.compile(rf"(<=|>=|!=|[<>≤≥≠≈≃~=]){_HSPACE}*$")
_COMPARATORS = {"<=": "≤", ">=": "≥", "!=": "≠", "~": "≈", "≃": "≈"}
_PHRASES_BY_COMPARATOR = {
    "≤": ("at most", "no more than", "not more than", "no greater than",
          "maximum", "maximum of", "up to", "do not exceed", "must not exceed", "should not exceed",
          "не более", "не больше", "не выше", "максимум", "максимумом в", "до",
          "не превышайте", "не превышать", "не должно превышать", "not above"),
    "≥": ("at least", "no less than", "not less than", "no fewer than",
          "minimum", "minimum of", "не менее", "не меньше", "не ниже", "минимум", "not below"),
    "<": ("less than", "lower than", "fewer than", "менее", "меньше", "ниже"),
    ">": ("more than", "greater than", "higher than", "более", "больше", "выше"),
    "≈": ("approximately", "приблизительно", "примерно"),
}
_PHRASES = {p: op for op, aliases in _PHRASES_BY_COMPARATOR.items() for p in aliases}
# Negated strict bounds become inclusive opposites. Include all strict English
# aliases so the suffix matcher cannot read 'no higher than' as 'higher than'.
_PHRASES.update({
    f"{negator} {phrase}": opposite
    for strict, opposite in (("<", "≥"), (">", "≤"))
    for phrase in _PHRASES_BY_COMPARATOR[strict] if phrase.isascii()
    for negator in ("no", "not")
})
_PHRASE_COMPARISON = re.compile(
    rf"(?<!\w)({_alternatives(_PHRASES)}){_HSPACE}*$", re.I
)
_POSTFIX_BY_COMPARATOR = {
    "≤": ("or less", "or fewer", "или меньше", "или менее"),
    "≥": ("or more", "или больше", "или более"),
}
_POSTFIX = {p: op for op, aliases in _POSTFIX_BY_COMPARATOR.items() for p in aliases}
_POSTFIX_COMPARISON = re.compile(
    rf"{_HSPACE}+({_alternatives(_POSTFIX)})(?!\w|{_HSPACE}+(?:than|чем)\b)", re.I
)
_UNIT_BOUND = re.compile(rf"{_HSPACE}+(max(?:imum)?|min(?:imum)?)(?!\w)\.?", re.I)
_NO_UNIT_BOUNDS = {"s", "ms", "us", "min", "h", "decade"}
_DECADE_NUMBER = re.compile(r"[12][0-9]{2}0")
_DECADE_CONTEXT = re.compile(
    rf"(?<!\w)(?:(?:early|late|mid)[-–—]?|"
    rf"(?:in|of|from|since|during|throughout){_HSPACE}+the){_HSPACE}*$", re.I
)
_DECADE_EN = re.compile(r"['’]?s(?!\w)")
_DECADE_RU = re.compile(r"[-‑–—](?:х|е|ые)(?!\w)", re.I)
_DECADE_EQUIPMENT_CONTEXT = re.compile(
    rf"(?<!\w)(?:a|an|the){_HSPACE}+(?:famous|classic|vintage|legendary|original){_HSPACE}*$", re.I
)
_DECADE_EQUIPMENT = re.compile(
    rf"{_HSPACE}+(?:[a-z]+-made{_HSPACE}+)?(?:amplifier|compressor|console|pedal|synthesizer)s?\b", re.I
)
_AMP_SECTION = re.compile(rf"{_HSPACE}*[0-9]+(?:\.[0-9]+)+{_HSPACE}+Amp{_HSPACE}+Simulations{_HSPACE}*")
_RANGE_START = re.compile(rf"(?<!\w)(between|между|from|от){_HSPACE}*$", re.I)
_RANGE_END = {
    "between": {"and"}, "между": {"и"}, "from": {"to", "up to"}, "от": {"до"},
}
_LINKS = {
    **dict.fromkeys(("-", "−", "–", "—", "…", "...", "to", "до"), "range"),
    **dict.fromkeys(("x", "х", "×"), "×"),
    "/": "/", "⁄": "/", ":": ":",
}


def _number(match):
    mantissa = match["mantissa"]
    # A single separator before a three-digit tail can denote thousands.
    # Don't localize it when there is a non-zero, normal-width leading group.
    decimal = re.fullmatch(r"(\d+)[.,](\d+)", mantissa)
    if mantissa[0] in ".,":
        mantissa = "0." + mantissa[1:]
    elif decimal:
        whole, tail = decimal.groups()
        if len(tail) != 3 or len(whole) > 3 or not whole.strip("0"):
            mantissa = whole + "." + tail
    exponent = (match["exponent"] or "").replace("−", "-")
    return mantissa, exponent


def _unit(text, end):
    unit = _UNIT.match(text, end)
    if not unit:
        return None, end
    terms = []
    while unit:
        spelling = " ".join((unit["symbol"] or unit["word"]).split())
        terms.append(_SYMBOLS[spelling] if unit["symbol"] else _WORDS[spelling.lower()])
        end = unit.end()
        # A qualifier after a spelled-out unit is as meaningful as the one
        # in VAC/VDC. Don't silently turn alternating or direct current into V.
        if terms[-1] in {"V", "mV", "kV"} and (mode := _VOLTAGE_SUFFIX.match(text, end)):
            terms[-1] += _VOLTAGE_MODES[" ".join(mode[1].lower().split())]
            end = mode.end()
        if power := _UNIT_POWER.match(text, end):
            terms.append("^" + _SUPERSCRIPTS.get(power[1], power[1][-1]))
            end = power.end()
        operator = _UNIT_CHAIN.match(text, end)
        unit = _UNIT.match(text, operator.end()) if operator else None
        if unit:
            terms.append("/" if operator[1] == "/" else "·")
    return tuple(terms), end


def _calendar_decade(text, match, gap):
    # A bare '1980s' is ambiguous: leave it as seconds without a calendar cue.
    # A decade remains a distinct ordered value, not an ignored unit or number.
    before = text[match.start() - 1] if match.start() else ""
    if not _DECADE_NUMBER.fullmatch(match[0]) or before.isalnum() or before == "_":
        return None
    suffix = _DECADE_RU.match(text, match.end())
    if suffix is None and (english := _DECADE_EN.match(text, match.end())) and (
        _DECADE_CONTEXT.search(gap) or (
            _DECADE_EQUIPMENT_CONTEXT.search(gap) and _DECADE_EQUIPMENT.match(text, english.end())
        )
    ):
        suffix = english
    if suffix and not (_UNIT_CHAIN.match(text, suffix.end()) or _UNIT_POWER.match(text, suffix.end())):
        return suffix.end()
    return None


def technical_values(text):
    """Return ordered numeric lexemes with their nearby operators and units."""
    text = expand_clock_hours(normalize_numeric_notation(text)).translate(_PRINTED_NUMBERS)
    dates = named_dates(text)
    amp_heading = _AMP_SECTION.fullmatch(text)
    values = []
    end = 0
    range_start = ""
    for match in _NUMBER.finditer(text):
        # Unit names containing numeric superscripts may be included in the unit.
        if match.start() < end:
            continue
        if match.start() in dates:
            iso, end = dates[match.start()]
            values.append(["", "", "", (iso, ""), ("date",)])
            range_start = ""
            continue
        gap = text[end:match.start()]
        sign = comparison = ""
        # A lone dash between numeric values joins a range; once preceded by
        # prose or another operator, an immediately preceding sign is unary.
        link = _LINKS.get(gap.strip().lower(), "") if values else ""
        if link != "range":
            unary = _SIGN.search(gap)
            if unary:
                sign = unary[1].replace("−", "-")
                gap = gap[:unary.start()]
            connector = " ".join(gap.lower().split())
            if connector in _RANGE_END.get(range_start, ()):
                link = "range"
            else:
                comp = _COMPARISON.search(gap)
                if comp:
                    comparison = _COMPARATORS.get(comp[1], comp[1])
                    gap = gap[:comp.start()]
                elif phrase := _PHRASE_COMPARISON.search(gap):
                    comparison = _PHRASES[" ".join(phrase[1].lower().split())]
                    gap = gap[:phrase.start()]
                link = _LINKS.get(gap.strip().lower(), "") if values else ""
        decade_end = None if sign or comparison or link else _calendar_decade(text, match, gap)
        if decade_end is not None:
            unit, end = ("decade",), decade_end
        elif amp_heading:
            # A numbered heading for amplifier effects is not a current rating.
            unit, end = None, match.end()
        elif _WITH_PREPOSITION.match(text, match.end()) and (
            _NUMBER_LABEL.search(gap)
            or _NUMBERED_ID.search(text, max(0, match.start() - 4), match.end())
        ):
            # In 'step 5 with the cable ...' the Russian '5 с отключённым
            # кабелем' follows an identifier, not a duration.
            unit, end = None, match.end()
        else:
            unit, end = _unit(text, match.end())
        if unit and len(unit) == 1 and (mode := _VOLTAGE_PREFIX.search(gap)):
            mode_name = mode[1].upper()
            if unit[0] in {"V", "mV", "kV"}:
                unit = (unit[0] + mode_name,)
            elif unit[0] in {"VAC", "VDC", "mVAC", "mVDC", "kVAC", "kVDC"}:
                if not unit[0].endswith(mode_name):
                    unit = (mode_name + "/" + unit[0],)
        postfix = ""
        if bound := _POSTFIX_COMPARISON.match(text, end):
            postfix = _POSTFIX[" ".join(bound[1].lower().split())]
            end = bound.end()
        elif unit and unit[0] not in _NO_UNIT_BOUNDS and (bound := _UNIT_BOUND.match(text, end)):
            postfix = "≤" if bound[1].lower().startswith("max") else "≥"
            end = bound.end()
        if postfix:
            comparison = comparison + "/" + postfix if comparison and comparison != postfix else postfix
        values.append([link, comparison, sign, _number(match), unit])
        if range := _RANGE_START.search(gap):
            range_start = range[1].lower()
        elif link != "×":
            range_start = ""

    for left, right in zip(values, values[1:]):
        if right[0] == "range":
            # '5–12 V' and 'from 5 V to 12 V' describe the same endpoints.
            if left[4] is None:
                left[4] = right[4]
            elif right[4] is None:
                right[4] = left[4]
    return values


def preserves_technical_values(source, target):
    return (
        technical_values(source) == technical_values(target)
        and date_layouts(source) == date_layouts(target)
        and _NUMBERED_ID.findall(source) == _NUMBERED_ID.findall(target)
    )
