"""Conservative numeric and unit comparison for proposed manual translations.

Compare source notation, not arbitrary mathematical equivalence. In particular,
changing SI prefixes or units is not allowed, even if the new value is equal.
Only recognized units/operators are checked; this is not a semantic review.
"""

import re

# These are case-sensitive symbols. Case distinguishes SI prefixes, and lower-
# case Cyrillic 'в' and English 'a' often begin a sentence, not a unit.
_SYMBOL_ALIASES = {
    "V": ("V", "В"),
    "mV": ("mV", "мВ"),
    "kV": ("kV", "кВ"),
    "VAC": ("VAC", "V AC", "В AC", "В перем. тока", "В переменного тока"),
    "VDC": ("VDC", "V DC", "В DC", "В пост. тока", "В постоянного тока"),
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
          "maximum", "maximum of", "не более", "не больше", "не выше", "максимум"),
    "≥": ("at least", "no less than", "not less than", "no fewer than",
          "minimum", "minimum of", "не менее", "не меньше", "не ниже", "минимум"),
    "<": ("less than", "lower than", "менее", "меньше", "ниже"),
    ">": ("more than", "greater than", "higher than", "более", "больше", "выше"),
    "≈": ("approximately", "приблизительно", "примерно"),
}
_PHRASES = {p: op for op, aliases in _PHRASES_BY_COMPARATOR.items() for p in aliases}
_PHRASE_COMPARISON = re.compile(
    rf"(?<!\w)({_alternatives(_PHRASES)}){_HSPACE}*$", re.I
)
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
        if power := _UNIT_POWER.match(text, end):
            terms.append("^" + _SUPERSCRIPTS.get(power[1], power[1][-1]))
            end = power.end()
        operator = _UNIT_CHAIN.match(text, end)
        unit = _UNIT.match(text, operator.end()) if operator else None
        if unit:
            terms.append("/" if operator[1] == "/" else "·")
    return tuple(terms), end


def technical_values(text):
    """Return ordered numeric lexemes with their nearby operators and units."""
    text = text.translate(_PRINTED_NUMBERS)
    values = []
    end = 0
    for match in _NUMBER.finditer(text):
        # Unit names containing numeric superscripts may be included in the unit.
        if match.start() < end:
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
            comp = _COMPARISON.search(gap)
            if comp:
                comparison = _COMPARATORS.get(comp[1], comp[1])
                gap = gap[:comp.start()]
            elif phrase := _PHRASE_COMPARISON.search(gap):
                comparison = _PHRASES[" ".join(phrase[1].lower().split())]
                gap = gap[:phrase.start()]
            link = _LINKS.get(gap.strip().lower(), "") if values else ""
        unit, end = _unit(text, match.end())
        values.append([link, comparison, sign, _number(match), unit])

    for left, right in zip(values, values[1:]):
        if right[0] == "range":
            # '5–12 V' and 'from 5 V to 12 V' describe the same endpoints.
            if left[4] is None:
                left[4] = right[4]
            elif right[4] is None:
                right[4] = left[4]
    return values


def preserves_technical_values(source, target):
    return technical_values(source) == technical_values(target)
