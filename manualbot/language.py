import re
from collections import Counter
from fractions import Fraction
from unicodedata import decomposition

# Multi-character panel labels first. Matches are case-sensitive by design.
PANEL = re.compile(r'(?<![\w])(?:MAINS INPUT|LINE IN|HEADPHONES|OVERDRIVE|Effect Selection|Gain Halo|AFL|PFL|VOLUME|INPUT|DRIVE|CLEAN|LOW|MID|HIGH|POWER|EQ|DEBUT BASS)(?![\w])')
SWITCH_STATE = re.compile(r'(?<!\w)(?:OFF|ON)(?!\w)')
PLACEMENT_PREPOSITION = re.compile(r'\b(PLACED\s+)ON(?=\s+(?:THIS|THE|THAT|THESE|THOSE|AN?)\b)')
PROSE_AFTER_LABEL = {
    'POWER': re.compile(r'\s+(?:SUPPLY|CORD|SOURCE|CONSUMPTION|OUTLET)\b'),
    'INPUT': re.compile(r'\s+(?:(?:SIGNAL|LEVEL|IMPEDANCE|VOLTAGE|SENSITIVITY|CURRENT|AND CONTROL INSTRUCTIONS)\b|\(ingresso\))'
                        r'|[ \t]*\r?\n[ \t]*(?:BALANCED|UNBALANCED|JACK)\b', re.I),
    'HIGH': re.compile(r'\s+(?:VOLTAGE|IMPEDANCE|SOUND PRESSURE)\b'),
    'LOW': re.compile(r'\s+(?:VOLTAGE|IMPEDANCE|SOUND PRESSURE)\b'),
}
FRACTION_GLYPHS = '¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞'
FRACTION_VALUE = re.compile(r'\d*[' + FRACTION_GLYPHS + r']')
NUM = re.compile(r'(?<!\d)[+−-]?(?:' + FRACTION_VALUE.pattern + r'|\d+(?:[.,]\d+)?)(?!\d)')
RANGE_DASH = re.compile(r'(?<=\d)[-−](?=\d)')
CRITICAL = re.compile(r'\b(?:safety|warning|caution|danger|voltage|mains|electric|shock|power|earth|ground|plug|watt|impedance|specifications?|input|output|ventilation|fuse|risk|do not|never|volume|speaker)\b', re.I)
EN_PROHIBITION = re.compile(r"\b(?:never|(?:do|must|should|can)\s+not|(?:do|ca)n['’]t|cannot)\b", re.I)
RU_NEGATION = re.compile(r'\b(?:не|ни|нет|нельзя|никогда|невозможно|недопустим\w*|запрещ\w*|избег\w*|воздерж\w*)\b', re.I)
UNITS = {
    'V': ('V', 'В'), 'W': ('W', 'Вт'), 'A': ('A', 'А'), 'mA': ('mA', 'мА'),
    'Hz': ('Hz', 'Гц'), 'kHz': ('kHz', 'кГц'), 'dB': ('dB', 'дБ'),
    'kg': ('kg', 'кг'), 'mm': ('mm', 'мм'), 'Ω': ('Ω', 'Ом', 'ом'),
}
UNIT_PATTERNS = {
    unit: re.compile(r'(' + NUM.pattern + r')\s*(?:' + '|'.join(map(re.escape, variants)) + r')(?!\w)')
    for unit, variants in UNITS.items()
}


def protected(text: str) -> tuple[str, ...]:
    labels = {}
    for match in PANEL.finditer(text):
        label = match.group()
        prose = PROSE_AFTER_LABEL.get(label)
        if prose is None or not prose.match(text, match.end()):
            labels[label] = None
    return tuple(labels)


def switch_positions(text):
    return SWITCH_STATE.findall(PLACEMENT_PREPOSITION.sub(r'\1on', text))


def _number(number: str) -> Fraction:
    number = number.replace(',', '.').replace('−', '-')
    if number[-1] in FRACTION_GLYPHS:
        whole = int(number[:-1].lstrip('+-') or '0')
        _, *points = decomposition(number[-1]).split()
        part = Fraction(''.join(chr(int(point, 16)) for point in points).replace('⁄', '/'))
        return -(whole + part) if number.startswith('-') else whole + part
    return Fraction(number)


def concerns(source: str, target: str, preserve: tuple[str, ...]) -> list[str]:
    out = []
    source_numbers = RANGE_DASH.sub('–', source)
    target_numbers = RANGE_DASH.sub('–', target)
    if re.search(r'\b2\s*(?:[-–]\s*way|vie)\b', source, re.I):
        target_numbers = re.sub(r'\bдвухполосн\w*\b', '2', target_numbers, flags=re.I)
    if Counter(map(_number, NUM.findall(source_numbers))) != Counter(map(_number, NUM.findall(target_numbers))):
        out.append('числа отличаются от оригинала')
    if any(not re.search(r'(?<!\w)' + re.escape(t) + r'(?!\w)', target) for t in preserve):
        out.append('не сохранены обозначения панели')
    if (switch_states := switch_positions(source)) and switch_positions(target) != switch_states:
        out.append('порядок или маркировка положений OFF/ON отличается от оригинала')
    for unit, pattern in UNIT_PATTERNS.items():
        expected = Counter(map(_number, pattern.findall(source_numbers)))
        if expected and expected - Counter(map(_number, pattern.findall(target_numbers))):
            out.append(f'проверьте значения с единицей {unit}')
    if EN_PROHIBITION.search(source) and not RU_NEGATION.search(target):
        out.append('в переводе не найден исходный запрет или отрицание')
    return out
