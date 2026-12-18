import unittest

from manualbot.technical_values import preserves_technical_values


class WingNumericNotationTests(unittest.TestCase):
    def test_calendar_dates_and_numbered_amplifier_heading(self):
        examples = (
            ("October 20, 2025", "20 октября 2025 г.", True),
            ("Released on February 29, 2024. Rating: 5 g.", "Выпуск 29 февраля 2024 года. Масса: 5 г.", True),
            ("October 20, 2025", "20 ноября 2025 г.", False),
            ("October 20, 2025", "21 октября 2025 г.", False),
            ("October 20, 2025", "20 октября 2026 г.", False),
            ("February 30, 2025", "2 марта 2025 г.", False),
            ("October 20, 2025; 10 V", "20 октября 2025 г.; 12 В", False),
            ("11.10 Amp Simulations", "11.10 Эмуляции усилителей", True),
            ("11.10 Amp Simulations", "11.11 Эмуляции усилителей", False),
            ("11.10 amp maximum", "11,10 без единицы", False),
            ("Based on a famous 1960s American-made amplifier.", "На основе лампового усилителя 1960-х годов.", True),
            ("Based on a famous 1960s American-made amplifier.", "На основе лампового усилителя 1970-х годов.", False),
            ("Program a delay of 1960s.", "Установите задержку 1960 с.", True),
        )
        self._verify(examples)

    def test_ranges_and_upper_bounds_still_require_the_same_values(self):
        examples = (
            ("From 2x2 up to 48x48 channels.", "От 2×2 до 48×48 каналов.", True),
            ("From 2x2 up to 48x48 channels.", "От 2×2 до 48×46 каналов.", False),
            ("From 2x2 up to 48x48 channels.", "2×2, 48×48 каналов.", False),
            ("Choose between -80 dB and -40 dB.", "Выберите от −80 дБ до −40 дБ.", True),
            ("Choose between -80 dB and -40 dB.", "Выберите между −80 дБ и −40 дБ.", True),
            ("Choose between -80 dB and -40 dB.", "Выберите от −80 дБ до 40 дБ.", False),
            ("Set -80 dB and -40 dB.", "Установите от −80 дБ до −40 дБ.", False),
            ("Limited to a maximum of 50 milliseconds.", "Ограничено максимумом в 50 миллисекунд.", True),
            ("Limited to a maximum of 50 milliseconds.", "Установлено ровно 50 миллисекунд.", False),
            ("Supports cards of up to 32 GB.", "Поддерживает карты объёмом до 32 GB.", True),
            ("Supports cards of up to 32 GB.", "Поддерживает карты объёмом не менее 32 GB.", False),
            ("Supports cards of up to 32 GB.", "Поддерживает карты объёмом 32 GB.", False),
        )
        self._verify(examples)

    def _verify(self, examples):
        for source, target, expected in examples:
            with self.subTest(source=source, target=target):
                self.assertEqual(preserves_technical_values(source, target), expected)
