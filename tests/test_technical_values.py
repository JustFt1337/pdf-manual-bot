import unittest

from manualbot.technical_values import preserves_technical_values


class TechnicalValueTests(unittest.TestCase):
    def test_rejects_magnitude_unit_boundary_and_operator_changes(self):
        for source, target in (
            ("Use 5 mA", "Подайте 5 А"),
            ("Use 5 milliamperes", "Подайте 5 ампер"),
            ("5 A / 12 V", "5 В / 12 А"),
            ("5 mA", "5"),
            ("5", "5 мА"),
            ("Use 5 V AC", "Подайте 5 В постоянного тока"),
            ("24 dB(A)", "24 дБ"),
            ("1 V/Hz", "1 В/кГц"),
            ("3 m/s²", "3 м/с³"),
            ("50%", "50"),
            ("Set 12.5 V", "Установите 12 5 В"),
            ("Set 12.5 V", "Установите 12–5 В"),
            ("Set .5 V", "Установите 5 В"),
            ("Set 1,000 mA", "Установите 1.000 мА"),
            ("Set ½ A", "Установите А"),
            ("12±2 dB", "12 2 дБ"),
            ("❶ 5 V", "❷ 5 В"),
            ("Set − 12 dB", "Установите 12 дБ"),
            ("Set − 12 dB", "Установите + 12 дБ"),
            ("Use < 12 V", "Используйте > 12 В"),
            ("Use ≤12 V", "Используйте <12 В"),
            ("At least 12 V", "Не более 12 В"),
            ("At most 12 V", "12 В"),
            ("Less than 12 V", "Не менее 12 В"),
            ("Use 5–12 V", "Используйте 5, 12 В"),
            ("Use 1e3 V", "Используйте 1 3 В"),
        ):
            with self.subTest(source=source, target=target):
                self.assertFalse(preserves_technical_values(source, target))

    def test_accepts_conservative_notation_equivalences(self):
        for source, target in (
            ("Set 12.5 V", "Установите 12,5 В"),
            ("Set .5 V", "Установите 0,5 В"),
            ("Set 0.125 V", "Установите 0,125 В"),
            ("Set 5 milliamperes", "Установите 5 мА"),
            ("Set 5 mA", "Установите 5 миллиампер"),
            ("Set 5 mA", "Установите 5мА"),
            ("Set µ current to 5 µA", "Установите ток 5 мкА"),
            ("Use 5 V AC", "Подайте 5 В переменного тока"),
            ("1.5 V/Hz", "1,5 В/Гц"),
            ("1.5 m/s^2", "1,5 м/с²"),
            ("+ 50 °C", "+50 °С"),
            ("Set - 12 dB", "Установите −12 дБ"),
            ("Use <= 12 V", "Используйте ≤12 В"),
            ("Use no more than 12 V", "Используйте не выше 12 В"),
            ("Use at least 12 V", "Используйте ≥12 В"),
            ("Maximum of 12 V", "Не более 12 В"),
            ("12±2 dB", "12 ± 2 дБ"),
            ("❶ 5 V", "1 5 В"),
            ("Use 5 V to 12 V", "Используйте 5–12 В"),
            ("Use 5 - 12 V", "Используйте от 5 до 12 В"),
            ("Model X-12: 5–12 V", "Модель X-12: 5–12 В"),
        ):
            with self.subTest(source=source, target=target):
                self.assertTrue(preserves_technical_values(source, target))
