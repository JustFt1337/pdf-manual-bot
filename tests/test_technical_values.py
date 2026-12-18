import unittest

from manualbot.technical_values import preserves_technical_values


class TechnicalValueTests(unittest.TestCase):
    def test_calendar_decades_do_not_consume_duration_units(self):
        for source, target in (
            ("Based on an early 1980s guitar pedal.", "Основан на гитарной педали начала 1980-х годов."),
            ("The console debuted in the early 2000s.", "Пульт представили в начале 2000-х."),
            ("A processor from the 1990s.", "Процессор 1990-х годов."),
            ("Introduced in the mid-1980s.", "Представлен в середине 1980‑х."),
            ("Wait for 1980s.", "Подождите 1980 секунд."),
            ("Wait for the 1980s delay.", "Выдержите задержку в 1980 секунд."),
            ("Wait at least 1980s.", "Подождите не менее 1980 секунд."),
            ("A unit from the 1990s; wait 1980s.", "Устройство 1990-х годов; подождите 1980 с."),
        ):
            with self.subTest(source=source, target=target):
                self.assertTrue(preserves_technical_values(source, target))
        for source, target in (
            ("Based on an early 1980s guitar pedal.", "Основан на гитарной педали начала 1990-х."),
            ("A processor from the 1990s.", "Процессор 1990 года."),
            ("A processor from the 1990s.", "Процессор 1990 секунд."),
            ("Wait 1980s.", "Подождите 1980."),
            ("Wait 1980s.", "Подождите 1980 миллисекунд."),
            ("Wait 1980s.", "Подождите до 1980-х."),
            ("Wait 1980s.", "Подождите 1990 с."),
        ):
            with self.subTest(source=source, target=target):
                self.assertFalse(preserves_technical_values(source, target))

    def test_rejects_magnitude_unit_boundary_and_operator_changes(self):
        for source, target in (
            ("Use 5 mA", "Подайте 5 А"),
            ("Use 5 milliamperes", "Подайте 5 ампер"),
            ("5 A / 12 V", "5 В / 12 А"),
            ("5 mA", "5"),
            ("5", "5 мА"),
            ("Use 5 V AC", "Подайте 5 В постоянного тока"),
            ("Output: 12 volts DC.", "Выход: 12 В."),
            ("Output: 12 volts DC.", "Выход: 12 В переменного тока."),
            ("Input: AC 12 volts.", "Вход: 12 В постоянного тока."),
            ("Input: 12 V~.", "Вход: 12 В⎓."),
            ("Input: 12 V⎓.", "Вход: 12 В."),
            ("Wait 5 seconds with the cable disconnected.", "Подождите 5 при отключённом кабеле."),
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
            ("Use no higher than 12 V", "Используйте выше 12 В"),
            ("Use not greater than 12 V", "Используйте более 12 В"),
            ("Voltage must be no lower than 12 V", "Напряжение должно быть ниже 12 В"),
            ("5 mA or less", "Не менее 5 мА"),
            ("5 mA max.", "5 мА"),
            ("Do not exceed 5 V.", "Превышайте 5 В."),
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
            ("Output: 12 volts DC.", "Выход: 12 В постоянного тока."),
            ("Output: 12 Vdc.", "Выход: 12 В постоянного тока."),
            ("Output: 12 volts dc.", "Выход: 12 В постоянного тока."),
            ("Wait 5 min.", "Подождите 5 минут."),
            ("Input: AC 12 volts.", "Вход: 12 В переменного тока."),
            ("Input: 12 V~.", "Вход: 12 В переменного тока."),
            ("Output: 12 V⎓.", "Выход: 12 В постоянного тока."),
            ("Repeat step 5 with the cable disconnected.", "Повторите шаг 5 с отключённым кабелем."),
            ("View figure 3 with the cover removed.", "См. рисунок 3 с открытой крышкой."),
            ("Channel 2 with a new setting.", "Канал 2 с новой настройкой."),
            ("Wait 5 seconds with the cable disconnected.", "Подождите 5 с при отключённом кабеле."),
            ("1.5 V/Hz", "1,5 В/Гц"),
            ("1.5 m/s^2", "1,5 м/с²"),
            ("+ 50 °C", "+50 °С"),
            ("Set - 12 dB", "Установите −12 дБ"),
            ("Use <= 12 V", "Используйте ≤12 В"),
            ("Use no more than 12 V", "Используйте не выше 12 В"),
            ("Use no higher than 12 V", "Используйте не выше 12 В"),
            ("Use not greater than 12 V", "Используйте не более 12 В"),
            ("Voltage must be no lower than 12 V", "Напряжение должно быть не ниже 12 В"),
            ("5 mA or less", "Не более 5 мА"),
            ("5 mA max.", "Не более 5 мА"),
            ("Do not exceed 5 V.", "Не превышайте 5 В."),
            ("Use ≤ 5 volts.", "Не превышайте 5 В."),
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
