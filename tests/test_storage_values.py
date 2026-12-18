import unittest

from manualbot.recovery import translation_issue
from manualbot.technical_values import preserves_technical_values


class StorageValueTests(unittest.TestCase):
    def test_explicit_identifiers_with_a_preposition_are_not_seconds(self):
        for src, ru in [
            ("Compare MAIN1 with other buses.", "Сравните MAIN1 с другими шинами."),
            ("Format as FAT32 with a cluster size of 32 kB.", "Форматируйте в FAT32 с кластером 32 кБ."),
            ("FAT16 with CHS addressing.", "FAT16 с адресацией CHS."),
            ("Set a 2 s pause.", "Задайте 2 с паузы."),
        ]:
            with self.subTest(src=src):
                self.assertIsNone(translation_issue(src, ru))
        for src, ru in [
            ("Compare MAIN1 with other buses.", "Сравните MAIN2 с другими шинами."),
            ("Use FAT32 with a cluster.", "Используйте FAT16 с кластером."),
            ("Read FAT32.", "Считайте данные с FAT 32."),
            ("Wait 2 seconds.", "Подождите 2."),
            ("Wait 32 seconds.", "Подождите 32."),
            ("Use a timeout of 32.", "Установите интервал 32 с ожидания."),
        ]:
            with self.subTest(src=src):
                self.assertEqual(translation_issue(src, ru), "technical-values")

    def test_cluster_and_capacity_unit_identity(self):
        for a,b in [
            ("32 kB", "32 КБ"), ("32 GB", "32 гигабайта"),
            ("2 gigabits", "2 Гбит"), ("64 KiB", "64 КиБ"),
            ("5 MB/s", "5 МБ/с"),
        ]:
            with self.subTest(a=a,b=b):
                self.assertTrue(preserves_technical_values(a, b))
        for a,b in [
            ("32 kB", "32 Кбит"), ("32 kB", "32 МБ"), ("32 kB", "32 КиБ"),
            ("32 GB", "32"), ("32 GiB", "32 ГБ"), ("2 Gb", "2 ГБ"),
            ("5 MB/s", "5 МБ"), ("32 kB; 32 GB", "32 ГБ; 32 КБ"),
            ("32 GB", "32 Гб"),
            ("32 KB", "32 kB"),
        ]:
            with self.subTest(a=a,b=b):
                self.assertFalse(preserves_technical_values(a, b))
