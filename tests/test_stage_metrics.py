from unittest import TestCase

from manualbot.telegram_ui import stage_metrics


class StageMetricsTest(TestCase):
    def test_reports_api_time_and_tokens_separately_from_local_cache(self):
        text = stage_metrics({'1. Анализ': {
            'requests': 14, 'elapsed_seconds': 251.049, 'wall_seconds': 251.818,
            'prompt_tokens': 84824, 'completion_tokens': 8119, 'usage_responses': 13,
            'cached': 18, 'cached_visual': 16, 'network_retries': 1,
        }})
        self.assertIn('251.82 с всего · API: 14 попыток за 251.05 с', text)
        self.assertIn('токены API: 84824 вх. / 8119 вых. (данные по 13/14)', text)
        self.assertIn('локальный кэш: 18 (с изображениями: 16)', text)
        self.assertIn('повторы связи: 1', text)

    def test_cache_only_does_not_display_api_token_usage(self):
        text = stage_metrics({'1. Анализ': {
            'requests': 0, 'elapsed_seconds': 0, 'wall_seconds': 0.76,
            'prompt_tokens': 0, 'completion_tokens': 0, 'usage_responses': 0,
            'cached': 38,
        }})
        self.assertIn('без запросов к API · локальный кэш: 38', text)
        self.assertNotIn('токены API', text)

    def test_unknown_usage_is_not_reported_as_zero(self):
        text = stage_metrics({'1. Анализ': {
            'requests': 1, 'elapsed_seconds': 3, 'wall_seconds': 3.1,
            'prompt_tokens': 0, 'completion_tokens': 0, 'usage_responses': 0,
            'visual_requests': 1,
        }})
        self.assertIn('шлюз не сообщил расход токенов', text)
        self.assertIn('API с изображениями: 1', text)
