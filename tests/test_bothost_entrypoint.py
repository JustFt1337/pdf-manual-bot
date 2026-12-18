import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main as launcher


ROOT = Path(__file__).resolve().parents[1]


class BotHostEntrypointTests(unittest.TestCase):
    def test_check_runtime_from_another_working_directory(self):
        with TemporaryDirectory() as work:
            run = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "--check-runtime"],
                cwd=work, capture_output=True, timeout=30, check=False,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(b"PDF Manual Bot runtime OK", run.stdout)

    def test_missing_package_is_a_deployment_error_not_a_raw_traceback(self):
        with TemporaryDirectory() as work:
            only_main = Path(work) / "main.py"
            shutil.copyfile(ROOT / "main.py", only_main)
            run = subprocess.run(
                [sys.executable, str(only_main), "--check-runtime"],
                cwd=work, capture_output=True, timeout=30, check=False,
            )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"manualbot/__main__.py", run.stderr)
        self.assertNotIn(b"ModuleNotFoundError", run.stderr)

    def test_relocated_runtime_preserves_existing_cache_and_explicit_configuration(self):
        with TemporaryDirectory() as work:
            base = Path(work).resolve()
            app, code = base / "app", base / "code"
            old_path = app / "local"
            old_path.mkdir(parents=True)
            code.mkdir()
            for selection, expected in ((None, old_path), (base / "persistent-volume", base / "persistent-volume")):
                env = {"MANUALBOT_LEGACY_APP_DIR": str(app)}
                if selection is not None:
                    env["MANUALBOT_DATA_DIR"] = str(selection)
                with patch.dict(os.environ, env, clear=True):
                    launcher.configure_runtime(code)
                    self.assertEqual(Path(os.environ["MANUALBOT_DATA_DIR"]), expected)
                    self.assertEqual(os.environ["MANUALBOT_AUTO"], "1")
                    self.assertEqual(Path(os.environ["MANUALBOT_OCR_DIR"]), code / "assets" / "ocr")

    def test_isolated_bot_does_not_inherit_legacy_production_cache(self):
        with TemporaryDirectory() as work:
            base = Path(work).resolve()
            (base / "app" / "local").mkdir(parents=True)
            with patch.dict(os.environ, {"MANUALBOT_LEGACY_APP_DIR": str(base / "app"),
                                         "MANUALBOT_TEST_TELEGRAM": "1"}, clear=True):
                launcher.configure_runtime(base / "code")
                self.assertNotIn("MANUALBOT_DATA_DIR", os.environ)
