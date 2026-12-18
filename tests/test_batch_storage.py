"""Batch exports must not overwrite inputs or claim a sibling file for staging."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf as pdf

from manualbot import auto
from manualbot.archive import write
from manualbot.auto_layout import compose_one


class BatchOutputTests(unittest.TestCase):
    def test_batch_cli_rejects_input_collision_before_extraction_or_billing(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            originals = {folder / 'Guide.pdf': b'original', folder / 'Guide_RU.pdf': b'other original'}
            for p, contents in originals.items():
                p.write_bytes(contents)
            argv = ['auto', str(folder), '--output', str(folder), '--translate']
            with (patch.object(sys, 'argv', argv), patch.object(auto, 'prepare_auto') as prepare,
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc):
                auto.main()
            self.assertEqual(exc.exception.code, 2)
            prepare.assert_not_called()
            self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_batch_export_preserves_neighbor_and_last_result_if_validation_fails(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source, out, cache = folder/'Guide.pdf', folder/'Guide_RU.pdf', folder/'cache'
            with pdf.open() as doc:
                doc.new_page().insert_text((50, 50), 'Connect this cable to the audio input.')
                doc.save(source)
            (checkpoint,) = auto.prepare_auto(source, cache, folder)
            data = json.loads(checkpoint.read_text(encoding='utf8'))
            data.update(ru={k: 'Подключите кабель.' for k in data['source']}, done=True)
            write(checkpoint, data)
            neighbor = folder / 'Guide_RU.part.pdf'
            neighbor.write_bytes(b'independent document')
            compose_one((source, cache, out))
            self.assertEqual(neighbor.read_bytes(), b'independent document')
            original = out.read_bytes()
            files = set(folder.iterdir())
            with patch('manualbot.auto_layout.validate', side_effect=ValueError('fixture')):
                with self.assertRaisesRegex(ValueError, 'fixture'):
                    compose_one((source, cache, out))
            self.assertEqual(out.read_bytes(), original)
            self.assertEqual(set(folder.iterdir()), files)
            self.assertEqual(neighbor.read_bytes(), b'independent document')

    def test_checkpoint_does_not_replace_neighbor(self):
        with TemporaryDirectory() as temp:
            data = Path(temp) / 'page.json'
            neighbor = data.with_suffix('.tmp')
            neighbor.write_text('other file')
            write(data, {'page': 1})
            self.assertEqual(neighbor.read_text(), 'other file')
            self.assertEqual(json.loads(data.read_text()), {'page': 1})
