import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / 'scripts/diagnose_fp32_pilot.py'
spec = importlib.util.spec_from_file_location('private_diagnostic_entrypoint', SCRIPT)
entrypoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entrypoint)


class TestPrivateDiagnosticEntrypoint(unittest.TestCase):
    def test_missing_core_fails_clearly(self):
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'private SeaDino-Core'):
                entrypoint.resolve_core_script(Path(name) / 'public')

    def test_sibling_core_is_resolved(self):
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {}, clear=True):
            root = Path(name)
            core = root / 'SeaDino-Core'
            (core / 'scripts').mkdir(parents=True)
            (core / 'ssl_train.py').touch()
            target = core / 'scripts/diagnose_fp32_pilot.py'
            target.touch()
            self.assertEqual(entrypoint.resolve_core_script(root / 'public'), target)

    def test_environment_override_is_used(self):
        with tempfile.TemporaryDirectory() as name:
            core = Path(name) / 'custom'
            (core / 'scripts').mkdir(parents=True)
            (core / 'ssl_train.py').touch()
            target = core / 'scripts/diagnose_fp32_pilot.py'
            target.touch()
            with patch.dict(os.environ, {'SEADINO_CORE_REPO': str(core)}):
                self.assertEqual(entrypoint.resolve_core_script(Path(name) / 'public'), target)

    def test_missing_training_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            core = Path(name) / 'custom'
            (core / 'scripts').mkdir(parents=True)
            (core / 'scripts/diagnose_fp32_pilot.py').touch()
            with patch.dict(os.environ, {'SEADINO_CORE_REPO': str(core)}):
                with self.assertRaises(ValueError):
                    entrypoint.resolve_core_script(Path(name) / 'public')


if __name__ == '__main__':
    unittest.main()
