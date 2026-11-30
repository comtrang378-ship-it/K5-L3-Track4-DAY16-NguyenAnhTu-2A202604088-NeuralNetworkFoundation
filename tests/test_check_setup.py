import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import check_setup
import labkit


class CheckSetupTest(unittest.TestCase):
    def check_training(self, accuracy, *, diverged=False, expected_exit=0):
        result = SimpleNamespace(val_acc=accuracy, seconds=1, diverged=diverged)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            for name in ("features.npz", "images.npz"):
                (root / "data" / name).touch()
            # Giả lập đủ thư viện để test không phụ thuộc máy (vd. thiếu jupyterlab).
            with patch.object(check_setup, "ROOT", root), patch.object(check_setup, "co_thu_vien", return_value=True), \
                    patch.object(labkit, "load_data"), \
                    patch.object(labkit, "set_log"), patch.object(labkit, "set_student"), \
                    patch.object(labkit, "run", return_value=result), contextlib.redirect_stdout(output):
                if expected_exit:
                    with self.assertRaises(SystemExit) as error:
                        check_setup.main()
                    self.assertEqual(error.exception.code, expected_exit)
                else:
                    check_setup.main()
        return output.getvalue()

    def test_low_accuracy_blocks_readiness(self):
        for accuracy in (3.1, 50.0):
            with self.subTest(accuracy=accuracy):
                stdout = self.check_training(accuracy, expected_exit=1)
                self.assertIn("[THIẾU] huấn luyện thử", stdout)
                self.assertNotIn("Sẵn sàng", stdout)

    def test_divergence_blocks_readiness_even_with_good_recorded_accuracy(self):
        stdout = self.check_training(90.0, diverged=True, expected_exit=1)
        self.assertIn("phân kỳ", stdout)
        self.assertNotIn("Sẵn sàng", stdout)

    def test_passing_training_is_ready(self):
        stdout = self.check_training(90.0)
        self.assertIn("[OK] huấn luyện thử", stdout)
        self.assertIn("Sẵn sàng", stdout)
