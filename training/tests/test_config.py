import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from src.utils.config import apply_params, load, validate


class ConfigTest(unittest.TestCase):
    def test_bad_settings(self):
        for section, key, value in [
            ("model", "rank", 0), ("model", "alpha", None),
            ("model", "revision", "main"), ("model", "targets", []),
            ("data", "validation_fraction", 1), ("data", "workers", -1),
            ("data", "resolution", 511), ("data", "source", "unknown"),
            ("tuning", "min_lr", 1.0), ("tuning", "alpha_ratios", [0.123]),
            ("selection", "prompts", ["same", "same"]),
            ("evaluation", "steps", True), ("mlflow", "enabled", "false"),
            ("data", "typo", 1),
        ]:
            with self.subTest(section=section, key=key):
                cfg = load()
                cfg[section][key] = value
                with self.assertRaises(ValidationError):
                    validate(cfg)

    def test_source_requirements(self):
        cfg = load()
        del cfg["data"]["root"]
        with self.assertRaisesRegex(ValidationError, "local data"):
            validate(cfg)
        cfg["data"]["source"] = "huggingface"
        validate(cfg)
        del cfg["data"]["revision"]
        with self.assertRaisesRegex(ValidationError, "revision"):
            validate(cfg)

    def test_reject_invalid_saved_parameters_before_applying(self):
        cfg = load()
        with self.assertRaisesRegex(ValidationError, "learning_rate"):
            apply_params(cfg, dict(rank=4, alpha=8, gradient_accumulation=2,
                                   learning_rate=float("inf")))
        self.assertEqual(cfg, load())

    def check_cli(self, script, *args, error=None):
        result = subprocess.run([sys.executable, script, "--check-config", *args],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        if error:
            self.assertIn(error, result.stderr)
        else:
            self.assertIn("Configuration valid", result.stdout)

    def test_cli_overrides_before_data_and_gpu(self):
        self.check_cli("train.py", "--data", "absent-folder")
        self.check_cli("tune.py", "--source", "huggingface", "--trials", "2")
        self.check_cli("evaluate.py", "--strength", "0")
        self.check_cli("train.py", "--lr", "nan", error="learning_rate")
        self.check_cli("tune.py", "--trials", "0", error="tuning.trials")
        self.check_cli("evaluate.py", "--prompt", " ", error="evaluation.prompts")

    def test_invalid_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "train.yaml"
            config.write_text("[]")
            self.check_cli("train.py", "--config", str(config), error="YAML mapping")
