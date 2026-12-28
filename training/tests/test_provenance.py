import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.tracking.mlflow_utils import tracking
from src.tracking.provenance import dataset_digest, provenance, code_state
from src.training.trainer import fingerprint
from src.tuning.objective import study_signature
from src.utils.config import load


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = load()
        self.cfg["data"]["root"] = str(self.root)
        self.rows = [{"file_name": n, "text": n} for n in ("a.png", "b.png")]
        for row in self.rows:
            (self.root / row["file_name"]).write_bytes(b"original")

    def test_content_order_and_split_identity(self):
        original = dataset_digest(self.root, self.rows, [])
        self.assertNotEqual(original, dataset_digest(self.root, self.rows[::-1], []))
        self.assertNotEqual(original, dataset_digest(self.root, self.rows[:1], self.rows[1:]))
        changed = [dict(row, text="different") for row in self.rows]
        self.assertNotEqual(original, dataset_digest(self.root, changed, []))
        before = study_signature(self.cfg, self.rows, [])
        (self.root / "a.png").write_bytes(b"replacement")
        after = dataset_digest(self.root, self.rows, [])
        self.assertNotEqual(original, after)
        self.assertNotEqual(before, study_signature(self.cfg, self.rows, []))
        self.assertNotEqual(fingerprint(self.cfg, original), fingerprint(self.cfg, after))

    def test_manifest_and_mlflow(self):
        self.cfg["data"].update(source="huggingface", resolved_revision="abc")
        meta = provenance(self.cfg, "digest")
        client = MagicMock()
        with patch.dict("sys.modules", mlflow=client):
            with tracking(self.cfg, self.root, "trial", meta):
                pass
        client.log_params.assert_any_call(meta)
        manifest, = (self.root / "runs").glob("*.json")
        client.log_artifact.assert_any_call(str(manifest))
        record = json.loads(manifest.read_text())
        self.assertEqual(record["config"], self.cfg)
        self.assertEqual(record["dataset_commit"], "abc")
        self.assertEqual(record["dataset_revision"], "v1.0.0")
        self.assertEqual(record["model_revision"], self.cfg["model"]["revision"])
        self.assertEqual(len(record["code_sha256"]), 64)
        self.assertIn("git_commit", record)

    def test_kaggle_source_revision(self):
        (self.root / "source_revision.json").write_text('{"git_commit":"abc","dirty":false}')
        self.assertEqual(code_state(self.root)["git_commit"], "abc")
