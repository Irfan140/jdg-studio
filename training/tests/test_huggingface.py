import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.dataset import split, Pairs
from src.data.huggingface import digest, read_snapshot
from src.utils.config import arguments


class HubTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = self.root / "commit"
        (self.snapshot / "data").mkdir(parents=True)
        self.cache = self.root / "cache"
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        self.png = buf.getvalue()
        self.write()

    def write(self, filename="images/train.png", bad_hash=False):
        lines = []
        for name in ("train", "validation"):
            row = dict(file_name=filename if name == "train" else "images/validation.png",
                       text=name, image={"bytes": self.png},
                       sha256="bad" if bad_hash else hashlib.sha256(self.png).hexdigest())
            path = f"data/{name}-00000-of-00001.parquet"
            pq.write_table(pa.Table.from_pylist([row]), self.snapshot / path)
            lines.append(f"{digest(self.snapshot / path)}  {path}")
        (self.snapshot / "SHA256SUMS").write_text("\n".join(lines))

    def test_train_and_tune_preserve_hub_splits_and_repair_cache(self):
        with patch("huggingface_hub.snapshot_download", return_value=str(self.snapshot)) as download, \
             patch("huggingface_hub.constants.HF_HOME", str(self.cache)), \
             patch("sys.argv", ["run", "--source", "huggingface", "--revision", "v1.0.0"]):
            for tuning in (False, True):
                cfg, _ = arguments(tuning)
                train, val = split(cfg, verify=True)
                self.assertEqual(download.call_args.kwargs["revision"], "v1.0.0")
                self.assertEqual([r["text"] for r in train], ["train"])
                self.assertEqual([r["text"] for r in val], ["validation"])
                self.assertEqual(Pairs(train, cfg["data"])[0][1], "train")
                cached = Path(cfg["data"]["root"]) / train[0]["file_name"]
                self.assertEqual(cached.read_bytes(), self.png)
                cached.write_bytes(b"damaged")

    def test_reject_corrupt_shard_and_image(self):
        (self.snapshot / "data/train-00000-of-00001.parquet").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_snapshot(self.snapshot, self.cache)
        self.write(bad_hash=True)
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_snapshot(self.snapshot, self.cache)

    def test_reject_unsafe_paths_and_overlap(self):
        for name in ("images/../../escape.png", "images/validation.png"):
            self.write(filename=name)
            with self.assertRaisesRegex(ValueError, "Invalid or repeated"):
                read_snapshot(self.snapshot, self.cache)
