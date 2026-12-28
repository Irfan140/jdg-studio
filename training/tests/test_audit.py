from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from types import SimpleNamespace

from src.auditing import images, captions, semantic
from src.auditing.integrity import inspect_local


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "images").mkdir()
        self.path = self.root / "images/example.png"
        Image.new("RGB", (32, 32), "yellow").save(self.path)

    def test_integrity_collects_bad_records_without_writing_images(self):
        before = self.path.read_bytes()
        (self.root / "images/bad.png").write_bytes(b"bad")
        rows = ["bad-json", json.dumps({"file_name": "images/example.png", "text": " "}),
                json.dumps({"file_name": "images/bad.png", "text": "earrings"}),
                json.dumps({"file_name": "../missing.png", "text": "pair"})]
        (self.root / "metadata.jsonl").write_text("\n".join(rows))
        self.assertEqual([r["line"] for r in inspect_local(self.root)["errors"]], [1, 2, 3, 4])
        self.assertEqual(self.path.read_bytes(), before)

    @unittest.skipUnless(find_spec("scipy"), "Install requirements-audit.txt")
    def test_pixel_and_byte_matches_are_distinct(self):
        photo = images.inspect_image(self.path)
        copy = self.root / "copy.png"
        with Image.open(self.path) as original:
            original.save(copy, compress_level=0)
        records = [dict(photo, file_name="a", split="train"),
                   dict(photo, file_name="b", split="train"),
                   dict(images.inspect_image(copy), file_name="c", split="validation")]
        pairs = list(images.duplicates(records, 0))
        self.assertEqual([r["kind"] for r in pairs], ["bytes", "pixels", "pixels"])
        self.assertEqual([r["cross_split"] for r in pairs], [False, True, True])

    def test_caption_overlap_and_mentions(self):
        rows = [dict(text=text, flags=[], split=split) for split, text in [
            ("train", "Green hearts on hoops"), ("validation", "Green hearts on hoops"),
            ("validation", "red beads on jhumkas"), ("validation", "red beads on jhumkas")]]
        captions.analyse(rows)
        self.assertEqual([i for i, r in enumerate(rows) if "caption_overlap" in r["flags"]], [1])
        terms = {r["term"]: r["count"] for r in captions.distribution(rows)}
        self.assertEqual(terms["green heart hoop"], 2)
        self.assertEqual(terms["red bead jhumka"], 2)

    @unittest.skipUnless(find_spec("sklearn"), "Install requirements-audit.txt")
    def test_clusters_exclude_self(self):
        vectors = np.array([[1., 0.], [0., 1.], [.8, .6]])
        labels, _, nearest, _ = semantic.cluster(vectors, SimpleNamespace(clusters=2, seed=42))
        self.assertEqual(len(set(labels)), 2)
        self.assertEqual(nearest.tolist(), [2, 2, 0])

    def test_pixel_ranking_prioritises_matching_photos(self):
        Image.new("RGB", (32, 32), "black").save(self.root / "other.png")
        name = "images/example.png"
        pairs = [dict(left=name, right=other, distance=0) for other in ("other.png", name)]
        ranked = images.rank_pairs(pairs, self.root)
        self.assertEqual([p["rgb_mae"] for p in ranked], [0, 170])

    def test_cached_features_must_match_manifest_length(self):
        cache = self.root / "cache.npz"
        np.savez(cache, images=np.ones((1, 2)), scores=[1.], lengths=[3])
        with self.assertRaisesRegex(ValueError, "Invalid CLIP cache"):
            semantic.features([{}, {}], self.root, None, cache)

    @unittest.skipUnless(find_spec("scipy"), "Install requirements-audit.txt")
    def test_core_audit_reports_cross_split_matches(self):
        from unittest.mock import patch
        import audit

        records = []
        for i in range(12):
            name = f"images/{i}.png"
            (self.root / name).write_bytes(self.path.read_bytes())
            records.append(json.dumps(dict(file_name=name, text="Gold hoops")))
        (self.root / "metadata.jsonl").write_text("\n".join(records))
        with tempfile.TemporaryDirectory() as folder:
            args = ["audit.py", "--data", str(self.root), "--output", folder]
            with patch("sys.argv", args):
                audit.main()
            out = Path(folder) / "core"
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["cross_split_pairs"], 11)
            self.assertEqual(summary["cross_split_validation_images"], 1)
            self.assertEqual(summary["validation_caption_overlap"], 1)
            self.assertFalse(summary["matches_v1"])
            self.assertTrue((out / "cross.jpg").exists())
            self.assertIn("cross.jpg", (out / "report.html").read_text())
