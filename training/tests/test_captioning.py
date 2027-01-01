import base64
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from caption import merge, select
from kaggle.build_captioning import TARGET, build, snapshot
from prepare_dataset import read
from src.captioning.checkpoint import initialise, restore
from src.captioning.generator import batches, run
from src.captioning.validator import Settings, flags, parse_answer


class CaptionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = [dict(file_name=str(i), text="old", split="train") for i in range(5)]
        self.cfg = Settings(model="test", revision="a"*40, gpus=2, batch_size=2,
                            seed=42, max_new_tokens=32)

    def test_sampling(self):
        rows = self.rows + [dict(file_name="held", split="validation")]
        self.assertEqual(select(rows, [rows[2]], 1, 42), [rows[2]])
        self.assertEqual(len(select(rows, [], None, 42)), 5)
        with self.assertRaises(ValueError):
            select(rows, [rows[-1]], 1, 42)
        pilot = read(Path("review/caption-pilot-ids.csv"))
        self.assertEqual(len(set(r["file_name"] for r in pilot)), 100)
        sizes = Counter(r["cluster"] for r in pilot)
        self.assertEqual(len(sizes), 16)
        self.assertEqual(set(sizes.values()), {6, 7})

    def test_settings_and_flags(self):
        with self.assertRaises(ValueError):
            Settings(**dict(self.cfg.model_dump(), gpus=0))
        self.assertIn("clip_limit", flags("A pair of earrings.", 78))
        self.assertIn("material_claim", flags("A pair of diamond earrings.", 10))
        self.assertFalse(flags("A pair of gold-tone earrings with a diamond-shaped pendant below each hoop and a row of clear stones along the rim.", 21))

    def test_resume_and_merge(self):
        initialise(self.out, {"run": 1}, False)
        with self.assertRaises(ValueError):
            initialise(self.out, {"run": 2}, True)
        initialise(self.out, {"run": 1}, True)
        answer = json.dumps(dict(tone="gold-tone", style="drop", top="round disc",
                                 middle="", bottom="green bead",
                                 caption="A pair of gold-tone drop earrings with round discs above green beads."))
        def fake(rows):
            batches(rows, self.out, self.out, 2, lambda paths, prompt=None: [answer]*len(paths),
                    lambda text: {"input_ids": [1]})
        fake(self.rows[:1])
        with self.assertRaises(ValueError):
            merge(self.out, self.rows)
        with patch("torch.cuda.device_count", return_value=2), patch("torch.multiprocessing.spawn") as spawn:
            run(self.rows, self.out, self.out, self.cfg, None)
            shards = spawn.call_args.kwargs["args"][0]
        self.assertEqual(shards, [self.rows[1::2], self.rows[2::2]])
        for shard in shards:
            fake(shard)
        merge(self.out, self.rows)
        result = read(self.out / "review.csv")
        self.assertEqual([r["file_name"] for r in result], list("01234"))
        self.assertTrue(all("repeated" in r["flags"] for r in result))
        self.assertEqual(restore(self.out, self.rows[0])["original"], "old")

    def test_structured_review(self):
        data = dict(tone="gold-tone", style="drop", top="", middle="straight bar",
                    bottom="white bead", caption="A pair of gold-tone hoop earrings with red beads.")
        text, parts, issues = parse_answer("```json\n" + json.dumps(data) + "\n```")
        self.assertEqual(parts["bottom"], "white bead")
        self.assertIn("check_hoop", issues)
        self.assertIn("unsupported_detail", issues)
        self.assertEqual(text, data["caption"])
        for bad in ("", "truncated", '{"caption":"Only a caption"}'):
            self.assertEqual(parse_answer(bad), ("", {}, ["invalid_structure"]))

    def test_pilot_failure_modes(self):
        text = "A pair of dolphin earrings with eight pearls and a hook clasp."
        self.assertTrue({"check_count", "check_motif", "material_claim", "check_construction"}
                        <= set(flags(text, 18)))

    def test_invalid_response_preserved(self):
        initialise(self.out, {}, False)
        batches(self.rows[:1], self.out, self.out, 1, lambda paths, prompt=None: ["truncated"], None)
        merge(self.out, self.rows[:1])
        record = read(self.out / "review.csv")[0]
        self.assertEqual(record["proposed"], "")
        self.assertEqual(record["flags"], "invalid_structure")
        self.assertEqual(restore(self.out, self.rows[0])["raw"], "truncated")

    def test_retry_prefers_clean_caption_and_preserves_attempts(self):
        initialise(self.out, {}, False)
        good = "A pair of gold-tone drop earrings with round discs above long slender chains ending in small green beads."
        def reply(text):
            return json.dumps(dict(tone="gold-tone", style="drop", top="round discs",
                                   middle="long chains", bottom="green beads", caption=text))
        short = reply("A pair of gold-tone drop earrings with pearls.")
        attempts = iter([short, reply(good), short, "bad", reply(good)])
        def generate(paths, prompt=None):
            return [next(attempts)]
        batches(self.rows[:3], self.out, self.out, 1, generate, lambda s: {"input_ids": [1]})
        merge(self.out, self.rows[:3])
        result = read(self.out / "review.csv")
        self.assertEqual([r["selected_attempt"] for r in result], ["2", "1", "1"])
        self.assertEqual([r["attempt_count"] for r in result], ["2", "2", "1"])
        self.assertEqual(restore(self.out, self.rows[0])["attempts"][0]["raw"], short)
        self.assertEqual(result[0]["first_flags"].split("|")[:3], ["check_omitted_colour", "length", "material_claim"])

    def test_review_hints_do_not_trigger_rewrites(self):
        initialise(self.out, {}, False)
        raw = json.dumps(dict(tone="gold-tone", style="drop", top="pink discs",
                              middle="", bottom="two green beads",
                              caption="A pair of gold-tone earrings with two green beads."))
        answers = iter([raw])
        batches(self.rows[:1], self.out, self.out, 1, lambda paths: [next(answers)],
                lambda text: {"input_ids": [1]})
        record = restore(self.out, self.rows[0])
        self.assertCountEqual(record["flags"], ["length", "check_count", "check_omitted_colour"])

    def test_material_and_selection(self):
        from src.captioning.generator import rank
        self.assertIn("material_claim", flags("A pair of gold earrings.", 8))
        self.assertNotIn("material_claim", flags("A pair of silver-tone earrings.", 8))
        self.assertLess(rank(dict(flags=["missing_parts", "check_count"])), rank(dict(flags=["length"])))
        self.assertLess(rank(dict(flags=["length"])), rank(dict(flags=["material_claim"])))

    def test_placement(self):
        record = dict(tone="gold-tone", style="drop", top="red bead", middle="chain",
                      bottom="green bead", caption="A pair of earrings with red beads at the bottom.")
        self.assertIn("check_placement", parse_answer(json.dumps(record))[2])
        record["caption"] = record["caption"].replace("bottom", "top")
        self.assertNotIn("check_placement", parse_answer(json.dumps(record))[2])

    def test_nf4_skips_nested_vision_projections(self):
        from src.captioning.model import configure_t4_nf4

        quant = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                     llm_int8_skip_modules=["visual", "lm_head"])
        configure_t4_nf4(quant)
        self.assertEqual(quant["bnb_4bit_compute_dtype"], "float16")
        self.assertEqual(quant["llm_int8_skip_modules"], ["visual", "lm_head", "model.visual"])

    def test_mixed_patch_weights_on_t4(self):
        import torch
        from src.captioning.model import align_t4_weights, verify_patch_precision

        proj = torch.nn.Conv3d(3, 4, 1).half()
        proj.weight.data = proj.weight.data.bfloat16()
        packed = torch.nn.Parameter(torch.tensor([42], dtype=torch.uint8), requires_grad=False)
        proj.register_parameter("packed", packed)
        proj.register_buffer("scale", torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "FP16 patch projection"):
            verify_patch_precision(proj)
        align_t4_weights(proj)
        verify_patch_precision(proj)
        pixels = torch.ones(1, 3, 2, 2, 2, dtype=proj.weight.dtype)
        self.assertEqual(proj(pixels).dtype, torch.float16)
        self.assertEqual(proj.packed.dtype, torch.uint8)
        self.assertEqual(proj.scale.dtype, torch.float32)

    def test_dual_t4(self):
        import yaml
        from src.captioning.model import dual_t4_map

        settings = yaml.safe_load(Path("configs/captioning-32b.yaml").read_text())
        cfg = Settings(**settings)
        with self.assertRaises(ValueError):
            Settings(**dict(settings, gpus=1))
        mapping = dual_t4_map(64)
        self.assertEqual([mapping[f"model.language_model.layers.{i}"] for i in range(64)],
                         [0]*30 + [1]*34)
        with patch("torch.cuda.device_count", return_value=1), self.assertRaises(RuntimeError):
            run(self.rows[:1], self.out, self.out, cfg, None)
        with patch("torch.cuda.device_count", return_value=2), patch("torch.cuda.max_memory_allocated", return_value=0), patch("src.captioning.model.Captioner") as model, patch("src.captioning.generator.batches") as batch:
            run(self.rows[:1], self.out, self.out, cfg, None)
            model.assert_called_once_with(cfg, "cuda:0")
            batch.assert_called_once()

    def test_notebook(self):
        notebook = json.loads(TARGET.read_text())
        self.assertEqual(notebook, build())
        self.assertIn("captions-32b-v4-{LIMIT}", "".join(notebook["cells"][2]["source"]))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "kaggle", "exec")
        with ZipFile(io.BytesIO(base64.b64decode(snapshot()))) as archive:
            self.assertIn("versions.json", archive.namelist())
            self.assertFalse(any(".env" in p or "outputs/" in p for p in archive.namelist()))
