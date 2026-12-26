#!/usr/bin/env python3
"""target_view.py on a small stand-in for Muse's BF16 base (torch and safetensors; SpecForge
too when it imports, for the check that matters):

    python test_target_view.py            # in the SpecForge venv: ./sf-muse.sh shell

The stand-in has Muse's key names (model.language_model.embed_tokens.weight, lm_head.weight,
a vision tower's patch embedding), two shards with an index, the logit cap in text_config,
a tokenizer. Checked: the view holds one model.safetensors with exactly the embedding and the
head, bit-identical; SpecForge's own TargetWeights opens the view (it refused the symlinked
shards) and resolves both; the cap is gone; tokenizer linked, no shard or index linked; a
second run says current; a view of the first version is replaced; a quantized base and a
foreign directory are refused.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "target_view.py"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False)


class View(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.src, self.out = t / "base", t / "view"
        self.src.mkdir()
        g = torch.Generator().manual_seed(0)
        self.embed = torch.randn(64, 16, generator=g).to(torch.bfloat16)
        self.head = torch.randn(64, 16, generator=g).to(torch.bfloat16)
        save_file({"model.language_model.embed_tokens.weight": self.embed,
                   "model.vision_tower.patch_embedder.patch_embedding.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
                  str(self.src / "model-00001-of-00002.safetensors"))
        save_file({"lm_head.weight": self.head,
                   "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(16, 16, dtype=torch.bfloat16)},
                  str(self.src / "model-00002-of-00002.safetensors"))
        wm = {"model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
              "model.vision_tower.patch_embedder.patch_embedding.weight": "model-00001-of-00002.safetensors",
              "lm_head.weight": "model-00002-of-00002.safetensors",
              "model.language_model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors"}
        (self.src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
        (self.src / "config.json").write_text(json.dumps({
            "model_type": "muse_glimmer", "tie_word_embeddings": False,
            "text_config": {"vocab_size": 64, "hidden_size": 16, "final_logit_softcapping": 20.0,
                            "output_soft_cap_temp": 20.0, "tie_word_embeddings": False}}))
        (self.src / "tokenizer.json").write_text("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def test_view(self):
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        names = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(names, [".gb10-target-view.json", "config.json", "model.safetensors", "tokenizer.json"])
        self.assertFalse((self.out / "model.safetensors").is_symlink())
        self.assertTrue((self.out / "tokenizer.json").is_symlink())
        got = load_file(str(self.out / "model.safetensors"))
        self.assertEqual(sorted(got), ["lm_head.weight", "model.language_model.embed_tokens.weight"])
        self.assertTrue(torch.equal(got["model.language_model.embed_tokens.weight"], self.embed))
        self.assertTrue(torch.equal(got["lm_head.weight"], self.head))
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertNotIn("final_logit_softcapping", cfg["text_config"])
        self.assertNotIn("output_soft_cap_temp", cfg["text_config"])

        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("is current", r.stdout)

    def test_specforge_opens_the_view(self):
        try:
            from specforge.checkpoint.target import TargetWeights
        except ImportError:
            self.skipTest("SpecForge not importable here")
        self.assertEqual(run(self.src, self.out).returncode, 0)
        tw = TargetWeights(str(self.out))
        self.assertTrue(torch.equal(tw.resolve("embed_tokens").read(), self.embed))
        self.assertTrue(torch.equal(tw.resolve("lm_head").read(), self.head))

    def test_specforge_refused_the_old_view(self):
        try:
            from specforge.checkpoint.target import TargetWeights
        except ImportError:
            self.skipTest("SpecForge not importable here")
        self.out.mkdir()
        for f in self.src.iterdir():
            if f.name != "config.json":
                os.symlink(f, self.out / f.name)
        (self.out / "config.json").write_text((self.src / "config.json").read_text())
        with self.assertRaisesRegex(ValueError, "leaves the checkpoint directory"):
            TargetWeights(str(self.out))

    def test_old_view_replaced(self):
        self.out.mkdir()
        for f in self.src.iterdir():
            if f.name != "config.json":
                os.symlink(f, self.out / f.name)
        (self.out / "config.json").write_text("{}")
        r = run(self.src, self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("old view removed", r.stdout)
        self.assertFalse((self.out / "model.safetensors.index.json").exists())
        self.assertTrue((self.src / "model.safetensors.index.json").is_file())  # the source untouched
        self.assertEqual(len(load_file(str(self.out / "model.safetensors"))), 2)

    def test_refusals(self):
        save_file({"model.language_model.embed_tokens.weight": torch.zeros(64, 8, dtype=torch.uint8)},
                  str(self.src / "model-00001-of-00002.safetensors"))
        r = run(self.src, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unquantized base", r.stderr)
        other = Path(self.tmp.name) / "other"
        other.mkdir()
        (other / "notes.txt").write_text("x")
        r = run(self.src, other)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a view", r.stderr)
        self.assertTrue((other / "notes.txt").is_file())


if __name__ == "__main__":
    unittest.main()
