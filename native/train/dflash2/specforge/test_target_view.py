#!/usr/bin/env python3
"""target_view.py on small stand-ins for Muse's checkpoints (torch and safetensors; SpecForge
too when it imports, for the check that matters):

    python test_target_view.py            # in the SpecForge venv: ./sf-muse.sh shell

The stand-in has Muse's key names (model.language_model.embed_tokens.weight, lm_head.weight,
a vision tower's patch embedding), two shards with an index, the logit cap in text_config,
a tokenizer. Checked: the view holds one model.safetensors with exactly the embedding and the
head, bit-identical; SpecForge's own TargetWeights opens the view (it refused the symlinked
shards) and resolves both; the cap is gone; tokenizer linked, no shard or index linked; a
second run says current; a view of the first version is replaced; an unknown quantized
table and a foreign directory are refused. From an NVFP4 checkpoint (Muse's own): both
tables dequantized exactly as SGLang 1.0.1's NVFP4 embedding does (in blocks of rows), no
quantization_config left, and SpecForge opens it.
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
        self.assertIn("without NVFP4 scales", r.stderr)
        other = Path(self.tmp.name) / "other"
        other.mkdir()
        (other / "notes.txt").write_text("x")
        r = run(self.src, other)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a view", r.stderr)
        self.assertTrue((other / "notes.txt").is_file())


def quantized(rows, cols, seed):
    """A random ModelOpt NVFP4 table: uint8 codes, E4M3 block scales, an FP32 scale_2."""
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.uint8)
    scale = (torch.rand(rows, cols // 16, generator=g) * 4 + 0.1).to(torch.float8_e4m3fn)
    return packed, scale, torch.tensor([0.0123], dtype=torch.float32)


def sglang_embedding(packed, scale, scale2):
    """SGLang 1.0.1 ModelOptNvFp4EmbeddingMethod.embedding over all rows (its code, restated)."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    rows, half = packed.shape
    hidden = half * 2
    codes = packed.new_empty((rows, hidden))
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    mag = lut[(codes & 0x7).long()]
    vals = torch.where(codes & 0x8 != 0, -mag, mag)
    eff = scale.float() * scale2.float()
    return (vals.view(rows, hidden // 16, 16) * eff.unsqueeze(-1)).view(rows, hidden).to(torch.bfloat16)


class Nvfp4(unittest.TestCase):
    def test_dequant_matches_sglang_in_blocks(self):
        sys.path.insert(0, str(HERE))
        import target_view

        packed, scale, s2 = quantized(37, 64, 1)
        saved = target_view.ROWS
        try:
            target_view.ROWS = 8  # 37 rows: four full blocks and a short one
            got = target_view.dequant_nvfp4(packed, scale, s2, torch.bfloat16)
        finally:
            target_view.ROWS = saved
        self.assertTrue(torch.equal(got, sglang_embedding(packed, scale, s2)))
        # scales stored as raw bytes (uint8) read the same
        got8 = target_view.dequant_nvfp4(packed, scale.view(torch.uint8), s2, torch.bfloat16)
        self.assertTrue(torch.equal(got8, got))

    def test_view_of_an_nvfp4_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "nvfp4", Path(tmp) / "view"
            src.mkdir()
            e, h = quantized(64, 32, 2), quantized(64, 32, 3)
            tensors = {"model.language_model.embed_tokens.weight": e[0],
                       "model.language_model.embed_tokens.weight_scale": e[1],
                       "model.language_model.embed_tokens.weight_scale_2": e[2],
                       "lm_head.weight": h[0], "lm_head.weight_scale": h[1], "lm_head.weight_scale_2": h[2],
                       "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(32, 16, dtype=torch.uint8)}
            save_file(tensors, str(src / "model-00001-of-00001.safetensors"))
            wm = dict.fromkeys(tensors, "model-00001-of-00001.safetensors")
            (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
            (src / "config.json").write_text(json.dumps({
                "model_type": "muse_glimmer",
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
                "text_config": {"final_logit_softcapping": 20.0, "tie_word_embeddings": False}}))
            (src / "tokenizer.json").write_text("{}")
            r = run(src, out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("NVFP4 dequantized", r.stdout)
            got = load_file(str(out / "model.safetensors"))
            self.assertEqual(sorted(got), ["lm_head.weight", "model.language_model.embed_tokens.weight"])
            self.assertTrue(torch.equal(got["model.language_model.embed_tokens.weight"], sglang_embedding(*e)))
            self.assertTrue(torch.equal(got["lm_head.weight"], sglang_embedding(*h)))
            cfg = json.loads((out / "config.json").read_text())
            self.assertNotIn("quantization_config", cfg)
            self.assertNotIn("final_logit_softcapping", cfg["text_config"])
            try:
                from specforge.checkpoint.target import TargetWeights
            except ImportError:
                return
            tw = TargetWeights(str(out))
            self.assertEqual(tw.resolve("embed_tokens").read().dtype, torch.bfloat16)
            self.assertEqual(tuple(tw.resolve("lm_head").read().shape), (64, 32))


if __name__ == "__main__":
    unittest.main()
