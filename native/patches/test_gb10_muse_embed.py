#!/usr/bin/env python3
"""CPU tests for gb10_muse_embed (no torch, no GPU, no SGLang):

    python3 patches/test_gb10_muse_embed.py
    GB10_SGLANG_SRC=/path/to/sglang/python python3 patches/test_gb10_muse_embed.py   # also the real sources

Stand-ins for SGLang 1.0.1's ModelOptMixedPrecisionConfig (its embedding
branch: the NVFP4 method only for "NVFP4") and the embedding classes: with
the patch a W4A16_NVFP4 embedding gets the NVFP4 embedding method with the
W4A16 config; the head, other algorithms, excluded or skipped layers and
anything the config already quantizes are untouched; applying twice wraps
once. With GB10_SGLANG_SRC the anchors the patch relies on are checked in
the real 1.0.1 sources. On the Spark, capture.log has "Muse embed:
...embed_tokens is W4A16_NVFP4" and the server loads.
"""

import os
import re
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gb10_muse_embed  # noqa: E402


class VocabParallelEmbedding:
    pass


class ParallelLMHead(VocabParallelEmbedding):
    pass


class Linear:
    pass


class EmbedMethod:
    def __init__(self, cfg):
        self.cfg = cfg


class A16Head:
    def __init__(self, cfg):
        self.cfg = cfg


def fake_modules():
    embed = types.ModuleType(gb10_muse_embed.EMBED_MODULE)
    embed.VocabParallelEmbedding = VocabParallelEmbedding
    embed.ParallelLMHead = ParallelLMHead

    mod = types.ModuleType(gb10_muse_embed.TARGET_MODULE)

    def is_layer_skipped(prefix, exclude, packed):
        return prefix in (exclude or [])

    class ModelOptMixedPrecisionConfig:
        def __init__(self, layers, exclude=(), excluded=()):
            self.quantized_layers = layers
            self.exclude_modules = list(exclude)
            self.packed_modules_mapping = None
            self._excluded = set(excluded)
            self.nvfp4_config = "nvfp4"
            self.nvfp4a16_config = "nvfp4a16"

        def _resolve_quant_algo(self, prefix):
            info = self.quantized_layers.get(prefix)
            return info["quant_algo"].upper() if info else None

        def is_layer_excluded(self, prefix):
            return prefix in self._excluded

        def get_quant_method(self, layer, prefix):  # SGLang 1.0.1, reduced
            algo = self._resolve_quant_algo(prefix)
            if isinstance(layer, ParallelLMHead):
                return A16Head(self.nvfp4a16_config) if algo == "W4A16_NVFP4" else None
            if isinstance(layer, VocabParallelEmbedding):
                if is_layer_skipped(prefix, self.exclude_modules, None) or self.is_layer_excluded(prefix):
                    return None
                if algo == "NVFP4":
                    return EmbedMethod(self.nvfp4_config)
                return None
            return None

    mod.ModelOptMixedPrecisionConfig = ModelOptMixedPrecisionConfig
    mod.ModelOptNvFp4EmbeddingMethod = EmbedMethod
    mod.is_layer_skipped = is_layer_skipped
    return mod, embed


MUSE = {
    "model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
    "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
    "model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
}


class Patch(unittest.TestCase):
    def setUp(self):
        self.mod, self.embed = fake_modules()
        self.saved = sys.modules.get(gb10_muse_embed.EMBED_MODULE)
        sys.modules[gb10_muse_embed.EMBED_MODULE] = self.embed

    def tearDown(self):
        if self.saved is None:
            sys.modules.pop(gb10_muse_embed.EMBED_MODULE, None)
        else:
            sys.modules[gb10_muse_embed.EMBED_MODULE] = self.saved

    def cfg(self, layers=MUSE, **kw):
        return self.mod.ModelOptMixedPrecisionConfig(dict(layers), **kw)

    def test_stock_leaves_w4a16_embedding_unquantized(self):
        self.assertIsNone(self.cfg().get_quant_method(VocabParallelEmbedding(), "model.embed_tokens"))

    def test_w4a16_embedding_gets_nvfp4_embedding_method_with_a16_config(self):
        gb10_muse_embed.apply(self.mod)
        got = self.cfg().get_quant_method(VocabParallelEmbedding(), "model.embed_tokens")
        self.assertIsInstance(got, EmbedMethod)
        self.assertEqual(got.cfg, "nvfp4a16")

    def test_untouched(self):
        gb10_muse_embed.apply(self.mod)
        c = self.cfg()
        head = c.get_quant_method(ParallelLMHead(), "lm_head")
        self.assertIsInstance(head, A16Head)  # the stock W4A16 head method
        nv = self.cfg({"model.embed_tokens": {"quant_algo": "NVFP4"}})
        self.assertEqual(nv.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens").cfg, "nvfp4")
        self.assertIsNone(self.cfg({}).get_quant_method(VocabParallelEmbedding(), "model.embed_tokens"))
        mx = self.cfg({"model.embed_tokens": {"quant_algo": "MXFP8"}})
        self.assertIsNone(mx.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens"))
        self.assertIsNone(c.get_quant_method(Linear(), "model.embed_tokens"))
        skipped = self.cfg(exclude=["model.embed_tokens"])
        self.assertIsNone(skipped.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens"))
        excluded = self.cfg(excluded=["model.embed_tokens"])
        self.assertIsNone(excluded.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens"))

    def test_head_without_method_stays_none(self):
        gb10_muse_embed.apply(self.mod)
        c = self.cfg({"lm_head": {"quant_algo": "MXFP8"}})
        self.assertIsNone(c.get_quant_method(ParallelLMHead(), "lm_head"))

    def test_apply_twice_wraps_once(self):
        gb10_muse_embed.apply(self.mod)
        first = self.mod.ModelOptMixedPrecisionConfig.get_quant_method
        gb10_muse_embed.apply(self.mod)
        self.assertIs(self.mod.ModelOptMixedPrecisionConfig.get_quant_method, first)

    def test_missing_classes_warn_and_skip(self):
        bare = types.ModuleType(gb10_muse_embed.TARGET_MODULE)
        with self.assertLogs(gb10_muse_embed.logger, "WARNING"):
            gb10_muse_embed.apply(bare)

    def test_sitecustomize_gate(self):
        text = (Path(__file__).parent / "sitecustomize.py").read_text()
        self.assertIn('os.environ.get("GB10_MUSE_EMBED") == "1"', text)
        self.assertIn("gb10_muse_embed.TARGET_MODULE, gb10_muse_embed.apply", text)


@unittest.skipUnless(os.environ.get("GB10_SGLANG_SRC"), "GB10_SGLANG_SRC not set")
class RealSources(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["GB10_SGLANG_SRC"]) / "sglang/srt"
        self.mq = (self.root / "layers/quantization/modelopt_quant.py").read_text()

    def test_embedding_branch_only_nvfp4(self):
        m = re.search(r"if isinstance\(layer, VocabParallelEmbedding\):(.*?)\n        if ", self.mq, re.S)
        self.assertIsNotNone(m)
        branch = m.group(1)
        self.assertIn('if quant_algo == "NVFP4":', branch)
        self.assertIn("return ModelOptNvFp4EmbeddingMethod(self.nvfp4_config)", branch)
        self.assertNotIn("W4A16_NVFP4", branch, "1.0.x handles it itself now: drop the patch")
        self.assertIn("is_layer_skipped(", branch)
        self.assertIn("self.is_layer_excluded(prefix)", branch)

    def test_head_branch_handles_w4a16(self):
        i = self.mq.index("if isinstance(layer, (LinearBase, ParallelLMHead)):")
        j = self.mq.index("if isinstance(layer, VocabParallelEmbedding):", i)
        self.assertIn('if quant_algo == "W4A16_NVFP4":', self.mq[i:j])

    def test_embedding_method_layout(self):
        i = self.mq.index("class ModelOptNvFp4EmbeddingMethod")
        body = self.mq[i:self.mq.index("\nclass ", i + 10)]
        self.assertIn("input_size_per_partition // 2, dtype=torch.uint8", body)
        self.assertIn("input_size_per_partition // group_size", body)
        self.assertIn("dtype=torch.float8_e4m3fn", body)
        self.assertIn('"weight_scale_2"', body)
        self.assertIn("group_size = self.quant_config.group_size", body)
        self.assertIn("def embedding(self, layer", body)

    def test_config_names(self):
        self.assertIn("class ModelOptMixedPrecisionConfig", self.mq)
        self.assertIn("self.nvfp4a16_config = nvfp4a16_config", self.mq)
        self.assertIn("def _resolve_quant_algo(self, prefix: str)", self.mq)
        # a module-level name the patch reads as mod.is_layer_skipped
        self.assertRegex(self.mq, r"from sglang\.srt\.layers\.quantization\.utils import \([^)]*\bis_layer_skipped,")
        vpe = (self.root / "layers/vocab_parallel_embedding.py").read_text()
        self.assertIn("class ParallelLMHead(VocabParallelEmbedding)", vpe)
        self.assertIn("self.quant_method.embedding(self", vpe)

    def test_muse_builds_embedding_with_quant_config(self):
        src = (self.root / "models/muse_glimmer.py").read_text()
        m = re.search(r"self\.embed_tokens = VocabParallelEmbedding\((.*?)\)", src, re.S)
        self.assertIsNotNone(m)
        self.assertIn("quant_config=quant_config", m.group(1))


if __name__ == "__main__":
    unittest.main()
