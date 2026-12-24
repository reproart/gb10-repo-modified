#!/usr/bin/env python3
"""Tests for gb10_qwen4 (CPU, no SGLang needed):

    python3 patches/test_gb10_qwen4.py
    GB10_SGLANG_SRC=/path/to/sglang/python python3 patches/test_gb10_qwen4.py   # also the real sources

Stand-ins for SGLang 1.0.1's two modules: the Qwen4 class gets Qwen3_5ForCausalLM's
LoRA modules and a get_hidden_dim that asks the text model, once; a class with its
own get_hidden_dim is left alone. The Qwen VL processor's image regex loses the
"<image>" alternative after __init__ (subclasses too), still matches the vision
tokens, and the combined regex is rebuilt. With GB10_SGLANG_SRC, the anchors are
checked in the real files: the Qwen4 class has no get_hidden_dim of its own, and
the processor's regex ends in "|<image>", the BF16 dispatch has no SM12x branch and the GDN
layers' fused input projection goes through it.
"""

import os
import re
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gb10_qwen4 as q  # noqa: E402


def qwen4_module(own_dims=False):
    m = types.ModuleType("sglang.srt.models.qwen4_exp")

    class Qwen3_5ForCausalLM:
        supported_lora_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkvz", "out_proj"]

        def get_hidden_dim(self, module_name, layer_idx):
            return (f"in:{module_name}", f"out:{layer_idx}")

    class Qwen3VLForConditionalGeneration:
        pass

    body = {"packed_modules_mapping": {}, "hf_to_sglang_mapper": None}
    if own_dims:
        body["get_hidden_dim"] = lambda self, n, i: ("own", "own")
    Qwen4 = type("Qwen4ExpForConditionalGeneration", (Qwen3VLForConditionalGeneration,), body)
    m.Qwen3_5ForCausalLM = Qwen3_5ForCausalLM
    m.Qwen4ExpForConditionalGeneration = Qwen4
    return m


def qwen_vl_module():
    m = types.ModuleType("sglang.srt.multimodal.processors.qwen_vl")

    class Tokens:
        def __init__(self, image_token_regex):
            self.image_token_regex = image_token_regex
            self.combined_regex = None

        def get_combined_regex(self):
            if self.combined_regex is None:
                self.combined_regex = re.compile("(" + self.image_token_regex.pattern + ")")
            return self.combined_regex

    class QwenVLImageProcessor:
        def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
            self.mm_tokens = Tokens(re.compile(r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<image>"))
            self.mm_tokens.get_combined_regex()   # built before the patch sees it

    class Qwen4Processor(QwenVLImageProcessor):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.extra = True

    m.QwenVLImageProcessor = QwenVLImageProcessor
    m.Qwen4Processor = Qwen4Processor
    return m


class LoRA(unittest.TestCase):
    def test_adds_modules_and_dims(self):
        m = qwen4_module()
        self.assertTrue(q.apply_lora(m))
        cls = m.Qwen4ExpForConditionalGeneration
        self.assertEqual(cls.supported_lora_modules, m.Qwen3_5ForCausalLM.supported_lora_modules)
        obj = cls()
        obj.model = m.Qwen3_5ForCausalLM()
        self.assertEqual(obj.get_hidden_dim("in_proj_qkvz", 3), ("in:in_proj_qkvz", "out:3"))
        self.assertFalse(q.apply_lora(m), "a second run changes nothing")

    def test_own_dims_left_alone(self):
        m = qwen4_module(own_dims=True)
        self.assertFalse(q.apply_lora(m))
        self.assertEqual(m.Qwen4ExpForConditionalGeneration().get_hidden_dim("x", 0), ("own", "own"))
        self.assertFalse(hasattr(m.Qwen4ExpForConditionalGeneration, "supported_lora_modules"))

    def test_missing_class(self):
        self.assertFalse(q.apply_lora(types.ModuleType("sglang.srt.models.qwen4_exp")))


class ImageAlias(unittest.TestCase):
    def test_drops_alternative(self):
        m = qwen_vl_module()
        self.assertTrue(q.apply_image_alias(m))
        for cls in (m.QwenVLImageProcessor, m.Qwen4Processor):
            p = cls(None, None, None)
            rx = p.mm_tokens.image_token_regex
            self.assertIsNone(rx.match("<image>"), cls.__name__)
            self.assertIsNotNone(rx.match("<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"))
            self.assertNotIn("<image>", p.mm_tokens.get_combined_regex().pattern, "combined regex rebuilt")
        self.assertTrue(m.Qwen4Processor(None, None, None).extra)
        self.assertFalse(q.apply_image_alias(m), "a second run changes nothing")

    def test_regex_without_alternative_untouched(self):
        t = types.SimpleNamespace(image_token_regex=re.compile("abc"), combined_regex="kept")
        self.assertFalse(q.drop_alias(t))
        self.assertEqual(t.combined_regex, "kept")
        self.assertFalse(q.drop_alias(None))


def unquant_module(eligible_rows=32):
    m = types.ModuleType("sglang.srt.layers.quantization.unquant")
    calls = []

    def orig(x, weight, bias, addend=None):
        calls.append(("cublas", x, addend is not None))
        return "cublas" if addend is None else "cublas+addend"

    def eligible(x, weight, bias=None):
        return x <= eligible_rows and bias is None

    class Out(str):
        def add_(self, other):
            calls.append(("add", other))
            return Out(self + "+addend")

    def gemv(x, weight, bias=None):
        calls.append(("gemv", x))
        return Out("gemv")

    m._bf16_gemm_dispatch_impl = orig
    m._sm12x_bf16_gemv_eligible = eligible
    m._sm12x_bf16_gemv = gemv

    def bf16_gemm_dispatch(x, weight, bias):   # the custom op: a global lookup at call time, as SGLang's
        return m._bf16_gemm_dispatch_impl(x, weight, bias)

    m.bf16_gemm_dispatch = bf16_gemm_dispatch
    return m, calls


class GemvDispatch(unittest.TestCase):
    def test_few_rows_to_gemv(self):
        m, calls = unquant_module()
        self.assertTrue(q.apply_gemv_dispatch(m))
        self.assertEqual(m.bf16_gemm_dispatch(8, "w", None), "gemv")
        self.assertEqual(m._bf16_gemm_dispatch_impl(8, "w", None, addend="a"), "gemv+addend")
        self.assertEqual(m.bf16_gemm_dispatch(4096, "w", None), "cublas", "prefill keeps cuBLAS")
        self.assertEqual(m._bf16_gemm_dispatch_impl(8, "w", "bias"), "cublas", "not eligible: the old route")
        self.assertEqual([c[0] for c in calls], ["gemv", "gemv", "add", "cublas", "cublas"])
        self.assertFalse(q.apply_gemv_dispatch(m), "a second run changes nothing")

    def test_missing_pieces(self):
        m = types.ModuleType("sglang.srt.layers.quantization.unquant")
        m._bf16_gemm_dispatch_impl = lambda *a: None
        self.assertFalse(q.apply_gemv_dispatch(m))


@unittest.skipUnless(os.environ.get("GB10_SGLANG_SRC"), "GB10_SGLANG_SRC not set")
class RealSources(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["GB10_SGLANG_SRC"]) / "sglang/srt"

    def test_qwen4_class_lacks_dims(self):
        src = (self.root / "models/qwen4_exp.py").read_text()
        body = src.split(f"class {q.LORA_CLASS}(", 1)[1].split("\nclass ", 1)[0]
        self.assertNotIn("def get_hidden_dim", body)
        self.assertNotIn("supported_lora_modules", body)
        self.assertIn("Qwen3_5ForCausalLM", src)

    def test_dispatch_lacks_sm12x_branch(self):
        src = (self.root / "layers/quantization/unquant.py").read_text()
        body = src.split("def _bf16_gemm_dispatch_impl(", 1)[1].split("\ndef ", 1)[0]
        self.assertNotIn("_sm12x_bf16_gemv", body)
        self.assertIn("def _sm12x_bf16_gemv_eligible(", src)
        self.assertIn("return _bf16_gemm_dispatch_impl(x, weight, bias)", src)
        gdn = (self.root / "models/qwen3_5.py").read_text()
        self.assertIn("bf16_gemm_dispatch(\n                hidden_states, self._fused_in_proj_weight", gdn)

    def test_processor_regex_has_alias(self):
        src = (self.root / "multimodal/processors/qwen_vl.py").read_text()
        self.assertIn(r'<\|vision_end\|>|<image>"', src)
        self.assertIn(f"class {q.IMAGE_CLASS}(", src)


if __name__ == "__main__":
    unittest.main(verbosity=1)
