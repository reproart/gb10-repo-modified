#!/usr/bin/env python3
"""CPU checks for the two container patches (no GPU, no SGLang; torch not needed):

    python3 test_patches_cpu.py

On verbatim excerpts of SGLang daba845f (testdata/, the nightly this lane pins):
1. patches/sglang_gigachat4_dsa_sm12.py: GigaChat 4 and its MTP layer pass the SM12
   FP8 sparse MLA gates (the default in overrides.py, the check in
   flash_mla_sm120.py); GLM keeps them; other models stay refused; BF16 KV or
   another GPU generation still do not get the path; a second run changes
   nothing; a file without the gate is refused.
2. patches/sglang_gigachat4_thinking.py: ChatCompletionRequest's validator, as
   patched: enable_thinking / thinking set "reasoning"; a request's own
   "reasoning" wins; a request naming none of them is left as it was; the
   reasoning_effort route (which sets enable_thinking) reaches "reasoning" too.
"""
import importlib.util
import shutil
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "testdata"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / "patches" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dsa = load("sglang_gigachat4_dsa_sm12")
thinking = load("sglang_gigachat4_thinking")


def tree():
    d = Path(tempfile.mkdtemp())
    shutil.copytree(DATA, d, dirs_exist_ok=True)
    return d


class DsaGateTest(unittest.TestCase):
    def setUp(self):
        self.root = tree()
        self.assertTrue(dsa.apply(self.root))
        self.assertFalse(dsa.apply(self.root))   # second run: nothing

    def tearDown(self):
        shutil.rmtree(self.root)

    def overrides_gate(self, arch, major=12, kv="fp8_e4m3", hip=False):
        ns = {}
        exec(compile((self.root / "srt/arg_groups/overrides.py").read_text(), "overrides", "exec"), ns)  # noqa: S102
        cfg = types.SimpleNamespace(architectures=[arch])
        return ns["_gate"](cfg, major, kv, lambda: types.SimpleNamespace(is_hip=hip))

    def kernel_check(self, arch, major=12, fp8=True):
        torch = types.SimpleNamespace(float8_e4m3fn="fp8", bfloat16="bf16", dtype=object)
        ns = {"torch": torch, "_is_hip": False}
        exec(compile((self.root / "kernels/ops/attention/flash_mla_sm120.py").read_text(), "sm120", "exec"), ns)  # noqa: S102
        return ns["_validate_flashinfer_sparse_mla_backend"](
            model_arch=arch, device_sm_major=major, kv_cache_dtype="fp8" if fp8 else "bf16",
            prefill_impl="flashinfer_sparse_mla", decode_impl="flashinfer_sparse_mla")

    def test_gigachat4_gets_the_path(self):
        for arch in ("GigaChat4ForCausalLM", "GigaChat4ForCausalLMNextN", "GlmMoeDsaForCausalLM"):
            self.assertTrue(self.kernel_check(arch), arch)
        self.assertTrue(self.overrides_gate("GigaChat4ForCausalLM"))
        self.assertTrue(self.overrides_gate("GlmMoeDsaForCausalLM"))

    def test_others_unchanged(self):
        self.assertFalse(self.overrides_gate("DeepseekV32ForCausalLM"))
        self.assertFalse(self.overrides_gate("GigaChat4ForCausalLM", kv="bfloat16"))
        self.assertFalse(self.overrides_gate("GigaChat4ForCausalLM", major=10))
        for kwargs in ({"arch": "DeepseekV32ForCausalLM"}, {"arch": "GigaChat4ForCausalLM", "fp8": False},
                       {"arch": "GigaChat4ForCausalLM", "major": 10}):
            with self.assertRaises(ValueError):
                self.kernel_check(**kwargs)

    def test_refuses_another_file(self):
        (self.root / "srt/arg_groups/overrides.py").write_text("x = 1\n")
        (self.root / "kernels/ops/attention/flash_mla_sm120.py").write_text("y = 2\n")
        with self.assertRaises(SystemExit):
            dsa.apply(self.root)


class ThinkingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tree()
        assert thinking.apply(cls.root)
        assert not thinking.apply(cls.root)
        ns = {"model_validator": lambda **kw: (lambda f: f), "Dict": dict,
              "_parse_effort": lambda v, what: v}
        exec(compile((cls.root / "srt/entrypoints/openai/protocol.py").read_text(), "protocol", "exec"), ns)  # noqa: S102
        cls.fn = staticmethod(ns["ChatCompletionRequest"].normalize_reasoning_inputs.__func__)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)

    def run_values(self, values):
        return self.fn(None, values)

    def test_enable_thinking_sets_reasoning(self):
        for flag in (False, True):
            out = self.run_values({"chat_template_kwargs": {"enable_thinking": flag}})
            self.assertIs(out["chat_template_kwargs"]["reasoning"], flag)
        out = self.run_values({"chat_template_kwargs": {"thinking": False}})
        self.assertIs(out["chat_template_kwargs"]["reasoning"], False)

    def test_own_reasoning_wins(self):
        out = self.run_values({"chat_template_kwargs": {"enable_thinking": False, "reasoning": True}})
        self.assertIs(out["chat_template_kwargs"]["reasoning"], True)

    def test_untouched_without_a_switch(self):
        out = self.run_values({"messages": []})
        self.assertNotIn("chat_template_kwargs", out)
        out = self.run_values({"chat_template_kwargs": {"enable_thinking": "no"}})
        self.assertNotIn("reasoning", out["chat_template_kwargs"])

    def test_reasoning_effort_route(self):
        out = self.run_values({"reasoning_effort": "none"})
        self.assertIs(out["chat_template_kwargs"]["reasoning"], False)

    def test_refuses_another_file(self):
        d = tree()
        try:
            (d / "srt/entrypoints/openai/protocol.py").write_text("z = 3\n")
            with self.assertRaises(SystemExit):
                thinking.apply(d)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
