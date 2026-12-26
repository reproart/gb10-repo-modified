#!/usr/bin/env python3
"""Tests for gb10_sf_save (CPU; the real-method checks need SpecForge importable):

    python3 patches/test_gb10_sf_save.py          # in the SpecForge venv for all of it

The rewrite changes exactly the two host copies and refuses code it does not
know. On the installed SpecForge: the patched method returns the optimizer's
own moments and FP32 masters (same storage, no copy) where the original returns
copies; both payloads are equal, and torch.save -> torch.load gives the same
tensors. On the Spark, train.log has "gb10_sf_save: ... without a host copy" and
the first checkpoint is written.
"""

import io
import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gb10_sf_save

SAMPLE = '''    def _torch_optimizer_state_dict(self, *, include_params=False, format_key=None):
        a = {k: local_tensor(value).detach().cpu().clone() for k, value in s.items()}
        b = [local_tensor(param.detach()).cpu().clone() for param in ps]
        return a, b
'''


class Rewrite(unittest.TestCase):
    def test_both_copies_dropped(self):
        out = gb10_sf_save.rewrite(SAMPLE)
        self.assertIsNotNone(out)
        self.assertNotIn(".cpu().clone()", out)
        self.assertIn("local_tensor(value).detach() for", out)
        self.assertIn("local_tensor(param.detach()) for", out)
        self.assertTrue(out.startswith("def _torch_optimizer_state_dict"))  # dedented

    def test_unknown_code_refused(self):
        self.assertIsNone(gb10_sf_save.rewrite(SAMPLE.replace(".cpu().clone()", ".to('cpu')", 1)))
        self.assertIsNone(gb10_sf_save.rewrite(SAMPLE + SAMPLE))  # twice: not the method we know

    def test_module_without_the_method(self):
        mod = types.ModuleType(gb10_sf_save.TARGET_MODULE)
        with self.assertLogs(gb10_sf_save.logger, "WARNING"):
            gb10_sf_save.apply(mod)

    def test_sitecustomize_gate(self):
        text = (Path(__file__).parent / "sitecustomize.py").read_text()
        self.assertIn('os.environ.get("GB10_SF_SAVE") == "1"', text)
        self.assertIn("gb10_sf_save.TARGET_MODULE, gb10_sf_save.apply", text)


class RealSpecForge(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from specforge.training import backend
        except ImportError as e:
            self.skipTest(f"SpecForge / torch not importable: {e}")
        self.torch, self.backend = torch, backend
        cls = next(c for c in vars(backend).values() if isinstance(c, type)
                   and c.__module__ == backend.__name__ and gb10_sf_save.METHOD in vars(c))
        self.cls = cls
        fn = vars(cls)[gb10_sf_save.METHOD]
        self.original = getattr(fn, "__wrapped__", fn)

    def owner(self):
        torch = self.torch
        params = [torch.nn.Parameter(torch.randn(8, 4)), torch.nn.Parameter(torch.randn(4))]
        opt = torch.optim.AdamW(params, lr=1e-3)
        sum((p * p).sum() for p in params).backward()
        opt.step()
        return types.SimpleNamespace(optimizer=opt, scheduler=None, _max_grad_norm=1.0,
                                     _optimizer_spec=None, _scheduler_spec=None), params

    def test_patched_returns_the_live_tensors(self):
        gb10_sf_save.apply(self.backend)
        patched = vars(self.cls)[gb10_sf_save.METHOD]
        self.assertTrue(getattr(patched, "_gb10_sf_save", False), "not patched: SpecForge's code changed?")
        owner, params = self.owner()
        got = patched(owner, include_params=True, format_key="k")
        ref = self.original(owner, include_params=True, format_key="k")
        live = owner.optimizer.state
        for i, p in enumerate(params):
            for key in ("exp_avg", "exp_avg_sq"):
                t = got["optimizer_state_dict"]["state"][i][key]
                self.assertEqual(t.data_ptr(), live[p][key].data_ptr())  # no copy
                r = ref["optimizer_state_dict"]["state"][i][key]
                self.assertNotEqual(r.data_ptr(), live[p][key].data_ptr())  # the original copies
                self.assertTrue(self.torch.equal(t, r))
        for t, r, p in zip(got["fp32_params"], ref["fp32_params"], params):
            self.assertEqual(t.data_ptr(), p.data_ptr())
            self.assertTrue(self.torch.equal(t, r))
            self.assertFalse(t.requires_grad)
        self.assertEqual(got["k"], True)
        self.assertEqual(set(got), set(ref))

        buf = io.BytesIO()
        self.torch.save(got, buf)
        buf.seek(0)
        back = self.torch.load(buf, map_location="cpu", weights_only=False)
        for t, r in zip(back["fp32_params"], ref["fp32_params"]):
            self.assertTrue(self.torch.equal(t, r))

    def test_apply_twice_is_once(self):
        gb10_sf_save.apply(self.backend)
        first = vars(self.cls)[gb10_sf_save.METHOD]
        gb10_sf_save.apply(self.backend)
        self.assertIs(vars(self.cls)[gb10_sf_save.METHOD], first)


if __name__ == "__main__":
    unittest.main()
