#!/usr/bin/env python3
"""CPU checks for patches/gb10_gigachat4_edit.py and its hook patch (torch on CPU, numpy;
gguf for the GGUF case, skipped without it):

    python3 test_edit_cpu.py

1. Loading a Lucid edit: P = orth(g * Q) with gains (Q without), the strengths times
   GB10_ABLATE_ALPHA, zero strengths skipped; other components and norm-preserving
   edits refused.
2. The hooks against the edited weights themselves: a stand-in layer with SGLang's
   shapes of the work (attention returning its output or a tuple; an MoE whose
   shared expert is a module call and whose routed sum is added into the shared
   tensor in place, shared.add_(routed, alpha=routed_scaling_factor), as
   deepseek_v2._scale_routed_and_add_shared does; a dense MLP) gives, hooked, what
   the same layer gives with W' = W - s P P^T W on o_proj, the shared expert's and
   every routed expert's down projection.
3. Steering: after a layer whose contribution is pending, the vector goes to the
   stream's residual, so residual + update(pending) = the stream + v; a written
   stream gets it in place; layers without a vector are untouched. Several files
   add up with their scales; '<file>:<scale>' parsing.
4. install(): only GigaChat4ForCausalLM instances get hooks (not a subclass such as
   a draft), and nothing happens without GB10_ABLATE / GB10_STEER.
5. patches/sglang_gigachat4_edit_hook.py on a verbatim excerpt of daba845f's
   gigachat4.py: appended once, compiles, refuses another file.
"""
import importlib.util
import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / "patches" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


edit = load("gb10_gigachat4_edit")
hook_patch = load("sglang_gigachat4_edit_hook")

D, H, E, TOPK, RSF = 16, 8, 4, 2, 2.5   # hidden, inner, experts, top-k, routed scaling


def edit_file(path, n_layer=3, comps=("attn", "mlp", "exp"), gains=True, seed=0, **extra):
    g = np.random.default_rng(seed)
    Q = g.standard_normal((n_layer, D, 1))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    scales = np.zeros((n_layer, len(comps)))
    scales[1:] = g.uniform(0.5, 4.0, (n_layer - 1, len(comps)))
    arrays = {"Q": Q.astype(np.float32), "scales": scales.astype(np.float32), "comps": np.array(comps)}
    if gains:
        G = g.uniform(0.01, 0.1, (n_layer, len(comps), D))
        G[:, 2 if len(comps) > 2 else -1] = G[:, 1]   # mlp and exp share the post-FFN norm
        arrays["G"] = G.astype(np.float32)
    arrays.update(extra)
    np.savez(path, **arrays)
    return arrays


class Attn(nn.Module):
    def __init__(self, W, as_tuple=False):
        super().__init__()
        self.W, self.as_tuple = W, as_tuple

    def forward(self, positions=None, hidden_states=None, forward_batch=None, **kw):
        y = hidden_states @ self.W.T
        return (y, None) if self.as_tuple else y


class Shared(nn.Module):
    def __init__(self, W1, W2):
        super().__init__()
        self.W1, self.W2 = W1, W2

    def forward(self, x, gemm_output_zero_allocator=None):
        return torch.relu(x @ self.W1.T) @ self.W2.T


class MoE(nn.Module):
    """SGLang's order: shared = shared_experts(x) (a module call), routed = experts(x),
    then shared.add_(routed, alpha=routed_scaling_factor), returned."""

    def __init__(self, shared, W1s, W2s, router):
        super().__init__()
        self.shared_experts, self.W1s, self.W2s, self.router = shared, W1s, W2s, router

    def forward(self, x, forward_batch=None):
        shared = self.shared_experts(x)
        logits = x @ self.router.T
        w, idx = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
        routed = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(TOPK):
                e = int(idx[t, j])
                routed[t] += w[t, j] * (torch.relu(x[t] @ self.W1s[e].T) @ self.W2s[e].T)
        return shared.add_(routed, alpha=RSF)


class Dense(nn.Module):
    def __init__(self, W1, W2):
        super().__init__()
        self.W1, self.W2 = W1, W2

    def forward(self, x, forward_batch=None):
        return torch.relu(x @ self.W1.T) @ self.W2.T


def weights(seed, dense=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64) / 3
    w = {"Wa": r(D, D), "Ws1": r(H, D), "Ws2": r(D, H)}
    if not dense:
        w.update(W1s=r(E, H, D), W2s=r(E, D, H), router=r(E, D))
    return w


def build(w, dense=False, as_tuple=False):
    layer = types.SimpleNamespace(self_attn=Attn(w["Wa"].clone(), as_tuple))
    layer.mlp = (Dense(w["Ws1"].clone(), w["Ws2"].clone()) if dense else
                 MoE(Shared(w["Ws1"].clone(), w["Ws2"].clone()), w["W1s"].clone(), w["W2s"].clone(),
                     w["router"].clone()))
    return layer


def edited(w, comps, dense=False):
    """The same weights with Lucid's W' = W - s P P^T W."""
    w = {k: v.clone() for k, v in w.items()}

    def cut(W, P, s):
        P = torch.from_numpy(P).double()
        return W - s * P @ (P.T @ W)
    if "attn" in comps:
        w["Wa"] = cut(w["Wa"], *comps["attn"])
    if "mlp" in comps:
        w["Ws2"] = cut(w["Ws2"], *comps["mlp"])
    if "exp" in comps and not dense:
        w["W2s"] = torch.stack([cut(w["W2s"][e], *comps["exp"]) for e in range(E)])
    return w


def run(layer, x):
    a = layer.self_attn(hidden_states=x)
    a = a[0] if isinstance(a, tuple) else a
    return a, layer.mlp(x.clone())


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_bases_and_strengths(self):
        a = edit_file(self.dir / "e.npz")
        edits, info = edit.load_ablation(str(self.dir / "e.npz"), alpha=0.5)
        self.assertEqual(sorted(edits), [1, 2])                       # layer 0: all zero
        for il in (1, 2):
            for ci, c in enumerate(("attn", "mlp", "exp")):
                P, s = edits[il][c]
                want = a["G"][il, ci] * a["Q"][il, :, 0]
                want = want / np.linalg.norm(want)
                self.assertTrue(np.allclose(P[:, 0], want, atol=1e-6))
                self.assertAlmostEqual(s, 0.5 * float(a["scales"][il, ci]), places=5)
        self.assertTrue(info["gains"])
        self.assertEqual(info["layers"], [1, 2])

    def test_without_gains_P_is_Q(self):
        a = edit_file(self.dir / "e.npz", gains=False)
        edits, _ = edit.load_ablation(str(self.dir / "e.npz"))
        self.assertTrue(np.allclose(edits[1]["attn"][0][:, 0], a["Q"][1, :, 0], atol=1e-6))

    def test_refused(self):
        edit_file(self.dir / "a.npz", comps=("attn", "mlp", "rup"))
        with self.assertRaises(ValueError):
            edit.load_ablation(str(self.dir / "a.npz"))
        edit_file(self.dir / "b.npz", norm_preserving=np.array(True))
        with self.assertRaises(ValueError):
            edit.load_ablation(str(self.dir / "b.npz"))
        np.savez(self.dir / "c.npz", x=np.zeros(3))
        with self.assertRaises(ValueError):
            edit.load_ablation(str(self.dir / "c.npz"))


class HookTest(unittest.TestCase):
    """Hooked layer == the layer with edited weights."""

    def check(self, comps_used, dense=False, as_tuple=False, seed=3):
        d = Path(tempfile.mkdtemp())
        try:
            edit_file(d / "e.npz", seed=seed)
            edits, _ = edit.load_ablation(str(d / "e.npz"))
        finally:
            shutil.rmtree(d)
        comps = {c: (P.astype(np.float64), s) for c, (P, s) in edits[1].items() if c in comps_used}
        w = weights(seed, dense)
        x = torch.randn(5, D, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        want_a, want_m = run(build(edited(w, comps, dense), dense, as_tuple), x)

        layer = build(w, dense, as_tuple)
        t = {c: (torch.from_numpy(P), s) for c, (P, s) in comps.items()}
        if "attn" in t:
            edit._wrap_attention(layer.self_attn, *t["attn"])
        if "mlp" in t or "exp" in t:
            edit._wrap_mlp(layer.mlp, t.get("mlp"), t.get("exp"))
        got_a, got_m = run(layer, x)
        self.assertTrue(torch.allclose(got_a, want_a, atol=1e-6), (got_a - want_a).abs().max())
        self.assertTrue(torch.allclose(got_m, want_m, atol=1e-6), (got_m - want_m).abs().max())

    def test_all_three(self):
        self.check(("attn", "mlp", "exp"))

    def test_routed_only_and_shared_only(self):
        self.check(("exp",))
        self.check(("mlp",))

    def test_tuple_attention_output(self):
        self.check(("attn",), as_tuple=True)

    def test_dense_layer(self):
        self.check(("attn", "mlp"), dense=True)

    def test_twice_in_a_row(self):
        """The shared expert's stash is per call (a CUDA graph replays the same calls)."""
        d = Path(tempfile.mkdtemp())
        try:
            edit_file(d / "e.npz", seed=4)
            edits, _ = edit.load_ablation(str(d / "e.npz"))
        finally:
            shutil.rmtree(d)
        comps = {c: (P.astype(np.float64), s) for c, (P, s) in edits[2].items()}
        w = weights(4)
        ref = build(edited(w, comps))
        layer = build(w)
        t = {c: (torch.from_numpy(P), s) for c, (P, s) in comps.items()}
        edit._wrap_attention(layer.self_attn, *t["attn"])
        edit._wrap_mlp(layer.mlp, t["mlp"], t["exp"])
        for seed in (1, 2):
            x = torch.randn(3, D, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
            self.assertTrue(torch.allclose(run(layer, x)[1], run(ref, x)[1], atol=1e-6))


class Contribution:
    def __init__(self, value):
        self.value = value


class Stream:
    def __init__(self, residual):
        self.residual, self.pending = residual, None


class SteerTest(unittest.TestCase):
    def layer(self, pending=True):
        """A layer that leaves its (pre-norm) output pending, as GigaChat's post-norm layers do."""
        class Layer:
            def forward(self, positions, hidden_states, forward_batch, zero_allocator, **kw):
                out = hidden_states * 3.0
                if pending:
                    forward_batch.residual_stream.pending = Contribution(out)
                    return out
                forward_batch.residual_stream.residual = out
                return out
        return Layer()

    @staticmethod
    def norm(v):
        return v / v.pow(2).mean(-1, keepdim=True).sqrt()

    def test_pending_goes_to_residual(self):
        v = torch.arange(D, dtype=torch.float32) / 10
        layer = self.layer()
        edit._wrap_steer(layer, v)
        resid = torch.randn(2, D)
        fb = types.SimpleNamespace(residual_stream=Stream(resid.clone()))
        h = torch.randn(2, D)
        out = layer.forward(None, h, fb, None)
        self.assertTrue(torch.equal(out, h * 3.0))                       # the contribution untouched
        stream = fb.residual_stream.residual + self.norm(fb.residual_stream.pending.value)
        self.assertTrue(torch.allclose(stream, resid + self.norm(h * 3.0) + v))

    def test_written_stream_in_place(self):
        v = torch.ones(D)
        layer = self.layer(pending=False)
        edit._wrap_steer(layer, v)
        fb = types.SimpleNamespace(residual_stream=Stream(None))
        h = torch.randn(2, D)
        out = layer.forward(None, h, fb, None)
        self.assertTrue(torch.allclose(out, h * 3.0 + 1.0))
        self.assertIs(out, fb.residual_stream.residual)

    def test_files_add_up(self):
        d = Path(tempfile.mkdtemp())
        try:
            np.savez(d / "a.npz", **{"1": np.ones(D, np.float32), "2": np.full(D, 2, np.float32)})
            np.savez(d / "b.npz", **{"2": np.ones(D, np.float32), "3": np.zeros(D, np.float32)})
            total = edit.load_steering(f"{d}/a.npz:1.5,{d}/b.npz:-1")
            self.assertEqual(sorted(total), [1, 2])                       # all-zero layer 3 dropped
            self.assertTrue(np.allclose(total[1], 1.5) and np.allclose(total[2], 2.0))
            self.assertEqual(edit.parse_steer(f"{d}/a.npz"), [(f"{d}/a.npz", 1.0)])
            with self.assertRaises(ValueError):
                edit.parse_steer("a.gguf:x")
        finally:
            shutil.rmtree(d)

    def test_gguf_controlvector(self):
        try:
            import gguf
        except ImportError:
            self.skipTest("needs gguf")
        d = Path(tempfile.mkdtemp())
        try:
            for name, sign in (("pos.gguf", 1.0), ("debias.gguf", -0.1)):
                w = gguf.GGUFWriter(str(d / name), "controlvector")
                w.add_string("controlvector.model_hint", "gigachat4")
                w.add_uint32("controlvector.layer_count", 4)
                for il in (1, 2, 3):
                    w.add_tensor(f"direction.{il}", np.full(D, sign * il, np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
            total = edit.load_steering(f"{d}/debias.gguf:1.0,{d}/pos.gguf:1.75")
            self.assertTrue(np.allclose(total[3], 3 * (1.75 - 0.1)))
        finally:
            shutil.rmtree(d)


class InstallTest(unittest.TestCase):
    def test_only_the_target_class(self):
        d = Path(tempfile.mkdtemp())
        try:
            np.savez(d / "v.npz", **{"1": np.ones(D, np.float32)})

            class Target(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.config = types.SimpleNamespace(hidden_size=D)
                    self.model = nn.Module()
                    self.model.layers = [types.SimpleNamespace(forward=lambda *a, **k: None) for _ in range(3)]
                    self.model.start_layer, self.model.end_layer = 0, 3
                    self.model.embed_tokens = nn.Embedding(4, D)

            class Draft(Target):
                pass

            os.environ["GB10_STEER"] = f"{d}/v.npz:2"
            try:
                edit.install(Target)
            finally:
                os.environ.pop("GB10_STEER")
            t, dr = Target(), Draft()
            self.assertIsNot(t.model.layers[1].forward, t.model.layers[0].forward)
            self.assertEqual(t.model.layers[1].forward.__name__, "forward")   # wrapped
            self.assertEqual(dr.model.layers[1].forward.__name__, "<lambda>")  # the draft untouched

            class Plain:
                pass
            edit.install(Plain)                       # no env: nothing
            self.assertFalse(getattr(Plain, "_gb10_edit_installed", False))
        finally:
            shutil.rmtree(d)


class HookPatchTest(unittest.TestCase):
    def test_excerpt(self):
        d = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(HERE / "testdata", d, dirs_exist_ok=True)
            self.assertTrue(hook_patch.apply(d))
            self.assertFalse(hook_patch.apply(d))
            src = (d / "srt/models/gigachat4.py").read_text()
            self.assertEqual(src.count("_gb10_edit.install(GigaChat4ForCausalLM)"), 1)
            (d / "srt/models/gigachat4.py").write_text("x = 1\n")
            with self.assertRaises(SystemExit):
                hook_patch.apply(d)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
