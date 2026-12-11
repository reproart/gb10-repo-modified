#!/usr/bin/env python3
"""CPU checks for patches/gb10_qwen4_ablate.py and its hook patch (torch, safetensors):

    python3 test_ablate_cpu.py

1. Dense writers (BF16): the stream's edit equals the published formula
   (W - a B B^T W, input columns back to their norms) bit for bit; the fused
   [E, hidden, inter] experts equal the per-expert 2-D edit.
2. FP8 experts (128 x 128 block scales): the weight and its scale are paired in
   either order; the result, dequantized, is the exact edit of the dequantized
   original within FP8 rounding, with the refusal subspace removed to that level.
3. What is left alone: mtp.*, the vision tower, layers outside the edit, a zero
   shared-expert strength; GB10_ABLATE_ALPHA scales every strength.
4. install(): wraps load_weights once, checks the counts (a checkpoint the edit
   does not fit is refused), does nothing without GB10_ABLATE.
5. patches/sglang_qwen4_ablate_hook.py: appended once to a qwen4_exp.py excerpt,
   compiles, refuses another file.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "patches"))
import gb10_qwen4_ablate as G  # noqa: E402
import sglang_qwen4_ablate_hook as H  # noqa: E402

H_, I_, E_, K = 256, 128, 4, 3  # hidden, expert inter, experts, rank (small)
START, END = 2, 5
P = "model.language_model.layers"


def reference(w_orig, B, a):
    """The published 2-D formula, written out (norm_mode col)."""
    w = w_orig.to(torch.float32)
    new = w - a * (B @ (B.T @ w))
    new = new * (torch.linalg.vector_norm(w, dim=0, keepdim=True).clamp_min(1e-8)
                 / torch.linalg.vector_norm(new, dim=0, keepdim=True).clamp_min(1e-8))
    return new.to(w_orig.dtype)


def make_basis(path, alpha_shared=0.0):
    g = torch.Generator().manual_seed(0)
    t = {}
    for li in range(START, END):
        q, _ = torch.linalg.qr(torch.randn(H_, K, generator=g))
        t[f"layer_{li}.basis"] = q.contiguous()
        t[f"layer_{li}.routed_alpha"] = torch.rand(E_, generator=g) * 3 + 0.2
    params = {"start_layer": START, "end_layer": END, "basis_rank": K, "alpha_attn": 1.6,
              "alpha_shared": alpha_shared, "layer_taper": 0.18, "norm_mode": "col"}
    save_file(t, path, metadata={"params_json": json.dumps(params)})


def fp8(w):
    return G.fp8_quant(w, (H_ // 128, I_ // 128), torch.float8_e4m3fn, torch.float32)


def check(cond, msg):
    if not cond:
        raise SystemExit("FAIL: " + msg)
    print("ok  ", msg)


def main():
    tmp = tempfile.mkdtemp()
    basis = os.path.join(tmp, "edit_basis.safetensors")
    make_basis(basis)
    edit = G.Edit(basis)
    g = torch.Generator().manual_seed(1)
    # 1. dense
    w = (torch.randn(H_, 2 * H_, generator=g) * 0.02).to(torch.bfloat16)
    name = f"{P}.3.linear_attn.out_proj.weight"
    out = dict(G.edit_weights(iter([(name, w)]), edit, device=torch.device("cpu")))
    check(torch.equal(out[name], reference(w, edit.basis[3], edit.attn[3])), "BF16 attention writer: the published formula, bit for bit")
    check(abs(edit.attn[2] - 1.6 * 0.82) < 1e-6 and abs(edit.attn[3] - 1.6) < 1e-6, "taper: 1 - 0.18 at the ends, 1 in the middle")
    fused = (torch.randn(E_, H_, I_, generator=g) * 0.02).to(torch.bfloat16)
    fname = f"{P}.4.mlp.experts.down_proj"
    out = dict(G.edit_weights(iter([(fname, fused)]), edit, device=torch.device("cpu")))
    per = torch.stack([G.project(fused[e].float(), edit.basis[4], float(edit.routed[4][e])) for e in range(E_)]).to(torch.bfloat16)
    check(torch.equal(out[fname], per), "fused BF16 experts: each expert its own strength")
    # 2. FP8 experts, scale before weight for expert 0, after for the rest
    ws = {e: (torch.randn(H_, I_, generator=g) * 0.02) for e in range(E_)}
    q = {e: fp8(ws[e]) for e in range(E_)}
    stream = [(f"{P}.3.mlp.experts.0.down_proj.weight_scale_inv", q[0][1]), (f"{P}.3.mlp.experts.0.down_proj.weight", q[0][0])]
    for e in range(1, E_):
        stream += [(f"{P}.3.mlp.experts.{e}.down_proj.weight", q[e][0]), (f"{P}.3.mlp.experts.{e}.down_proj.weight_scale_inv", q[e][1])]
    counts = {}
    out = list(G.edit_weights(iter(stream), edit, counts, device=torch.device("cpu")))
    check(counts["experts"] == E_ and len(out) == 2 * E_, "FP8 experts: weight and scale paired in either order")
    od = dict(out)
    B = edit.basis[3]
    for e in range(E_):
        wn = f"{P}.3.mlp.experts.{e}.down_proj.weight"
        deq = G.fp8_dequant(*q[e])
        exact = reference(deq, B, float(edit.routed[3][e]))
        got = G.fp8_dequant(od[wn], od[wn + "_scale_inv"])
        rel = ((got - exact).norm() / exact.norm()).item()
        check(od[wn].dtype == torch.float8_e4m3fn and od[wn + "_scale_inv"].dtype == torch.float32 and rel < 0.04,
              f"FP8 expert {e} (a={float(edit.routed[3][e]):.2f}): the exact edit within FP8 rounding ({rel:.2%})")
    # 3. left alone
    keep = [("mtp.layers.0.self_attn.o_proj.weight", w), ("model.visual.blocks.3.attn.proj.weight", w),
            (f"{P}.7.self_attn.o_proj.weight", w), (f"{P}.3.mlp.shared_expert.down_proj.weight", w),
            (f"{P}.3.mlp.gate.weight", w)]
    out = list(G.edit_weights(iter(keep), edit, device=torch.device("cpu")))
    check(all(a is b for (_, a), (_, b) in zip(out, keep)), "mtp, vision, layers outside, zero shared strength, other tensors: untouched")
    half = G.Edit(basis, alpha=0.5)
    check(abs(half.attn[3] - 0.8) < 1e-6 and torch.allclose(half.routed[3], edit.routed[3] * 0.5), "ALPHA scales every strength")
    # 4. install
    class Model:
        config = type("C", (), {"num_experts": E_})()

        def load_weights(self, weights):
            return dict(weights)

    os.environ.pop("GB10_ABLATE", None)
    G.install(Model)
    check(not getattr(Model.load_weights, "_gb10_ablate", False), "no GB10_ABLATE: nothing installed")
    os.environ["GB10_ABLATE"] = basis
    G.install(Model)
    G.install(Model)
    check(Model.load_weights._gb10_ablate, "installed once")
    full = []
    for li in range(START, END):
        full.append((f"{P}.{li}.linear_attn.out_proj.weight", w))
        for e in range(E_):
            full += [(f"{P}.{li}.mlp.experts.{e}.down_proj.weight", q[e][0]), (f"{P}.{li}.mlp.experts.{e}.down_proj.weight_scale_inv", q[e][1])]
    got = Model().load_weights(iter(full))
    check(len(got) == len(full), "a fitting checkpoint loads")
    try:
        Model().load_weights(iter(full[: -2 * E_ - 1]))
        check(False, "a checkpoint short of a layer is refused")
    except RuntimeError:
        check(True, "a checkpoint short of a layer is refused")
    os.environ.pop("GB10_ABLATE")
    # 5. the hook patch
    root = Path(tmp) / "sglang"
    (root / "srt/models").mkdir(parents=True)
    src = root / "srt/models/qwen4_exp.py"
    src.write_text("class Qwen4ExpForConditionalGeneration:\n    def load_weights(self, weights):\n        pass\n\n\n"
                   "EntryClass = [Qwen4ExpForConditionalGeneration]\n")
    check(H.apply(root) is True and H.apply(root) is False, "hook appended once")
    compile(src.read_text(), str(src), "exec")
    check(src.read_text().count(H.MARK) == 1, "the patched file compiles, one hook")
    src.write_text("EntryClass = [Other]\n")
    try:
        H.apply(root)
        check(False, "another file is refused")
    except SystemExit:
        check(True, "another file is refused")
    print("all checks passed")


if __name__ == "__main__":
    main()
