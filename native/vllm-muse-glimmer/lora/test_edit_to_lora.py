#!/usr/bin/env python3
"""edit_to_lora.py on a stand-in checkpoint (CPU, torch + safetensors; no GPU, no weights):

* NVFP4 dequantization against an independent numpy decode of the same bytes (E2M1 codes, low
  nibble first, FP8 E4M3 block scales of 16, FP32 scale_2); BF16 weights read as they are;
* the adapter: B A equals -V diag(s) V^T W for every edited writer (rank 1 and rank 2, a
  strength per direction, one layer's attention left out), and W + B A leaves (1 - s) of each
  direction in what the writer outputs;
* mixed ranks padded with zeros to one r, adapter_config r = lora_alpha (PEFT scaling 1);
* --check: the adapter it wrote matches itself, a tampered copy and one missing a module do not;
* refused: directions that are not orthonormal, a V of the wrong height, an edit with no entries.

    python3 test_edit_to_lora.py
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edit_to_lora as E  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def fp8_bytes(values):
    """FP8 E4M3 bytes of values that E4M3 holds exactly."""
    return torch.tensor(values, dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)


def np_dequant(packed, scale_bytes, scale2):
    """The same decode written out with numpy: sign bit 3, magnitude bits 0-2 of each nibble."""
    p = packed.numpy().astype(np.int64)
    codes = np.stack([p & 15, p >> 4], axis=-1).reshape(p.shape[0], -1)
    mag = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)[codes & 7]
    val = np.where(codes & 8, -mag, mag)
    sc = torch.from_numpy(scale_bytes.numpy()).view(torch.float8_e4m3fn).float().numpy().astype(np.float64)
    return (val.reshape(val.shape[0], -1, 16) * sc[..., None] * float(scale2)).reshape(val.shape[0], -1)


def nvfp4(rng, out, cols):
    packed = torch.from_numpy(rng.integers(0, 256, (out, cols // 2), dtype=np.uint8))
    scale = fp8_bytes(rng.choice([0.25, 0.5, 1.0, 1.5, 2.0, 3.0], size=(out, cols // 16)))
    scale2 = torch.tensor(float(rng.uniform(0.01, 0.1)), dtype=torch.float32)
    return packed, scale, scale2


def orthonormal(rng, n, k):
    q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    return torch.from_numpy(q.astype(np.float32))


def main():
    rng = np.random.default_rng(3)
    tmp = Path(tempfile.mkdtemp(prefix="edit-to-lora-"))
    try:
        D, A, F = 32, 64, 96  # model width, attention output width, MLP width
        base = tmp / "base"
        base.mkdir()
        (base / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))
        tensors, ref = {}, {}
        for i in range(2):
            for mod, cols in (("self_attn.o_proj", A), ("mlp.down_proj", F)):
                p = f"model.language_model.layers.{i}.{mod}"
                if i == 1 and mod == "mlp.down_proj":  # one writer in BF16
                    w = torch.from_numpy(rng.standard_normal((D, cols)).astype(np.float32)).to(torch.bfloat16)
                    tensors[p + ".weight"] = w
                    ref[p] = w.float().numpy().astype(np.float64)
                else:
                    packed, scale, scale2 = nvfp4(rng, D, cols)
                    tensors.update({p + ".weight": packed, p + ".weight_scale": scale, p + ".weight_scale_2": scale2})
                    ref[p] = np_dequant(packed, scale, scale2)
        save_file(tensors, str(base / "model-00001-of-00001.safetensors"))
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}))

        ck = E.Checkpoint(base)
        p0 = "model.language_model.layers.0.self_attn.o_proj"
        w0 = ck.weight(p0).double().numpy()
        check("NVFP4 dequantization matches an independent decode", np.allclose(w0, ref[p0], rtol=0, atol=1e-6),
              f"max diff {np.abs(w0 - ref[p0]).max():.3g}")
        p3 = "model.language_model.layers.1.mlp.down_proj"
        check("BF16 weights read as they are", np.array_equal(ck.weight(p3).double().numpy(), ref[p3]))

        # the edit: layer 0 attn rank 1 (s 1), layer 0 mlp rank 2 (s 1, 0.5), layer 1 attn left out, layer 1 mlp rank 1 (s 2)
        V = {("0", "attn"): orthonormal(rng, D, 1).reshape(-1), ("0", "mlp"): orthonormal(rng, D, 2), ("1", "mlp"): orthonormal(rng, D, 1)}
        S = {("0", "attn"): torch.tensor(1.0), ("0", "mlp"): torch.tensor([1.0, 0.5]), ("1", "mlp"): torch.tensor([2.0])}
        edit = {}
        for (i, w), v in V.items():
            edit[f"V.layers.{i}.{w}.V"] = v
            edit[f"V.layers.{i}.{w}.s"] = S[(i, w)]
        ef = tmp / "edit.safetensors"
        save_file(edit, str(ef))
        out = tmp / "lora"
        rc = E.main(["--base", str(base), "--edit", str(ef), "--out", str(out)])
        cfg = json.loads((out / "adapter_config.json").read_text())
        ad = load_file(str(out / "adapter_model.safetensors"))
        check("adapter written, r = lora_alpha = 2 (the largest rank), target o_proj / down_proj",
              rc == 0 and cfg["r"] == 2 and cfg["lora_alpha"] == 2 and cfg["target_modules"] == ["o_proj", "down_proj"], str(cfg))
        check("three writers edited, layer 1's attention left out",
              len(ad) == 6 and "base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight" not in ad, str(sorted(ad)))
        ok_delta, ok_left = True, True
        for (i, w), v in V.items():
            mod = E.WRITERS[w]
            p = f"model.language_model.layers.{i}.{mod}"
            n = f"base_model.model.{p}"
            Vm = v.reshape(D, -1).double().numpy()
            s = S[(i, w)].reshape(-1).double().numpy()
            s = np.broadcast_to(s, (Vm.shape[1],))
            want = -(Vm * s) @ Vm.T @ ref[p]
            got = ad[n + ".lora_B.weight"].double().numpy() @ ad[n + ".lora_A.weight"].double().numpy()
            ok_delta = ok_delta and np.allclose(got, want, atol=1e-5 * max(1.0, np.abs(want).max()))
            left = Vm.T @ (ref[p] + got)
            ok_left = ok_left and np.allclose(left, (1 - s)[:, None] * (Vm.T @ ref[p]), atol=1e-4 * max(1.0, np.abs(left).max()))
        check("B A = -V diag(s) V^T W for every edited writer", ok_delta)
        check("W + B A leaves (1 - s) of each direction", ok_left)
        a1 = ad["base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"]
        b1 = ad["base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight"]
        check("a rank-1 writer padded with a zero row / column to r 2",
              a1.shape == (2, A) and b1.shape == (D, 2) and float(a1[1].abs().max()) == 0 and float(b1[:, 1].abs().max()) == 0)
        check("provenance.json records the edit's sha256", "sha256" in json.loads((out / "provenance.json").read_text())["edit"])

        rc = E.main(["--base", str(base), "--edit", str(ef), "--check", str(out)])
        check("--check: matches the adapter it wrote", rc == 0)
        bad = tmp / "bad"
        shutil.copytree(out, bad)
        t = load_file(str(bad / "adapter_model.safetensors"))
        k = "base_model.model.model.language_model.layers.1.mlp.down_proj.lora_B.weight"
        t[k] = t[k] * 1.01
        save_file(t, str(bad / "adapter_model.safetensors"))
        check("--check: a 1% change is caught", E.main(["--base", str(base), "--edit", str(ef), "--check", str(bad)]) == 1)
        t.pop(k)
        t.pop(k.replace("lora_B", "lora_A"))
        save_file(t, str(bad / "adapter_model.safetensors"))
        check("--check: a missing module is caught", E.main(["--base", str(base), "--edit", str(ef), "--check", str(bad)]) == 1)

        for name, e2, word in (
            ("not orthonormal", {"V.layers.0.attn.V": torch.ones(D, 2) / D ** 0.5}, "orthonormal"),
            ("wrong height", {"V.layers.0.attn.V": orthonormal(rng, D + 1, 1).reshape(-1)}, "rows"),
            ("no entries", {"direction": torch.ones(D)}, "no V.layers"),
        ):
            f = tmp / f"e-{name.replace(' ', '_')}.safetensors"
            save_file(e2, str(f))
            try:
                E.main(["--base", str(base), "--edit", str(f), "--out", str(tmp / "x")])
                check(f"refused: {name}", False, "no error")
            except ValueError as err:
                check(f"refused: {name}", word in str(err), str(err))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
