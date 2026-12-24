#!/usr/bin/env python3
"""dequant_base.py on a stand-in NVFP4 checkpoint (CPU, torch + safetensors):

* NVFP4 tensors (one with a 1-element weight_scale_2, one with a 0-d one, as the real
  checkpoint has both) come out as BF16 of an independent numpy decode, rounded once;
* an MXFP8 tensor (E4M3 + E8M0 per 32 inputs) comes out exact;
* BF16 and F32 tensors are copied bit for bit; no scale tensor is left in the output;
* the MLP input scales go to act_scales.safetensors, the others do not;
* shards split at --shard-gib and the index names every tensor once;
* config.json loses quantization_config and says bfloat16; the tokenizer files are copied;
  provenance.json counts the tensors and gives the largest BF16 rounding (<= 2^-8);
* a non-empty output directory is refused.

    python3 test_dequant_base.py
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
import dequant_base as Q  # noqa: E402
from test_edit_to_lora import np_dequant, nvfp4  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def main():
    rng = np.random.default_rng(7)
    tmp = Path(tempfile.mkdtemp(prefix="dequant-base-"))
    try:
        src = tmp / "src"
        src.mkdir()
        t = {}
        L = "model.language_model.layers.0"
        a_packed, a_scale, a_s2 = nvfp4(rng, 64, 128)  # q_proj-like: weight_scale_2 of shape [1]
        t.update({f"{L}.self_attn.q_proj.weight": a_packed, f"{L}.self_attn.q_proj.weight_scale": a_scale,
                  f"{L}.self_attn.q_proj.weight_scale_2": a_s2.reshape(1)})
        m_packed, m_scale, m_s2 = nvfp4(rng, 96, 64)  # mlp-like: a 0-d weight_scale_2 and an input scale
        t.update({f"{L}.mlp.down_proj.weight": m_packed, f"{L}.mlp.down_proj.weight_scale": m_scale,
                  f"{L}.mlp.down_proj.weight_scale_2": m_s2, f"{L}.mlp.down_proj.input_scale": torch.tensor(0.0123),
                  f"{L}.mlp.gate_proj.input_scale": torch.tensor(0.0456)})
        e4 = torch.from_numpy(rng.choice([-2.0, -0.5, 0.0, 0.25, 1.0, 1.5, 3.0], size=(16, 64)).astype(np.float32))
        sc = torch.from_numpy(rng.integers(120, 134, size=(16, 2), dtype=np.uint8))
        V = "model.vision_tower.layers.0.attn.q_proj"
        t.update({f"{V}.weight": e4.to(torch.float8_e4m3fn), f"{V}.weight_scale_inv": sc})
        norm = torch.from_numpy(rng.standard_normal(64).astype(np.float32)).to(torch.bfloat16)
        bias = torch.from_numpy(rng.standard_normal(16).astype(np.float32))
        t.update({f"{L}.input_layernorm.weight": norm, f"{V}.bias": bias,
                  "model.vision_tower.layers.0.attn.k_proj.input_scale": torch.tensor(1.0)})
        names = list(t)
        save_file({k: t[k] for k in names[:5]}, str(src / "model-00001-of-00002.safetensors"))
        save_file({k: t[k] for k in names[5:]}, str(src / "model-00002-of-00002.safetensors"))
        wm = {k: ("model-00001-of-00002.safetensors" if i < 5 else "model-00002-of-00002.safetensors") for i, k in enumerate(names)}
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
        (src / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "dtype": "bfloat16",
                                                      "quantization_config": {"quant_method": "modelopt"}, "text_config": {"num_hidden_layers": 1}}))
        for f in ("tokenizer.json", "chat_template.jinja", "generation_config.json"):
            (src / f).write_text("{}")

        out = tmp / "out"
        rc = Q.main(["--src", str(src), "--out", str(out), "--shard-gib", str(10000 / 2**30)])
        idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        got = {}
        for f in set(idx.values()):
            got.update(load_file(str(out / f)))
        check("written, in several shards", rc == 0 and len(set(idx.values())) >= 2, str(sorted(set(idx.values()))))
        want_names = {f"{L}.self_attn.q_proj.weight", f"{L}.mlp.down_proj.weight", f"{V}.weight", f"{L}.input_layernorm.weight", f"{V}.bias"}
        check("every weight once, no scale tensor left", set(idx) == want_names == set(got), str(sorted(idx)))
        for name, (p, s, s2) in ((f"{L}.self_attn.q_proj.weight", (a_packed, a_scale, a_s2)), (f"{L}.mlp.down_proj.weight", (m_packed, m_scale, m_s2))):
            ref = torch.from_numpy(np_dequant(p, s, s2)).float().to(torch.bfloat16)
            check(f"NVFP4 -> BF16 of an independent decode: {name.split('.')[-2]}",
                  got[name].dtype == torch.bfloat16 and got[name].shape == ref.shape and torch.equal(got[name], ref))
        mref = (e4.reshape(16, 2, 32) * torch.pow(2.0, sc.float() - 127).unsqueeze(-1)).reshape(16, 64)
        check("MXFP8 -> BF16, exact", torch.equal(got[f"{V}.weight"].float(), mref) and got[f"{V}.weight"].dtype == torch.bfloat16)
        check("BF16 and F32 tensors copied bit for bit", torch.equal(got[f"{L}.input_layernorm.weight"], norm) and torch.equal(got[f"{V}.bias"], bias))
        acts = load_file(str(out / "act_scales.safetensors"))
        check("MLP input scales kept apart, others not",
              set(acts) == {f"{L}.mlp.down_proj.input_scale", f"{L}.mlp.gate_proj.input_scale"} and abs(float(acts[f"{L}.mlp.down_proj.input_scale"]) - 0.0123) < 1e-7, str(acts))
        cfg = json.loads((out / "config.json").read_text())
        check("config.json: no quantization_config, bfloat16", "quantization_config" not in cfg and cfg["dtype"] == "bfloat16")
        check("tokenizer, chat template, generation config copied",
              all((out / f).exists() for f in ("tokenizer.json", "chat_template.jinja", "generation_config.json")))
        prov = json.loads((out / "provenance.json").read_text())
        check("provenance: 2 NVFP4, 1 MXFP8, rounding <= 2^-8",
              prov["nvfp4_tensors"] == 2 and prov["mxfp8_tensors"] == 1 and 0 < prov["bf16_rounding_max_rel"] <= 2 ** -8, str(prov))
        try:
            Q.main(["--src", str(src), "--out", str(out)])
            check("a non-empty output directory refused", False, "no error")
        except SystemExit:
            check("a non-empty output directory refused", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
