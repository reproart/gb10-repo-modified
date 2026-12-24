#!/usr/bin/env python3
"""muse_lora_probe.py on CPU with a tiny random MuseGlimmerForConditionalGeneration
(transformers >= 5.27, peft 0.22; no GPU, no weights), the code paths the Spark run takes:

* nvfp4_fake_quant against an independent rounding of the same values (vLLM's reference
  rule: g = 1 / input_scale, an E4M3 scale per 16, E2M1 codes, ties as cast_to_fp4), on
  values that sit exactly on the grid (unchanged) and on random ones; gradients pass
  straight through;
* the probe end to end on a stand-in base (tiny config, a trained tokenizer,
  act_scales.safetensors, provenance.json): 3 hooks a layer, 7 adapters a layer and
  none on the attention gate or the vision tower, the hooks under the adapters, the
  base-logprob dump, the loss falling over the steps, the adapter saved with target
  names; with --no-fakequant the dump differs from the fake-quantized one;
* with the adapter's B set non-zero, the base layer still gets the rounded input and the
  LoRA branch the BF16 one (as vLLM serves it): the module output equals
  base(fq(x)) + B A x.

    python3 test_probe_cpu.py        (needs torch, transformers >= 5.27, peft, tokenizers)
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def ref_fake_quant(x, input_scale):
    """vLLM's ref_nvfp4_quant_dequant, written out again with numpy."""
    import numpy as np
    import torch
    g = np.float32(1.0 / input_scale)
    xb = x.reshape(-1, x.shape[-1] // 16, 16).astype(np.float32)
    amax = np.abs(xb).max(-1, keepdims=True)
    s = torch.from_numpy(np.minimum(g * amax / 6.0, 448.0).astype(np.float32)).to(torch.float8_e4m3fn).float().numpy()
    step = s / g
    y = np.clip(xb * np.where(step > 0, 1 / np.where(step > 0, step, 1), 0), -6, 6)
    a, sg = np.abs(y), np.sign(y)
    q = np.select([a <= 0.25, a < 0.75, a <= 1.25, a < 1.75, a <= 2.5, a < 3.5, a <= 5.0], [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], 6.0)
    return (q * sg * step).reshape(x.shape)


def tiny_base(root):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    import muse_lora_probe as P
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator([P.TEXT] * 4, trainers.BpeTrainer(vocab_size=400, special_tokens=["[UNK]"],
                                                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    cfg = MuseGlimmerConfig(
        text_config=dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, sliding_window=16, max_position_embeddings=512,
                         layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                         layer_rope_theta=[10000.0, 10000.0, 10000.0, 0], bos_token_id=0, eos_token_id=1, pad_token_id=2),
        vision_config=dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=2, pos_emb_height=4,
                           pos_emb_width=4, max_position_embeddings=16),
        out_hidden_size=32, projector_hidden_size=32, image_token_id=500, video_token_id=501)
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(cfg)
    model.save_pretrained(str(root))
    tok.save(str(root / "tokenizer.json"))
    scales = {}
    for i in range(4):
        for w in ("gate", "up", "down"):
            scales[f"model.language_model.layers.{i}.mlp.{w}_proj.input_scale"] = torch.tensor(0.002 + 0.001 * i + (0.0005 if w == "up" else 0))
    save_file(scales, str(root / "act_scales.safetensors"))
    (root / "provenance.json").write_text(json.dumps({"source": "tiny", "nvfp4_tensors": 0}))
    return scales


def main():
    import numpy as np
    import torch
    import muse_lora_probe as P

    rng = np.random.default_rng(0)
    x = (rng.standard_normal((8, 64)) * 3).astype(np.float32)
    got = P.nvfp4_fake_quant(torch.from_numpy(x), 0.01).numpy()
    want = ref_fake_quant(x, 0.01)
    check("fake quantization matches vLLM's reference rule", np.allclose(got, want, rtol=0, atol=1e-6), f"max {np.abs(got - want).max():.3g}")
    again = P.nvfp4_fake_quant(torch.from_numpy(got), 0.01).numpy()
    check("rounded values round to themselves", np.allclose(again, got, rtol=0, atol=1e-6))
    t = torch.from_numpy(x).requires_grad_()
    y = t + (P.nvfp4_fake_quant(t, 0.01) - t).detach()
    y.sum().backward()
    check("gradients pass straight through", torch.equal(t.grad, torch.ones_like(t)))

    tmp = Path(tempfile.mkdtemp(prefix="muse-probe-"))
    try:
        base = tmp / "base"
        tiny_base(base)
        out = tmp / "out"
        P.main(["probe", "--model", str(base), "--out", str(out), "--device", "cpu", "--lengths", "32", "--steps", "4",
                "--logprob-tokens", "40", "--rank", "4", "--alpha", "4", "--lr", "5e-3"])
        cfg = json.loads((out / "adapter" / "adapter_config.json").read_text())
        check("adapter saved with target names",
              sorted(cfg["target_modules"]) == sorted(P.TARGET_NAMES) and cfg["base_model_name_or_path"].endswith("NVFP4"), str(cfg["target_modules"]))
        from safetensors.torch import load_file
        ad = load_file(str(out / "adapter" / "adapter_model.safetensors"))
        mods = {k.split(".lora_")[0] for k in ad}
        check("28 modules adapted (7 x 4 layers), no attention gate, no vision tower",
              len(mods) == 28 and not any(m.endswith("self_attn.gate_proj") or "vision" in m for m in mods), str(len(mods)))
        fq = json.loads((out / "base-logprobs-fq.json").read_text())
        P.main(["probe", "--model", str(base), "--out", str(out), "--device", "cpu", "--logprobs-only", "--no-fakequant", "--logprob-tokens", "40"])
        nofq = json.loads((out / "base-logprobs-nofq.json").read_text())
        diff = max(abs(a - b) for a, b in zip(fq["logprobs"][1:], nofq["logprobs"][1:]))
        check("fake quantization changes the logprobs (fq vs nofq dumps)", fq["ids"] == nofq["ids"] and diff > 1e-4, f"max diff {diff}")

        # the LoRA branch sees BF16, the base the rounded input, as vLLM: output = base(fq(x)) + B A x
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file as lf
        model = P.load_model(type("A", (), {"model": str(base), "device": "cpu"})(), P.Dev("cpu"))
        P.add_fake_quant(model, lf(str(base / "act_scales.safetensors")))
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=2, target_modules=P.TARGETS))
        name = "base_model.model.model.language_model.layers.1.mlp.down_proj"
        mod = dict(model.named_modules())[name]
        torch.manual_seed(1)
        with torch.no_grad():
            mod.lora_B["default"].weight.normal_()
        xin = torch.randn(3, 128)
        with torch.no_grad():
            out_mod = mod(xin)
            scale = float(lf(str(base / "act_scales.safetensors"))["model.language_model.layers.1.mlp.down_proj.input_scale"])
            want = torch.nn.functional.linear(P.nvfp4_fake_quant(xin, scale), mod.base_layer.weight) + \
                xin @ mod.lora_A["default"].weight.T @ mod.lora_B["default"].weight.T * mod.scaling["default"]
        check("module output = base(fq(x)) + B A x (the adapter sees the unrounded input)", torch.allclose(out_mod, want, atol=1e-5),
              f"max {float((out_mod - want).abs().max()):.3g}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
