#!/usr/bin/env python3
"""Can LoRA adapters for Muse Glimmer 1.5 be trained on one DGX Spark against the
weights vLLM serves? A probe on the NVFP4 checkpoint dequantized to BF16
(../lora/dequant_base.py; train/dequant.sh makes it): load it in transformers, fake-
quantize the MLP inputs as vLLM's W4A4 kernels do, put a PEFT LoRA on the modules
vLLM serves adapters on, and run a few forward + backward + AdamW steps at a few
sequence lengths.

    ./probe.sh                                   # in the serving image, see there
    python3 muse_lora_probe.py compare --logprobs OUT/base-logprobs.json   # host, server up

What it reports, in this order:
  1. load: time, memory after loading, the weights' dtypes (all BF16 expected);
  2. fake quantization: the MLP input scales found (act_scales.safetensors: 52 layers x
     gate / up / down) and the hooks put on the base linears. The base layer sees the
     NVFP4-rounded input (E2M1 codes, an FP8 E4M3 scale per 16, the static global
     scale 1 / input_scale; gate and up share the larger of their two, as vLLM fuses
     them); the LoRA branch, wrapped around it by PEFT, sees the BF16 input, as vLLM's
     LoRA layers do (requires_unquantized_input). Gradients pass straight through the
     rounding. --no-fakequant leaves the MLP inputs in BF16;
  3. adapter: the modules wrapped (expect 364: 52 x q / k / v / o_proj and 52 x mlp
     gate / up / down_proj; never self_attn.gate_proj, the attention's output gate,
     whose name vLLM serves for the MLP's gate), trainable parameters;
  4. base logprobs: per-token logprobs of a fixed ~300-token text with the fresh
     adapter (B = 0: the base), saved to OUT/base-logprobs[-TAG].json; `compare` scores
     the same ids on the running vLLM server (prompt_logprobs): the training numerics
     against the serving ones, with and without fake quantization;
  5. steps: per sequence length, a forward-only pass (tok/s), then --steps training
     steps on one sequence (loss, gradient norm, s/step, tok/s), peak allocated memory
     and the lowest MemAvailable seen (unified memory). The loss should fall, the
     lora_B gradients must be non-zero;
  6. the adapter, saved to OUT/adapter (PEFT, target_modules written out by name):
     LORAS="probe=OUT/adapter" ../serve.sh serves it on the NVFP4 weights.
"""

import argparse
import json
import math
import re
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "train"))
from qwen4_lora_probe import TEXT, Dev, MemWatch, gib, mem_available, report  # noqa: E402

TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
TARGET_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MLP = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj$")


def cast_to_fp4(x):
    """The nearest E2M1 value, ties as vLLM's reference (cast_to_fp4) breaks them."""
    import torch
    s, a = torch.sign(x), torch.abs(x)
    out = torch.zeros_like(a)
    for lo, hi, v, lo_in, hi_in in ((0.25, 0.75, 0.5, False, False), (0.75, 1.25, 1.0, True, True),
                                    (1.25, 1.75, 1.5, False, False), (1.75, 2.5, 2.0, True, True),
                                    (2.5, 3.5, 3.0, False, False), (3.5, 5.0, 4.0, True, True)):
        m = ((a >= lo) if lo_in else (a > lo)) & ((a <= hi) if hi_in else (a < hi))
        out = torch.where(m, torch.full_like(a, v), out)
    out = torch.where(a > 5.0, torch.full_like(a, 6.0), out)
    return out * s


def nvfp4_fake_quant(x, input_scale):
    """x rounded as vLLM's NVFP4 activation quantization rounds it (ref_nvfp4_quant_dequant):
    global multiplier g = 1 / input_scale, an FP8 E4M3 scale per 16 values along the last
    axis, E2M1 codes clipped to +-6; returned in x's dtype."""
    import torch
    shape, k = x.shape, x.shape[-1]
    g = 1.0 / float(input_scale)
    xb = x.float().reshape(-1, k // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    s = torch.clamp(g * amax / 6.0, max=448.0).to(torch.float8_e4m3fn).float()
    step = s / g
    inv = torch.where(step > 0, 1.0 / step, torch.zeros_like(step))
    q = cast_to_fp4(torch.clamp(xb * inv, -6.0, 6.0)) * step
    return q.reshape(shape).to(x.dtype)


def add_fake_quant(model, scales):
    """Pre-hooks on the text MLPs' linears (before PEFT wraps them: the hooks stay on the base
    layer). Returns the number of hooks."""
    by_layer = {}
    for name, v in scales.items():
        m = re.match(r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.input_scale$", name)
        if m:
            by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = float(v)
    n = 0
    for name, mod in model.named_modules():
        m = MLP.match(name)
        if not m:
            continue
        layer, which = int(m.group(1)), m.group(2)
        sc = by_layer.get(layer, {})
        scale = max(sc.get("gate", 0.0), sc.get("up", 0.0)) if which in ("gate", "up") else sc.get("down", 0.0)
        if scale <= 0:
            raise SystemExit(f"no input scale for {name} in act_scales.safetensors")

        def hook(_mod, args, scale=scale):
            x = args[0]
            return (x + (nvfp4_fake_quant(x, scale) - x).detach(),) + tuple(args[1:])

        mod.register_forward_pre_hook(hook)
        n += 1
    return n


def tokens_for(tok, n):
    ids = tok.encode(TEXT, add_special_tokens=False).ids
    out = []
    while len(out) < n:
        out += ids
    return out[:n]


def logprobs_of(model, ids, device):
    import torch
    with torch.no_grad():
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x).logits[0].float()
        lp = torch.log_softmax(logits[:-1], -1).gather(1, x[0, 1:, None])[:, 0]
    return [None] + [round(float(v), 6) for v in lp]


def load_model(a, dev):
    import torch
    import transformers
    cls = getattr(transformers, "MuseGlimmerForConditionalGeneration", None)
    if cls is None:
        raise SystemExit(f"transformers {transformers.__version__} has no MuseGlimmerForConditionalGeneration (5.27 and later do)")
    return cls.from_pretrained(a.model, dtype=torch.bfloat16 if dev.cuda else torch.float32, device_map=a.device)


def probe(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    dev = Dev(a.device)
    gpu = (f"GPU {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}"
           if dev.cuda else "CPU (code paths only)")
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, {gpu}")
    try:
        import peft
        print(f"   peft {peft.__version__}")
    except Exception as e:  # noqa: BLE001
        print(f"   peft: not importable ({e})")
    tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer.json"))
    prov = Path(a.model) / "provenance.json"
    if prov.exists():
        p = json.loads(prov.read_text())
        print(f"   base: {a.model}, dequantized from {p.get('source')} ({p.get('nvfp4_tensors')} NVFP4 tensors)")
    else:
        print(f"   WARN: {a.model} has no provenance.json: not made by dequant_base.py (the BF16 release?)")

    # 1. load
    print(f"\n== 1. load {a.model}")
    t0 = time.time()
    with MemWatch() as mw:
        model = load_model(a, dev)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    dts = sorted({str(p.dtype).replace("torch.", "") for p in model.parameters()})
    print(f"   {time.time() - t0:.0f} s, allocated {gib(dev.allocated()):.1f} GiB, MemAvailable now "
          f"{gib(mem_available()):.1f} GiB (lowest {gib(mw.low):.1f}); parameter dtypes {', '.join(dts)}")

    # 2. fake quantization of the MLP inputs
    print("\n== 2. MLP input fake quantization")
    if a.no_fakequant:
        print("   off (--no-fakequant): the MLP inputs stay BF16, unlike vLLM's W4A4 kernels")
        hooks = 0
    else:
        sp = Path(a.model) / "act_scales.safetensors"
        if not sp.exists():
            raise SystemExit(f"{sp} missing: make the base with dequant_base.py, or --no-fakequant")
        scales = load_file(str(sp))
        hooks = add_fake_quant(model, scales)
        print(f"   {len(scales)} input scales, {hooks} hooks (expect 156: 52 x gate / up / down)")

    # 3. adapter
    print(f"\n== 3. LoRA r={a.rank} alpha={a.alpha}")
    from peft import LoraConfig, get_peft_model
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0,
                                             target_modules=a.targets, bias="none"))
    wrapped = sorted({n.split(".lora_A.")[0] for n, _ in model.named_parameters() if ".lora_A." in n})
    kinds = {}
    for n in wrapped:
        k = ".".join(n.split(".")[-2:])
        kinds[k] = kinds.get(k, 0) + 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   {len(wrapped)} modules wrapped ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}), "
          f"{trainable / 1e6:.1f}M trainable parameters")
    if any(k == "self_attn.gate_proj" for k in kinds):
        raise SystemExit("the attention's output gate (self_attn.gate_proj) got an adapter: fix --targets")
    if any("vision" in n for n in wrapped):
        raise SystemExit("a vision-tower module got an adapter: fix --targets")
    layers = model.base_model.model.config.text_config.num_hidden_layers
    if a.targets == TARGETS and len(wrapped) != 7 * layers:
        print(f"   WARN: expected {7 * layers} (7 per layer)")
    if hooks:
        # the hooks must sit on the base layers, under the adapters, not on the wrappers
        on_base = sum(1 for n, m in model.named_modules() if n.endswith(".base_layer") and MLP.match(
            n.replace("base_model.model.", "", 1)[: -len(".base_layer")]) and m._forward_pre_hooks)
        print(f"   fake quantization on the base layers under the adapters: {on_base} of {hooks}")
        if on_base != hooks:
            raise SystemExit("the fake-quantization hooks are not on the wrapped base layers")

    # 4. base logprobs
    print("\n== 4. base logprobs")
    ids = tokens_for(tok, a.logprob_tokens)
    model.eval()
    lp = logprobs_of(model, ids, a.device)
    tag = a.tag or ("nofq" if a.no_fakequant else "fq")
    path = out / f"base-logprobs-{tag}.json"
    text = [tok.decode([i]) for i in ids]
    path.write_text(json.dumps({"model": a.model, "source": f"transformers {tag}", "ids": ids, "logprobs": lp, "text": text}))
    vals = [v for v in lp if v is not None]
    print(f"   {len(ids)} tokens, mean logprob {statistics.mean(vals):.3f} -> {path}")
    if a.logprobs_only:
        return

    # 5. steps
    print(f"\n== 5. steps (batch 1, AdamW lr {a.lr}, gradient checkpointing)")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    for n in a.lengths:
        x = torch.tensor([tokens_for(tok, n)], device=a.device)
        dev.reset()
        try:
            with MemWatch() as mw:
                model.eval()
                with torch.no_grad():
                    dev.sync()
                    t = time.time()
                    model(input_ids=x)
                    dev.sync()
                    fwd = time.time() - t
                model.train()
                rows = []
                for _ in range(a.steps):
                    dev.sync()
                    t = time.time()
                    loss = model(input_ids=x, labels=x).loss
                    loss.backward()
                    b_grad = max((p.grad.abs().max().item() for name, p in model.named_parameters()
                                  if p.grad is not None and ".lora_B." in name), default=0.0)
                    gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    dev.sync()
                    rows.append((loss.item(), gn, b_grad, time.time() - t))
        except Exception as e:  # noqa: BLE001 - the failing length is the result
            print(f"   {n} tokens: FAILED: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc(limit=6)
            break
        dts = [r[3] for r in rows[1:]] or [rows[0][3]]
        step = statistics.median(dts)
        print(f"   {n} tokens: forward {n / fwd:,.0f} tok/s; train {step:.2f} s/step = {n / step:,.0f} tok/s; "
              f"peak allocated {gib(dev.peak()):.1f} GiB, MemAvailable low {gib(mw.low):.1f} GiB")
        print("      loss " + " ".join(f"{r[0]:.3f}" for r in rows)
              + "   grad norm " + " ".join(f"{r[1]:.2g}" for r in rows)
              + f"   max |grad lora_B| {max(r[2] for r in rows):.2g}")
        if not all(math.isfinite(r[0]) for r in rows):
            print("      WARN: a non-finite loss")
        elif rows[-1][0] >= rows[0][0]:
            print("      WARN: the loss did not fall over the steps")

    # 6. adapter
    path = out / "adapter"
    model.save_pretrained(str(path))
    cfg_path = path / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["target_modules"] = sorted({k.split(".")[-1] for k in kinds})  # names, not a regex
    cfg["base_model_name_or_path"] = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"\n== 6. adapter -> {path} (serve: LORAS=\"probe={path}\" ../serve.sh)")


def compare(a):
    """Score a logprob dump's ids on the running vLLM server (/v1/completions, prompt_logprobs),
    or two dumps against each other."""
    here = Path(a.logprobs).expanduser().parent
    a.logprobs = str(Path(a.logprobs).expanduser())
    for k in ("save", "against"):
        v = getattr(a, k)
        if v:
            v = Path(v).expanduser()
            setattr(a, k, str(here / v if v.parent == Path() else v))
    ref = json.loads(Path(a.logprobs).read_text())
    name_a = ref.get("source", "transformers")
    if a.against:
        other = json.loads(Path(a.against).read_text())
        if other["ids"] != ref["ids"]:
            sys.exit(f"{a.against}: other token ids than {a.logprobs}")
        text = ref.get("text") or other.get("text") or [str(i) for i in ref["ids"]]
        report(ref["ids"], text, ref["logprobs"], other["logprobs"], name_a, other.get("source", "other"), a.top)
        return
    import urllib.request
    sys.path.insert(0, str(HERE.parent.parent / "bench"))
    import common
    body = {"model": a.model or common.MODEL, "prompt": ref["ids"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    req = urllib.request.Request(common.BASE_URL.rstrip("/") + "/completions", json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=600) as r:
        pl = json.loads(r.read())["choices"][0]["prompt_logprobs"]
    srv, text = [], []
    for i, entry in zip(ref["ids"], pl):
        if not entry:
            srv.append(None)
            text.append(ref.get("text", [""] * len(ref["ids"]))[len(text)])
            continue
        e = entry.get(str(i)) or entry.get(i)
        srv.append(None if e is None else float(e["logprob"]))
        text.append((e or {}).get("decoded_token") or str(i))
    report(ref["ids"], text, ref["logprobs"], srv, name_a, a.name, a.top)
    if a.save:
        Path(a.save).write_text(json.dumps({"model": ref.get("model"), "source": a.name, "ids": ref["ids"], "logprobs": srv, "text": text}))
        print(f"   server logprobs -> {a.save}")
    print("Read: the fake-quantized dump (fq) should sit closer to vLLM than the BF16-input one (nofq);"
          " a flat, small median is the remaining rounding and summation-order noise.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("probe", help="(default) load, fake-quantize, wrap, step")
    p.add_argument("--model", default="/models/gb10/Muse-Glimmer-1.5-30B-NVFP4-as-BF16")
    p.add_argument("--out", default="muse-probe-out")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 4096])
    p.add_argument("--logprob-tokens", type=int, default=300)
    p.add_argument("--targets", default=TARGETS, help="PEFT target regex (default: q/k/v/o + MLP of the text layers)")
    p.add_argument("--no-fakequant", action="store_true", help="leave the MLP inputs in BF16")
    p.add_argument("--logprobs-only", action="store_true", help="stop after the base logprobs")
    p.add_argument("--tag", default="", help="name the dump base-logprobs-TAG.json (default fq / nofq)")
    p.add_argument("--device", default="cuda", help=argparse.SUPPRESS)  # cpu: a code-path check on a tiny model
    c = sub.add_parser("compare", help="score a base-logprobs dump on the running vLLM server")
    c.add_argument("--logprobs", default=str(Path.home() / ".cache/gb10-train/muse-probe-out/base-logprobs-fq.json"))
    c.add_argument("--model", help="the served model id (default: bench/common.py's, GB10_MODEL)")
    c.add_argument("--top", type=int, default=12)
    c.add_argument("--against", help="another dump to compare with instead of the server")
    c.add_argument("--save", help="write the server's logprobs as a dump")
    c.add_argument("--name", default="vLLM")
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("probe", "compare", "-h", "--help"):
        argv = ["probe", *argv]
    a = ap.parse_args(argv)
    (compare if a.cmd == "compare" else probe)(a)


if __name__ == "__main__":
    main()
