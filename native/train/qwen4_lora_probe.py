#!/usr/bin/env python3
"""Can a LoRA be trained on Qwen4-35B-A3B on one DGX Spark? A probe: load the
FP8 checkpoint in transformers, put a PEFT LoRA on the attention and GDN
projections (the modules ../sglang-qwen4/ serves adapters on), and run a few
forward + backward + AdamW steps at a few sequence lengths.

    ./probe.sh                                  # in the serving image, see there
    python3 qwen4_lora_probe.py compare --logprobs OUT/base-logprobs.json   # host, server up

What it reports, in this order:
  1. load: time, the checkpoint's quantization as loaded (FP8 experts / FP8
     n-gram table / BF16 attention and GDN), memory after loading;
  2. adapter: the modules PEFT wrapped (expect 130: 10 x q/k/v/o, 30 x
     in_proj_qkv/in_proj_z/out_proj), trainable parameters;
  3. base logprobs: per-token logprobs of a fixed ~300-token text through the
     model with the fresh adapter (B = 0, so the base model), saved to
     OUT/base-logprobs.json; `compare` later scores the same ids on SGLang
     (the serving numerics against the training ones);
  4. steps: per sequence length, a forward-only pass (tok/s), then --steps
     training steps on one sequence (loss, gradient norm, s/step, tok/s), with
     peak allocated memory and the lowest MemAvailable seen (unified memory:
     what the rest of the box had left). The loss should fall over the steps
     (the same sequence each time), and the lora_B gradients must be non-zero;
  5. the adapter after the steps, saved to OUT/adapter (PEFT format, the
     target list written out by name, as SGLang wants it): serve it with
     LORA="probe=OUT/adapter" ../sglang-qwen4/serve.sh to close the loop.

A failure is a result too: the step that fails, and the error, say what is
missing (the FP8 Triton kernel, a backward, memory). --dequantize loads the
experts as BF16 instead (~64 GiB more), the fallback when the FP8 kernel is not
available for this platform.
"""

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"

TEXT = (
    "Санкт-Петербург основан Петром Первым в 1703 году в устье Невы. Город строился как "
    "морской порт и новая столица, и за два века стал одним из крупнейших городов Европы. "
    "Его центр с каналами, мостами и набережными внесён в список всемирного наследия ЮНЕСКО.\n\n"
    "The immune system defends the body against infection. Innate immunity reacts within "
    "minutes and is not specific; adaptive immunity takes days, learns the shape of a pathogen "
    "and remembers it, which is why a vaccine can teach it without the disease.\n\n"
    "def lru_cache(capacity):\n"
    "    \"\"\"A minimal LRU cache: get and put in O(1).\"\"\"\n"
    "    from collections import OrderedDict\n"
    "    data = OrderedDict()\n\n"
    "    def get(key):\n"
    "        if key not in data:\n"
    "            return None\n"
    "        data.move_to_end(key)\n"
    "        return data[key]\n\n"
    "    def put(key, value):\n"
    "        data[key] = value\n"
    "        data.move_to_end(key)\n"
    "        if len(data) > capacity:\n"
    "            data.popitem(last=False)\n\n"
    "    return get, put\n\n"
    "Чтобы заварить зелёный чай, воду нагревают до 70–80 °C: кипяток делает чай горьким. "
    "Берут одну-две чайные ложки на 200 мл и настаивают две-три минуты.\n"
)


def gib(n):
    return n / 2**30


def mem_available():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


class Dev:
    """CUDA timing and memory, or nothing on --device cpu (the CPU run only checks the code paths)."""

    def __init__(self, name):
        import torch
        self.name, self.torch, self.cuda = name, torch, name.startswith("cuda")

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def allocated(self):
        return self.torch.cuda.memory_allocated() if self.cuda else 0

    def peak(self):
        return self.torch.cuda.max_memory_allocated() if self.cuda else 0

    def reset(self):
        if self.cuda:
            self.torch.cuda.empty_cache()
            self.torch.cuda.reset_peak_memory_stats()


class MemWatch:
    """The lowest MemAvailable seen (unified memory: what the rest of the box had left)."""

    def __init__(self, every=0.2):
        self.low = mem_available()
        self.every = every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.low = min(self.low, mem_available())
            time.sleep(self.every)

    def __enter__(self):
        self.low = mem_available()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._stop.clear()
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def tokens_for(tok, n):
    ids = tok.encode(TEXT, add_special_tokens=False).ids
    out = []
    while len(out) < n:
        out += ids
    return out[:n]


def describe_quant(model):
    import torch
    kinds = {}
    for name, p in model.named_parameters():
        if not name.startswith("model.language_model."):
            continue
        key = re.sub(r"\.\d+\.", ".N.", name.split("model.language_model.", 1)[1])
        key = re.sub(r"shard_\d+", "shard_N", key)
        kinds.setdefault(key, set()).add(str(p.dtype).replace("torch.", ""))
    groups = {
        "experts": [k for k in kinds if ".mlp.experts." in k],
        "n-gram table": [k for k in kinds if "ngram_embedding" in k],
        "attention": [k for k in kinds if ".self_attn." in k and "proj.weight" in k],
        "GDN": [k for k in kinds if ".linear_attn." in k and "proj" in k],
        "shared expert": [k for k in kinds if "shared_expert." in k],
    }
    for g, keys in groups.items():
        dts = sorted({d for k in keys for d in kinds[k]})
        print(f"   {g:<14} {', '.join(dts) or '-'}  ({len(keys)} tensor kinds)")
    experts = {type(m).__name__ for n, m in model.named_modules() if n.endswith("mlp.experts")}
    print(f"   expert module: {', '.join(sorted(experts)) or '?'}"
          f"; implementation {getattr(model.config, '_experts_implementation', None) or 'default'}")
    del torch


def logprobs_of(model, ids, device):
    import torch
    with torch.no_grad():
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x).logits[0].float()
        lp = torch.log_softmax(logits[:-1], -1).gather(1, x[0, 1:, None])[:, 0]
    return [None] + [round(float(v), 6) for v in lp]


def probe(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from tokenizers import Tokenizer
    dev = Dev(a.device)
    gpu = (f"GPU {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}"
           if dev.cuda else "CPU (code paths only)")
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, {gpu}")
    for pkg in ("peft", "kernels", "fla"):
        try:
            m = __import__(pkg)
            print(f"   {pkg} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001 - report and go on
            print(f"   {pkg}: not importable ({e})")
    tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer-compat/tokenizer.json"))

    # 1. load
    print(f"\n== 1. load {a.model}{' (experts dequantized to BF16)' if a.dequantize else ''}")
    cls = getattr(transformers, "Qwen4MoeForConditionalGeneration", None) or transformers.AutoModelForImageTextToText
    kw = {"dtype": torch.bfloat16 if dev.cuda else torch.float32, "device_map": a.device}
    if a.dequantize:
        kw["quantization_config"] = transformers.FineGrainedFP8Config(dequantize=True)
    if a.experts:
        kw["experts_implementation"] = a.experts
    t0 = time.time()
    with MemWatch() as mw:
        model = cls.from_pretrained(a.model, **kw)
    model.config.use_cache = False
    print(f"   {time.time() - t0:.0f} s, allocated {gib(dev.allocated()):.1f} GiB, "
          f"MemAvailable now {gib(mem_available()):.1f} GiB (lowest {gib(mw.low):.1f})")
    describe_quant(model)

    # 2. adapter
    print(f"\n== 2. LoRA r={a.rank} alpha={a.alpha} on attention + GDN")
    from peft import LoraConfig, get_peft_model
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0,
                                             target_modules=TARGETS, bias="none"))
    wrapped = sorted({n.split(".lora_A.")[0] for n, _ in model.named_parameters() if ".lora_A." in n})
    kinds = {}
    for n in wrapped:
        k = n.split(".")[-1]
        kinds[k] = kinds.get(k, 0) + 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   {len(wrapped)} modules wrapped ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}), "
          f"{trainable / 1e6:.1f}M trainable parameters")
    if len(wrapped) != 130 and a.device != "cpu":
        print("   WARN: expected 130 (10 x q/k/v/o, 30 x in_proj_qkv/in_proj_z/out_proj)")

    # 3. base logprobs (B = 0: the adapter adds nothing yet)
    print("\n== 3. base logprobs")
    ids = tokens_for(tok, a.logprob_tokens)
    model.eval()
    lp = logprobs_of(model, ids, a.device)
    path = out / f"base-logprobs{'-' + a.tag if a.tag else ''}.json"
    text = [tok.decode([i]) for i in ids]
    path.write_text(json.dumps({"model": a.model, "source": f"transformers{' ' + a.tag if a.tag else ''}",
                                "ids": ids, "logprobs": lp, "text": text}))
    vals = [v for v in lp if v is not None]
    print(f"   {len(ids)} tokens, mean logprob {statistics.mean(vals):.3f} -> {path}")
    if a.logprobs_only:
        return

    # 4. steps
    print(f"\n== 4. steps (batch 1, AdamW lr {a.lr}, gradient checkpointing)")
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
                for s in range(a.steps):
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
              f"peak allocated {gib(dev.peak()):.1f} GiB, MemAvailable low "
              f"{gib(mw.low):.1f} GiB")
        print("      loss " + " ".join(f"{r[0]:.3f}" for r in rows)
              + "   grad norm " + " ".join(f"{r[1]:.2g}" for r in rows)
              + f"   max |grad lora_B| {max(r[2] for r in rows):.2g}")
        if not all(math.isfinite(r[0]) for r in rows):
            print("      WARN: a non-finite loss")
        elif rows[-1][0] >= rows[0][0]:
            print("      WARN: the loss did not fall over the steps")

    # 5. adapter
    path = out / "adapter"
    model.save_pretrained(str(path))
    cfg_path = path / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["target_modules"] = sorted(kinds)  # SGLang wants names, not a regex
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"\n== 5. adapter -> {path} (serve: LORA=\"probe={path}\" ../sglang-qwen4/serve.sh)")


def report(ids, text, lp_a, lp_b, name_a, name_b, top):
    """Where two per-token logprob lists over the same ids part: by likelihood, by position, the largest."""
    rows = [(i, x, y) for i, (x, y) in enumerate(zip(lp_a, lp_b)) if x is not None and y is not None]
    d = [abs(x - y) for _, x, y in rows]
    print(f"{len(rows)} tokens: {name_a} mean logprob {statistics.mean(x for _, x, _ in rows):.3f}, "
          f"{name_b} {statistics.mean(y for _, _, y in rows):.3f}; |difference| mean {statistics.mean(d):.4f}, "
          f"median {statistics.median(d):.4f}, max {max(d):.3f}")
    bands = [("likely (logprob > -1)", lambda t: t > -1), ("middling (-1 .. -5)", lambda t: -5 < t <= -1),
             ("unlikely (< -5)", lambda t: t <= -5)]
    for name, f in bands:
        sel = [abs(x - y) for _, x, y in rows if f(x)]
        if sel:
            print(f"   {name:<24} {len(sel):>4} tokens  |diff| mean {statistics.mean(sel):.4f}  "
                  f"median {statistics.median(sel):.4f}  max {max(sel):.3f}")
    for lo, hi in ((1, 16), (16, 64), (64, 128), (128, 10**9)):
        sel = [abs(x - y) for i, x, y in rows if lo <= i < hi]
        if sel:
            name = f"positions {lo}-{hi - 1}" if hi < 10**9 else f"positions {lo}+"
            print(f"   {name:<24} {len(sel):>4} tokens  |diff| mean {statistics.mean(sel):.4f}  "
                  f"median {statistics.median(sel):.4f}  max {max(sel):.3f}")
    big = sum(x > 0.5 for x in d)
    print(f"   {big} tokens differ by more than 0.5 ({100 * big / len(d):.1f}%); the largest:")
    for i, x, y in sorted(rows, key=lambda r: -abs(r[1] - r[2]))[:top]:
        print(f"      pos {i:>4}  {text[i]!r:<16} {name_a} {x:8.3f}  {name_b} {y:8.3f}  "
              f"after {''.join(text[max(0, i - 6):i])!r}")


def compare(a):
    """Score a logprob dump's ids on the SGLang server (native /generate), or two dumps against each other."""
    # --save / --against without a directory: next to the --logprobs dump
    here = Path(a.logprobs).expanduser().parent
    a.logprobs = str(Path(a.logprobs).expanduser())
    for k in ("save", "against"):
        v = getattr(a, k)
        if v and Path(v).parent == Path():
            setattr(a, k, str(here / v))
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
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
    import common
    body = {"input_ids": ref["ids"], "return_logprob": True, "logprob_start_len": 0,
            "return_text_in_logprobs": True, "sampling_params": {"max_new_tokens": 1, "temperature": 0}}
    req = urllib.request.Request(common.SERVER_ROOT + "/generate", json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=600) as r:
        meta = json.loads(r.read())["meta_info"]
    entries = meta["input_token_logprobs"]
    srv = [e[0] for e in entries]
    text = [(e[2] if len(e) > 2 and e[2] is not None else str(e[1])) for e in entries]
    report(ref["ids"], text, ref["logprobs"], srv, name_a, a.name, a.top)
    if a.save:
        Path(a.save).write_text(json.dumps({"model": ref.get("model"), "source": a.name, "ids": ref["ids"],
                                            "logprobs": srv, "text": text}))
        print(f"   server logprobs -> {a.save}")
    print("Read: differences on likely tokens, or growing with the position, are a mismatch (state carried"
          " along the text: the GDN state dtype, a kernel); a flat, small median is quantization noise."
          " Locate it with dumps from other setups (--save, --against).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("probe", help="(default) load, wrap, step")
    p.add_argument("--model", default="/models/Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--out", default="probe-out")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 4096])
    p.add_argument("--logprob-tokens", type=int, default=300)
    p.add_argument("--dequantize", action="store_true", help="experts as BF16 (no FP8 kernel needed, ~64 GiB more)")
    p.add_argument("--experts", help="transformers experts implementation (eager, grouped_mm, batched_mm, ...)")
    p.add_argument("--logprobs-only", action="store_true", help="stop after the base logprobs (no adapter steps)")
    p.add_argument("--tag", default="", help="name the logprob dump base-logprobs-TAG.json (e.g. bf16 with --dequantize)")
    p.add_argument("--device", default="cuda", help=argparse.SUPPRESS)  # cpu: a code-path check on a tiny model
    c = sub.add_parser("compare", help="score base-logprobs.json on the running SGLang server")
    c.add_argument("--logprobs", default=str(Path.home() / ".cache/gb10-train/probe-out/base-logprobs.json"),
                   help="the dump to score (default: probe.sh's output)")
    c.add_argument("--top", type=int, default=12, help="the largest differences to list")
    c.add_argument("--against", help="another dump to compare with instead of the server")
    c.add_argument("--save", help="write the server's logprobs as a dump (for --against later)")
    c.add_argument("--name", default="SGLang", help="the server's label in the output and in --save")
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("probe", "compare", "-h", "--help"):
        argv = ["probe", *argv]
    a = ap.parse_args(argv)
    (compare if a.cmd == "compare" else probe)(a)


if __name__ == "__main__":
    main()
