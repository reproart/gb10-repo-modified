#!/usr/bin/env python3
"""LoRA SFT on one DGX Spark, with forks from the middle: Qwen4-35B-A3B, or Muse
Glimmer 1.5 (the model directory's config.json says which).

    ./run.sh sft.py --data base.jsonl --name trunk                    # in the serving image, see run.sh
    ./run.sh sft.py --fork RUNS/trunk/fork --data base.jsonl:0.4 niche.jsonl:0.6 --tokens 2e6 --name niche
    ./run.sh sft.py --fork RUNS/trunk/fork --grow-rank 16 --data ... --name niche-wide
    ../vllm-muse-glimmer/train/sft.sh --data ... --name hooks          # Muse Glimmer, its image and base

Qwen4, as ../train/qwen4_lora_probe.py measured it: Qwen's FP8 checkpoint in
transformers 5.26 (FP8 experts and n-gram table frozen), a PEFT LoRA on the
attention and GDN projections (the modules ../sglang-qwen4/ serves adapters
on), activation checkpointing, ~390 tok/s at 4K tokens.

Muse Glimmer, as ../vllm-muse-glimmer/train/muse_lora_probe.py measured it: Meta's
NVFP4 checkpoint dequantized to BF16 (../vllm-muse-glimmer/train/dequant.sh), the
MLP inputs fake-quantized to NVFP4 under the adapters as vLLM's W4A4 kernels round
them (--no-fakequant: BF16), a LoRA on the text layers' q / k / v / o and MLP
gate / up / down (--targets attn,mlp), ~94 tok/s at 4K tokens. Tool-call
arguments go to its template as objects (JSON strings are parsed).

Data: JSON lines, one example a line, either
    {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...,
                  "reasoning_content": ..., "tool_calls": [...]}, {"role": "tool", ...}, ...],
     "tools": [...], "chat_template_kwargs": {"enable_thinking": false}}
rendered with Qwen4's own chat template; the loss is on what the assistant
writes (reasoning, answer, tool calls, the closing <|im_end|>: the template's
generation blocks), in every assistant turn; or
    {"text": "..."}
plain text, every token in the loss. Longer than --seq-len: cut (and counted).

Several --data FILE[:WEIGHT]: WEIGHT is the source's share of the training
tokens (sampled with replacement past one pass); no weights: one pass over
everything, shuffled. --tokens sets the run's length in tokens.

Schedule: WSD (warmup, stable, decay). At the start of the decay the run
saves OUT/fork/ (adapter + optimizer + where it was): the point to branch
from. --fork DIR starts a new run there and runs a decay only, from the
fork's learning rate to zero, on this run's --data (a niche extender: base
data mixed with the niche's). --grow-rank N adds N ranks first, exactly:
A' = [A; A_new], B' = [B, 0] with alpha scaled so alpha / r stays, so the
fork's function is unchanged and the niche gets room of its own (the
optimizer starts fresh then). --resume DIR continues a run from OUT/last/.

Out: OUT/adapter (PEFT, targets by name: serve with
LORA="name=OUT/adapter" ../sglang-qwen4/serve.sh, or LORAS="name=OUT/adapter"
../vllm-muse-glimmer/serve.sh), OUT/fork, OUT/last,
OUT/log.jsonl (one line per logged step), OUT/run.json (arguments, data,
eval losses).
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

TARGET_SETS = {
    "attn": r"self_attn\.(q|k|v|o)_proj",
    "gdn": r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)",
    "mlp": r"mlp\.(gate|up|down)_proj",   # Muse: never self_attn.gate_proj (the attention's output gate)
}
# per model family: the transformers class, default targets, measured train speed (tok/s at 4K, for the plan),
# where its adapters are served, and the checkpoint name adapters record as their base
ARCHS = {
    "qwen4": {"cls": "Qwen4MoeForConditionalGeneration", "targets": "attn,gdn", "tok_s": 390,
              "serve": 'LORA="{name}={path}" ../sglang-qwen4/serve.sh', "base": None},
    "muse": {"cls": "MuseGlimmerForConditionalGeneration", "targets": "attn,mlp", "tok_s": 94,
             "serve": 'LORAS="{name}={path}" ../vllm-muse-glimmer/serve.sh',
             "base": "meta-models/Muse-Glimmer-1.5-30B-NVFP4"},
}


def detect_arch(model_dir):
    try:
        mt = json.loads((Path(model_dir) / "config.json").read_text()).get("model_type", "")
    except (OSError, ValueError):
        mt = ""
    return "muse" if mt.startswith("muse_glimmer") else "qwen4"


def targets_regex(names):
    parts = [TARGET_SETS[n] for n in names.split(",")]
    return r"model\.language_model\.layers\.\d+\.(" + "|".join(parts) + ")"


# ---- data ----------------------------------------------------------------

def args_as_objects(messages):
    """Tool-call arguments as objects (Muse's template refuses JSON strings); the input is left as it is."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=(
                json.loads(c["function"].get("arguments") or "{}")
                if isinstance(c["function"].get("arguments"), str) else c["function"].get("arguments") or {})))
                for c in m["tool_calls"]])
        out.append(m)
    return out


def encode(tok, ex, seq_len, template_kwargs, arch="qwen4"):
    """(input ids, labels with -100 outside the loss, cut?) for one example."""
    if "messages" in ex:
        # Muse: no "Current date" from today's clock, as the servers render it (TEMPLATE_DATE)
        kw = {"current_date": ""} if arch == "muse" else {}
        kw.update(template_kwargs)
        kw.update(ex.get("chat_template_kwargs") or {})
        msgs = args_as_objects(ex["messages"]) if arch == "muse" else ex["messages"]
        d = tok.apply_chat_template(msgs, tools=ex.get("tools"), tokenize=True, return_dict=True,
                                    return_assistant_tokens_mask=True, **kw)
        ids, mask = list(d["input_ids"]), list(d["assistant_masks"])
        labels = [t if m else -100 for t, m in zip(ids, mask)]
    elif "text" in ex:
        ids = tok(ex["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        labels = list(ids)
    else:
        raise ValueError("an example needs 'messages' or 'text'")
    cut = len(ids) > seq_len
    return ids[:seq_len], labels[:seq_len], cut


def load_source(path, tok, seq_len, template_kwargs, limit=None, arch="qwen4"):
    out, cut, empty = [], 0, 0
    with open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            if limit and len(out) >= limit:
                break
            try:
                ids, labels, c = encode(tok, json.loads(line), seq_len, template_kwargs, arch)
            except Exception as e:  # noqa: BLE001 - any bad line: name it and stop
                raise SystemExit(f"{path}:{n + 1}: {type(e).__name__}: {e}") from None
            if not any(x != -100 for x in labels[1:]):
                empty += 1
                continue
            cut += c
            out.append((ids, labels))
    return out, cut, empty


class Mixer:
    """Examples drawn so that each source gives its WEIGHT share of the tokens; shuffled passes per source."""

    def __init__(self, sources, weights, seed):
        self.sources, self.rng = sources, random.Random(seed)
        self.order = [[] for _ in sources]
        self.passes = [0] * len(sources)
        mean_len = [statistics.mean(len(ids) for ids, _ in s) for s in sources]
        # examples drawn per source ~ weight / mean length gives the token shares
        p = [w / m for w, m in zip(weights, mean_len)]
        self.p = [x / sum(p) for x in p]

    def next(self):
        i = self.rng.choices(range(len(self.sources)), self.p)[0]
        if not self.order[i]:
            self.order[i] = list(range(len(self.sources[i])))
            self.rng.shuffle(self.order[i])
            self.passes[i] += 1
        return self.sources[i][self.order[i].pop()]


# ---- schedule ------------------------------------------------------------

def lr_at(step, total, a, peak, decay_only):
    """WSD: linear warmup, flat, then decay to a.min_lr x peak over the last a.decay share (all of it with --fork)."""
    warm = 0 if decay_only else max(1, round(a.warmup * total))
    decay_steps = total if decay_only else max(1, round(a.decay * total))
    start = total - decay_steps
    if step < warm:
        return peak * (step + 1) / warm
    if step < start:
        return peak
    x = (step - start + 1) / decay_steps
    lo = a.min_lr * peak
    if a.decay_shape == "sqrt":
        f = 1 - math.sqrt(x)
    elif a.decay_shape == "cosine":
        f = 0.5 * (1 + math.cos(math.pi * x))
    else:
        f = 1 - x
    return lo + (peak - lo) * f


# ---- model ---------------------------------------------------------------

def add_muse_fake_quant(model, model_dir):
    """The MLP inputs rounded to NVFP4 under the adapters (muse_lora_probe.add_fake_quant); hooks put on."""
    from safetensors.torch import load_file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm-muse-glimmer" / "train"))
    from muse_lora_probe import add_fake_quant
    sp = Path(model_dir) / "act_scales.safetensors"
    if not sp.exists():
        raise SystemExit(f"{sp} missing: make the base with ../vllm-muse-glimmer/train/dequant.sh, or --no-fakequant")
    return add_fake_quant(model, load_file(str(sp)))


def load_model(a, rank, alpha):
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    cls = getattr(transformers, ARCHS[a.arch]["cls"], None)
    if cls is None and a.arch == "muse":
        raise SystemExit(f"transformers {transformers.__version__} has no MuseGlimmerForConditionalGeneration (5.27+)")
    cls = cls or transformers.AutoModelForImageTextToText
    cuda = a.device.startswith("cuda")
    t0 = time.time()
    model = cls.from_pretrained(a.model, dtype=torch.bfloat16 if cuda else torch.float32, device_map=a.device)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if a.arch == "muse":
        if a.no_fakequant:
            print("MLP inputs stay BF16 (--no-fakequant), unlike vLLM's W4A4 kernels", flush=True)
        else:  # before PEFT, so the hooks stay on the base layers and the LoRA branch sees BF16
            print(f"MLP inputs fake-quantized to NVFP4: {add_muse_fake_quant(model, a.model)} hooks", flush=True)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=a.dropout,
                                             target_modules=targets_regex(a.targets), bias="none"))
    n = sum(".lora_A." in k for k, _ in model.named_parameters())
    print(f"model loaded in {time.time() - t0:.0f} s; LoRA r={rank} alpha={alpha:g} on {n} modules "
          f"({a.targets}), {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable",
          flush=True)
    return model


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if ".lora_" in k}


def load_lora(model, state, grow_from=None):
    """Copy saved LoRA weights in; with grow_from=r_old, into the first r_old ranks (the rest: A as initialised,
    B zero), which leaves the function unchanged."""
    import torch
    params = dict(model.named_parameters())
    missing = [k for k in state if k not in params]
    if missing:
        raise SystemExit(f"the checkpoint's LoRA does not fit this model: {missing[:3]} ...")
    with torch.no_grad():
        for k, v in state.items():
            p = params[k]
            if grow_from is None:
                p.copy_(v.to(p.dtype))
            elif ".lora_A." in k:
                p[:grow_from].copy_(v.to(p.dtype))
            else:
                p.zero_()
                p[:, :grow_from].copy_(v.to(p.dtype))


def save_adapter(model, path, names, base=None):
    model.save_pretrained(str(path))
    cfg_path = Path(path) / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["target_modules"] = names  # SGLang and vLLM want names, not a regex
    if base:  # the served checkpoint, not the dequantized copy trained on
        cfg["base_model_name_or_path"] = base
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


def target_names(model):
    return sorted({k.split(".lora_A.")[0].split(".")[-1] for k, _ in model.named_parameters() if ".lora_A." in k})


def save_checkpoint(model, opt, path, meta, base=None):
    import torch
    path.mkdir(parents=True, exist_ok=True)
    save_adapter(model, path / "adapter", target_names(model), base)
    torch.save({"lora": lora_state(model), "opt": opt.state_dict(), "meta": meta}, path / "state.pt")
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def evaluate(model, examples, device):
    import torch
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for ids, labels in examples:
            x = torch.tensor([ids], device=device)
            y = torch.tensor([labels], device=device)
            k = sum(t != -100 for t in labels[1:])
            tot += model(input_ids=x, labels=y).loss.item() * k
            n += k
    model.train()
    return tot / max(n, 1)


# ---- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", nargs="+", required=True, help="FILE[:WEIGHT] JSON lines")
    ap.add_argument("--eval", help="a JSON-lines file scored before, at the fork, at the end, and every --eval-every")
    ap.add_argument("--name", default=time.strftime("sft-%Y%m%dT%H%M%S"))
    ap.add_argument("--out", help="default: $TRAIN_CACHE/runs/NAME")
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "/models/Qwen/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--targets", default=None, help="attn, gdn, mlp (default: attn,gdn for Qwen4, attn,mlp for Muse)")
    ap.add_argument("--arch", choices=["auto", *ARCHS], default="auto", help="default: from the model's config.json")
    ap.add_argument("--no-fakequant", action="store_true", help="Muse: leave the MLP inputs in BF16")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default: = rank")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4, help="peak (with --fork: the fork's, unless given)")
    ap.add_argument("--min-lr", type=float, default=0.0, help="the decay's end, as a share of the peak")
    ap.add_argument("--warmup", type=float, default=0.03, help="share of the steps")
    ap.add_argument("--decay", type=float, default=0.2, help="share of the steps (the fork is saved where it starts)")
    ap.add_argument("--decay-shape", choices=["linear", "sqrt", "cosine"], default="sqrt")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="input tokens per optimizer step")
    ap.add_argument("--tokens", type=float, help="the run's length in input tokens (default: one pass of --data)")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--template-kwargs", default="{}", help='JSON, e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--fork", help="a run's fork/ directory: run a decay from there (niche extender)")
    ap.add_argument("--grow-rank", type=int, default=0, help="with --fork: add N ranks (exact; fresh optimizer)")
    ap.add_argument("--resume", help="a run's last/ directory: continue that run")
    ap.add_argument("--save-every", type=int, default=200, help="steps between OUT/last checkpoints")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--limit", type=int, help="examples per source (a quick try)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="tokenize and plan only, no model")
    ap.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.grow_rank and not a.fork:
        sys.exit("--grow-rank goes with --fork")
    if a.fork and a.resume:
        sys.exit("--fork or --resume, not both")
    a.arch = detect_arch(a.model) if a.arch == "auto" else a.arch
    a.targets = a.targets or ARCHS[a.arch]["targets"]
    base_name = ARCHS[a.arch]["base"]
    out = Path(a.out or Path(os.environ.get("TRAIN_CACHE", ".")) / "runs" / a.name)
    out.mkdir(parents=True, exist_ok=True)

    # where we start from
    start = None
    if a.fork or a.resume:
        import torch
        src = Path(a.fork or a.resume)
        start = torch.load(src / "state.pt", map_location="cpu", weights_only=False)
        m = start["meta"]
        print(f"{'fork' if a.fork else 'resume'} from {src}: run {m['name']}, step {m['step']}, "
              f"r={m['rank']}, lr {m['lr']:.3g}")
    rank = (start["meta"]["rank"] if start else a.rank) + a.grow_rank
    alpha0 = start["meta"]["alpha"] if start else (a.alpha if a.alpha is not None else a.rank)
    alpha = alpha0 * rank / (rank - a.grow_rank) if a.grow_rank else alpha0
    if a.fork and "--lr" not in sys.argv:
        a.lr = start["meta"]["lr"]
    if a.resume:
        a.lr = start["meta"]["peak_lr"]

    # data
    from transformers import AutoTokenizer
    tok_dir = Path(a.model) / "tokenizer-compat"
    tok = AutoTokenizer.from_pretrained(str(tok_dir if tok_dir.is_dir() else a.model))
    template_kwargs = json.loads(a.template_kwargs)
    sources, weights, data_info = [], [], []
    for spec in a.data:
        path, _, w = spec.rpartition(":") if spec.rpartition(":")[2].replace(".", "", 1).isdigit() else (spec, "", "")
        ex, cut, empty = load_source(path, tok, a.seq_len, template_kwargs, a.limit, a.arch)
        if not ex:
            sys.exit(f"{path}: no example with tokens in the loss")
        n_tok = sum(len(i) for i, _ in ex)
        n_lab = sum(sum(t != -100 for t in lab) for _, lab in ex)
        sources.append(ex)
        weights.append(float(w) if w else float(n_tok))
        data_info.append({"path": path, "examples": len(ex), "tokens": n_tok, "loss_tokens": n_lab,
                          "cut": cut, "skipped_empty": empty, "weight": float(w) if w else None})
        print(f"data {path}: {len(ex)} examples, {n_tok:,} tokens ({n_lab:,} in the loss), {cut} cut at "
              f"{a.seq_len}, {empty} without loss tokens skipped{f', weight {w}' if w else ''}", flush=True)
    total_tokens = int(a.tokens or sum(d["tokens"] for d in data_info))
    steps = max(1, math.ceil(total_tokens / a.batch_tokens))
    decay_only = bool(a.fork)
    fork_step = None if decay_only else steps - max(1, round(a.decay * steps))
    eval_ex = load_source(a.eval, tok, a.seq_len, template_kwargs, arch=a.arch)[0] if a.eval else []
    print(f"plan: {total_tokens:,} tokens, {steps} steps of ~{a.batch_tokens:,}, peak lr {a.lr:g}, "
          + ("decay only (fork)" if decay_only else f"warmup {a.warmup:.0%}, decay {a.decay:.0%} "
             f"({a.decay_shape}) from step {fork_step} (the fork is saved there)")
          + f"; {a.arch}, at ~{ARCHS[a.arch]['tok_s']} tok/s about "
          f"{total_tokens / ARCHS[a.arch]['tok_s'] / 3600:.1f} h", flush=True)
    run = {"args": vars(a), "data": data_info, "steps": steps, "rank": rank, "alpha": alpha, "eval": []}
    if a.resume and (out / "run.json").exists():
        run["eval"] = json.loads((out / "run.json").read_text()).get("eval", [])
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    if a.dry_run:
        return

    import torch
    model = load_model(a, rank, alpha)
    names = target_names(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    step0 = 0
    if start:
        load_lora(model, start["lora"], grow_from=(rank - a.grow_rank) if a.grow_rank else None)
        if a.grow_rank:
            print(f"grew the LoRA {rank - a.grow_rank} -> {rank} ranks (alpha {alpha0:g} -> {alpha:g}); "
                  "the optimizer starts fresh")
        else:
            opt.load_state_dict(start["opt"])
        if a.resume:
            step0 = start["meta"]["step"]
            steps = start["meta"]["steps"]
            fork_step = start["meta"].get("fork_step")
            decay_only = start["meta"].get("decay_only", False)
    mixer = Mixer(sources, weights, a.seed + step0)
    log = (out / "log.jsonl").open("a")

    def meta(step, lr):
        return {"name": a.name, "step": step, "steps": steps, "lr": lr, "peak_lr": a.lr, "rank": rank,
                "alpha": alpha, "fork_step": fork_step, "decay_only": decay_only, "targets": a.targets,
                "arch": a.arch}

    def do_eval(tag, step):
        if eval_ex:
            loss = evaluate(model, eval_ex, a.device)
            run["eval"].append({"step": step, "at": tag, "loss": loss})
            (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            print(f"eval ({tag}, step {step}): loss {loss:.4f}", flush=True)

    do_eval("start", step0)
    model.train()
    t_run, seen, losses = time.time(), 0, []
    lr = a.lr
    for step in range(step0, steps):
        if fork_step is not None and step == fork_step:
            save_checkpoint(model, opt, out / "fork", meta(step, lr), base_name)
            print(f"fork saved at step {step} (lr {lr:.3g}) -> {out / 'fork'}", flush=True)
            do_eval("fork", step)
        lr = lr_at(step, steps, a, a.lr, decay_only)
        for g in opt.param_groups:
            g["lr"] = lr
        batch, n_in = [], 0
        while n_in < a.batch_tokens:
            ids, labels = mixer.next()
            batch.append((ids, labels))
            n_in += len(ids)
        n_lab = sum(sum(t != -100 for t in lab[1:]) for _, lab in batch)
        t = time.time()
        tot = 0.0
        for ids, labels in batch:
            k = sum(t_ != -100 for t_ in labels[1:])
            loss = model(input_ids=torch.tensor([ids], device=a.device),
                         labels=torch.tensor([labels], device=a.device)).loss
            (loss * k / n_lab).backward()
            tot += loss.item() * k
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t
        seen += n_in
        losses.append(tot / n_lab)
        rec = {"step": step + 1, "lr": lr, "loss": tot / n_lab, "grad_norm": gn, "tokens": n_in,
               "loss_tokens": n_lab, "s": round(dt, 2), "tok_s": round(n_in / dt)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (step + 1) % a.log_every == 0 or step + 1 == steps:
            el = time.time() - t_run
            eta = el / (step + 1 - step0) * (steps - step - 1)
            mem = f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if a.device.startswith("cuda") else ""
            print(f"step {step + 1}/{steps}  lr {lr:.3g}  loss {statistics.mean(losses):.4f}  grad {gn:.3g}  "
                  f"{seen / el:,.0f} tok/s{mem}  eta {eta / 3600:.1f} h", flush=True)
            losses = []
        if a.eval_every and (step + 1) % a.eval_every == 0:
            do_eval("every", step + 1)
        if a.save_every and (step + 1) % a.save_every == 0:
            save_checkpoint(model, opt, out / "last", meta(step + 1, lr), base_name)
    save_checkpoint(model, opt, out / "last", meta(steps, lr), base_name)
    save_adapter(model, out / "adapter", names, base_name)
    do_eval("end", steps)
    run["passes"] = mixer.passes
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"adapter -> {out / 'adapter'}  (serve: {ARCHS[a.arch]['serve'].format(name=a.name, path=out / 'adapter')})")


if __name__ == "__main__":
    main()
