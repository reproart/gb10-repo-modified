#!/usr/bin/env python3
"""../../train/sft.py for Muse Glimmer on CPU, with a tiny random
MuseGlimmerForConditionalGeneration (transformers >= 5.27, peft 0.22; no GPU, no weights):

* the model family is read from config.json (muse_glimmer -> muse; anything else: qwen4);
* a hooks example as collect.py writes it (tool-call arguments as a JSON string, reasoning on
  every assistant turn, chat_template_kwargs): the arguments reach the template as an object
  (the stand-in template refuses strings, as Muse's does), the loss covers the assistant's
  reasoning, tool call and answer and nothing of the user turn or the tool result; the Qwen4
  path leaves the arguments as they are;
* the model as loaded for training: the MLP inputs fake-quantized (3 hooks a layer, on the base
  layers under the adapters), none with --no-fakequant; 7 adapters a layer, none on the
  attention gate or the vision tower;
* a run end to end (eval, fork, the end): the loss falls, the adapter is saved with target
  names and the served checkpoint as its base, run.json names the family.

    python3 test_sft_cpu.py        (needs torch, transformers >= 5.27, peft, tokenizers)
"""

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "train"))
FAILED = []

# Muse's format in miniature: generation blocks around what the assistant writes, and a refusal of
# tool-call arguments that are not an object (Muse's template raises the same way)
TEMPLATE = (
    "{{ bos_token }}{% if tools %}<|start|>system<|message|>{{ tools | tojson }}<|eot|>{% endif %}"
    "{% for m in messages %}"
    "{% if m.role == 'user' %}<|start|>user<|message|>{{ m.content }}<|eot|>"
    "{% elif m.role == 'tool' %}<|start|>tool<|message|>{{ m.content }}<|eot|>"
    "{% elif m.role == 'assistant' %}{% generation %}"
    "{% if m.reasoning_content %}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif %}"
    "{% if m.tool_calls %}{% for tc in m.tool_calls %}"
    "{% if tc.function.arguments is not mapping %}{{ raise_exception('arguments must be a dict') }}{% endif %}"
    "<|start|>assistant to={{ tc.function.name }}<|message|>{{ tc.function.arguments | tojson }}<|eot|>"
    "{% endfor %}{% else %}<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{% endif %}"
    "{% endgeneration %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant{% endif %}")
SPECIALS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]
TOOL = {"type": "function", "function": {"name": "kb_search", "description": "Search.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def chat_base(root):
    """test_probe_cpu's tiny base, with a tokenizer that knows Muse's control tokens and a chat template."""
    from tokenizers import Tokenizer, decoders
    import test_probe_cpu
    test_probe_cpu.tiny_base(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS)
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|begin_of_text|>", "eos_token": "<|eot|>"}))
    (root / "chat_template.jinja").write_text(TEMPLATE)


def hooks_example(answer="The default port is 8888."):
    return {"tools": [TOOL], "chat_template_kwargs": {"reasoning_effort": "low"}, "meta": {"type": "search"},
            "messages": [
                {"role": "user", "content": "Which port does the muse lane use?"},
                {"role": "assistant", "content": "", "reasoning_content": "Look it up.",
                 "tool_calls": [{"id": "c0", "type": "function",
                                 "function": {"name": "kb_search", "arguments": json.dumps({"query": "muse PORT"})}}]},
                {"role": "tool", "tool_call_id": "c0", "content": "TOOLRESULT config.sh PORT=8888"},
                {"role": "assistant", "content": answer, "reasoning_content": "Found it."}]}


def main():
    import torch
    from transformers import AutoTokenizer
    import sft

    tmp = Path(tempfile.mkdtemp(prefix="muse-sft-"))
    try:
        base = tmp / "base"
        chat_base(base)
        check("config.json muse_glimmer -> muse; no config -> qwen4",
              sft.detect_arch(base) == "muse" and sft.detect_arch(tmp / "none") == "qwen4")

        tok = AutoTokenizer.from_pretrained(str(base))
        ex = hooks_example()
        ids, labels, cut = sft.encode(tok, ex, 4096, {}, "muse")
        loss_text = tok.decode([t for t in labels if t != -100])
        ctx_text = tok.decode([t for t, lab in zip(ids, labels) if lab == -100])
        check("hooks example: string arguments reach the template as an object", '"query"' in loss_text, loss_text[:200])
        check("hooks example: the loss holds the reasoning, the call and the answer",
              all(s in loss_text for s in ("Look it up.", "kb_search", "Found it.", "8888.")) and not cut, loss_text[:300])
        check("hooks example: the user turn and the tool result are context only",
              "TOOLRESULT" in ctx_text and "TOOLRESULT" not in loss_text and "Which port" not in loss_text)
        check("the example itself is left as it was (arguments still a string)",
              isinstance(ex["messages"][1]["tool_calls"][0]["function"]["arguments"], str))
        try:
            sft.encode(tok, hooks_example(), 4096, {}, "qwen4")
            qwen_untouched = False
        except Exception as e:  # noqa: BLE001 - the stand-in template refuses strings
            qwen_untouched = "dict" in str(e)
        check("qwen4 path: arguments passed on as they are", qwen_untouched)

        # the model as sft.py loads it: hooks under the adapters
        a = argparse.Namespace(arch="muse", model=str(base), device="cpu", no_fakequant=False, targets="attn,mlp",
                               dropout=0.0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            model = sft.load_model(a, 4, 4)
        pre = {n: len(m._forward_pre_hooks) for n, m in model.named_modules()
               if n.endswith(("mlp.gate_proj.base_layer", "mlp.up_proj.base_layer", "mlp.down_proj.base_layer"))}
        check("fake quantization: a hook on each MLP base layer (3 x 4 layers)",
              len(pre) == 12 and all(v == 1 for v in pre.values()) and "12 hooks" in out.getvalue(), f"{pre} {out.getvalue()}")
        wrapped = {n.split(".lora_A.")[0] for n, _ in model.named_parameters() if ".lora_A." in n}
        check("7 adapters a layer, no attention gate, no vision tower",
              len(wrapped) == 28 and not any(w.endswith("self_attn.gate_proj") or "vision" in w for w in wrapped), str(len(wrapped)))
        a.no_fakequant = True
        with contextlib.redirect_stdout(io.StringIO()):
            model = sft.load_model(a, 4, 4)
        check("--no-fakequant: no hooks", not any(len(m._forward_pre_hooks) for m in model.modules()))
        del model

        # a run end to end
        data = tmp / "hooks.jsonl"
        with data.open("w") as f:
            for i in range(6):
                f.write(json.dumps(hooks_example(f"The default port is 8888, case {i}.")) + "\n")
            f.write(json.dumps({"tools": [TOOL], "messages": [{"role": "user", "content": "What is 2+2?"},
                                                              {"role": "assistant", "content": "4."}]}) + "\n")
        out_dir = tmp / "run"
        argv = ["sft.py", "--model", str(base), "--data", str(data), "--eval", str(data), "--out", str(out_dir),
                "--name", "hooks", "--device", "cpu", "--rank", "4", "--lr", "3e-3", "--batch-tokens", "300",
                "--tokens", "6000", "--log-every", "100", "--dropout", "0", "--save-every", "0"]
        old = sys.argv
        sys.argv = argv
        log = io.StringIO()
        try:
            torch.manual_seed(0)
            with contextlib.redirect_stdout(log):
                sft.main()
        finally:
            sys.argv = old
        text = log.getvalue()
        run = json.loads((out_dir / "run.json").read_text())
        ev = [e["loss"] for e in run["eval"]]
        check("run: the plan names the family and its speed", "muse, at ~94 tok/s" in text, text[:400])
        check("run: eval loss falls (start -> fork -> end)", len(ev) == 3 and ev[2] < ev[0], str(ev))
        cfg = json.loads((out_dir / "adapter" / "adapter_config.json").read_text())
        check("adapter: target names and the served checkpoint as its base",
              sorted(cfg["target_modules"]) == sorted(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
              and cfg["base_model_name_or_path"] == "meta-models/Muse-Glimmer-1.5-30B-NVFP4", str(cfg))
        meta = json.loads((out_dir / "fork" / "meta.json").read_text())
        check("fork saved with the family", meta.get("arch") == "muse" and (out_dir / "fork" / "state.pt").exists())
        check("serve hint is vLLM's", "LORAS=\"hooks=" in text and "vllm-muse-glimmer/serve.sh" in text, text[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
