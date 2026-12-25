#!/usr/bin/env python3
"""regen.jsonl -> SpecForge's pre-tokenized training file: {"input_ids",
"loss_mask"} a line, tokenized by the target's own tokenizer exactly as the
server rendered the prompts: Qwen4 (below), or Muse Glimmer (--target muse,
picked from the checkpoint's model_type; see muse_example()).

    ../../run.sh dflash2/specforge/prepare.py              # in the serving image (tiktoken, xgrammar)
    ../../run.sh dflash2/specforge/prepare.py --check 3    # also print 3 examples, token by token

Why pre-tokenized: Qwen4 ships its own chat encoder (tokenization_qwen4.py, remote
code); SpecForge's template path renders text and tokenizes it again, which
Qwen4's README warns does not always give the encoder's token ids. Here every
example is the encoder's prompt (system "Reasoning effort is set to low/off.",
the user turn, "<|im_start|>assistant\\n<think>" and, thinking off, "</think>")
followed by the answer, rendered by the same encoder with the same settings as
regenerate.py used (thinking: reasoning_effort low; otherwise enable_thinking
false); the prompt must be a prefix of the whole, or the example is dropped.

Loss on what the target wrote: the reasoning, "</think>", the answer and the
closing <|im_end|>; not the prompt, not the newline after <|im_end|> (the
template's, not the model's). Answers cut at max_tokens: no <|im_end|> in the
loss (the model never wrote it); cut while still thinking (no answer at all):
the reasoning alone, the sequence ending where the model was cut, before the
</think> the template would add (--drop-unfinished: dropped instead).
Longer than --max-length: cut (the loss then ends at the cut).
Out: TRAIN_CACHE/dflash2/train-tokens.jsonl (and a summary).

Muse Glimmer (regen-muse.jsonl -> train-tokens-muse.jsonl): its template puts the
effort in the system turn ("Reasoning strength: 256."), the prompt ends with
"<|start|>assistant", and the model writes " to=self<|message|>" + reasoning +
"<|eom|><|start|>assistant to=user<|message|>" + answer + "<|eot|>". Each example
is rendered with the reasoning_effort regenerate.py used for it (meta.effort); the
loss covers everything after the prompt up to and including <|eot|>. Cut at
max_tokens: the end token the model never wrote (the answer's <|eot|>, or the
<|eom|> after reasoning when no answer started) is left out of the sequence.
"""

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

CACHE = Path(os.environ.get("TRAIN_CACHE", Path.home() / ".cache/gb10-train")) / "dflash2"


def ids_of(x):
    if isinstance(x, list):
        return x
    return list(x["input_ids"])


def muse_example(tok, user, answer, meta, ends):
    """One Muse example -> (ids, mask, note) or (None, None, why)."""
    eot, eom = ends
    kw = {"reasoning_effort": meta.get("effort") or "high"}
    assistant = {"role": "assistant", "content": answer.get("content") or ""}
    if answer.get("reasoning_content"):
        assistant["reasoning_content"] = answer["reasoning_content"]
    msgs = [{"role": "user", "content": user["content"]}]
    prompt = ids_of(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw))
    full = ids_of(tok.apply_chat_template(msgs + [assistant], add_generation_prompt=False, tokenize=True, **kw))
    if full[: len(prompt)] != prompt:
        return None, None, "dropped: prompt not a prefix"
    cut = meta.get("finish") == "length"
    answered = bool(assistant["content"].strip())
    want = eot if answered else eom          # the token that closes what the model wrote last
    if not full or full[-1] != want:
        return None, None, "dropped: unexpected end token"
    if not answered and not cut:
        return None, None, "dropped: no answer and not cut"
    note = "kept"
    if cut:
        full = full[:-1]                     # the model never wrote that end token
        note = "kept: cut (answer)" if answered else "kept: cut while thinking (reasoning only)"
    mask = [0] * len(prompt) + [1] * (len(full) - len(prompt))
    return full, mask, note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regen", default=None, help="default: regen.jsonl (qwen4), regen-muse.jsonl (muse)")
    ap.add_argument("--out", default=None, help="default: train-tokens.jsonl (qwen4), train-tokens-muse.jsonl (muse)")
    ap.add_argument("--target", choices=["qwen4", "muse"], default=None,
                    help="default: from the checkpoint's config.json (model_type muse_glimmer -> muse)")
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR"), help="the target checkpoint (its tokenizer)")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--check", type=int, default=0, help="print this many examples token by token")
    ap.add_argument("--drop-unfinished", action="store_true",
                    help="drop answers cut while still thinking (default: keep their reasoning)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.model:
        raise SystemExit("--model (or MODEL_DIR): the target checkpoint")
    if a.target is None:
        mt = json.loads((Path(a.model) / "config.json").read_text()).get("model_type", "")
        a.target = "muse" if "muse" in mt else "qwen4"
    muse = a.target == "muse"
    a.regen = a.regen or str(CACHE / ("regen-muse.jsonl" if muse else "regen.jsonl"))
    a.out = a.out or str(CACHE / ("train-tokens-muse.jsonl" if muse else "train-tokens.jsonl"))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if muse:
        ends = (tok.convert_tokens_to_ids("<|eot|>"), tok.convert_tokens_to_ids("<|eom|>"))
    else:
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        think_end = tok.convert_tokens_to_ids("</think>")

    with open(a.regen) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    random.Random(a.seed).shuffle(rows)
    stats, kinds, lengths = Counter(), Counter(), []
    acc = {"loss_tokens": 0, "shown": 0}

    def emit(out, r, meta, full, mask, prompt):
        if len(full) > a.max_length:
            stats["cut at --max-length"] += 1
            full, mask = full[: a.max_length], mask[: a.max_length]
        if sum(mask) == 0:
            stats["dropped: no loss tokens within --max-length"] += 1
            return
        out.write(json.dumps({"input_ids": full, "loss_mask": mask}) + "\n")
        stats["kept"] += 1
        style = meta.get("effort") or ("think" if meta.get("thinking") else "plain")
        kinds[f"{meta.get('kind')}/{style}"] += 1
        lengths.append(len(full))
        acc["loss_tokens"] += sum(mask)
        if acc["shown"] < a.check:
            acc["shown"] += 1
            print(f"--- {r['id']} ({meta.get('kind')}, {style}, {meta.get('finish')}): "
                  f"{len(full)} tokens, loss on {sum(mask)}")
            print("prompt: " + repr(tok.decode(full[: len(prompt)])[-200:]))
            lo = [i for i, m in enumerate(mask) if m]
            print("loss starts: " + repr(tok.decode(full[lo[0]: lo[0] + 12])))
            print("loss ends:   " + repr(tok.decode(full[lo[-1] - 11: lo[-1] + 1])))
            print("after:       " + repr(tok.decode(full[lo[-1] + 1:])))

    tmp = Path(a.out + ".tmp")
    with tmp.open("w") as out:
        for r in rows:
            meta = r.get("meta") or {}
            user, answer = r["conversations"][0], r["conversations"][1]
            if muse:
                full, mask, note = muse_example(tok, user, answer, meta, ends)
                if full is None:
                    stats[note] += 1
                    continue
                if note != "kept":
                    stats[note] += 1
                prompt = full[: mask.index(1)] if 1 in mask else full
                emit(out, r, meta, full, mask, prompt)
                continue
            cut = meta.get("finish") == "length"
            unfinished = cut and not (answer.get("content") or "").strip()
            if unfinished and (a.drop_unfinished or not answer.get("reasoning_content")):
                stats["dropped: cut while thinking"] += 1
                continue
            kw = {"reasoning_effort": "low"} if meta.get("thinking") else {"enable_thinking": False}
            assistant = {"role": "assistant", "content": answer.get("content") or ""}
            if meta.get("thinking") and answer.get("reasoning_content"):
                assistant["reasoning_content"] = answer["reasoning_content"]
            msgs = [{"role": "user", "content": user["content"]}]
            prompt = ids_of(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw))
            full = ids_of(tok.apply_chat_template(msgs + [assistant], add_generation_prompt=False, tokenize=True, **kw))
            if full[: len(prompt)] != prompt:
                stats["dropped: prompt not a prefix"] += 1
                continue
            if unfinished:
                # cut while thinking: keep the reasoning, stop before the </think> the template adds
                ends = [i for i in range(len(prompt), len(full)) if full[i] == think_end]
                if not ends:
                    stats["dropped: no </think>"] += 1
                    continue
                full = full[: ends[-1]]
                mask = [0] * len(prompt) + [1] * (len(full) - len(prompt))
                stats["kept: cut while thinking (reasoning only)"] += 1
            # the template's newline after the last <|im_end|>; and <|im_end|> itself for a cut answer
            end = len(full)
            if not unfinished:
                while end > len(prompt) and full[end - 1] != im_end:
                    end -= 1
                if end == len(prompt):
                    stats["dropped: no <|im_end|>"] += 1
                    continue
                if cut:
                    end -= 1
                mask = [0] * len(prompt) + [1] * (end - len(prompt)) + [0] * (len(full) - end)
            emit(out, r, meta, full, mask, prompt)
    tmp.replace(a.out)
    lengths.sort()
    pct = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0
    summary = {"examples": stats["kept"], "loss_tokens": acc["loss_tokens"], "tokens": sum(lengths),
               "length_p50": pct(0.5), "length_p90": pct(0.9), "length_max": lengths[-1] if lengths else 0,
               "by_kind": dict(sorted(kinds.items())), "notes": {k: v for k, v in stats.items() if k != "kept"}}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
