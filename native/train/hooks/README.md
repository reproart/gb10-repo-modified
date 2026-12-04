# The "hooks" pilot: an adapter that knows when to look things up

The idea and its reasons: [`../../docs/research-notes.md`](../../docs/research-notes.md)
(§1.1, §1.5, §11). In short: teach a LoRA not the facts of a niche but when to
search a knowledge base for them and what to ask; the facts stay in the base,
where they are cheap to fix. The niche here is this repository: its docs and
lane configs change, many answers are exact strings, a fact is easy to edit.

```bash
cd native/train/hooks
python3 questions.py                         # data/questions.jsonl (313 questions)
python3 kb.py search "sglang-qwen4 default port"     # the knowledge base, by hand
# with the server up: ../../sglang-qwen4/serve.sh (MTP, any LORA)
python3 collect.py eval                      # the stock model, tool offered, no prompt: the baseline
python3 collect.py eval --arm teacher        # with the teacher prompt
python3 collect.py eval --arm closed         # no tool at all
python3 collect.py collect                   # training data -> data/hooks-train.jsonl
# server stopped:
../run.sh sft.py --data hooks/data/hooks-train.jsonl --name hooks --seq-len 8192
# serve and measure the adapter:
(cd ../../sglang-qwen4 && LORA="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh)
python3 collect.py eval --model qwen4-35b:hooks
```

## Pieces

- **`kb.py`**: the knowledge base. The repository's markdown (split at
  headings, code blocks kept whole) and lane configs (split at knob blocks):
  ~930 chunks, BM25 in pure Python, built in 0.2 s. `kb_search(query)` returns
  the top 3 passages with their file and heading. `KB(edits={old: new})`
  rewrites strings first: the counterfactual base.
- **`questions.py`**: three kinds, every one with a judge-free check
  (`verify.py`), split train / eval by a hash of the id (~20% eval):
  - `config` (237): the default of a knob in a lane's `config.sh` or a
    `models/*.sh` profile, asked in Russian or English; each with an edit (the
    same line with another plausible value) for the counterfactual examples;
  - `doc` (36, `curated.jsonl`): measurements and findings from the docs, by hand;
  - `general` (40, `general.jsonl`): general knowledge, the "do not search" side.
- **`verify.py`**: a reply passes when it contains an accepted answer: case,
  Markdown and ё/е ignored; numbers compared as numbers (0.6 = 0.60, 8,888,
  248 320, a decimal comma as in "69,5"); `/regex/` for the rest.
- **`collect.py collect`** (train split): closed book `--probe` times (the
  model "knows" when all pass) → a direct-answer example; otherwise up to
  `--tries` dialogues with `kb_search` under a teacher prompt, the first whose
  answer passes becomes the example; `--cf-share` of the config questions also
  run against a base with the fact changed and must answer the new value. The
  examples keep the tool and drop the teacher prompt, so the adapter learns to
  do it unprompted; dialogues whose reasoning mentions the instructions are
  dropped. `data/collect-log.jsonl` keeps what failed (next round's material).
- **`collect.py eval`** (eval split, temperature 0): accuracy per kind; search
  rate where the base model did not know (closed book, probed once and kept in
  `data/eval-knows.jsonl`) and where it did; the counterfactual: the answer
  follows the changed base, or keeps the remembered value. Arms: `tools`
  (default: tool offered, no prompt, as a client would), `teacher`, `closed`.

The reasoning effort for collection and eval is `low` (`--template`), so
dialogues stay short. Everything runs against the server on :8888
(`GB10_BASE_URL` otherwise), 8 requests at a time.

Checked here against a fake tool-calling server (the loop, the counterfactual
base, eval, the examples rendering through Qwen4's template for `sft.py` with
the loss on the reasoning, the tool call and the answer); not yet on the model.
