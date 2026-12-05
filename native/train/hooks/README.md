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
python3 collect.py report data/eval-qwen4-35b-tools.json    # the misses, by group
python3 collect.py collect                   # training data -> data/hooks-train.jsonl
# server stopped:
../run.sh sft.py --data hooks/data/hooks-train.jsonl --name hooks --seq-len 8192
# serve and measure the adapter:
(cd ../../sglang-qwen4 && LORA="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh)
python3 collect.py eval --model qwen4-35b:hooks
```

## First eval of the stock model (2026-12-04; 64 questions, before traps and implicit phrasing)

| | tool, no prompt | teacher prompt | no tool |
|---|---|---|---|
| accuracy, all | **92%** | 89% | 19% |
| config / doc / general | 92% / 83% / 100% | 90% / 67% / 100% | 10% / 0% / 100% |
| searched when it did not know | **100%** | 100% | - |
| searched when it knew (project facts it guessed + general) | 42% | 42% | - |
| counterfactual: the answer holds the base's new value | 82% | 69% | - |
| counterfactual: the answer holds the remembered value | 56% | 51% | - |

Qwen4 already searches when a question names "this repository" and a knob:
the explicit questions were too easy a test of the hooks. The teacher prompt
did not help (worse on the counterfactuals). The weak spot is the conflict:
over half the counterfactual answers carry the remembered value, mostly next
to the base's. Since then: implicit phrasing for half the config questions,
trap questions, the search rate split into general questions and project
questions (known / not known), the counterfactuals split into new only / both
/ old only / neither, and `report`, which lists the misses.

## Second eval (2026-12-04; 70 questions, with traps and implicit phrasing)

Tool offered, no prompt: accuracy 93% (config 92%, implicit 92%, explicit 92%,
doc 83%, **traps 100%**, general 100%); searched for **none** of the general
questions and for **every** project question, known or not. Of the 5 misses,
4 were empty answers after 3-4 searches: the harness stopped at its call
budget on a tool call. Fixed: past the budget (4 calls) the request goes
without the tool and with a user turn asking for the answer from what was
found (with `tool_choice: none` Qwen4 still wrote the call, as text);
dialogues that hit the budget are not kept as training examples.
Third run (after the first fix): the same 93%, 2.2 searches per question; the
4 budget misses then showed the call written as text, hence the user turn.

The counterfactuals were a flawed test: the edit changed the config line only,
while its comment and the docs kept the old value, so the base contradicted
itself, and the model said so ("the file says 0.75, but the comment above
says 0.80: looks like a copy-paste error"; "the code and the docs disagree").
It took the config line and flagged the conflict: careful handling of
conflicting sources, not memory against the base (it knows ~10% of these
facts closed-book). Edits are now marked `clean` when the old value appears in
no other passage (21 of 187, 5 held out), and the eval reports them apart.

What it means for the pilot: on this niche the stock Qwen4 with a BM25 tool
already does what the hooks adapter was meant to teach (when to search, not
searching general knowledge, trusting the base, noticing contradictions).
Left for an adapter: fewer searches per question (2-3 now), shorter answers,
the doc questions' retrieval; or a niche where the model's memory misleads.

## The knowledge base as an MCP server (`kb_mcp.py`)

The same base and search for everyday use: in Claude Code, rebox or any MCP
client. Pure Python 3.9+, no packages.

```bash
# Claude Code (it starts the server itself, stdio):
claude mcp add gb10-kb -- python3 ~/gb10-repo-modified/native/train/hooks/kb_mcp.py
# or as a service for clients on this machine (Streamable HTTP at /mcp):
python3 kb_mcp.py --http 127.0.0.1:8765
claude mcp add --transport http gb10-kb http://127.0.0.1:8765/mcp
# other folders (notes, another project's docs), several at once:
python3 kb_mcp.py --root ~/notes --root ~/gb10-repo-modified/native
```

Tools, all read-only:
- `kb_search(query, k=5, path?)` returns the best passages, each with its file
  and heading;
- `kb_read(path, section?)` returns a file, or one section of it: a markdown
  heading, or the block of a shell file that sets a knob;
- `kb_files(path?)` lists the indexed files.

The index rebuilds itself when files change (checked every 3 s, ~0.2 s a
rebuild). Over HTTP the server is stateless and answers every POST with JSON.
Browser requests from other origins are refused unless `--allow-origin` names
them. Bound to anything but localhost, the base is open to whoever reaches the
port. Any folder other than this repository is indexed by its `.md`, `.txt`
and `.sh` files; dot-directories, `results`, `data` and builds are skipped.

Checked with the MCP Python SDK's client over stdio and HTTP (handshake,
`tools/list`, every tool, errors); also checked by hand: rebuild on a changed
file, a batch, a notification, a foreign origin.

**Search for knob names** (December 5, `kb.py`):
- path and heading words weigh more than body words;
- a passage that defines the knob the question names, and a passage from the
  lane or profile it names, rank higher;
- common Russian words are bridged to the configs' English ("порт" finds `PORT`).

On the 237 config questions the defining passage now ranks first for every
question; it was 39% with plain BM25, and 60% in the top 3. On the doc and trap
questions the top 3 holds the answer for 42 of 48; it was 37. The pilot's evals
above ran on the old search.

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
  - `trap` (12, `traps.jsonl`, half held out): natural questions about this
    setup where general knowledge suggests a plausible wrong answer (SGLang's
    default port is 30000, ours 8888; the cookbook's MTP 3 steps, ours 2);
  - `general` (40, `general.jsonl`): general knowledge, the "do not search" side.
  Half the config questions are phrased without "this repository" (`style`
  implicit): the lane's name is the only cue.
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
