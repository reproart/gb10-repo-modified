# The "hooks" pilot: an adapter that knows when to look things up

`collect.py --kb notes` runs the same collection and eval over the user's notes library: `../notes/`.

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
python3 collect.py collect                   # training data -> data/hooks-train-qwen4-35b.jsonl
# server stopped:
../run.sh sft.py --data hooks/data/hooks-train-qwen4-35b.jsonl --name hooks --seq-len 8192
# serve and measure the adapter:
(cd ../../sglang-qwen4 && LORA="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh)
python3 collect.py eval --model qwen4-35b:hooks
```

Muse Glimmer 1.5 (`../../vllm-muse-glimmer/`, vLLM) runs the same loop; its section is below.
Files are named after the model (`hooks-train-<model>.jsonl`, `collect-log-<model>.jsonl`,
`eval-knows-<stock model>.jsonl`), so the two models' data stay apart. Runs before
December 24 wrote `hooks-train.jsonl`, `collect-log.jsonl` and `eval-knows.jsonl` (Qwen4's).

## Muse Glimmer 1.5 on vLLM

```bash
cd native/train/hooks && python3 questions.py
# the stock model, no adapter (another terminal; NO_VIDEO=1 starts ~3 minutes sooner):
(cd ../../vllm-muse-glimmer && NO_VIDEO=1 LORAS=none ./serve.sh)
python3 collect.py eval                      # baseline: tool offered, no prompt
python3 collect.py eval --arm teacher        # with the teacher prompt
python3 collect.py eval --arm closed         # no tool
python3 collect.py report data/eval-muse-glimmer-tools.json
python3 collect.py collect                   # -> data/hooks-train-muse-glimmer.jsonl
# server stopped; from native/vllm-muse-glimmer:
./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192 --dry-run
./train/sft.sh --data ../train/hooks/data/hooks-train-muse-glimmer.jsonl --name hooks --seq-len 8192
NO_VIDEO=1 LORAS="hooks=$HOME/.cache/gb10-train/runs/hooks/adapter" ./serve.sh
# from native/train/hooks:
python3 collect.py eval --model hooks        # vLLM serves the adapter under its own name; ends with
                                             # ../../bench/kl_check.py: KL to the base on neutral text
GB10_TEMPLATE_KWARGS='{"reasoning_effort":"low"}' python3 ../../bench/lora_check.py hooks --max-tokens 600
```

What differs from Qwen4:
- **The reply's reasoning** comes as `reasoning` on vLLM, `reasoning_content` on SGLang; both
  are kept.
- **The reasoning goes back with each tool call.** Muse's template renders every assistant
  turn's reasoning, so the training example has it, and the next step at collection time sees
  the same context. Qwen4's template keeps the reasoning after the last user turn, the same
  thing within one question.
- **Tool-call arguments** reach Muse's template as objects: vLLM parses them when serving,
  `../sft.py` when training (the template refuses a JSON string).
- **The examples carry their `chat_template_kwargs`** (`{"reasoning_effort": "low"}`, as
  collected). Muse writes the strength into its system prompt (`Reasoning strength: 8.`), so
  training renders the same prompt the dialogue ran with.
- **"Did not know" for an adapter** is its parent's closed book (`/v1/models`), not its own.
- **Training** (`../../vllm-muse-glimmer/train/sft.sh`) is `../sft.py` on Meta's NVFP4 weights
  dequantized to BF16, the MLP inputs rounded to NVFP4 as vLLM rounds them, LoRA on q / k / v / o
  and gate / up / down of the 52 text layers. The probe measured ~94 tok/s and 70 GiB at 4K
  tokens. One search with 3 passages renders to ~1.8K tokens with Muse's system prompt and the
  tool's description, so `--seq-len 8192` holds 3-4 searches; the dry run counts the cuts.

The baseline decides what the adapter is for. Qwen4 already searched right on this niche (93%,
below). If Muse does too, what is left is fewer searches and shorter answers; if it does not
search, or searches general knowledge, that is the adapter's job.

`test_collect_stub.py` runs `collect` and `eval` against a stand-in vLLM server (the reasoning
field, the reasoning sent back, the files per model, an adapter's parent);
`../../vllm-muse-glimmer/train/test_sft_cpu.py` runs `../sft.py` on a tiny random Muse (a hooks
example's arguments and loss mask, the fake quantization under the adapters, a run with eval
and fork). Neither has met the real model yet.

## Muse Glimmer, stock model (2026-12-25; 85 eval questions)

| | tool, no prompt | no tool |
|---|---|---|
| accuracy, all | **95.3%** | 23.5% |
| config / doc / trap / general | 97% / 100% / 67% / 100% | 18% / 0% / 17% / 100% |
| searched: project fact not known / known / general | 100% / 100% / **100%** | - |
| searches per question | 1.51 | - |
| counterfactual: new only / both / old only / neither | 53% / 33% / 8% / 6% | - |

Muse with the tool is where Qwen4 was (93%), with fewer searches (1.5 against 2.2), and it
searches every project question, known or not, as it should. **Its one clear miss: it searched
all 7 general questions** ("Who wrote War and Peace?"), where Qwen4 searched none. That is
the adapter's job here. The "both" counterfactuals are again the base contradicting itself
(the edit leaves comments and docs with the old value), and Muse says so ("looks like a
copy-paste error").

Of the 4 wrong answers, none was the model's:
- **2 traps were stale**: `traps.jsonl` still wanted the BF16 KV and the `4d35041f` pin, both
  changed on 2026-12-24; Muse answered the current values. Fixed (and trap:009, MTP_STEPS 2 -> 3,
  a train question: it would have made wrong examples).
- **`verify.py` read `${CHUNKED_PREFILL:-2048}` as -2048**: the bash default's dash taken for a
  minus sign. Fixed; it also failed right answers at collection time, dropping examples.
- **2 searches came back without the assignment** (`vllm-b12x` REASONING_PARSER, 5 calls;
  `qwen4-35b` SERVED_MODEL_NAME): `kb.py` showed 1,200 characters of chunks up to 1,500-3,000,
  and in a shell file the `KNOB="${KNOB:-...}"` line comes after its comment: 39 of 367 shell
  chunks hid one. Now the cut part's assignments follow the cut (`kb.shown`, in
  `kb_mcp.py` too).

And one change to collection: **`--direct general`** (the default) makes no-search examples of
known general questions only; a project fact the model knows closed-book still gets a search
example. Muse guesses ~18% of the config facts from names (a lane's SERVED_MODEL_NAME is its
name); direct examples for those would teach it to skip checking exactly what the base
changes (as the two traps did). `--direct all` is the first pilot's rule.

Then the stock model again on the fixed bench: **100%** (85/85), 1.18 searches a question,
general questions still searched 7/7; counterfactual new only 65%, both 35%, old only 0%.
Collection on 305 train questions: 347 examples (267 searches, 47 counterfactuals, 33 direct),
5 searches and 3 counterfactuals that never passed, 24.4 min. The behaviour to teach was only
33 of 347 examples, and the eval had 7 general questions, so `general.jsonl` grew from 40 to
120 (91 train, 29 eval): more technical ones near the project's subject but not about it
(ports, git, shell, units), where the line between "look it up" and "I know this" runs.
`collect --resume` appends what is not in the log yet, so the new ones cost minutes.

## Muse Glimmer: the first adapter (2026-12-25)

405 examples (267 searches, 47 counterfactuals, 91 direct answers to general questions),
659,518 tokens, 62,188 of them in the loss, none cut at 8192; `train/sft.sh --seq-len 8192`:
41 steps of ~16K tokens, one epoch, LoRA r16 on q/k/v/o and gate/up/down of the 52 text layers,
~1.9 h on the Spark. Served on Meta's NVFP4 weights (`LORAS=hooks=...`), the same 107 questions:

| | stock Muse | `hooks` adapter |
|---|---|---|
| accuracy, all (107) | 100% | **100%** |
| searched: general (29) | 96.6% (28) | **0%** |
| searched: project fact known / not known | 100% / 100% | 100% / 100% |
| searches per searched question | 1.22 | **1.09** |
| counterfactual: new only / both / old only | 65% / 35% / 0% | **82%** / 18% / 0% |
| decode, code / Russian (`lora_check`) | 65.9 / 22.7 tok/s | 67.5 / 22.8 |

**It learned exactly the missing behaviour and kept the rest:** no search for general
knowledge (28 of 29 -> 0 of 29), every project fact still checked, known or not, nothing lost
on accuracy, fewer repeat searches, and the base wins more cleanly (the remembered value is
mentioned beside the new one in 18% of the counterfactuals, from 35%). `lora_check`: harmless
answers differ in wording only (none refused; the Russian tea answer is shorter), and the
LoRA costs no decode speed. One epoch was enough; the fork at step 33 was not needed.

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
- **`collect.py collect`** (train split, out: `data/hooks-train-<model>.jsonl`): closed book `--probe` times (the
  model "knows" when all pass) → a direct-answer example; otherwise up to
  `--tries` dialogues with `kb_search` under a teacher prompt, the first whose
  answer passes becomes the example; `--cf-share` of the config questions also
  run against a base with the fact changed and must answer the new value. The
  examples keep the tool and drop the teacher prompt, so the adapter learns to
  do it unprompted; dialogues whose reasoning mentions the instructions are
  dropped. `data/collect-log-<model>.jsonl` keeps what failed (next round's material).
- **`collect.py eval`** (eval split, temperature 0): accuracy per kind; search
  rate where the base model did not know (closed book, probed once and kept in
  `data/eval-knows-<stock model>.jsonl`) and where it did; the counterfactual: the answer
  follows the changed base, or keeps the remembered value. Arms: `tools`
  (default: tool offered, no prompt, as a client would), `teacher`, `closed`.

The reasoning effort for collection and eval is `low` (`--template`), so
dialogues stay short. Everything runs against the server on :8888
(`GB10_BASE_URL` otherwise), 8 requests at a time.

Checked here against a fake tool-calling server (the loop, the counterfactual
base, eval, the examples rendering through Qwen4's template for `sft.py` with
the loss on the reasoning, the tool call and the answer); not yet on the model.
