# Notes hooks: an adapter that looks in the user's notes

The `hooks` pilot (`../hooks/`) taught Muse when to search this repository's knowledge base and when to answer
from memory. This directory does the same for the user's own notes library: the iA Writer folder that the user
and their assistants (Rebox, Hermes) share. The model learns to look in the notes for anything about the user
and their affairs, even when the question does not mention notes, and not for general knowledge.

The behaviour is taught with one tool protocol, `PROTOCOL.md` (`protocol.py`), which both clients speak, so the
adapter works in either.

## Status

| Step | State |
|---|---|
| Protocol: `search_notes` (meaning + words, exact text, tags) and `read_note`, the system block | done (`protocol.py`, `PROTOCOL.md`) |
| The library: the copy of the folder, Hermes' chunks / hybrid search / authorship, exact search, tags | done (`library.py`, `hermes_search.py`, `potion.py`; `test_library.py`, 28 checks) |
| Hermes: the protocol's tools, the learn button, the copy on the Spark | done in `reproart/hermes-agent` `main` (3f680ef7; not tried in the app yet) |
| Rebox: the protocol's tools (Settings → Chat; the learn button and the copy are Hermes') | done in `reproart/rebox` 0.1.146 (`main` 098de9d1; not tried in the app yet) |
| Questions from the selected notes (Muse writes them, the answer keys are words of the note) | done (`questions.py`) |
| Collection and eval: `../hooks/collect.py --kb notes` with this library and protocol | done (`test_pipeline_stub.py`, 18 checks on a stand-in server) |
| First run on the real library: questions, the stock model's baseline | done (below) |
| Collection, training, the adapter's eval | next |
| Training and serving: as `hooks` (`../../vllm-muse-glimmer/train/sft.sh`, `LORAS=notes=...` on either Muse server) | after |

## Use

```bash
python3 potion.py fetch                 # once: the embedding model (~530 MB, pinned, SHA-256 checked)
python3 library.py stats                # what the copy holds: notes, tags, notes to learn from, not downloaded
python3 library.py search "когда продлевать страховку"
python3 library.py search --exact "AB-1234"
python3 library.py search --tags "#trip" "-#done"
python3 library.py read "Путешествия/Грузия 2027.md"
python3 test_library.py
python3 test_pipeline_stub.py

# with a Muse server up (either; no adapter needed), from here:
python3 questions.py make --select all --limit 30     # a trial: 30 windows, look at the questions
python3 questions.py make --select all                # ~3 windows a note: ~900 for 300 notes
python3 ../hooks/collect.py eval --kb notes           # the stock model with the tools: the baseline
python3 ../hooks/collect.py collect --kb notes        # -> NOTES_DATA/notes-train-<model>.jsonl
python3 ../hooks/collect.py report --kb notes "$HOME/.cache/gb10-train/notes/data/eval-muse-glimmer-tools.json"
```

`questions.py make --select` takes `learn` (the default: notes tagged `#learn`), `all`, `tags:#a,#b` or
`folders:A,B`; several add up. Every question records its note, its section and its split.

Settings, from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `NOTES_DIR` | `~/.cache/gb10-train/notes/library` | the copy of the library |
| `NOTES_CACHE` | `~/.cache/gb10-train/notes/index.npz` | the vectors, per file by size and mtime |
| `NOTES_LEARN_TAG` | `learn` | the tag that marks the notes questions are made from |
| `NOTES_DATA` | `~/.cache/gb10-train/notes/data` | questions, collection logs, examples, evals |
| `GB10_POTION_DIR` | `~/.cache/gb10-train/models/potion-multilingual-128M` | the embedding model |

## First run (2026-12-27)

The library: 300 notes, 4,966 chunks, 12 folders, no `#learn` yet, so `--select all`.

**Questions** (`questions.py make --select all`, 11 min on Muse): 499 windows of 208 notes gave 589 questions.
17 were dropped: 12 keys not in the note, 4 questions that held their answer, 1 key too long.
- train: 411 (202 explicit, 209 implicit; 183 Russian, 228 English; 53 with a counterfactual edit) and 94 general;
- eval: 178 (113 from the 42 held-out notes) and 26 general.

**The stock model with the tools and the system block** (`collect.py eval --kb notes`, 33 min):

| | |
|---|---|
| accuracy, notes | 91.6% (explicit 92.2%, implicit 90.9%; seen notes 93.8%, unseen 90.3%) |
| accuracy, general | 100% |
| searched: personal questions | 100% (169 + 9) |
| searched: general knowledge | **19%** (5 of 26) |
| calls per search | **2.85** |
| counterfactual: new value only / both / old only / neither | 80% / 13% / 0% / 7% |

The block alone already makes Muse look in the notes for every personal question, implicit ones too: the
part the repository pilot needed the adapter for. What is left is the other side and the cost. It searched 5
general questions, and it makes almost three calls a question: on the repository with no block, the stock model
made 1.2-1.5. That is the adapter's job here: skip general knowledge, search once, read only when the found part
is not enough, and keep the accuracy.

**The protocol on other models, no adapter.** The same eval measures how any served model takes the two tools
and the block, with the same questions (made once, on Muse). Start that model's server and run, from here:

```bash
python3 ../hooks/collect.py eval --kb notes      # GB10_MODEL from the server: e.g. nemochonk-nano, inkling-2-mini
python3 ../hooks/collect.py report --kb notes "$HOME/.cache/gb10-train/notes/data/eval-nemochonk-nano-tools.json"
```

The closed-book pass (which questions the model knows without the notes) runs once per model, into
`eval-knows-<model>.jsonl`. On a vLLM server with a Mistral tokenizer (`../../vllm-nemochonk*/`), which refuses
`chat_template_kwargs`, the eval goes without them after the first refusal, with `reasoning_effort` `low` at
the top level (the shortest there: its thinking cannot be switched off). Compare with the Muse table above:
accuracy, search on general knowledge, calls per search.

**Mistral 5 Nano (sojufx's recipe), 2026-12-28,** the same 204 questions, effort `low`, 39 min; accuracy as
`report` rescores it with the verify.py of 2026-12-29 (17 answers the first one marked wrong):

| | NemoChonk Nano | Muse, stock |
|---|---:|---:|
| accuracy, notes | 86.0% (explicit 91.1%, implicit 80.7%) | 91.6% |
| searched: general knowledge | **0%** (0 of 26) | 19% |
| searched: personal questions | 98.3% | 100% |
| calls per search | 2.66 | 2.85 |
| counterfactual: new value only | 86.7% | 80% |

It needs no adapter to leave general knowledge alone, which is what Muse's adapter was for. It rephrases more
than Muse (often in English, units translated). Of its 25 misses left: about 12 notes it did not find in
4-6 calls (its queries, as Muse finds them in the same library), 5 right answers a rule cannot match
("30-second timeout" for "30-секундный лимит", "не разрабатывать" for "DO NOT DEVELOP", a typo in a key),
2 personal questions it took as questions about itself or its tool, a value from a neighbouring note, an
empty answer after 5 calls. In one counterfactual it kept Cyprus's real 185 days over the note's 765.

**Trying a wording before it goes into the protocol.** `eval --system-extra FILE --name NAME` adds the file's text
after the protocol's block in every eval dialogue and writes `eval-<model>-tools-NAME.json`, so the baseline stays.
The first candidate (search hints: key words, the notes' own language, exact for names and codes, read the
note when its excerpt lacks the answer, "my" questions are about the notes) went into the protocol as version
1.1 (PROTOCOL.md). Only eval takes `--system-extra`: the examples carry the protocol's own block, as the
clients send it. What helps goes into `protocol.py`, Hermes and Rebox together.

The hints on NemoChonk Nano, 2026-12-29, every run scored by the same verify.py (`report`; a later fix for number
words and msec adds about 1% to both hint runs, and gives the 3072 run back its one general question):

| | protocol 1 | + hints, --max-tokens 1536 | + hints, 3072 |
|---|---:|---:|---:|
| accuracy, notes | 86.0% | **89.9%** (explicit 94.4%, implicit 85.2%) | 87.6% |
| searched: general knowledge / personal | 0% / 98.3% | 0% / 98.3% | 0% / 99.4% |
| calls per search | 2.66 | 2.61 | 2.52 |
| counterfactual: new value only | 86.7% | 73.3% | 86.7% |
| empty answers | 1 | 4 | 1 |

Most of the notes it could not find before it now finds (Modbus port, TAS5825, Loxone, M5Stack, FLASHINFER,
livejournal, conda, remootio). The 1536-token runs left answers empty when the reasoning took the whole
budget, so --kb notes now takes 3072 by default. The counterfactual's misses are the test's own: one value is in
two notes, and one edit changed a number the note also writes in words.

**Protocol 1.1 on Muse, 2026-12-29** (both runs scored by the same verify.py): worse than 1 on the model the
adapter is trained on.

| Muse Glimmer | protocol 1 | protocol 1.1 |
|---|---:|---:|
| accuracy, notes | **94.9%** | 92.1% |
| searched: general knowledge / personal | 19% / 100% | 19% / 100% |
| calls per search | 2.85 | 3.16 |
| counterfactual: new value only | 80% | 66.7% |

The new misses are mostly "the notes do not have it" after 4-6 calls: the key-words advice seems to weaken
the meaning search, which Muse used well with whole questions. `trials/p11b.md` is the next candidate: 1.1
without "a few key words" and without "say the notes do not have it only after…", keeping the language, exact,
reading the note and the "my" questions. `eval --system trials/p11b.md --name p11b` replaces the whole block
(`trials/p1.md` is protocol 1, for a baseline run). Whichever wins on both models goes into the protocol.

## Design

- **The protocol is ours, the clients follow it.** Both clients are the user's own forks, so they can
  send `protocol.TOOLS` and `protocol.SYSTEM` verbatim. Then the training context and the served one are the
  same, and one adapter serves both. Version 1 only reads; writing notes is a later version, and later training.
- **The search is the clients' own.** The ranking code is Hermes' (MIT, `THIRD_PARTY.md`), which follows
  Rebox's: the same chunks, the same model and pin, the same fusion and gates. What the model sees while
  learning is what it will see when served.
- **Questions come only from notes tagged `#learn`.** The search runs over the whole library, so other notes
  are the realistic near-misses. The answer key of each question has to be words that occur in its note (a
  number, a name, a date, a decision), so a dialogue is checked mechanically, as `../hooks/verify.py` checks
  config values. Question kinds:
  - explicit ("what did I note about …");
  - implicit ("which … do we have", "how did I decide …");
  - by tag;
  - general knowledge (no search: `../hooks/general.jsonl`);
  - traps (a personal question the notes do not answer: search, then say so).
- **A "learn" button in the clients** tags a note `#learn` and can show the questions it would give, for
  the user to approve. The approved ones are kept beside the note (`<note folder>/.learn/<file name>.json`, `PROTOCOL.md`)
  and used instead of the model's. The note itself is not rewritten for training.
- **The adapter learns the notes' subjects as of the copy.** Notes on a new subject may not be looked up
  until the next run, so collection and training are meant to be one command, run again as the library grows.
- **Privacy:** the library, the questions, the dialogues and the adapter stay under `~/.cache/gb10-train/notes/`
  on the Spark. Nothing of the notes goes into this repository, and the tests use made-up notes.
