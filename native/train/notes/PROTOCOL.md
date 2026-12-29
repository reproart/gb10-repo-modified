# Shared-notes protocol, version 1.1 (`notes-protocol/1.1`)

The tools and the system block that a client (Rebox, Hermes) gives the model for the user's notes library.
The "notes" adapter is trained with exactly these (`protocol.py`), so it behaves the same in either client
when the client sends the same. Version 1 reads only; writing notes comes in a later version. Version 1.1
(2026-12-29) adds the second paragraph of the system block, how to search; the tools are as in 1.

## The library

A folder of `.md` / `.markdown` / `.mdx` / `.txt` / `.text` files in sub-folders: the iA Writer library in
iCloud. Hidden folders and files, iA Writer's `.backup` files and files over 2 MB are not notes.

- **id:** the path inside the library, with `/`, in Unicode NFC (`Путешествия/Грузия 2027.md`; macOS often
  writes names decomposed). Text and titles are NFC too.
- **title:** the file name without its extension.
- **date:** the file's modification date, `YYYY-MM-DD`.
- **tags:** `#word` in the text, lowercased, without `#`; not inside code, not numbers (`#12`).
- **Authorship:** the Markdown Annotations block at the end of a file (iA Writer's; Hermes marks its text
  there). `written_by` lists who wrote the returned text: `"the user"` for the user, otherwise the name from
  the block (`&Hermes` → `Hermes`). A block whose hash does not match the text counts as the user's.

## System block

Added to the system prompt whenever the tools are offered (`protocol.SYSTEM`, verbatim):

> ## Shared notes
> You and the user keep a shared library of notes: Markdown files in folders, written by both of you. It holds
> what the user knows, decided and plans: projects, people, places, purchases, settings, ideas. Look in it
> before answering anything about the user or their affairs, even when they do not mention notes; answer
> general knowledge from what you know. search_notes finds notes by meaning and words (query), by an exact
> piece of text (exact: a name, a number, a code) and by #tags (tags; alone, it lists the newest notes with
> them); read_note reads one note whole. Search again with other words, in the other language, or by a tag
> when the first search misses. A note may be out of date or someone's opinion (written_by says who wrote
> it). Say which note an answer comes from; when the notes do not have it, say so instead of guessing.
>
> How to search: a few key words work better than the whole question. The notes may be written in another
> language than the question: search in that language too. For a name, a model, a number or a code, also try
> exact. A hit shows only the matching part of a note: when the right note is found but that part does not
> hold the answer, read the note with read_note before deciding. Say the notes do not have something only
> after another wording or language and a read of the most likely note. A question about "my", "our", "I
> noted", or about settings, limits and plans, is about the user's notes, not about you or this chat.

The second paragraph came from an eval on the user's library (NemoChonk Nano, 204 questions, the same
verify.py): accuracy on the notes 86.0% → 89.9%, no search on general knowledge either way, 2.66 → 2.61
calls a search.

## `search_notes`

Arguments (all optional, at least one of `query`, `exact`, `tags`):

| Argument | Type | Meaning |
|---|---|---|
| `query` | string | by meaning and words, any language |
| `exact` | string | notes containing this text; case and ё/е do not matter |
| `tags` | string[] | only notes with these `#tags` and without those written `-#tag`; alone: the newest notes with them |
| `limit` | integer | results, default 6, at most 20 |

`query` with `exact`: the search by meaning and words among the notes that contain the text.

**`query` search:** as Hermes' `semantic_search` and Rebox's notes search do it. Chunks of ~800 characters
split at headings are ranked by `potion-multilingual-128M` (revision `73908c34`) and BM25 over word stems.
The two are fused with RRF (k 60, half and half). A chunk is kept when its cosine is at least 0.35, or when
BM25 ranks it in the top `limit` and it holds every informative query word. A hit is expanded to its whole
section when that fits in 1,200 characters, and one section gives one result. Without the embedding model:
words only.

Answer (JSON text):

```json
{"results": [
  {"id": "Путешествия/Грузия 2027.md", "title": "Грузия 2027", "folder": "Путешествия", "date": "2027-03-02",
   "tags": ["learn", "trip"], "section": "Грузия 2027 › Жильё",
   "text": "В Казбеги гостевой дом «Мта», бронь до 1 июня. #trip #learn",
   "written_by": ["the user"], "matched_by": "meaning", "relevance": 0.512}
]}
```

- `text`: at most 1,200 characters (`…` where cut).
- `matched_by`: `meaning`, `words`, `exact` or `tags`.
- `relevance`: the cosine, only for `query` hits that had one.
- `exact` hits add `matches`: how often the text occurs. Their `text` is the passage around the first match
  (300 characters on each side), and `section` is the nearest heading above it.
- `tags` alone: the newest notes, `text` the start of each.
- Nothing found: `{"results": [], "note": "Nothing found. Try other words, the other language, exact text or a tag."}`.
  A `query` searched by words only adds `"note": "Searched by words only (the embedding model is not installed)."`.
- Neither `query`, `exact` nor `tags`: `{"error": "Give query, exact or tags."}`.

## `read_note`

Argument: `id`, the id from a search. A title or a file name that names exactly one note also works.

```json
{"id": "...", "title": "...", "folder": "...", "date": "...", "tags": [...], "written_by": ["the user", "Hermes"],
 "text": "the whole note, without the authorship block"}
```

The text is cut at 30,000 characters, and then `"note": "Cut: the note is longer."` is added.
An unknown id gives `{"error": "No note 'x': use an id from search_notes."}`.

## What a client does

- Send `protocol.TOOLS` and `protocol.SYSTEM` as they are, and answer the tools as above. `library.py` is the
  reference: `python3 library.py call search_notes '{"query": "..."}'` prints the answer for any arguments.
- Keep the library copy current on the Spark (below).
- A client's own notes outside the folder may come through the same two tools, with an id that is not a path
  (Rebox: `rebox:<id>`, folder `Rebox`): the model learns two tools, and a third would be one it never saw.

Where the clients stand (2026-12-27):

| | Hermes (`reproart/hermes-agent`, `main` since 3f680ef7; 1.1 since ed5d79c5) | Rebox (`reproart/rebox`, 0.1.146, `main` 25dbc104; 1.1 in 0.1.149, fc8bca6) |
|---|---|---|
| The tools and the block | `plugins/semantic_search/notes_protocol.py`, on with `semantic_search.notes_protocol: true`; checked identical to `protocol.py` | `src/main/notes-protocol.ts`, Settings → Chat → "Notes as a model trained on them expects"; checked identical to `protocol.py`, and its answers byte-identical to `library.py`'s on the same library (exact, tags, read). The notes saved in the app come through the same two tools (ids `rebox:…`, folder `Rebox`) |
| The learn button | the note reader: questions proposed, approved, saved in `.learn/` | not yet (Hermes' writes the same files) |
| The copy on the Spark | Settings → Backup → "Copy for training" | not needed: Hermes makes it |

## Marking notes to learn from

A client's "learn" button on a note does two things.

1. **Adds the tag `#learn`** to the note, on a line of its own at the end: the user's edit (they pressed the button). `questions.py make`
   (default `--select learn`) takes the notes with it.
2. **Optionally, shows the questions that note would give, for the user to approve.** The client asks its model
   with the writer prompt of `questions.py` (Hermes: `hermes_cli/note_learn.py`, the same rules for a whole note) and the note as the
   user message: `Note: <title>`, `Folder: <folder>`, then the text between `<<<` and `>>>`. It shows the questions
   with their keys, the user keeps, edits or drops them, and the client saves the kept ones beside the note:

   `<note folder>/.learn/<file name>.json` (`Путешествия/.learn/Грузия 2027.md.json`). The place depends only on
   the note, not on which folder a client or the copy takes as the library's root:

   ```json
   {"note": "Грузия 2027.md", "approved": "2026-12-27",
    "questions": [{"question": "Сколько дней займёт поездка по Грузии?", "key": "9 дней", "style": "implicit"}]}
   ```

   - `key` is the answer as the note writes it, word for word: at most 8 words and 80 characters, not inside the
     question. A question that breaks this is dropped at collection, and counted as "approved, but …".
   - `style` is `explicit` (the question mentions the notes) or `implicit`.
   - A note with such a file gives these questions instead of the model's.

The note itself is not rewritten for training: the search returns notes as they are, and the model has to learn
on what it will see. When the model sees a fact missing ("no date"), it may suggest adding it as an ordinary
edit, for the user to accept.

## The copy on the Spark

Training reads a copy of the library at `NOTES_DIR` (default `~/.cache/gb10-train/notes/library` on the
Spark). The client that runs on the Mac makes it, at start or on a schedule. Hermes: Settings → Backup → "Copy
for training" (`notes_copy` in its config.yaml: the target `user@spark:.cache/gb10-train/notes/library`, ssh
with a key). By hand, the same command:

```bash
rsync -a --delete --include '.learn/' --exclude '.*/' --exclude '*.backup' \
  "$HOME/Library/Mobile Documents/27N4MQEA55~pro~writer/Documents/" spark:.cache/gb10-train/notes/library/
```

- `-a` keeps the modification times, which are the notes' dates and the index cache's key.
- Hidden folders stay behind, except the `.learn/` folders (above), at any depth (the files inside are ordinary
  ones; no `***` pattern, which openrsync on macOS 15+ may not know). Hidden files come along, so the placeholders below can be
  counted.
- Notes that iCloud has not downloaded are placeholders (`.Name.md.icloud`). They are skipped, and
  `library.py stats` counts them as `not_downloaded`. Mark the library "Keep Downloaded" in Finder.
