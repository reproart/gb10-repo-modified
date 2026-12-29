"""The shared-notes protocol: the tools and the system block a client (Rebox, Hermes) gives the model for the
user's notes library, and that the "notes" adapter is trained with. One definition, so an adapter trained here
works the same in either client; PROTOCOL.md describes it for the clients' side.

Read-only for now (search and read). Writing notes comes as a later version of the protocol.
"""

VERSION = "notes-protocol/1.1"

SEARCH = "search_notes"
READ = "read_note"

#: Default and largest number of results of one search.
DEFAULT_LIMIT = 6
MAX_LIMIT = 20
#: One result's text: the matched part of a note (read_note gives the whole).
RESULT_CHARS = 1200
#: read_note cuts a note here.
READ_CHARS = 30_000

SYSTEM = (
    "## Shared notes\n"
    "You and the user keep a shared library of notes: Markdown files in folders, written by both of you. It holds "
    "what the user knows, decided and plans: projects, people, places, purchases, settings, ideas. Look in it before "
    "answering anything about the user or their affairs, even when they do not mention notes; answer general "
    f"knowledge from what you know. {SEARCH} finds notes by meaning and words (query), by an exact piece of text "
    "(exact: a name, a number, a code) and by #tags (tags; alone, it lists the newest notes with them); "
    f"{READ} reads one note whole. Search again with other words, in the other language, or by a tag when the "
    "first search misses. A note may be out of date or someone's opinion (written_by says who wrote it). Say which "
    "note an answer comes from; when the notes do not have it, say so instead of guessing.\n\n"
    # 1.1: how to search (eval on the user's library, NemoChonk Nano: notes 86.0% -> 89.9%, 2026-12-29)
    "How to search: a few key words work better than the whole question. The notes may be written in another "
    "language than the question: search in that language too. For a name, a model, a number or a code, also try "
    "exact. A hit shows only the matching part of a note: when the right note is found but that part does not hold "
    f"the answer, read the note with {READ} before deciding. Say the notes do not have something only after another "
    'wording or language and a read of the most likely note. A question about "my", "our", "I noted", or about '
    "settings, limits and plans, is about the user's notes, not about you or this chat."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": SEARCH,
            "description": (
                "Search the shared notes library. query: by meaning and words, in any language. exact: notes "
                "containing this text (case does not matter). tags: only notes with these #tags and without those "
                "written -#tag; with neither query nor exact, the newest notes with them. Returns for each hit the "
                "note's id, title, folder, date, tags, the section and its text, who wrote it and how it matched; "
                f"read the whole note with {READ}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, as a question or phrase.",
                    },
                    "exact": {
                        "type": "string",
                        "description": "A piece of text the note must contain.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": 'Only notes with these #tags, and without those written -#tag, e.g. ["#trip", "-#done"].',
                    },
                    "limit": {
                        "type": "integer",
                        "description": f"Maximum results (default {DEFAULT_LIMIT}, at most {MAX_LIMIT}).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": READ,
            "description": f"Read one note whole, by the id from {SEARCH}.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": f"The note id from a {SEARCH} result.",
                    }
                },
                "required": ["id"],
            },
        },
    },
]
