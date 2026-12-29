#!/usr/bin/env python3
"""questions.py and ../hooks/collect.py --kb notes against a stand-in server and a made-up library (no model, no
GPU; the search compares words only):

* questions.py make: a question is kept when its key is words of its note; one that holds its answer and one whose
  key is not in the note are dropped (and counted); a numeric key gets a counterfactual edit of its note; the file
  has ids, styles, sources, splits, unseen notes, and the general questions; the writer gets the note's title and
  section and the language asked for;
* collect --kb notes: the examples (notes-train-<model>.jsonl) start with the protocol's system block and carry its
  two tools, never the teacher's hints, which the server did get; the tool results are the library's JSON; a
  counterfactual example searches the changed note and answers its new number;
* eval --kb notes: the dialogues carry the protocol's system block, not the teacher's; the summary has the note
  accuracy, by style, and seen / unseen notes.

    python3 test_pipeline_stub.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import protocol
from test_library import library as make_library

FAILED = []
SEEN = []


def check(name, ok, detail=""):
    print(
        ("ok   " if ok else "FAIL ")
        + name
        + (f": {detail}" if not ok and detail else "")
    )
    if not ok:
        FAILED.append(name)


WRITTEN = {
    "Страховка квартиры": [
        {
            "question": "Когда мне продлевать страховку квартиры?",
            "key": "до 15 марта",
            "style": "implicit",
        },
        {
            "question": "Что у меня записано про стоимость страховки квартиры в 2026 году?",
            "key": "8 400",
            "style": "explicit",
        },
        {
            "question": "Где у меня полис AB-1234?",
            "key": "AB-1234",
            "style": "explicit",
        },
    ],
    "Грузия 2027": [
        {
            "question": "Сколько дней займёт поездка по Грузии?",
            "key": "9 дней",
            "style": "implicit",
        },
        {
            "question": "Какая страховая у поездки?",
            "key": "Росгосстрах",
            "style": "implicit",
        },
    ],
}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.send({"data": [{"id": "muse-glimmer", "root": "/m"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        msgs = body["messages"]
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = next(m["content"] for m in msgs if m["role"] == "user")
        if "You write test questions" in system:
            title = re.search(r"^Note: (.+)$", user, re.MULTILINE).group(1)
            msg = {
                "role": "assistant",
                "content": "```json\n"
                + json.dumps(WRITTEN.get(title, []), ensure_ascii=False)
                + "\n```",
            }
        elif "France" in user:
            msg = {"role": "assistant", "content": "Paris."}
        elif body.get("tools") and msgs[-1]["role"] != "tool":
            query = "страховка квартиры" if "страхов" in user else "Грузия дней"
            msg = {
                "role": "assistant",
                "content": "",
                "reasoning": "Look in the notes.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "search_notes",
                            "arguments": json.dumps(
                                {"query": query}, ensure_ascii=False
                            ),
                        },
                    }
                ],
            }
        elif msgs[-1]["role"] == "tool":
            res = json.loads(msgs[-1]["content"])["results"]
            msg = {
                "role": "assistant",
                "content": (res[0]["text"] + f" (заметка «{res[0]['title']}»)")
                if res
                else "Не нашёл.",
                "reasoning": "Found it.",
            }
        else:
            msg = {"role": "assistant", "content": "Не знаю."}
        self.send({"choices": [{"message": msg, "finish_reason": "stop"}]})


def run(args, env):
    return subprocess.run(
        [sys.executable, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tmp = Path(tempfile.mkdtemp(prefix="notes-pipeline-"))
    try:
        lib = tmp / "lib"
        make_library(lib)
        side = lib / "Tech" / ".learn" / "Router setup.md.json"
        side.parent.mkdir(parents=True)
        side.write_text(
            json.dumps(
                {
                    "note": "Tech/Router setup.md",
                    "questions": [
                        {
                            "question": "Какой у меня домашний роутер?",
                            "key": "Keenetic Giga",
                            "style": "implicit",
                        },
                        {
                            "question": "Which router do I have, the Keenetic Giga?",
                            "key": "Keenetic Giga",
                            "style": "explicit",
                        },
                    ],
                }
            )
        )
        data = tmp / "data"
        env = dict(
            os.environ,
            GB10_BASE_URL=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            GB10_MODEL="muse-glimmer",
            NOTES_DIR=str(lib),
            NOTES_DATA=str(data),
            NOTES_CACHE=str(tmp / "index.npz"),
            GB10_POTION_DIR=str(tmp / "no-model"),
        )

        r = run(
            [
                str(HERE / "questions.py"),
                "make",
                "--select",
                "all",
                "--parallel",
                "2",
                "--cross-lang",
                "0",
            ],
            env,
        )
        check(
            "questions.py make runs",
            r.returncode == 0,
            r.stderr[-600:] + r.stdout[-300:],
        )
        qs = (
            [json.loads(x) for x in (data / "questions.jsonl").read_text().splitlines()]
            if (data / "questions.jsonl").exists()
            else []
        )
        notes = {q["question"]: q for q in qs if q["kind"] == "note"}
        appr = notes.pop("Какой у меня домашний роутер?", {})
        check(
            "a note with approved questions: those, through the same checks, marked; the model not asked about it",
            appr.get("approved") is True
            and appr.get("source") == "Tech/Router setup.md"
            and "'approved, but the question holds its answer': 1" in r.stdout
            and not any(
                "Note: Router setup" in b["messages"][1]["content"]
                for b in SEEN
                if len(b["messages"]) > 1
            ),
            r.stdout[-500:],
        )
        check(
            "kept: the three whose key is words of the note",
            sorted(notes)
            == sorted(
                [
                    "Когда мне продлевать страховку квартиры?",
                    "Что у меня записано про стоимость страховки квартиры в 2026 году?",
                    "Сколько дней займёт поездка по Грузии?",
                ]
            ),
            str(sorted(notes)),
        )
        check(
            "dropped and counted: the question holding its answer, the key not in the note",
            "'the question holds its answer': 1" in r.stdout
            and "'key not in the note': 1" in r.stdout,
            r.stdout[-400:],
        )
        cost = notes.get(
            "Что у меня записано про стоимость страховки квартиры в 2026 году?", {}
        )
        e = cost.get("edit") or {}
        check(
            "a numeric key: an edit of its note (another number of the same shape)",
            e.get("note") == "Дом/Страховка квартиры.md"
            and e.get("old") == "8 400"
            and e.get("new") != "8 400"
            and len(e.get("new", "")) == 5
            and e.get("answer") == e.get("new")
            and e.get("clean") is True,
            str(e),
        )
        check(
            "a text key: no edit",
            notes.get("Когда мне продлевать страховку квартиры?", {}).get("edit")
            is None,
        )
        q0 = next(iter(notes.values()), {})
        check(
            "fields: id, style, lang, answers, source, section, split, unseen_note",
            q0.get("id", "").startswith("note:")
            and q0.get("style") in ("explicit", "implicit")
            and q0.get("lang") == "ru"
            and q0.get("split") in ("train", "eval")
            and "unseen_note" in q0
            and q0.get("source"),
            str(q0),
        )
        check(
            "the general questions come along",
            sum(q["kind"] == "general" for q in qs) > 50,
        )
        asked = [
            b for b in SEEN if "You write test questions" in b["messages"][0]["content"]
        ]
        check(
            "the writer gets the title, the section (short ones joined, headings kept), the language",
            any(
                "Note: Грузия 2027" in b["messages"][1]["content"]
                and "Section: Грузия 2027 › Маршрут" in b["messages"][1]["content"]
                and "## Жильё" in b["messages"][1]["content"]
                for b in asked
            )
            and all(
                "in Russian" in b["messages"][0]["content"]
                for b in asked
                if "Note: Грузия" in b["messages"][1]["content"]
            ),
            str([b["messages"][1]["content"][:80] for b in asked[:3]]),
        )

        rows = [dict(q, split="train") for q in notes.values()] + [
            {
                "id": "g1",
                "kind": "general",
                "split": "train",
                "question": "Capital of France?",
                "answers": ["Paris"],
            }
        ]
        rows += [
            dict(q, id=q["id"] + "e", split="eval", unseen_note=(i == 0))
            for i, q in enumerate(notes.values())
        ]
        rows += [
            {
                "id": "g2",
                "kind": "general",
                "split": "eval",
                "question": "Capital of France?",
                "answers": ["Paris"],
            }
        ]
        mine = tmp / "q.jsonl"
        mine.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        collect = str(HERE.parent / "hooks" / "collect.py")
        common = [
            "--kb",
            "notes",
            "--questions",
            str(mine),
            "--parallel",
            "2",
            "--probe",
            "1",
            "--tries",
            "1",
        ]
        SEEN.clear()
        r = run([collect, "collect", *common, "--cf-share", "1"], env)
        check(
            "collect --kb notes runs",
            r.returncode == 0,
            r.stderr[-600:] + r.stdout[-300:],
        )
        train = data / "notes-train-muse-glimmer.jsonl"
        exs = (
            [json.loads(x) for x in train.read_text().splitlines()]
            if train.exists()
            else []
        )
        types = sorted(e["meta"]["type"] for e in exs)
        check(
            "examples: three searches, one direct, one counterfactual",
            types == ["counterfactual", "direct", "search", "search", "search"],
            str(types),
        )
        check(
            "every example starts with the protocol's system block and carries its two tools",
            exs
            and all(
                e["messages"][0] == {"role": "system", "content": protocol.SYSTEM}
                and [t["function"]["name"] for t in e["tools"]]
                == ["search_notes", "read_note"]
                for e in exs
            ),
        )
        check(
            "no teacher hints in the examples; the server got them",
            not any(
                "even when you think you know" in json.dumps(e, ensure_ascii=False)
                for e in exs
            )
            and any(
                "even when you think you know"
                in (b["messages"][0].get("content") or "")
                for b in SEEN
                if b.get("tools")
            ),
        )
        s = next((e for e in exs if e["meta"]["type"] == "search"), {})
        tool = next((m for m in s.get("messages", []) if m["role"] == "tool"), {})
        check(
            "a tool result is the library's JSON",
            '"results"' in tool.get("content", "")
            and '"written_by"' in tool.get("content", ""),
        )
        cf = next((e for e in exs if e["meta"]["type"] == "counterfactual"), {})
        cf_tool = next(
            (m["content"] for m in cf.get("messages", []) if m["role"] == "tool"), ""
        )
        new = e.get("new", "?")
        check(
            "the counterfactual searched the changed note and answered its new number",
            new in cf_tool
            and "8 400" not in cf_tool
            and new in cf.get("messages", [{}])[-1].get("content", ""),
            cf_tool[:200],
        )

        SEEN.clear()
        r = run([collect, "eval", *common], env)
        check(
            "eval --kb notes runs", r.returncode == 0, r.stderr[-600:] + r.stdout[-300:]
        )
        out = data / "eval-muse-glimmer-tools.json"
        summ = json.loads(out.read_text())["summary"] if out.exists() else {}
        check(
            "the summary: note accuracy, by style, seen and unseen notes",
            summ.get("accuracy_note", [None])[0] == 1.0
            and "accuracy_note_implicit" in summ
            and summ.get("accuracy_note_unseen", [None, 0])[1] == 1
            and "search_general" in summ,
            str(summ),
        )
        tooled = [b for b in SEEN if b.get("tools")]
        check(
            "eval dialogues carry the protocol's system block, not the teacher's",
            tooled
            and all(
                b["messages"][0] == {"role": "system", "content": protocol.SYSTEM}
                for b in tooled
            ),
        )

        SEEN.clear()
        hints = "Try the words of the notes."
        (tmp / "extra.md").write_text(hints + "\n")
        r = run([collect, "eval", *common, "--system-extra", str(tmp / "extra.md"), "--name", "hints"], env)
        tooled = [b for b in SEEN if b.get("tools")]
        check(
            "eval --system-extra FILE --name N: the file after the protocol's block, a file of its own, the baseline kept",
            r.returncode == 0
            and (data / "eval-muse-glimmer-tools-hints.json").exists()
            and out.exists()
            and tooled
            and all(b["messages"][0]["content"] == protocol.SYSTEM + "\n\n" + hints for b in tooled),
            r.stderr[-400:],
        )
    finally:
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    print(
        "test_pipeline_stub: " + ("all ok" if not FAILED else f"{len(FAILED)} failed")
    )
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
