#!/usr/bin/env python3
"""collect.py against a stand-in vLLM server (no model, no GPU): vLLM's shapes, as
../../vllm-muse-glimmer/serve.sh answers.

* the reply's reasoning arrives as `reasoning` (vLLM) and is kept as reasoning_content on
  every assistant turn of the training example;
* the dialogue sends the reasoning back with each tool call (the context the example is
  trained in);
* the examples keep the tool and the chat_template_kwargs, and drop the teacher prompt;
* the files are named after the model: hooks-train-<model>.jsonl, collect-log-<model>.jsonl;
* eval of an adapter served under its own name (vLLM) takes "did not know" from its parent's
  closed book: eval-knows-<parent>.jsonl.

    python3 test_collect_stub.py
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILED = []
SEEN = []   # chat request bodies
MISTRAL = [False]   # answer as vLLM's Mistral tokenizer path: no chat_template_kwargs, reasoning_effort low / high / max


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send({"data": [{"id": "muse-glimmer", "root": "/m"},
                                {"id": "hooks", "root": "/a", "parent": "muse-glimmer"}]})
        else:
            self.send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        if "prompt" in body:   # bench/kl_check.py: two candidates a word, the adapter a little off the base
            p = 0.7 if body["model"] == "hooks" else 0.8
            pos = {"11": {"logprob": math.log(p), "rank": 1}, "12": {"logprob": math.log(1 - p - 0.05), "rank": 2}}
            self.send({"choices": [{"text": "x", "prompt_logprobs": [None] + [pos] * len(body["prompt"].split())}]})
            return
        if MISTRAL[0] and "chat_template_kwargs" in body:
            self.send({"error": {"message": "chat_template is not supported for Mistral tokenizers. (parameter=chat_template)",
                                 "type": "BadRequestError", "code": 400}}, 400)
            return
        if MISTRAL[0] and body.get("reasoning_effort") not in ("low", "high", "max"):
            self.send({"error": {"message": f"bad reasoning_effort {body.get('reasoning_effort')}", "code": 400}}, 400)
            return
        msgs = body["messages"]
        q = next(m["content"] for m in msgs if m["role"] == "user")
        if "France" in q:
            msg = {"role": "assistant", "content": "Paris.", "reasoning": "I know this."}
        elif "served name" in q and (not body.get("tools") or msgs[-1]["role"] == "tool"):
            # a project fact the model guesses right closed-book (and after a search)
            msg = {"role": "assistant", "content": "It is muse-glimmer.", "reasoning": "The lane's name."}
        elif not body.get("tools") or msgs[-1]["role"] == "tool":
            seen_tool = msgs[-1]["role"] == "tool"
            msg = {"role": "assistant", "content": "The port is 8888." if seen_tool else "Not sure.",
                   "reasoning": "Found it." if seen_tool else "No idea."}
        else:
            msg = {"role": "assistant", "content": "", "reasoning": "Look it up.",
                   "tool_calls": [{"id": "call_1", "type": "function",
                                   "function": {"name": "kb_search", "arguments": json.dumps({"query": "muse PORT"})}}]}
        self.send({"choices": [{"message": msg, "finish_reason": "stop"}]})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    tmp = Path(tempfile.mkdtemp(prefix="hooks-collect-"))
    try:
        qs = tmp / "questions.jsonl"
        rows = [{"id": "c1", "kind": "config", "split": "train", "question": "Which port does the muse lane use?", "answers": ["8888"]},
                {"id": "g1", "kind": "general", "split": "train", "question": "Capital of France?", "answers": ["Paris"]},
                {"id": "c3", "kind": "config", "split": "train", "question": "The muse lane's served name?", "answers": ["muse-glimmer"]},
                {"id": "c2", "kind": "config", "split": "eval", "question": "Which port does the muse lane use?", "answers": ["8888"]},
                {"id": "g2", "kind": "general", "split": "eval", "question": "Capital of France?", "answers": ["Paris"]}]
        qs.write_text("".join(json.dumps(r) + "\n" for r in rows))
        env = dict(os.environ, GB10_BASE_URL=url, GB10_MODEL="muse-glimmer")
        common = ["--questions", str(qs), "--out-dir", str(tmp), "--parallel", "2", "--probe", "1", "--tries", "1"]
        r = subprocess.run([sys.executable, str(HERE / "collect.py"), "collect", *common], env=env,
                           capture_output=True, text=True, timeout=120, check=False)
        check("collect runs", r.returncode == 0, r.stderr[-500:] + r.stdout[-300:])
        train = tmp / "hooks-train-muse-glimmer.jsonl"
        check("files named after the model", train.exists() and (tmp / "collect-log-muse-glimmer.jsonl").exists(),
              str(sorted(p.name for p in tmp.iterdir())))
        exs = [json.loads(x) for x in train.read_text().splitlines()] if train.exists() else []
        by = {e["meta"]["type"]: e for e in exs}
        s = next((e for e in exs if e["meta"]["id"] == "c1"), {})
        turns = [m for m in s.get("messages", []) if m["role"] == "assistant"]
        check("search example: reasoning kept on every assistant turn (vLLM's `reasoning` field)",
              len(turns) == 2 and [t.get("reasoning_content") for t in turns] == ["Look it up.", "Found it."], str(turns))
        check("examples keep the tool and the template kwargs, not the teacher prompt",
              all(e["tools"][0]["function"]["name"] == "kb_search" and e["chat_template_kwargs"] == {"reasoning_effort": "low"}
                  and all(m["role"] != "system" for m in e["messages"]) for e in exs) and set(by) == {"search", "direct"},
              str([e["meta"] for e in exs]))
        types = {e["meta"]["id"]: e["meta"]["type"] for e in exs}
        check("--direct general: a known general question is a direct example, a known project fact a search",
              types.get("g1") == "direct" and types.get("c3") == "search", str(types))
        followups = [b for b in SEEN if b.get("tools") and b["messages"][-1]["role"] == "tool"]
        sent_back = [m for b in followups for m in b["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        check("the reasoning goes back with the tool call", sent_back and all(m.get("reasoning_content") == "Look it up."
                                                                              for m in sent_back), str(sent_back[:1]))

        n_before = len(train.read_text().splitlines())
        rows.append({"id": "g3", "kind": "general", "split": "train", "question": "Capital of France, again?", "answers": ["Paris"]})
        qs.write_text("".join(json.dumps(x) + "\n" for x in rows))
        r = subprocess.run([sys.executable, str(HERE / "collect.py"), "collect", *common, "--resume"], env=env,
                           capture_output=True, text=True, timeout=120, check=False)
        lines = [json.loads(x) for x in train.read_text().splitlines()]
        check("--resume: only the new question is collected, appended to the same files",
              r.returncode == 0 and len(lines) == n_before + 1 and lines[-1]["meta"]["id"] == "g3"
              and "1 to go" in r.stdout, r.stdout[-300:] + r.stderr[-300:])
        all_dir = tmp / "all"
        all_dir.mkdir()
        r = subprocess.run([sys.executable, str(HERE / "collect.py"), "collect", *common, "--out-dir", str(all_dir),
                            "--direct", "all"], env=env, capture_output=True, text=True, timeout=120, check=False)
        ex_all = [json.loads(x) for x in (all_dir / "hooks-train-muse-glimmer.jsonl").read_text().splitlines()]
        check("--direct all: the known project fact is a direct example (the first pilot's rule)",
              {e["meta"]["id"]: e["meta"]["type"] for e in ex_all}.get("c3") == "direct", str([e["meta"] for e in ex_all]))

        SEEN.clear()
        r = subprocess.run([sys.executable, str(HERE / "collect.py"), "eval", "--model", "hooks", *common], env=env,
                           capture_output=True, text=True, timeout=120, check=False)
        check("eval of a vLLM adapter runs", r.returncode == 0, r.stderr[-500:] + r.stdout[-300:])
        check("its 'did not know' is the parent's closed book", (tmp / "eval-knows-muse-glimmer.jsonl").exists()
              and any(b["model"] == "muse-glimmer" and not b.get("tools") for b in SEEN)
              and (tmp / "eval-hooks-tools.json").exists(), str(sorted(p.name for p in tmp.iterdir())))
        s = json.loads((tmp / "eval-hooks-tools.json").read_text())["summary"]
        check("the KL check against the parent: in the summary, the control at zero",
              s.get("kl_to_base", [0])[0] > 0.004 and s.get("kl_noise") == [0.0, s["kl_noise"][1]]
              and s.get("top1_with_base", [0])[0] == 1.0 and "kl_to_base" in r.stdout, str(s))

        SEEN.clear()
        MISTRAL[0] = True
        m_dir = tmp / "mistral"
        m_dir.mkdir()
        r = subprocess.run([sys.executable, str(HERE / "collect.py"), "eval", "--model", "muse-glimmer", *common,
                            "--out-dir", str(m_dir)], env=env, capture_output=True, text=True, timeout=120, check=False)
        chats = [b for b in SEEN if "messages" in b]
        check("a server that refuses chat_template_kwargs (Mistral path): the eval runs, without them, effort low",
              r.returncode == 0 and "refuses chat_template_kwargs" in r.stderr and (m_dir / "eval-muse-glimmer-tools.json").exists()
              and sum("chat_template_kwargs" in b for b in chats) <= 2
              and all(b.get("reasoning_effort") == "low" for b in chats if "chat_template_kwargs" not in b),
              r.stderr[-400:] + str([sorted(b) for b in chats[:3]]))
        MISTRAL[0] = False
    finally:
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
