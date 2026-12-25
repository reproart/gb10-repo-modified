#!/usr/bin/env python3
"""regenerate.py against a stand-in server (no model, no GPU).

    python3 test_regenerate_stub.py

* muse (the served id names it): every request carries a reasoning_effort (high by
  default; drawn from --efforts when given), none enable_thinking; vLLM's `reasoning` field is kept as reasoning_content;
  the default file is regen-muse.jsonl, max_tokens 2048;
* qwen4: thinking on (reasoning_effort low) or off (enable_thinking false) per prompt,
  SGLang's reasoning_content kept, regen.jsonl, max_tokens 1536;
* a rerun does only the prompts not in the file yet;
* a bad --efforts is refused.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILED = []
SEEN = []
MODEL = ["muse-glimmer"]


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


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
        self.send({"data": [{"id": MODEL[0]}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        kw = body.get("chat_template_kwargs") or {}
        msg = {"role": "assistant", "content": "Ответ."}
        if MODEL[0].startswith("muse"):
            msg["reasoning"] = f"thinking at {kw.get('reasoning_effort')}"          # vLLM's field
        elif kw.get("enable_thinking") is not False:
            msg["reasoning_content"] = "thinking"                                  # SGLang's field
        self.send({"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {"completion_tokens": 7}})


def run(args, cache):
    env = dict(os.environ, GB10_BASE_URL=URL, TRAIN_CACHE=str(cache))
    env.pop("GB10_MODEL", None)
    return subprocess.run([sys.executable, str(HERE / "regenerate.py"), *args], env=env,
                          capture_output=True, text=True, timeout=120, check=False)


srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}/v1"
tmp = Path(tempfile.mkdtemp(prefix="regen-"))
try:
    cache = tmp / "cache"
    (cache / "dflash2").mkdir(parents=True)
    prompts = cache / "dflash2/prompts.jsonl"
    prompts.write_text("".join(json.dumps({"id": f"p{i}", "prompt": f"Вопрос {i}", "kind": "ru", "lang": "ru"}) + "\n"
                               for i in range(200)))

    r = run(["--limit", "20", "--parallel", "8", "--out", str(tmp / "default.jsonl")], cache)
    check("muse: high effort by default", r.returncode == 0 and len(SEEN) == 20 and all(
        (b.get("chat_template_kwargs") or {}).get("reasoning_effort") == "high" for b in SEEN), r.stderr[-300:])
    SEEN.clear()
    mix = ["--efforts", "low:0.5,medium:0.3,high:0.2"]
    r = run(["--limit", "120", "--parallel", "8", *mix], cache)
    out = cache / "dflash2/regen-muse.jsonl"
    check("muse: runs, writes regen-muse.jsonl", r.returncode == 0 and out.exists(), r.stdout[-300:] + r.stderr[-300:])
    recs = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    kws = [b.get("chat_template_kwargs") or {} for b in SEEN]
    check("muse: every request has a reasoning_effort, none enable_thinking, max_tokens 2048",
          all("reasoning_effort" in k and "enable_thinking" not in k for k in kws)
          and all(b["max_tokens"] == 2048 for b in SEEN), str(kws[:3]))
    eff = Counter(r_["meta"].get("effort") for r_ in recs)
    check("muse: efforts drawn about 50 / 30 / 20 (low / medium / high)",
          set(eff) == {"low", "medium", "high"} and eff["low"] > eff["medium"] > eff["high"] > 5, str(eff))
    check("muse: vLLM's `reasoning` kept as reasoning_content, matching the effort sent",
          all(r_["conversations"][1].get("reasoning_content") == f"thinking at {r_['meta']['effort']}" for r_ in recs),
          str(recs[:1]))

    SEEN.clear()
    r = run(["--parallel", "8", *mix], cache)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    check("muse: a rerun does only the 80 prompts not done", r.returncode == 0 and len(SEEN) == 80 and len(recs) == 200
          and len({x["id"] for x in recs}) == 200, f"{len(SEEN)} requests, {len(recs)} lines")
    again = {x["id"]: x["meta"]["effort"] for x in recs}
    check("muse: a prompt's effort is fixed by its id", all(
        again[k] == v for k, v in {x["id"]: x["meta"]["effort"] for x in recs[:120]}.items()))

    MODEL[0] = "qwen4-35b"
    SEEN.clear()
    r = run(["--limit", "100", "--parallel", "8"], cache)
    q = cache / "dflash2/regen.jsonl"
    qrecs = [json.loads(x) for x in q.read_text().splitlines()] if q.exists() else []
    kws = [b.get("chat_template_kwargs") or {} for b in SEEN]
    on = [k for k in kws if k.get("reasoning_effort") == "low"]
    off = [k for k in kws if k.get("enable_thinking") is False]
    check("qwen4: regen.jsonl, thinking on (low) or off per prompt, max_tokens 1536",
          r.returncode == 0 and len(qrecs) == 100 and on and off and len(on) + len(off) == 100
          and all(b["max_tokens"] == 1536 for b in SEEN), f"{len(on)} on, {len(off)} off, rc {r.returncode}")
    check("qwen4: reasoning_content kept with thinking on only",
          all(bool(x["conversations"][1].get("reasoning_content")) == x["meta"]["thinking"] for x in qrecs))

    r = run(["--target", "muse", "--efforts", "low:1,turbo:1", "--limit", "1"], cache)
    check("a bad --efforts is refused", r.returncode != 0 and "--efforts" in (r.stdout + r.stderr), r.stderr[-200:])
finally:
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
sys.exit(1 if FAILED else 0)
