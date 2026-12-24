#!/usr/bin/env python3
"""needle.py and think_budget.py against a stand-in server (no GPU, no model).

    python3 bench/test_needle_budget_stub.py

The stand-in answers /v1/models and /v1/chat/completions: for a needle prompt it
returns the warehouse lines it finds (all, or one dropped, or one wrong code,
by the MODE env), for a budget request reasoning tokens min(budget, 300) (or
budget + 100 in MODE=over), with or without usage.reasoning_tokens.
"""
import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = {"mode": "ok"}


class Stub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.reply({"data": [{"id": "stub-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        mode = STATE["mode"]
        usage = {"prompt_tokens": 2 * len(prompt.split()), "completion_tokens": 10}
        content, reasoning = "OK", ""
        facts = re.findall(r"Warehouse (\w+): access code (\d+)", prompt)
        if facts and "List every one" in prompt:
            if mode == "drop":
                facts = facts[1:]
            if mode == "wrong":
                facts = [(facts[0][0], "99999")] + facts[1:]
            content = "\n".join(f"{n}: {c}" for n, c in facts)
        elif "ANSWER" in prompt:
            budget = (body.get("custom_params") or {}).get("thinking_budget")
            think = 300 if budget is None else (budget + 100 if mode == "over" else min(budget, 300))
            answer = {"1000": "401", "train": "14:35", "n!": "24"}
            got = next(v for k, v in answer.items() if k in prompt)
            content = f"Some words.\nANSWER: {got}"
            reasoning = "x " * think
            usage["completion_tokens"] = think + 20
            if mode != "no-reasoning-usage":
                usage["completion_tokens_details"] = {"reasoning_tokens": think}
        self.reply({"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                                 "finish_reason": "stop"}], "usage": usage})


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def run(script, *args, mode="ok"):
    STATE["mode"] = mode
    env = dict(os.environ, GB10_BASE_URL=f"http://127.0.0.1:{PORT}/v1", GB10_RUN_DIR="",
               GB10_GPU_WATCH="0")
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], env=env,
                       capture_output=True, text=True, timeout=120, check=False)
    return p.returncode, p.stdout + p.stderr


PORT = free_port()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Stub)
threading.Thread(target=srv.serve_forever, daemon=True).start()

fails = 0


def check(name, ok, out=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        fails += 1
        print(out[-1500:])


rc, out = run("needle.py", "--ctx", "3000", "--needles", "6", "--seed", "5")
check("needle: all recalled, exit 0", rc == 0 and "recalled 6/6" in out and "seed 5" in out, out)
rc, out = run("needle.py", "--ctx", "3000", "--needles", "6", "--seed", "5", mode="drop")
check("needle: one dropped -> LOST missing, exit 1", rc == 1 and "recalled 5/6" in out and "missing" in out, out)
rc, out = run("needle.py", "--ctx", "3000", "--needles", "6", "--seed", "5", mode="wrong")
check("needle: a wrong code -> LOST with the answer shown", rc == 1 and "99999" in out and "LOST" in out, out)
rc, out = run("needle.py", "--needles", "99")
check("needle: refuses too many needles", rc != 0 and "--needles must be" in out, out)

rc, out = run("think_budget.py", "--budgets", "none", "128", "0")
check("think_budget: within budget, answers right, exit 0",
      rc == 0 and "over budget: 0, without an answer: 0" in out and out.count(" yes ") >= 6 and "OVER" not in out, out)
rc, out = run("think_budget.py", "--budgets", "128", mode="over")
check("think_budget: over budget -> OVER, exit 1", rc == 1 and "OVER" in out and "over budget: 3" in out, out)
rc, out = run("think_budget.py", "--budgets", "128", mode="no-reasoning-usage")
check("think_budget: no reasoning_tokens in usage -> '?' and a note",
      rc == 0 and "no reasoning_tokens" in out and "      ?" in out, out)
rc, out = run("think_budget.py", "--budgets", "lots")
check("think_budget: refuses a bad budget", rc != 0 and "integers or 'none'" in out, out)

srv.shutdown()
print("all ok" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
