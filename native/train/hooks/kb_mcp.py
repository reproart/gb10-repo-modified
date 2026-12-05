#!/usr/bin/env python3
"""kb.py as an MCP server: search and read this repository's docs and configs
(or any folders of notes) from an assistant: Claude Code, rebox, any MCP client.

    python3 kb_mcp.py                                # stdio (the client starts it)
    python3 kb_mcp.py --http 127.0.0.1:8765          # Streamable HTTP at http://127.0.0.1:8765/mcp
    python3 kb_mcp.py --root ~/notes --root ~/gb10-repo-modified/native     # other folders

Claude Code:  claude mcp add gb10-kb -- python3 /path/to/native/train/hooks/kb_mcp.py
              (or, with --http running: claude mcp add --transport http gb10-kb http://127.0.0.1:8765/mcp)

Tools (all read-only):
  kb_search(query, k=5, path?)   the best passages (BM25; a knob's definition and the
                                 lane or profile named in the query ranked up), each
                                 with its file and heading
  kb_read(path, section?)        a file, or one section of it: a markdown heading,
                                 or the block of a shell file that defines a knob
  kb_files(path?)                the indexed files and their passages

No dependencies beyond Python 3.9+. The index is rebuilt when a file changes
(checked at most every few seconds; a rebuild takes ~0.2 s for this repository).
Protocol: MCP over JSON-RPC 2.0, the initialize handshake (2024-11-05 to
2025-11-25); over HTTP each POST gets one JSON reply (no SSE stream), the server
is stateless, and requests with a foreign Origin are refused unless allowed with
--allow-origin.
"""

import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import KB, NATIVE, default_files  # noqa: E402

NAME, VERSION = "gb10-kb", "1.0"
VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
READ_CHARS = 20000
RECHECK = 3.0  # seconds between looks for changed files

TOOLS = [
    {
        "name": "kb_search",
        "description": ("Search the knowledge base (documentation, notes and configuration files) for passages "
                        "matching the query. Keyword search: use the words the text would use, including exact "
                        "names (a setting such as MEM_FRACTION, a lane or profile such as sglang-qwen4). Returns "
                        "the best passages with their file and heading; read more with kb_read."),
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "keywords or a question"},
            "k": {"type": "integer", "description": "how many passages (default 5, at most 20)",
                  "minimum": 1, "maximum": 20},
            "path": {"type": "string", "description": "only files whose path contains this, e.g. sglang-qwen4/"}},
            "required": ["query"]},
        "annotations": {"title": "Search the knowledge base", "readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "kb_read",
        "description": ("Read a file of the knowledge base, or one section of it: a markdown heading (any part of "
                        "it) or, in a shell file, the block that sets a variable (its name). Paths as kb_search "
                        "and kb_files show them."),
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "the file, e.g. native/sglang-qwen4/README.md"},
            "section": {"type": "string", "description": "a heading, or a variable name in a shell file"}},
            "required": ["path"]},
        "annotations": {"title": "Read a file", "readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "kb_files",
        "description": "List the files in the knowledge base (optionally those whose path contains a string).",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "only paths containing this"}}},
        "annotations": {"title": "List files", "readOnlyHint": True, "openWorldHint": False},
    },
]

INSTRUCTIONS = ("A searchable knowledge base of documentation, notes and configuration. Search it before answering "
                "questions about the projects it covers (settings and their defaults, measurements, decisions, "
                "how things are run) rather than answering from memory; cite the file.")


class Library:
    """The KB over the roots, rebuilt when a file is added, removed or changed."""

    def __init__(self, roots):
        self.roots = roots
        self.lock = threading.Lock()
        self.sig, self.kb, self.checked = None, None, 0.0

    def signature(self):
        files = [f for r in self.roots for f in default_files(r)]
        return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files), files

    def get(self):
        with self.lock:
            if self.kb is None or time.monotonic() - self.checked > RECHECK:
                sig, files = self.signature()
                if sig != self.sig:
                    self.kb, self.sig = KB(files=files, roots=self.roots), sig
                    log(f"indexed {len(self.kb.chunks)} passages from {len(files)} files")
                self.checked = time.monotonic()
            return self.kb


def log(msg):
    print(f"[{NAME}] {msg}", file=sys.stderr, flush=True)


def section_of(text, path, section):
    """The part of a file a section names, or None."""
    want = section.strip().lower()
    if path.endswith(".sh"):
        for block in re.split(r"\n\s*\n", text):
            if re.search(rf"^\s*(?:export\s+)?{re.escape(section.strip())}=", block, re.MULTILINE):
                return block.strip()
        return None
    lines, start, level, fence = text.splitlines(), None, 0, False
    for n, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,6})\s+(.*)", line)
        if not m:
            continue
        if start is not None and len(m.group(1)) <= level:
            return "\n".join(lines[start:n]).strip()
        if start is None and want in m.group(2).lower():
            start, level = n, len(m.group(1))
    return "\n".join(lines[start:]).strip() if start is not None else None


def headings(text):
    out, fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence and re.match(r"^#{1,3}\s", line):
            out.append(line.strip())
    return out


def call(lib, name, args):
    """A tool call -> (text, is_error)."""
    kb = lib.get()
    if name == "kb_search":
        query = str(args.get("query") or "").strip()
        if not query:
            return "Empty query.", True
        k = max(1, min(int(args.get("k") or 5), 20))
        hits = kb.search(query, k, path=args.get("path") or None)
        if not hits:
            return "No results. Try other words: exact names, or the words the documents would use.", False
        out = []
        for h in hits:
            text = h["text"] if len(h["text"]) <= 1500 else h["text"][:1500] + " …"
            where = h["path"] + (f" > {h['title']}" if h["title"] else "")
            out.append(f"[{where}] (score {h['score']})\n{text}")
        return "\n\n---\n\n".join(out), False
    if name == "kb_read":
        want = str(args.get("path") or "").strip().lstrip("./")
        match = [p for p in kb.files if p == want] or [p for p in kb.files if p.endswith(want)] if want else []
        if len(match) != 1:
            near = [p for p in kb.files if want and Path(want).name in p][:10]
            return (f"No file {want!r}" if not match else f"{want!r} matches {len(match)} files") + \
                (": " + ", ".join(near) if near else "") + ". Use kb_files for the paths.", True
        rel = match[0]
        text = kb.files[rel].read_text(errors="replace")
        if args.get("section"):
            part = section_of(text, rel, str(args["section"]))
            if part is None:
                hs = headings(text)
                return f"No section {args['section']!r} in {rel}." + \
                    (" Headings: " + " | ".join(hs[:60]) if hs else ""), True
            text = part
        if len(text) > READ_CHARS:
            hs = headings(text)
            text = text[:READ_CHARS] + f"\n\n[cut at {READ_CHARS} characters; read a section: " + \
                " | ".join(hs[:60]) + "]"
        return f"# {rel}\n\n{text}", False
    if name == "kb_files":
        sub = str(args.get("path") or "")
        counts = {}
        for c in kb.chunks:
            counts[c["path"]] = counts.get(c["path"], 0) + 1
        rows = [f"{p}  ({n} passages)" for p, n in sorted(counts.items()) if sub in p]
        return "\n".join(rows) or "No files.", False
    return f"Unknown tool {name!r}.", True


def handle(lib, msg):
    """One JSON-RPC message -> the reply, or None for a notification."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        if isinstance(msg, dict) and ("result" in msg or "error" in msg):
            return None  # a reply to something we never ask
        return {"jsonrpc": "2.0", "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid request"}}
    method, params, mid = msg["method"], msg.get("params") or {}, msg.get("id")
    if "id" not in msg:
        return None  # notifications/initialized, cancelled, ...

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    try:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return ok({"protocolVersion": asked if asked in VERSIONS else VERSIONS[-1],
                       "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": NAME, "version": VERSION}, "instructions": INSTRUCTIONS})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            text, err = call(lib, params.get("name"), params.get("arguments") or {})
            return ok({"content": [{"type": "text", "text": text}], "isError": err})
        if method in ("resources/list", "prompts/list"):
            return ok({method.split("/")[0]: []})
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    except Exception as e:  # a tool's failure is the model's to see, not a dead server
        log(f"{method}: {type(e).__name__}: {e}")
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}


def dispatch(lib, body):
    """A parsed message or batch -> the reply (None when nothing is owed)."""
    if isinstance(body, list):
        replies = [r for r in (handle(lib, m) for m in body) if r is not None]
        return replies or None
    return handle(lib, body)


def serve_stdio(lib):
    log(f"stdio; roots: {', '.join(map(str, lib.roots))}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = dispatch(lib, json.loads(line))
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def serve_http(lib, host, port, allow):
    local = {"localhost", "127.0.0.1", "::1", "[::1]"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def send(self, code, body=None):
            data = json.dumps(body, ensure_ascii=False).encode() if body is not None else b""
            self.send_response(code)
            if body is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refused(self):
            origin = self.headers.get("Origin")
            if not origin:
                return False
            o = urlparse(origin)
            return not (o.hostname in local or origin in allow or "*" in allow)

        def do_POST(self):
            if urlparse(self.path).path.rstrip("/") != "/mcp":
                return self.send(404, {"error": "not found; the endpoint is /mcp"})
            if self.refused():
                return self.send(403, {"error": "origin not allowed (see --allow-origin)"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            except (ValueError, json.JSONDecodeError):
                return self.send(400, {"jsonrpc": "2.0", "id": None,
                                       "error": {"code": -32700, "message": "Parse error"}})
            reply = dispatch(lib, body)
            self.send(202) if reply is None else self.send(200, reply)

        def do_GET(self):  # no server-initiated stream
            self.send_response(405)
            self.send_header("Allow", "POST")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_DELETE(self):  # stateless: nothing to end
            self.send_response(405)
            self.send_header("Allow", "POST")
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = ThreadingHTTPServer((host, port), Handler)
    log(f"http://{host}:{port}/mcp; roots: {', '.join(map(str, lib.roots))}")
    if host not in local:
        log("listening beyond this machine: anyone who reaches the port can read the knowledge base")
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", action="append", help=f"a folder to index (repeatable; default {NATIVE})")
    ap.add_argument("--http", metavar="HOST:PORT", help="serve Streamable HTTP instead of stdio")
    ap.add_argument("--allow-origin", action="append", default=[],
                    help="a browser Origin allowed over HTTP besides localhost (or *)")
    a = ap.parse_args()
    roots = [Path(r).expanduser().resolve() for r in a.root or [NATIVE]]
    for r in roots:
        if not r.is_dir():
            raise SystemExit(f"--root {r}: not a folder")
    lib = Library(roots)
    lib.get()
    if a.http:
        host, _, port = a.http.rpartition(":")
        serve_http(lib, host or "127.0.0.1", int(port), set(a.allow_origin))
    else:
        serve_stdio(lib)


if __name__ == "__main__":
    main()
