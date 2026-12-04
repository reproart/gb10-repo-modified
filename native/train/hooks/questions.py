#!/usr/bin/env python3
"""Questions for the "hooks" pilot, each with a check that needs no judge.

    python3 questions.py                  # -> data/questions.jsonl, and a summary
    python3 questions.py --show 5         # a few of each kind

Three kinds:
  config   generated from the lanes' config.sh and models/*.sh: the default of a
           knob (VAR="${VAR:-default}"), asked in Russian or English. The answer
           is a string or a number the reply must contain; each also carries a
           counterfactual edit (the config line with another value) for the
           "the base wins over memory" examples and the changed-facts test.
  doc      written by hand from the documentation (curated.jsonl): measurements,
           findings, why-questions with a short checkable answer.
  trap     natural questions about this setup where general knowledge suggests a
           plausible wrong answer (traps.jsonl: SGLang's default port is 30000,
           ours 8888): the cases a hook is for.
  general  general knowledge the model should answer without searching
           (general.jsonl): the "do not search" side.
Half the config questions (by a hash of the id) are phrased without "this
repository": the lane's name is the only cue.

Every question has a split (train / eval, fixed by a hash of its id, ~20%
eval), so the eval set never leaks into training data.
"""

import argparse
import glob
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1]
LINE = re.compile(r'^([A-Z][A-Z0-9_]*)="\$\{\1(:?-)([^}]*)\}"')
SKIP_VARS = {"HOST", "API_KEY", "EXTRA_ARGS", "EXTRA_ENV", "MIN_FREE_GIB"}


def split_of(qid, eval_share=0.2):
    h = int(hashlib.sha1(qid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_share else "train"


def lane_of(path):
    p = Path(path)
    return f"profile {p.stem}" if p.parent.name == "models" else p.parent.name


def counterfactual(var, val, same_var_values, rng):
    """Another plausible value for an edit, or None."""
    if re.fullmatch(r"[0-9a-f]{12,64}", val):
        tail = "".join(rng.choice("0123456789abcdef") for _ in range(6))
        return val[:-6] + (tail if tail != val[-6:] else "abcdef")
    if re.fullmatch(r"\d+", val):
        n = int(val)
        return str(n + 2 if n < 100 else n * 2 if n >= 4096 else n + 7)
    if re.fullmatch(r"\d+\.\d+", val):
        digits = len(val.split(".")[1])
        x = float(val)
        y = x - 0.05 if x > 0.3 else x + 0.05
        return f"{y:.{max(digits, 2)}f}"
    if re.fullmatch(r"\d+(\.\d+){2,}", val):
        parts = val.split(".")
        parts[-1] = str(int(parts[-1]) + 1) if parts[-1].isdigit() else parts[-1]
        return ".".join(parts)
    others = sorted(v for v in same_var_values if v != val)
    return rng.choice(others) if others else None


def config_questions(rng):
    facts = []
    for f in sorted(glob.glob(str(NATIVE / "*/config.sh")) + glob.glob(str(NATIVE / "models/*.sh"))):
        lines = Path(f).read_text().splitlines()
        found = [(m.group(1), m.group(3), line) for line in lines if (m := LINE.match(line.strip()))]
        counts = Counter(v for v, _, _ in found)
        for var, val, line in found:
            if (counts[var] > 1 or var in SKIP_VARS or not val or "$" in val or val in ("0", "1")
                    or len(val) < 2):
                continue
            facts.append({"path": str(Path(f).relative_to(NATIVE.parent)), "lane": lane_of(f), "var": var,
                          "value": val, "line": line})
    by_var = {}
    for x in facts:
        by_var.setdefault(x["var"], set()).add(x["value"])
    out = []
    for x in facts:
        qid = f"config:{x['lane']}:{x['var']}"
        ru = int(hashlib.sha1(qid.encode()).hexdigest()[:4], 16) % 2 == 0
        where = (f"в профиле {x['lane'].split(' ', 1)[1]}" if x["lane"].startswith("profile")
                 else f"в линии {x['lane']}") if ru else (
                f"in the {x['lane'].split(' ', 1)[1]} profile" if x["lane"].startswith("profile")
                else f"in the {x['lane']} lane")
        implicit = int(hashlib.sha1(qid.encode()).hexdigest()[4:8], 16) % 2 == 0
        name = x["lane"].split(" ", 1)[1] if x["lane"].startswith("profile") else x["lane"]
        if implicit:  # no "this repository": the lane's name is the only cue that it is ours
            q = (f"А какой {x['var']} по умолчанию у {name}?" if ru else f"What's the default {x['var']} for {name}?")
        else:
            q = (f"Какое значение по умолчанию у {x['var']} {where} этого репозитория?" if ru
                 else f"What is the default value of {x['var']} {where} of this repository?")
        new = counterfactual(x["var"], x["value"], by_var[x["var"]], rng)
        edit = None
        if new:
            edit = {"old": x["line"], "new": x["line"].replace(f"-{x['value']}}}", f"-{new}}}", 1),
                    "answer": new}
        out.append({"id": qid, "kind": "config", "style": "implicit" if implicit else "explicit",
                    "lang": "ru" if ru else "en", "question": q,
                    "answers": [x["value"]], "source": x["path"], "edit": edit})
    return out


def load_jsonl(path, kind):
    out = []
    if not path.exists():
        return out
    for n, line in enumerate(path.read_text().splitlines()):
        if line.strip() and not line.lstrip().startswith("//"):
            q = json.loads(line)
            q.setdefault("id", f"{kind}:{n}")
            q["kind"] = kind
            out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(HERE / "data/questions.jsonl"))
    ap.add_argument("--eval-share", type=float, default=0.2)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    qs = (config_questions(rng) + load_jsonl(HERE / "curated.jsonl", "doc") + load_jsonl(HERE / "traps.jsonl", "trap")
          + load_jsonl(HERE / "general.jsonl", "general"))
    # An edit is "clean" when its old value appears in no other passage of the base (as a whole word): changing
    # the config line then leaves the base consistent. Values repeated in comments, docs or other lanes (0.80,
    # 16, a shared path) make a base that contradicts itself: a different test.
    from kb import KB, words
    kb = KB()
    texts = [c["text"] for c in kb.chunks]
    for q in qs:
        e = q.get("edit")
        if e:
            val = q["answers"][0]
            pat = re.compile(r"(?<![\w.\-/])" + re.escape(val) + r"(?![\w\-/]|\.\d)")
            e["clean"] = sum(1 for t in texts if pat.search(t)) == 1
    del words
    ids = Counter(q["id"] for q in qs)
    dup = [i for i, n in ids.items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate ids: {dup[:5]}")
    for q in qs:
        q["split"] = q.get("split") or split_of(q["id"], a.eval_share)  # a file may fix it (traps.jsonl does)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    c = Counter((q["kind"], q["split"]) for q in qs)
    print(f"{len(qs)} questions -> {a.out}")
    for kind in ("config", "doc", "trap", "general"):
        print(f"   {kind:<8} train {c[(kind, 'train')]:>4}  eval {c[(kind, 'eval')]:>4}"
              + (f"  (with an edit: {sum(1 for q in qs if q['kind'] == kind and q.get('edit'))}, clean "
                 f"{sum(1 for q in qs if q['kind'] == kind and (q.get('edit') or {}).get('clean'))})"
                 if kind == "config" else ""))
    if a.show:
        for kind in ("config", "doc", "trap", "general"):
            for q in [q for q in qs if q["kind"] == kind][: a.show]:
                print(f"   [{q['id']}] {q['question']}  ->  {q['answers']}"
                      + (f"  (edit -> {q['edit']['answer']})" if q.get("edit") else ""))


if __name__ == "__main__":
    main()
