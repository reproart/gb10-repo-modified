"""Checking an answer against a question's accepted answers, without a judge.

A reply passes when it contains one of the accepted answers: case and
Markdown (backticks, quotes, bold) ignored, ё read as е; a number matches a
number in the reply equal to it (0.6 = 0.60, 8,888 = 8888), not a substring
of a longer one; an answer written as /regex/ is a regular expression. Only
the final answer counts, not the reasoning.

Text answers are also found when written another way: without spaces and
brackets, with a decimal comma or point, any dash, "oC" for "°C"; a list
("v1.0, v2.0") when all of its parts are there; and an answer with two or more
numbers by its numbers alone, when the words around them were translated
("14 out of 32" = "14 из 32"). The answer keys of the notes questions are words
copied from a note, and the model writes them back in its own form.
"""

import re

NUM = re.compile(r"(?<![\w.])[-+]?\d(?:[\d,]|[ \u00a0\u202f](?=\d{3}))*(?:\.\d+)?(?![\w.]*\d)")


def norm(text):
    t = text.lower().replace("ё", "е")
    t = re.sub(r"[`*\"'«»“”]", "", t)
    return re.sub(r"\s+", " ", t)


def numbers(text):
    """Numbers in the text: a comma before exactly three digits groups thousands (8,888), any other comma is a
    decimal comma (69,5 as Russian writes it); spaces between digit groups are thousands separators."""
    out = []
    for mt in NUM.finditer(text):
        m = mt.group()
        # bash's ${VAR:-2048}: that dash is syntax, not a minus sign (${VAR-2048} never matches
        # the sign: the lookbehind sees the name's last letter)
        if m[0] in "-+" and re.search(r"\$\{\w+:$", text[:mt.start()]):
            m = m[1:]
        s = re.sub(r"[ \u00a0\u202f]", "", m.strip())
        if "," in s:
            s = s.replace(",", "") if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", s) else s.replace(",", ".", 1)
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def squash(text):
    """norm() without spaces, brackets and quotes, with one form for what is written several ways: a decimal comma
    between digits (71,5 = 71.5), dashes (– — − = -), "40oC" (= 40°C)."""
    t = norm(text)
    t = re.sub(r"(?<=\d)o(?=c\b)", "°", t)
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"[–—−]", "-", t)
    return re.sub(r"[\s()\[\]{}]", "", t)


def _found(a, r, sq):
    """One accepted answer (not a number, not a regex) in the reply: as written, squashed, as a list whose parts are
    all there ("v1.0, v2.0"), or by its numbers when it has two or more and the words around them may be translated
    ("14 out of 32 (44%)" = "14 из 32 (44%)")."""
    if norm(a) in r:
        return True
    s = squash(a)
    if len(s) >= 2 and s in sq:
        return True
    parts = [p for p in re.split(r",\s+|\s+(?:и|and)\s+", a) if p.strip()]
    if len(parts) >= 2 and all(len(squash(p)) >= 1 and squash(p) in sq for p in parts):
        return True
    want = numbers(a)
    if len(want) >= 2:
        got = numbers(r)
        return all(any(abs(x - w) < 1e-9 for x in got) for w in want)
    return False


def passes(reply, answers):
    if not reply:
        return False
    r = norm(reply)
    sq = squash(reply)
    nums = None
    for a in answers:
        a = str(a)
        if len(a) > 2 and a.startswith("/") and a.endswith("/"):
            if re.search(a[1:-1], reply, re.IGNORECASE):
                return True
            continue
        if re.fullmatch(r"[-+]?\d+(\.\d+)?", a):
            nums = numbers(reply) if nums is None else nums
            if any(abs(x - float(a)) < 1e-9 for x in nums):
                return True
            continue
        if _found(a, r, sq):
            return True
    return False


if __name__ == "__main__":
    cases = [
        ("Порт по умолчанию — `8888`.", ["8888"], True),
        ("It is 18888.", ["8888"], False),
        ("Доля памяти 0.6.", ["0.60"], True),
        ("MEM_FRACTION defaults to 0.65 with DFlash2", ["0.60"], False),
        ("The revision is **4d35041fcd017a5608bd83bb65388757919d029c**.",
         ["4d35041fcd017a5608bd83bb65388757919d029c"], True),
        ("Ёлка", ["елка"], True),
        ("around 65 tok/s", ["/6[45](\\.\\d)? ?tok/s/"], True),
        ("8,888 requests", ["8888"], True),
        ("пик 69,5 ГиБ", ["69.5"], True),
        ("артефакт 21,2 ГиБ", ["21.2"], True),
        ("248 320 строк", ["248320"], True),
        ("1,234,567 tokens", ["1234567"], True),
        ("1, 2 и 3", ["123"], False),
        ('CHUNKED_PREFILL="${CHUNKED_PREFILL:-2048}"', ["2048"], True),
        ('MTP_STEPS="${MTP_STEPS-3}"', ["3"], True),
        ("offset -1 from the end", ["1"], False),
        ("X=-1", ["-1"], True),
        # the notes pilot's first eval: right answers written another way
        ("**E32 (default): 71.5 tok/s**", ["71,5 tok/s"], True),
        ("reduces LOCAL temperatures (-3–7°C) in the area", ["(-3–7 °C)"], True),
        ("reduces LOCAL temperatures by -3–7°C", ["(-3–7 °C)"], True),
        ("Operating temperature -40°C ~ +85°C", ["-40oC ~ +85oC"], True),
        ("- **Python прототип v1.0**\n- **Python прототип v2.0**", ["v1.0, v2.0"], True),
        ("Interested: 14 из 32 (44%)", ["14 out of 32 (44%)"], True),
        # and not more than that
        ("Interested: 14 из 33 (44%)", ["14 out of 32 (44%)"], False),
        ("only v1.0 is there", ["v1.0, v2.0"], False),
        ("qwen4 at 35 tok/s", ["qwen4-35b"], False),
        ("8 gang gateway", ["4gang"], False),
    ]
    bad = [(r, a, want) for r, a, want in cases if passes(r, a) != want]
    print("ok" if not bad else f"FAILED: {bad}")
