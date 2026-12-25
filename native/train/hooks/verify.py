"""Checking an answer against a question's accepted answers, without a judge.

A reply passes when it contains one of the accepted answers: case and
Markdown (backticks, quotes, bold) ignored, ё read as е; a number matches a
number in the reply equal to it (0.6 = 0.60, 8,888 = 8888), not a substring
of a longer one; an answer written as /regex/ is a regular expression. Only
the final answer counts, not the reasoning.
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


def passes(reply, answers):
    if not reply:
        return False
    r = norm(reply)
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
        if norm(a) in r:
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
    ]
    bad = [(r, a, want) for r, a, want in cases if passes(r, a) != want]
    print("ok" if not bad else f"FAILED: {bad}")
