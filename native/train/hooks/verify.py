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
("14 out of 32" = "14 из 32"). Units after a number are read in one form (440 Гц =
440 Hz, 63 ГБ = 63 GB, 71.5 tokens/s = 71.5 tok/s, a 128-гигабайтная = 128 GB), an
ordinal date as its number ("5th of June" = "5 June"), a hyphen between a word and
the next one's letters as nothing ("fixed-point" = "fixed point", "4-gang" = "4gang").
An answer of two or more words is also found when every one of its words is in the
reply ("GPIO2 CMT" in "GPIO2 on the CMT2300A"), a number among them as a number.
The answer keys of the notes questions are words copied from a note, and the model
writes them back in its own form.
"""

import re

NUM = re.compile(r"(?<![\w.])[-+]?\d(?:[\d,]|[ \u00a0\u202f](?=\d{3}))*(?:\.\d+)?(?![\w.]*\d)")


UNITS = {"гц": "hz", "кгц": "khz", "мгц": "mhz", "ггц": "ghz", "гб": "gb", "гиб": "gib", "мб": "mb", "миб": "mib",
         "тб": "tb", "мс": "ms", "мкс": "us", "вт": "w", "квт": "kw", "дб": "db", "в": "v", "мв": "mv",
         "msec": "ms", "мсек": "ms", "sec": "s", "сек": "s"}
#: An answer that is one number word: the number (Четыре = 4)
NUMBER_WORDS = {"один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
                "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "one": 1, "two": 2, "three": 3, "four": 4,
                "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
BYTES = {"гига": "gb", "мега": "mb", "тера": "tb"}


def norm(text):
    t = text.lower().replace("ё", "е")
    t = re.sub(r"[`*\"'«»“”]", "", t)
    t = re.sub(r"(\d)(?:st|nd|rd|th)\b(?:\s+of\b)?", r"\1", t)    # 5th of june = 5 june
    t = re.sub(r"(\d)\s*-?\s*(гига|мега|тера)байтн\w*", lambda m: f"{m.group(1)} {BYTES[m.group(2)]}", t)
    t = re.sub(r"\s*(?:\bв год|\bper year|\ba year|/\s*year|/\s*год)\b", " /yr", t)   # 240 € a year = 240 евро в год
    t = re.sub(r"(\d)\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")(?![^\W\d_])",
               lambda m: f"{m.group(1)} {UNITS[m.group(2)]}", t)
    t = re.sub(r"(\d)\s*(?:tokens?|tok|токен(?:ов|а)?)\s*(?:/\s*(?:s|sec|с|сек)\b|per second\b|в секунду)", r"\1 tok/s", t)
    # money: €2,000 = 2000€ = 2000 евро
    t = re.sub(r"€\s*(\d[\d,.]*)", r"\1 eur", t)
    t = re.sub(r"(\d)\s*(?:€|евро\b|eur\b)", r"\1 eur", t)
    # "approximately 2000" = "~2000": the approximation is not part of the value
    t = re.sub(r"\b(?:approximately|approx\.?|about|around|roughly|около|примерно|приблизительно)\s+(?=[~≈]?\d)", "", t)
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
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)   # 2,000 = 2000, as numbers() reads it
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"[–—−]", "-", t)
    # a range in one form: -40°C ~ +85°C = −40…+85 °C = -40~+85°c; 3–7 = 3~7; 32K–64K = 32–64K
    t = re.sub(r"(\d)(?:\s*°c)?\s*(?:~|…|\.{3}|-)\s*(?=[-+]?\d)", r"\1~", t)
    t = re.sub(r"(?<=\d)k~(?=\d+k)", "~", t)
    t = re.sub(r"(?<![\d~])[~≈](?=\d)", "", t)   # ~2000 = 2000
    t = re.sub(r"(?<=[^\W_])-(?=[^\W\d_])", "", t)    # fixed-point = fixed point, 4-gang = 4gang (squashed below)
    return re.sub(r"[\s()\[\]{}]", "", t)


def _in(s, sq):
    """s in the (squashed) reply, a number at either end of s not part of a longer one there (5 june is not in
    15 june)."""
    return re.search(("(?<![\\d.])" if s[0].isdigit() else "") + re.escape(s) + ("(?!\\d)" if s[-1].isdigit() else ""),
                     sq) is not None


def _found(a, r, sq):
    """One accepted answer (not a number, not a regex) in the reply: as written, squashed, as a list whose parts are
    all there ("v1.0, v2.0"), or by its numbers when it has two or more and the words around them may be translated
    ("14 out of 32 (44%)" = "14 из 32 (44%)")."""
    if _in(norm(a), r):
        return True
    s = squash(a)
    if len(s) >= 2 and _in(s, sq):
        return True
    # a range written with its sign ("(-3–7 °C)" for "reduces by 3–7°C"): the range alone
    if re.match(r"[-+]\d", s) and "~" in s and _in(s[1:], sq):
        return True
    # a remark in brackets is not part of the answer: "PEST (Внешняя среда?)" is found as PEST
    rest = re.sub(r"\s*\([^)]*\)\s*", " ", a).strip()
    if rest != a.strip() and len(squash(rest)) >= 3 and _found(rest, r, sq):
        return True
    parts = [p for p in re.split(r",\s+|\s+(?:и|and)\s+", a) if p.strip()]
    if len(parts) >= 2 and all(len(squash(p)) >= 1 and _in(squash(p), sq) for p in parts):
        return True
    # every word apart, when none is a bare number ("4 gang" must stay together: 4gang)
    na = re.sub(r"(\d) (?=(?:" + "|".join(sorted(set(UNITS.values()), key=len, reverse=True)) + r"|tok/s)\b)", r"\1",
                norm(a))   # a number with its unit is one word: 128 gb
    words = [w for w in (squash(w) for w in na.split()) if len(w) >= 2]
    if len(words) >= 2 and not any(re.fullmatch(r"[-+]?\d+([.,]\d+)?", w) for w in na.split()) \
            and all(_in(w, sq) for w in words):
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
        # an answer copied from a note may end a sentence: "500 msec." is found as "500 msec"
        if len(a) > 2 and not a.startswith("/"):
            a = a.strip().rstrip(".;:!")
        # a number word is found as the word itself or as its number ("Четыре" in "Четыре точки" or "4 точки")
        word = norm(a).strip(" .")
        if word in NUMBER_WORDS:
            if re.search(rf"(?<![^\W\d_]){re.escape(word)}(?![^\W\d_])", r):
                return True
            a = str(NUMBER_WORDS[word])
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
        # the NemoChonk eval: units, ordinal dates, hyphens, the words of an answer apart
        ("the internet should be switched on **from 5 June**", ["5th of June"], True),
        ("You noted **71.5 tokens/s** for decoding", ["71,5 tok/s"], True),
        ("you used **440 Hz** as the fundamental", ["440 Гц"], True),
        ("Частота — **438,7 Гц**.", ["438.7 Hz"], True),
        ("a **4-gang DALI gateway**", ["4gang"], True),
        ("с **fixed-point арифметикой**", ["fixed point"], True),
        ("GPIO3 is connected to GPIO2 on the CMT2300A RF module", ["GPIO2 CMT"], True),
        ("Нужна DGX Spark с 128 ГБ unified memory — версия на 64 ГБ не подойдёт", ["128-гигабайтная версия Spark"], True),
        # and still not more than that
        ("**64.7 tokens/s** for single-user inference", ["76.7 tok/s"], False),
        ("an 8 gang gateway with 4 inputs", ["4 gang"], False),
        ("the switch is on 15 June", ["5th of June"], False),
        ("only M5Stack devices", ["M5Stack NanoC6"], False),
        ("`tags: [\"#работа\", \"#проект\"]`", ["/s #работа проект"], False),
        # the second look at it: dB, money, an approximate value, ranges
        ("**SNR: 19,1 дБ.**", ["19.1 dB"], True),
        ("the median target price is **approximately €2,000**", ["~2000€"], True),
        ("can reduce local temperatures by **3–7°C**", ["(-3–7 °C)"], True),
        ("рассчитаны на **−40…+85 °C**", ["-40oC ~ +85oC"], True),
        ("try **32K–64K** first", ["32–64K"], True),
        ("saves roughly 240 € a year", ["240 евро"], True),
        ("around €2,500", ["~2000€"], False),
        ("from 3 to 17 °C", ["(-3–7 °C)"], False),
        ("−40…+70 °C", ["-40oC ~ +85oC"], False),
        ("dates 2024-01-04", ["2024-01-05"], False),
        # the eval with search hints: number words, a remark in brackets, volts, a year
        ("записано: **4 ключевые точки на период**", ["Четыре"], True),
        ("После **SWOT** идёт **PEST**.", ["PEST (Внешняя среда?)"], True),
        ("We decided on a **24 V power supply**", ["24В"], True),
        ("saves approximately €240 per year", ["240 евро в год"], True),
        ("5 ключевых точек", ["Четыре"], False),
        ("a 12 V supply", ["24В"], False),
        ("saves €240 per month", ["240 евро в год"], False),
        ("После SWOT идёт ТРИЗ", ["PEST (Внешняя среда?)"], False),
        # a number word written as a word; msec
        ("Spiders have **eight legs**.", ["8", "eight", "восемь"], True),
        ("записано: «Четыре ключевые точки на период»", ["Четыре"], True),
        ("a **500 ms delay after the mDNS scan**", ["500 msec."], True),
        ("Spiders have eighteen legs", ["eight"], False),
        ("a 50 ms delay", ["500 msec."], False),
    ]
    bad = [(r, a, want) for r, a, want in cases if passes(r, a) != want]
    print("ok" if not bad else f"FAILED: {bad}")
