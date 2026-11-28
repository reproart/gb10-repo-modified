"""SGLang's Inkling chat path: make enable_thinking=false mean reasoning_effort 0 ("none").

SGLang renders Inkling prompts natively (serving_inkling.py, not the Jinja
template) and reads only reasoning_effort; a chat client's "thinking off"
switch (chat_template_kwargs.enable_thinking=false, what ../bench/ sends too)
did nothing. With this patch a request that names no effort and sends
enable_thinking=false gets 0.0; a request's own reasoning_effort still wins,
and the default for requests naming neither stays SGLANG_INKLING_DEFAULT_REASONING_EFFORT
(serve.sh sets it from REASONING_EFFORT).

Applied inside the container at each start (the container is --rm), like
sglang_inkling_dflash2.py; a second run changes nothing. Written against
lmsysorg/sglang:inkling-2-mini @ efac853b4681 (serving_inkling.py sha256 0ab727f4c3bd...).
"""
from pathlib import Path


def apply():
    import sglang
    path = Path(sglang.__file__).resolve().parent / "srt/entrypoints/openai/serving_inkling.py"
    s = path.read_text()
    marker = "# gb10: enable_thinking=false -> effort 0"
    if marker in s:
        return False
    old = ("        reasoning_effort = parse_reasoning_effort(request.reasoning_effort)\n"
           "        if reasoning_effort is None:\n"
           "            reasoning_effort = self._default_reasoning_effort\n")
    new = ("        reasoning_effort = parse_reasoning_effort(request.reasoning_effort)\n"
           f"        {marker}\n"
           "        if reasoning_effort is None and (request.chat_template_kwargs or {}).get(\n"
           "                \"enable_thinking\") is False:\n"
           "            reasoning_effort = 0.0\n"
           "        if reasoning_effort is None:\n"
           "            reasoning_effort = self._default_reasoning_effort\n")
    assert s.count(old) == 1, "serving_inkling.py: the effort lines are not as expected"
    s = s.replace(old, new)
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
