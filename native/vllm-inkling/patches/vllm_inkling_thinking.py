"""vLLM's Inkling renderer: enable_thinking=false means reasoning_effort 0, and a default from the env.

vLLM renders Inkling prompts natively (vllm/renderers/inkling.py, not the Jinja
template) from chat_template_kwargs.reasoning_effort alone, with 0.9 when it is
missing; a chat client's "thinking off" switch (enable_thinking=false, what
../bench/ sends too) did nothing. With this patch:

  * reasoning_effort in the request: used, as before;
  * else enable_thinking=false: "none" (0.0);
  * else GB10_INKLING_DEFAULT_REASONING_EFFORT (a name or a number; serve.sh
    sets it from REASONING_EFFORT), else 0.9 as before.

Applied inside the container at each start (the container is --rm); a second
run changes nothing. Written against vllm/vllm-openai:inkling-2-mini @
c2dc759f5984 (renderers/inkling.py sha256 c7a8c0eba4dd...).
"""
from pathlib import Path


def apply():
    import importlib.util
    spec = importlib.util.find_spec("vllm")
    path = Path(spec.origin).resolve().parent / "renderers/inkling.py"
    s = path.read_text()
    marker = "# gb10: enable_thinking / default effort"
    if marker in s:
        return False
    call = 'kwargs.get("reasoning_effort")'
    assert s.count(call) == 2, f"renderers/inkling.py: expected 2 x {call}, found {s.count(call)}"
    s = s.replace(call, "_gb10_effort(kwargs)")
    anchor = "class _HfBackedTmlTokenizer:"
    assert s.count(anchor) == 1, "renderers/inkling.py: tokenizer class not found"
    helper = (
        f"{marker}\n"
        "def _gb10_effort(kwargs):\n"
        "    import os\n"
        "    if kwargs.get(\"reasoning_effort\") is not None:\n"
        "        return kwargs.get(\"reasoning_effort\")\n"
        "    if kwargs.get(\"enable_thinking\") is False:\n"
        "        return \"none\"\n"
        "    env = os.environ.get(\"GB10_INKLING_DEFAULT_REASONING_EFFORT\", \"\").strip()\n"
        "    if not env:\n"
        "        return None\n"
        "    if env in _NAMED_REASONING_EFFORT:\n"
        "        return env\n"
        "    return float(env)\n\n\n"
    )
    s = s.replace(anchor, helper + anchor)
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
