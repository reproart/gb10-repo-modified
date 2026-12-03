"""SGLang's chat requests: enable_thinking / thinking also set GigaChat 4's "reasoning".

GigaChat 4's chat template and SGLang's gigachat4 reasoning parser both read
one chat-template kwarg, "reasoning" (default on). A chat client's "thinking
off" switch (chat_template_kwargs.enable_thinking=false, what ../bench/ sends
too) therefore did nothing to the prompt, and the parser kept treating the
answer as reasoning. With this patch, a request that sets enable_thinking (or
thinking) to a boolean and does not name "reasoning" gets "reasoning" set to
the same value, in ChatCompletionRequest's own validator, before the template
or the parser look at the request. A request's own "reasoning" wins; requests
naming none of them keep the template's default (reasoning on).

Applied inside the container at each start (the container is --rm); a second
run changes nothing. Written against lmsysorg/sglang:nightly-dev-cu13-20261203-
daba845f (SGLang daba845f, entrypoints/openai/protocol.py).
"""
from pathlib import Path

MARK = "gb10: enable_thinking -> reasoning (GigaChat 4)"
OLD = ('            ctk.setdefault("enable_thinking", thinking)\n'
       '            values["chat_template_kwargs"] = ctk\n'
       '\n'
       '        return values\n')
NEW = ('            ctk.setdefault("enable_thinking", thinking)\n'
       '            values["chat_template_kwargs"] = ctk\n'
       '\n'
       f'        # {MARK}\n'
       '        ctk = values.get("chat_template_kwargs")\n'
       '        if isinstance(ctk, dict) and "reasoning" not in ctk:\n'
       '            for key in ("enable_thinking", "thinking"):\n'
       '                if isinstance(ctk.get(key), bool):\n'
       '                    ctk["reasoning"] = ctk[key]\n'
       '                    break\n'
       '\n'
       '        return values\n')


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/entrypoints/openai/protocol.py"
    s = path.read_text()
    if MARK in s:
        return False
    if s.count(OLD) != 1:
        raise SystemExit(f"{path}: the chat_template_kwargs lines are not as expected; "
                         "not the SGLang this patch was written for")
    s = s.replace(OLD, NEW)
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
