"""Hook gb10_gigachat4_edit (GB10_ABLATE / GB10_STEER) into SGLang's GigaChat 4 model.

Appends to sglang/srt/models/gigachat4.py an import of gb10_gigachat4_edit (mounted
with this directory at /gb10-patches, on PYTHONPATH in the container) that wraps
GigaChat4ForCausalLM.__init__, when GB10_ABLATE or GB10_STEER is set; nothing
otherwise. The MTP draft (gigachat4_mtp.py) is another class and is not edited.

Applied inside the container at each start (the container is --rm); a second run
changes nothing. Written against SGLang daba845f.
"""
from pathlib import Path

MARK = "gb10: ABLATE / STEER hooks"
ANCHOR = "EntryClass = [GigaChat4ForCausalLM]\n"
HOOK = f'''
# --- {MARK} (sglang-gigachat4/patches/gb10_gigachat4_edit.py)
import os as _gb10_os

if _gb10_os.environ.get("GB10_ABLATE") or _gb10_os.environ.get("GB10_STEER"):
    import gb10_gigachat4_edit as _gb10_edit

    _gb10_edit.install(GigaChat4ForCausalLM)
'''


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/models/gigachat4.py"
    s = path.read_text()
    if MARK in s:
        return False
    if s.count(ANCHOR) != 1 or "class GigaChat4ForCausalLM(" not in s:
        raise SystemExit(f"{path}: no single {ANCHOR.strip()!r}; not the SGLang this patch was written for")
    s = s.rstrip("\n") + "\n" + HOOK
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
