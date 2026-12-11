"""Hook gb10_qwen4_ablate (GB10_ABLATE) into SGLang's Qwen4 model.

Appends to sglang/srt/models/qwen4_exp.py an import of gb10_qwen4_ablate (mounted
with this directory at /gb10-patches, on PYTHONPATH in the container) that wraps
Qwen4ExpForConditionalGeneration.load_weights when GB10_ABLATE is set; nothing
otherwise. The MTP draft (qwen4_exp_mtp.py, Qwen4ExpForCausalLMMTP) is another
class and is not edited.

Applied inside the container at each start (the container is --rm); a second run
changes nothing. Written against the SGLang of lmsysorg/sglang:qwen4 (b69214f).
"""
from pathlib import Path

MARK = "gb10: ABLATE edit"
ANCHOR = "EntryClass = [Qwen4ExpForConditionalGeneration]\n"
HOOK = f'''
# --- {MARK} (sglang-qwen4/patches/gb10_qwen4_ablate.py)
import os as _gb10_os

if _gb10_os.environ.get("GB10_ABLATE"):
    import gb10_qwen4_ablate as _gb10_ablate

    _gb10_ablate.install(Qwen4ExpForConditionalGeneration)
'''


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/models/qwen4_exp.py"
    s = path.read_text()
    if MARK in s:
        return False
    if s.count(ANCHOR) != 1 or "def load_weights(self, weights" not in s:
        raise SystemExit(f"{path}: no single {ANCHOR.strip()!r}; not the SGLang this patch was written for")
    s = s.rstrip("\n") + "\n" + HOOK
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
