"""SGLang's Qwen VL processor: the literal text "<image>" stops counting as an image.

QwenVLImageProcessor (multimodal/processors/qwen_vl.py) matches image placeholders
with
    <|vision_start|>(?:<|image_pad|>)+<|vision_end|>|<image>
The second alternative is a legacy sentinel of SGLang's /generate. In a chat it
matches any "<image>" in the text: an SVG, HTML, documentation, a tool result.
A conversation that ever contains one then has more placeholders than images,
and the next request that carries a real image fails with HTTP 400 (seen by
sojufx in agent chats on this image; their scripts/sglang_image_fix.py makes the
same change, Apache-2.0). Real images reach the processor as Qwen's vision
tokens, which the first alternative matches, so they are unaffected.
Requests to /generate that use the "<image>" sentinel stop working.

Applied inside the container at each start (the container is --rm); a second
run changes nothing, and a build without the alternative is left as it is.
Written against lmsysorg/sglang:qwen4 a574b8c4d271; SGLang 1.0.1 has the same
line.
"""
from pathlib import Path

OLD = r'<\|vision_end\|>|<image>"'
NEW = r'<\|vision_end\|>"'


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/multimodal/processors/qwen_vl.py"
    s = path.read_text()
    n = s.count(OLD)
    if n == 0:
        return False
    s = s.replace(OLD, NEW)
    compile(s, str(path), "exec")
    path.write_text(s)
    return n


if __name__ == "__main__":
    n = apply()
    print(f"dropped the <image> alternative ({n}x)" if n else "nothing to change (no <image> alternative)")
