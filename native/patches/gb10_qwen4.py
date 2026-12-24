"""Two fixes for Qwen4-35B-A3B on stock SGLang (models/qwen4-35b.sh), as import hooks.

GB10_QWEN4_LORA=1, on sglang.srt.models.qwen4_exp: LoRA dimensions for the Qwen4
class. Qwen4ExpForConditionalGeneration runs Qwen4ExpModel, a subclass of
Qwen3_5ForCausalLM, but does not pass on that class's supported_lora_modules and
get_hidden_dim, as Qwen 3.5's own multimodal class does. Without them SGLang's
LoRA pool falls back to a config-driven default that knows neither the attention
output gate (q_proj is twice the heads) nor the GDN projection (in_proj_qkvz), and
an adapter on them fails the boot ("get_hidden_dim not implemented for
in_proj_qkv"). Both are added, delegating to the text model. The Docker lane does
the same by editing the file (../sglang-qwen4/patches/sglang_qwen4_lora.py).
SGLang 1.0.1 still lacks them; a build whose class has its own get_hidden_dim is
left as it is.

GB10_QWEN_IMAGE_ALIAS=1, on sglang.srt.multimodal.processors.qwen_vl: the literal
text "<image>" stops counting as an image. QwenVLImageProcessor matches image
placeholders with <|vision_start|>(?:<|image_pad|>)+<|vision_end|>|<image>; the
second alternative is a legacy /generate sentinel, and in a chat it matches any
"<image>" in the text (an SVG, HTML, docs). A conversation that ever contains one
has more placeholders than images, and the next request with a real image fails
with HTTP 400 (sojufx's Qwen4 recipe, scripts/sglang_image_fix.py, Apache-2.0).
After each processor is built, the alternative is dropped from its image regex.
Real images arrive as Qwen's vision tokens, unaffected; /generate requests that
use the "<image>" sentinel stop working. Written against SGLang 1.0.1.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("sglang.srt.models.gb10_qwen4")

LORA_MODULE = "sglang.srt.models.qwen4_exp"
IMAGE_MODULE = "sglang.srt.multimodal.processors.qwen_vl"
LORA_CLASS = "Qwen4ExpForConditionalGeneration"
IMAGE_CLASS = "QwenVLImageProcessor"
ALIAS = "|<image>"
MARK = "_gb10_qwen4"


def apply_lora(module) -> bool:
    cls = getattr(module, LORA_CLASS, None)
    base = getattr(module, "Qwen3_5ForCausalLM", None)
    if cls is None or base is None:
        logger.warning("GB10_QWEN4_LORA: %s or Qwen3_5ForCausalLM not in %s; left as it is", LORA_CLASS, module.__name__)
        return False
    if "get_hidden_dim" in cls.__dict__:
        logger.info("GB10_QWEN4_LORA: %s has its own get_hidden_dim; not needed", LORA_CLASS)
        return False

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        return self.model.get_hidden_dim(module_name, layer_idx)

    get_hidden_dim.__dict__[MARK] = True
    if "supported_lora_modules" not in cls.__dict__ and hasattr(base, "supported_lora_modules"):
        cls.supported_lora_modules = base.supported_lora_modules
    cls.get_hidden_dim = get_hidden_dim
    logger.info("GB10_QWEN4_LORA: %s gets Qwen3_5ForCausalLM's LoRA modules and dims", LORA_CLASS)
    return True


def drop_alias(mm_tokens) -> bool:
    """The image regex without the "<image>" alternative; the combined regex is rebuilt on next use."""
    rx = getattr(mm_tokens, "image_token_regex", None)
    if rx is None or not rx.pattern.endswith(ALIAS):
        return False
    mm_tokens.image_token_regex = re.compile(rx.pattern[: -len(ALIAS)], rx.flags)
    if hasattr(mm_tokens, "combined_regex"):
        mm_tokens.combined_regex = None
    return True


def apply_image_alias(module) -> bool:
    cls = getattr(module, IMAGE_CLASS, None)
    if cls is None:
        logger.warning("GB10_QWEN_IMAGE_ALIAS: no %s in %s; left as it is", IMAGE_CLASS, module.__name__)
        return False
    if getattr(cls.__init__, MARK, False):
        return False
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if drop_alias(getattr(self, "mm_tokens", None)):
            logger.info("GB10_QWEN_IMAGE_ALIAS: %s no longer takes the text <image> for an image",
                        type(self).__name__)

    setattr(__init__, MARK, True)
    __init__.__wrapped__ = orig
    cls.__init__ = __init__
    return True
