"""Muse Glimmer's NVFP4 token embedding on SGLang 1.0.1.

Meta's Muse Glimmer 1.5 NVFP4 checkpoint is ModelOpt MIXED_PRECISION and
lists its token embedding (model.language_model.embed_tokens) as
W4A16_NVFP4, group 16: uint8 weight [vocab, hidden/2], FP8 block scales
[vocab, hidden/16], an FP32 weight_scale_2. SGLang 1.0.1 has a method for
exactly that layout, ModelOptNvFp4EmbeddingMethod (dequantize on gather),
but ModelOptMixedPrecisionConfig.get_quant_method hands it out only when the
layer's quant_algo is "NVFP4". For "W4A16_NVFP4" it returns None, the
embedding is built in BF16 [vocab, 6656], and loading the packed
[vocab, 3328] weight fails:

    vocab_parallel_embedding.py weight_loader
    RuntimeError: The size of tensor a (6656) must match the size of tensor b (3328)

NVFP4 and W4A16_NVFP4 differ only in the activations a GEMM takes, and an
embedding does no GEMM (it gathers rows), so the same method is right for
both. This patch returns it for a W4A16_NVFP4 VocabParallelEmbedding that
the config would otherwise leave unquantized, with the W4A16 config (its
group size is the checkpoint's). ParallelLMHead (Muse's lm_head is W4A16
too, and untied) already gets ModelOptNvFp4A16LinearMethod and is left
alone; so is anything excluded or skipped.

Enabled by GB10_MUSE_EMBED=1 (../train/dflash2/specforge/sf-muse.sh sets it
for the capture server). Written against SGLang 1.0.1.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("sglang.srt.layers.quantization.gb10_muse_embed")

TARGET_MODULE = "sglang.srt.layers.quantization.modelopt_quant"
EMBED_MODULE = "sglang.srt.layers.vocab_parallel_embedding"
ALGO = "W4A16_NVFP4"


def wants_embedding_method(config, layer, prefix, mod, embed_mod) -> bool:
    """True when `layer` is a (non-head) VocabParallelEmbedding whose
    checkpoint entry is W4A16_NVFP4 and that is not excluded."""
    if not isinstance(layer, embed_mod.VocabParallelEmbedding):
        return False
    if isinstance(layer, embed_mod.ParallelLMHead):
        return False
    if config._resolve_quant_algo(prefix) != ALGO:
        return False
    skipped = getattr(mod, "is_layer_skipped", None)
    if skipped is not None and skipped(prefix, config.exclude_modules, config.packed_modules_mapping):
        return False
    excluded = getattr(config, "is_layer_excluded", None)
    return not (excluded is not None and excluded(prefix))


def apply(mod) -> None:
    cfg = getattr(mod, "ModelOptMixedPrecisionConfig", None)
    method = getattr(mod, "ModelOptNvFp4EmbeddingMethod", None)
    if cfg is None or method is None:
        logger.warning("Muse embed: %s has no ModelOptMixedPrecisionConfig / "
                       "ModelOptNvFp4EmbeddingMethod; not patched", mod.__name__)
        return
    orig = cfg.get_quant_method
    if getattr(orig, "_gb10_muse_embed", False):
        return

    def get_quant_method(self, layer, prefix):
        got = orig(self, layer, prefix)
        if got is not None:
            return got
        import importlib

        embed_mod = importlib.import_module(EMBED_MODULE)
        if not wants_embedding_method(self, layer, prefix, mod, embed_mod):
            return got
        logger.info("Muse embed: %s is %s; NVFP4 embedding (dequantize on gather)", prefix, ALGO)
        return method(self.nvfp4a16_config)

    get_quant_method._gb10_muse_embed = True
    get_quant_method.__wrapped__ = orig
    cfg.get_quant_method = get_quant_method
