"""SGLang's sparse MLA kernel for SM120/SM121 (GB10) opened to GigaChat 4.

GigaChat 4's eight attention layers are MLA with DeepSeek Sparse Attention
(DSA). On SM12x, SGLang picks its DSA kernels by GPU generation: with an FP8
KV cache trtllm (major >= 10), with BF16 flashmla_sparse / trtllm; those are
SM90 / SM100 kernels. The one sparse MLA kernel it has for SM120/SM121 is
FlashInfer's (flashinfer_sparse_mla, kernels/ops/attention/flash_mla_sm120.py),
and two gates keep it to GLM's DSA models with an FP8 KV cache:

  sglang/srt/arg_groups/overrides.py         is_glm_sm12_fp8 picks it by default
  sglang/kernels/ops/attention/flash_mla_sm120.py
                                            _GLM_DSA_MODEL_ARCHS: any other
                                            model asking for it is refused

GigaChat 4's MLA geometry is DeepSeek's (kv_lora_rank 512, qk_rope 64,
qk_nope 128), the layout FlashInfer's trtllm MLA kernel was written for. This
patch adds GigaChat4ForCausalLM and its MTP layer (GigaChat4ForCausalLMNextN)
to both gates, so the same SM12 FP8 path serves it; nothing else changes, and
GLM keeps its path. Needs --kv-cache-dtype fp8_e4m3 (serve.sh sets it).

Applied inside the container at each start (the container is --rm); a second
run changes nothing. Written against lmsysorg/sglang:nightly-dev-cu13-20261203-
daba845f (SGLang daba845f, 2026-12-02).
"""
from pathlib import Path

MARK = "gb10: GigaChat 4 on the SM12 sparse MLA path"
ARCHS = '"GigaChat4ForCausalLM",\n    "GigaChat4ForCausalLMNextN",\n'

KERNEL_OLD = ('_GLM_DSA_MODEL_ARCHS = (\n    "GlmMoeDsaForCausalLM",\n'
              '    "GlmMoeDsaForCausalLMNextN",\n)\n')
KERNEL_NEW = ('_GLM_DSA_MODEL_ARCHS = (  # ' + MARK + '\n    "GlmMoeDsaForCausalLM",\n'
              '    "GlmMoeDsaForCausalLMNextN",\n    ' + ARCHS + ')\n')

OVERRIDES_OLD = '        model_arch == "GlmMoeDsaForCausalLM"\n        and major == 12\n'
OVERRIDES_NEW = ('        # ' + MARK + '\n'
                 '        model_arch in ("GlmMoeDsaForCausalLM", "GigaChat4ForCausalLM",\n'
                 '                       "GigaChat4ForCausalLMNextN")\n'
                 '        and major == 12\n')


def patch_file(path, old, new):
    s = path.read_text()
    if MARK in s:
        return False
    if s.count(old) != 1:
        raise SystemExit(f"{path}: the GLM-only SM12 gate is not as expected; "
                         "not the SGLang this patch was written for")
    s = s.replace(old, new)
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    root = Path(root)
    a = patch_file(root / "kernels/ops/attention/flash_mla_sm120.py", KERNEL_OLD, KERNEL_NEW)
    b = patch_file(root / "srt/arg_groups/overrides.py", OVERRIDES_OLD, OVERRIDES_NEW)
    return a or b


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
