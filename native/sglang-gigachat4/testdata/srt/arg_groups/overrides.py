# ruff: noqa - a verbatim excerpt, not a module
# Excerpt of SGLang daba845f (2026-12-02) python/sglang/srt/arg_groups/overrides.py,
# lines 715-722 (the SM12 GLM gate in _dsa_split_backend_resolution), for ../test_patches_cpu.py.
def _gate(hf_config, major, kv_cache_dtype, get_platform):
    declared: Dict[str, Any] = {}
    model_arch = hf_config.architectures[0]
    is_glm_sm12_fp8 = (
        model_arch == "GlmMoeDsaForCausalLM"
        and major == 12
        and kv_cache_dtype == "fp8_e4m3"
        and not get_platform().is_hip
    )
    return is_glm_sm12_fp8
