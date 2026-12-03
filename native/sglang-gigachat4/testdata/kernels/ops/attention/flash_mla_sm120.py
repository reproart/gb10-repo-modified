# ruff: noqa - a verbatim excerpt, not a module
# Excerpt of SGLang daba845f (2026-12-02) python/sglang/kernels/ops/attention/flash_mla_sm120.py,
# lines 31-34 and 680-715, for ../test_patches_cpu.py (torch and _is_hip come from the test).
_GLM_DSA_MODEL_ARCHS = (
    "GlmMoeDsaForCausalLM",
    "GlmMoeDsaForCausalLMNextN",
)


def _validate_flashinfer_sparse_mla_backend(
    *,
    model_arch: str,
    device_sm_major: int,
    kv_cache_dtype: torch.dtype,
    prefill_impl: str,
    decode_impl: str,
) -> bool:
    selected = {prefill_impl, decode_impl}
    uses_flashinfer_sparse_mla = "flashinfer_sparse_mla" in selected
    is_glm_sm12_fp8 = (
        model_arch in _GLM_DSA_MODEL_ARCHS
        and device_sm_major == 12
        and kv_cache_dtype == torch.float8_e4m3fn
        and not _is_hip
    )
    if uses_flashinfer_sparse_mla and not is_glm_sm12_fp8:
        raise ValueError(
            "flashinfer_sparse_mla supports only GLM DSA with FP8 KV cache "
            "on NVIDIA SM120/SM121; "
            f"got model_arch={model_arch!r}, sm_major={device_sm_major}, "
            f"kv_cache_dtype={kv_cache_dtype}, prefill_impl={prefill_impl!r}, "
            f"decode_impl={decode_impl!r}."
        )
    if is_glm_sm12_fp8:
        # flashinfer_sparse_mla stays the auto-selected default on this
        # platform; triton_sparse_mla is a validated alternative prefill
        # implementation that the user may select explicitly.
        unsupported = selected - {"flashinfer_sparse_mla", "triton_sparse_mla"}
        if unsupported:
            raise ValueError(
                "GLM DSA with FP8 KV cache on NVIDIA SM120/SM121 supports "
                "only flashinfer_sparse_mla (default) or triton_sparse_mla "
                f"(prefill), but got {sorted(unsupported)}."
            )
    return uses_flashinfer_sparse_mla
