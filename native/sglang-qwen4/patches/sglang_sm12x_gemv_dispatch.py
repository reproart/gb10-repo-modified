"""SGLang's BF16 GEMM dispatch: few-row GEMMs on SM12x go to SGLang's own GB10 GEMV.

SGLang has a Triton GEMV for SM120 / SM121 (kernels/ops/gemm/sm12x_bf16_gemv.py:
at most 32 rows, at least 2048 columns). UnquantizedLinearMethod.apply uses it for
plain BF16 linear layers, but _bf16_gemm_dispatch_impl, which callers outside a
Linear module use, does not know it and sends them to cuBLAS. Qwen4's GDN layers
are such a caller: they fuse in_proj_qkvz and in_proj_ba into one [12352 x 2048]
BF16 weight and run it through bf16_gemm_dispatch (models/qwen3_5.py,
_forward_input_proj). On GB10 cuBLAS takes that GEMM on an sm80 WMMA kernel: in the
DFlash2 decode profile (README, 2026-12-24) 30 calls a verify round at 475 us, ~15 ms
of a 45.7 ms round, ~106 GB/s, while the GEMV reads the other layers at ~236 GB/s.

The patch adds the SM12x branch at the top of _bf16_gemm_dispatch_impl, with the
eligibility check apply() uses (_sm12x_bf16_gemv_eligible: the SM12x auto backend,
<= 32 rows, >= 2048 columns, BF16, unit strides). Same weights, FP32 accumulation:
results can differ from cuBLAS's in the last bit, as cuBLAS's own do between batch
sizes. Prefill-sized inputs keep the old route.

Applied inside the container at each start (the container is --rm); a second run
changes nothing. Written against lmsysorg/sglang:qwen4 a574b8c4d271 (SGLang
0.5.24.dev1); SGLang 1.0.1 has the same function.
"""
from pathlib import Path

MARK = "# gb10: SM12x GEMV for few-row dispatch"
ANCHOR = ("    addend: Optional[torch.Tensor] = None,\n"
          ") -> torch.Tensor:\n"
          "    output = _bf16_low_m_autotune(x, weight, bias)\n")
INSERT = ("    addend: Optional[torch.Tensor] = None,\n"
          ") -> torch.Tensor:\n"
          f"    {MARK} (gb10-repo sglang-qwen4/patches/sglang_sm12x_gemv_dispatch.py)\n"
          "    if _sm12x_bf16_gemv_eligible(x, weight, bias):\n"
          "        output = _sm12x_bf16_gemv(x, weight, bias)\n"
          "        return output if addend is None else output.add_(addend)\n"
          "    output = _bf16_low_m_autotune(x, weight, bias)\n")


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/layers/quantization/unquant.py"
    s = path.read_text()
    if MARK in s:
        return "already patched"
    head = s.split("def _bf16_gemm_dispatch_impl(", 1)
    if len(head) != 2 or not head[1].split("\ndef ", 1)[0].count(ANCHOR) == 1:
        raise SystemExit(f"{path}: _bf16_gemm_dispatch_impl is not as expected; GEMV_FIX=0 to start without this patch")
    if "def _sm12x_bf16_gemv_eligible(" not in s or "_sm12x_bf16_gemv = " not in s:
        raise SystemExit(f"{path}: no SM12x GEMV in this SGLang; GEMV_FIX=0")
    body, rest = head[1].split("\ndef ", 1)
    s = head[0] + "def _bf16_gemm_dispatch_impl(" + body.replace(ANCHOR, INSERT) + "\ndef " + rest
    compile(s, str(path), "exec")
    path.write_text(s)
    return "patched"


if __name__ == "__main__":
    print(apply())
