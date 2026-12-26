"""Runs at the start of every Python process that has native/patches on its
PYTHONPATH, which a profile's model_env() sets up for the server only. SGLang
starts its scheduler in fresh (spawned) processes, so a patch has to be
installed at interpreter start to reach the process that loads the model.

It only installs import hooks, gated by environment variables; the patches
themselves run when SGLang imports the module they change. This file shadows
the system's sitecustomize (on Ubuntu, the apport crash hook) for the server
process only.
"""

import os

if os.environ.get("GB10_PLE_MMAP") == "1":
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook()

if os.environ.get("GB10_MARLIN_LEAN") == "1":
    import gb10_marlin_lean
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_marlin_lean.TARGET_MODULE, gb10_marlin_lean.apply)

_fp8_target_head = os.environ.get("GB10_FP8_TARGET_HEAD", "0")
if os.environ.get("GB10_FP8_SIDE") == "1" or _fp8_target_head == "load":
    import gb10_fp8_side
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_fp8_side.target_spec()[0], gb10_fp8_side.apply_target)
    if os.environ.get("GB10_FP8_SIDE") == "1" and not os.environ.get("GB10_FP8_SIDE_TARGET"):
        gb10_ple_mmap.install_import_hook(gb10_fp8_side.MTP_MODULE, gb10_fp8_side.apply_mtp)

if os.environ.get("GB10_FP8_DFLASH") == "1":
    import gb10_fp8_side
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_fp8_side.DFLASH_MODULE, gb10_fp8_side.apply_dflash)

if os.environ.get("GB10_FP8_DRAFT_HEAD") == "1" or _fp8_target_head not in ("0", "load"):
    import gb10_fp8_side
    import gb10_ple_mmap

    for _mod in gb10_fp8_side.SPEC_MODULES:
        gb10_ple_mmap.install_import_hook(_mod, gb10_fp8_side.apply_spec)

if os.environ.get("GB10_FP8_HC") == "1":
    import gb10_fp8_hc
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_fp8_hc.HC_MODULE, gb10_fp8_hc.apply_hc)
    gb10_ple_mmap.install_import_hook(gb10_fp8_hc.TARGET_MODULE, gb10_fp8_hc.apply_target)
    gb10_ple_mmap.install_import_hook(gb10_fp8_hc.MTP_MODULE, gb10_fp8_hc.apply_mtp)

if os.environ.get("GB10_MTP_FP4") == "1":
    import gb10_mtp_fp4
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_mtp_fp4.TARGET_MODULE, gb10_mtp_fp4.apply)

if os.environ.get("GB10_SKINNY_BF16") == "1":
    import gb10_ple_mmap
    import gb10_skinny

    gb10_ple_mmap.install_import_hook(gb10_skinny.TARGET_MODULE, gb10_skinny.apply_target)
    gb10_ple_mmap.install_import_hook(gb10_skinny.MTP_MODULE, gb10_skinny.apply_mtp)

if os.environ.get("GB10_NVFP4_SCALES") == "1":
    import gb10_nvfp4_scales
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_nvfp4_scales.TARGET_MODULE, gb10_nvfp4_scales.apply)

if os.environ.get("GB10_TOOL_FENCES") == "1":
    import gb10_ple_mmap
    import gb10_tool_fences

    gb10_ple_mmap.install_import_hook(gb10_tool_fences.TARGET_MODULE, gb10_tool_fences.apply)

if os.environ.get("GB10_SERVED_ALIASES"):
    import gb10_ple_mmap
    import gb10_served_aliases

    gb10_ple_mmap.install_import_hook(gb10_served_aliases.TARGET_MODULE, gb10_served_aliases.apply_http)
    gb10_ple_mmap.install_import_hook(gb10_served_aliases.RESPONSES_MODULE, gb10_served_aliases.apply_responses)

if os.environ.get("GB10_FP8_TUNE_ROWS"):
    import gb10_fp8_tune
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_fp8_tune.TARGET_MODULE, gb10_fp8_tune.apply)

if os.environ.get("GB10_ABLATE"):
    import gb10_ablate
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_ablate.TARGET_MODULE, gb10_ablate.apply_target)
    gb10_ple_mmap.install_import_hook(gb10_ablate.QWEN3_5_MODULE, gb10_ablate.apply_qwen3_5)

if os.environ.get("GB10_MUSE_EMBED") == "1":
    import gb10_muse_embed
    import gb10_ple_mmap

    gb10_ple_mmap.install_import_hook(gb10_muse_embed.TARGET_MODULE, gb10_muse_embed.apply)

if os.environ.get("GB10_SF_SAVE") == "1":
    import gb10_ple_mmap
    import gb10_sf_save

    gb10_ple_mmap.install_import_hook(gb10_sf_save.TARGET_MODULE, gb10_sf_save.apply)
    gb10_ple_mmap.install_import_hook(gb10_sf_save.CONTROLLER_MODULE, gb10_sf_save.apply_controller)

if os.environ.get("GB10_QWEN4_LORA") == "1":
    import gb10_ple_mmap
    import gb10_qwen4

    gb10_ple_mmap.install_import_hook(gb10_qwen4.LORA_MODULE, gb10_qwen4.apply_lora)

if os.environ.get("GB10_QWEN_IMAGE_ALIAS") == "1":
    import gb10_ple_mmap
    import gb10_qwen4

    gb10_ple_mmap.install_import_hook(gb10_qwen4.IMAGE_MODULE, gb10_qwen4.apply_image_alias)

if os.environ.get("GB10_QWEN4_GEMV") == "1":
    import gb10_ple_mmap
    import gb10_qwen4

    gb10_ple_mmap.install_import_hook(gb10_qwen4.GEMV_MODULE, gb10_qwen4.apply_gemv_dispatch)
