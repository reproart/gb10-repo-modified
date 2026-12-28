#!/usr/bin/env bash
# serve.sh against stubs (no GPU, no docker, no network): `docker` records the
# command it would run; stand-in model, drafter and adapter directories.
# Checks the vLLM command for: the default (base + the uncensored LoRA, rank cap
# 1, DFlash-2 with the batch-size schedule, Humming W4A16, the parsers, read-only
# mounts), LORA_AS_MAIN, LORAS=none, two adapters (rank cap and slots), a rank
# rounded up to vLLM's list, runtime loading, FP8 KV, no drafter, a fixed draft
# count, Humming for all, DETACH; and the refusals (a batch too small for
# LoRA with drafts, a missing adapter, a bad name, a name used twice, too
# little free memory).
#   ./test-lane.sh
# shellcheck disable=SC2319  # check takes the status of the test before it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
fails=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

M="$T/model"; D="$T/draft"; mkdir -p "$M" "$D"; echo '{}' > "$M/config.json"; echo '{}' > "$D/config.json"
adapter() {  # adapter <dir> <rank>
  mkdir -p "$1"; printf '{"peft_type": "LORA", "r": %s, "target_modules": ["o_proj"]}' "$2" > "$1/adapter_config.json"
  : > "$1/adapter_model.safetensors"
}
adapter "$T/lora1" 1; adapter "$T/lora16" 16; adapter "$T/lora12" 12
B="$T/bin"; mkdir -p "$B"
cat > "$B/docker" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  info|image) exit 0 ;;
  run) shift; printf '%s\n' "$@" > "$STUB/cmd"; exit 0 ;;
esac
exit 0
EOF
chmod +x "$B/docker"

run() {  # run [VAR=value ...]: serve.sh with the stand-ins; the command in $T/cmd, output in $T/out
  rm -f "$T/cmd"
  env PATH="$B:$PATH" STUB="$T" IMAGE_DIGEST=sha256:abc MEM_PREP=0 MIN_FREE_GIB=0 \
    MODEL_DIR="$M" DRAFT_DIR="$D" LORA_DIR="$T/lora1" CACHE_DIR="$T/cache" "$@" "$HERE/serve.sh" > "$T/out" 2>&1
}
has() { grep -qxF -- "$1" "$T/cmd" 2>/dev/null; }             # one argument, exactly
after() { grep -A1 -xF -- "$1" "$T/cmd" 2>/dev/null | sed -n 2p; }  # the argument after $1

run; rc=$?
[ "$rc" = 0 ] && [ "$(after --served-model-name)" = muse-glimmer ] && has --enable-lora && [ "$(after --max-lora-rank)" = 1 ] &&
  [ "$(after --max-loras)" = 1 ] && [ "$(after --lora-modules)" = "muse-glimmer-uncensored=$T/lora1" ]
check "default: base muse-glimmer, LoRA muse-glimmer-uncensored, rank cap 1, one slot" $?
spec="$(after --speculative-config)"
[ "$spec" = "{\"method\":\"dflash\",\"model\":\"$D\",\"num_speculative_tokens\":15,\"num_speculative_tokens_per_batch_size\":[[1,3,15],[4,15,7],[16,31,3],[32,64,2]]}" ]
check "default: DFlash-2, 15 drafts, the batch-size schedule" $?
[ "$(after --kernel-config)" = '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming"}}' ] && [ "$(after --tool-call-parser)" = muse_glimmer ] &&
  [ "$(after --reasoning-parser)" = muse_glimmer ] && [ "$(after --gpu-memory-utilization)" = 0.7 ] && [ "$(after --generation-config)" = auto ]
check "default: Humming W4A16, the muse_glimmer parsers, GMU 0.7, generation config" $?
has "$M:$M:ro" && has "$D:$D:ro" && has "$T/lora1:$T/lora1:ro" && has --rm && has HF_HUB_OFFLINE=1 && [ "$(after --entrypoint)" = vllm ]
check "default: model, drafter and adapter mounted read-only, in the foreground" $?

run LORA_AS_MAIN=1
[ "$(after --served-model-name)" = muse-glimmer-base ] && [ "$(after --lora-modules)" = "muse-glimmer=$T/lora1" ]
check "LORA_AS_MAIN=1: the LoRA answers to muse-glimmer, the base to muse-glimmer-base" $?

run LORAS=none
[ -f "$T/cmd" ] && ! has --enable-lora && ! has --lora-modules; check "LORAS=none: no LoRA flags" $?

run LORAS="a=$T/lora1,b=$T/lora16"
[ "$(after --max-lora-rank)" = 16 ] && [ "$(after --max-loras)" = 2 ] && has "b=$T/lora16"
check "two adapters: rank cap 16, two slots" $?

run LORAS="x=$T/lora12"; [ "$(after --max-lora-rank)" = 16 ]; check "rank 12 rounded up to 16" $?

run LORA_RUNTIME=1 MAX_LORAS=4 LORA_LIBRARY="$T/lora16"
has VLLM_ALLOW_RUNTIME_LORA_UPDATING=True && [ "$(after --max-lora-rank)" = 32 ] && [ "$(after --max-loras)" = 4 ] && has "$T/lora16:$T/lora16:ro"
check "LORA_RUNTIME=1: runtime loading, rank cap 32, the library mounted" $?

run KV_DTYPE=fp8; [ "$(after --kv-cache-dtype)" = fp8 ] && [ "$(after --kv-cache-dtype-skip-layers)" = sliding_window ]
check "KV_DTYPE=fp8: FP8 for the global layers only" $?

run DRAFT=off; [ -f "$T/cmd" ] && ! has --speculative-config && ! has "$D:$D:ro"; check "DRAFT=off: no drafter" $?

run SPEC_SCHEDULE=; [ "$(after --speculative-config)" = "{\"method\":\"dflash\",\"model\":\"$D\",\"num_speculative_tokens\":15}" ]
check "SPEC_SCHEDULE=: a fixed draft count" $?

run DRAFTER=diffbot
[ "$(after --speculative-config)" = "{\"method\":\"dflash\",\"model\":\"$D\",\"num_speculative_tokens\":23,\"num_speculative_tokens_per_batch_size\":[[1,1,23],[2,3,15],[4,15,7],[16,31,3],[32,64,2]]}" ] &&
  grep -q "drafter dflash diffbot (23" "$T/out"
check "DRAFTER=diffbot: 23 drafts for one request, then the usual steps down" $?
run DRAFTER=diffbot DRAFT_DIR= DIFFBOT_DIR="$T/diffbot"; rc=$?
[ "$rc" = 1 ] && grep -q "no drafter at $T/diffbot/drafter: .*fetch.sh diffbot" "$T/out"
check "DRAFTER=diffbot without its drafter: points to fetch.sh diffbot" $?
mkdir -p "$T/diffbot/drafter"; echo '{}' > "$T/diffbot/drafter/config.json"
run DRAFTER=diffbot DRAFT_DIR= DIFFBOT_DIR="$T/diffbot"
[[ "$(after --speculative-config)" == *"\"model\":\"$T/diffbot/drafter\""* ]] && has "$T/diffbot/drafter:$T/diffbot/drafter:ro"
check "DRAFTER=diffbot: its drafter/ folder, mounted read-only" $?

run DRAFT_SAMPLE=probabilistic:0.65 SPEC_SCHEDULE=
[ "$(after --speculative-config)" = "{\"method\":\"dflash\",\"model\":\"$D\",\"num_speculative_tokens\":15,\"draft_sample_method\":\"probabilistic\",\"draft_temperature_scale\":0.65}" ]
check "DRAFT_SAMPLE=probabilistic:0.65: sampled drafts, scaled temperature" $?

run DRAFT_SAMPLE=probabilistic:x; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/cmd" ]; check "DRAFT_SAMPLE with a bad scale refused" $?

run; [ "$(after --default-chat-template-kwargs)" = '{"current_date":""}' ] && run TEMPLATE_DATE=1 && [ -f "$T/cmd" ] && ! has --default-chat-template-kwargs
check "TEMPLATE_DATE: no server date in the prompt by default, 1 keeps it" $?
run NO_VIDEO=1 ATTN_BACKEND=TRITON_ATTN
[ "$(after --limit-mm-per-prompt)" = '{"video":0}' ] && [ "$(after --attention-backend)" = TRITON_ATTN ]
check "NO_VIDEO=1, ATTN_BACKEND: no video, the backend" $?

run HUMMING=all; [ "$(after --kernel-config)" = '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}' ]
check "HUMMING=all: W4A4 too" $?

run DETACH=1; has -d && [ "$(after --restart)" = unless-stopped ] && ! has --rm; check "DETACH=1: in the background, restarted" $?

run MAX_BATCHED=512; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/cmd" ] && grep -q "MAX_SEQS x (SPEC_K + 1)" "$T/out"
check "a batch too small for LoRA with drafts refused" $?

run LORAS="u=$T/nowhere"; rc=$?; [ "$rc" = 1 ] && [ ! -f "$T/cmd" ] && grep -q "not a PEFT adapter" "$T/out"
check "a missing adapter refused" $?

run LORA_DIR="$T/nowhere"; rc=$?; [ "$rc" = 1 ] && grep -q "fetch.sh lora" "$T/out"
check "the default adapter missing: points to fetch.sh lora" $?

run LORAS="bad name=$T/lora1"; rc=$?; [ "$rc" = 2 ] && [ ! -f "$T/cmd" ]; check "a bad adapter name refused" $?

run LORAS="muse-glimmer=$T/lora1"; rc=$?; [ "$rc" = 2 ] && grep -q "base model's name" "$T/out"
check "an adapter named like the base refused" $?

run MIN_FREE_GIB=100000; rc=$?; [ "$rc" = 1 ] && [ ! -f "$T/cmd" ] && grep -q "GiB available" "$T/out"
check "too little free memory refused" $?

if [ "$fails" = 0 ]; then echo "test-lane: all ok"; else echo "test-lane: $fails failed"; exit 1; fi
