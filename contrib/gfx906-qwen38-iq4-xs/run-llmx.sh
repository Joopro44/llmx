#!/usr/bin/env bash
# Run llmx on the two 32 GB gfx906 cards of host `ai` with
# unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS.
#
# The two 32 GB cards are HIP devices 1 and 3 (rocm-smi GPU[1], GPU[3]).
# The running Strata container uses them; this wrapper stops it while llmx
# runs and starts it again when llmx exits.
#
# Usage:
#   run-llmx.sh generate "<prompt>" [extra llmx flags...]
#   run-llmx.sh bench [extra llmx flags...]
#   run-llmx.sh serve [extra llmx flags...]
#   run-llmx.sh raw <llmx command and arguments...>
#
# Environment overrides:
#   MODEL_HOST_DIR   host directory holding the four GGUF shards
#   MODEL_FILE       first shard name inside MODEL_HOST_DIR
#   LLMX_BIN         host path to the gfx906 llmx binary
#   LLMX_IMAGE       runtime image (ROCm 10.1 gfx906)
#   STRATA_CONTAINER container to stop while llmx runs
#   PROFILE          layer (default) or tp2 (short-context speed profile)
#   LAYER_SHARES     layers per card (default 25,23: card 0 gets the embedding,
#                    card 1 the output head; this balances bytes)
#   DTYPE            default int8
#   KV_TOKENS        generate/bench default 30720 (layer) or 4096 (tp2);
#                    serve auto-fits unless set
#   UBATCH           default 512 (layer) or 32 (tp2)
#   N_CPU_MOE        default 0; set 1.. to move the first N layers' experts to RAM
#   TENSOR_WIDTH     default 1 (layer) or 2 (tp2); refused with N_CPU_MOE > 0
#   PORT             default 8090 (serve)
#   CTX_SIZE         serve default 30720 (layer) or 4096 (tp2)

set -euo pipefail

MODEL_HOST_DIR="${MODEL_HOST_DIR:-/opt/docker/strata50/models}"
MODEL_REL_DIR="${MODEL_REL_DIR:-qwen3.8-flash-next/UD-IQ4_XS}"
MODEL_FILE="${MODEL_FILE:-Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf}"
MODEL_IN_CONTAINER="/models/${MODEL_REL_DIR}/${MODEL_FILE}"
MODEL_HOST_PATH="${MODEL_HOST_DIR}/${MODEL_REL_DIR}/${MODEL_FILE}"

LLMX_BIN="${LLMX_BIN:-/home/ai/llmx/build-gfx906/llmx}"
LLMX_IMAGE="${LLMX_IMAGE:-audio906/rocm-gfx906:10.1-build}"
STRATA_CONTAINER="${STRATA_CONTAINER:-strata-gfx906}"
GPU_HIP_IDS="${GPU_HIP_IDS:-1,3}"

PROFILE="${PROFILE:-layer}"
DTYPE="${DTYPE:-int8}"
KV_TOKENS="${KV_TOKENS:-}"
N_CPU_MOE="${N_CPU_MOE:-0}"
LOAD_MODE="${LOAD_MODE:-auto}"
LOOKUP_STORAGE="${LOOKUP_STORAGE:-file}"
PORT="${PORT:-8090}"
HOST_CACHE="${HOST_CACHE:-8g}"

die() { echo "run-llmx: $*" >&2; exit 1; }

case "$PROFILE" in
  layer)
    TENSOR_WIDTH="${TENSOR_WIDTH:-1}"
    ;;
  tp2)
    TENSOR_WIDTH="${TENSOR_WIDTH:-2}"
    ;;
  *)
    die "unknown PROFILE=$PROFILE (use layer or tp2)"
    ;;
esac
if (( TENSOR_WIDTH > 1 )); then
  UBATCH="${UBATCH:-32}"
  KV_DEFAULT="${KV_DEFAULT:-4096}"
  CTX_SIZE="${CTX_SIZE:-4096}"
else
  LAYER_SHARES="${LAYER_SHARES:-25,23}"
  UBATCH="${UBATCH:-512}"
  KV_DEFAULT="${KV_DEFAULT:-30720}"
  CTX_SIZE="${CTX_SIZE:-30720}"
fi

[[ -f "$LLMX_BIN" ]] || die "missing $LLMX_BIN (build it with build-in-container.sh)"
[[ -f "$MODEL_HOST_PATH" ]] || die "missing $MODEL_HOST_PATH (download/reassembly not finished?)"
check_shard() {
  local suffix="$1" want="$2"
  local f="${MODEL_HOST_DIR}/${MODEL_REL_DIR}/Qwen3.8-Flash-Next-UD-IQ4_XS-${suffix}-of-00004.gguf"
  [[ -f "$f" ]] || die "missing shard $f"
  local have
  have=$(stat -c %s "$f")
  [[ "$have" == "$want" ]] || die "shard $suffix has $have bytes, expected $want: download/reassembly not finished?"
}
check_shard 00001 10946618
check_shard 00002 49604491008
check_shard 00003 15256783680
check_shard 00004 28800138432
if (( N_CPU_MOE > 0 && TENSOR_WIDTH > 1 )); then
  die "N_CPU_MOE=$N_CPU_MOE cannot be combined with TENSOR_WIDTH=$TENSOR_WIDTH"
fi

COMMON=(
  --device rocm:0,rocm:1
  --tensor-width "$TENSOR_WIDTH"
  --dtype "$DTYPE"
  --ubatch "$UBATCH"
  --n-cpu-moe "$N_CPU_MOE"
  --lookup-storage "$LOOKUP_STORAGE"
  --load-mode "$LOAD_MODE"
)
# One share per tensor group; only the layer split (width 1) takes per-card shares.
if (( TENSOR_WIDTH == 1 )); then
  COMMON+=(--layer-shares "$LAYER_SHARES")
fi

# Stop Strata only when it is running, and always bring it back on exit.
STRATA_WAS_RUNNING=0
LLMX_CONTAINER="llmx-gfx906-$$"
CHILD_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$CHILD_PID" ]]; then
    # Kill the container itself; killing only the docker client can leave it running.
    docker kill "$LLMX_CONTAINER" >/dev/null 2>&1 || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=""
  fi
  if (( STRATA_WAS_RUNNING )); then
    echo "run-llmx: restarting $STRATA_CONTAINER" >&2
    STRATA_WAS_RUNNING=0
    docker start "$STRATA_CONTAINER" >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

if docker ps --format '{{.Names}}' | grep -qx "$STRATA_CONTAINER"; then
  STRATA_WAS_RUNNING=1
  echo "run-llmx: stopping $STRATA_CONTAINER to free the two 32 GB cards" >&2
  docker stop "$STRATA_CONTAINER" >/dev/null
  # Wait until GPU 1 and GPU 3 have released their VRAM (Strata held ~33 GB each).
  freed=0
  for _ in $(seq 1 30); do
    used=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '
      /GPU\[1\].*VRAM Total Used Memory/ {gsub(/[^0-9]/,"",$NF); g1=$NF}
      /GPU\[3\].*VRAM Total Used Memory/ {gsub(/[^0-9]/,"",$NF); g3=$NF}
      END {print (g1+0) " " (g3+0)}')
    read -r u1 u3 <<<"$used"
    if (( u1 < 1000000000 && u3 < 1000000000 )); then freed=1; break; fi
    sleep 1
  done
  if (( ! freed )); then
    die "GPU 1/3 VRAM was not released within 30 s after stopping $STRATA_CONTAINER (used: ${u1:-?} / ${u3:-?} bytes)"
  fi
fi

run_llmx() {
  # -p publishes serve's port on the host; harmless for the batch commands.
  docker run --rm --name "$LLMX_CONTAINER" \
    --device /dev/kfd --device /dev/dri \
    -p "${PORT}:${PORT}" \
    -e "HIP_VISIBLE_DEVICES=${GPU_HIP_IDS}" \
    -v "${MODEL_HOST_DIR}:/models:ro" \
    -v "${LLMX_BIN}:/llmx/llmx:ro" \
    "$LLMX_IMAGE" /llmx/llmx "$@" &
  CHILD_PID=$!
  local rc=0
  wait "$CHILD_PID" || rc=$?
  CHILD_PID=""
  return "$rc"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  generate)
    [[ $# -ge 1 ]] || die 'usage: run-llmx.sh generate "<prompt>" [extra flags...]'
    prompt="$1"; shift
    run_llmx generate "$MODEL_IN_CONTAINER" "$prompt" \
      "${COMMON[@]}" --kv-tokens "${KV_TOKENS:-$KV_DEFAULT}" "$@"
    ;;
  bench)
    run_llmx bench --model "$MODEL_IN_CONTAINER" \
      "${COMMON[@]}" --kv-tokens "${KV_TOKENS:-$KV_DEFAULT}" "$@"
    ;;
  serve)
    kv=()
    if [[ -n "$KV_TOKENS" ]]; then
      kv=(--kv-tokens "$KV_TOKENS")
    fi
    run_llmx serve "$MODEL_IN_CONTAINER" \
      "${COMMON[@]}" "${kv[@]}" \
      --host 0.0.0.0 --port "$PORT" --no-auth \
      --ctx-size "$CTX_SIZE" --max-seqs 1 --state-checkpoints 0 \
      --host-cache-bytes "$HOST_CACHE" "$@"
    ;;
  raw)
    [[ $# -ge 1 ]] || die 'usage: run-llmx.sh raw <llmx args...>'
    run_llmx "$@"
    ;;
  *)
    die "usage: run-llmx.sh {generate|bench|serve|raw} ..."
    ;;
esac
