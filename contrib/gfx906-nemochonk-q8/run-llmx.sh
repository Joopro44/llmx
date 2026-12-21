#!/usr/bin/env bash
# Run llmx on the two 32 GB gfx906 cards of host `ai` with
# unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF UD-Q8_K_XL or UD-Q4_K_XL, its
# Q8_0 MTP sidecar and the Pixtral mmproj on the CPU.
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
#   MODEL_HOST_DIR    host directory holding the Q8_K_XL / Q4_K_XL shards (default /opt/models/NemoChonk-Nano-95B-A7B-Preview-GGUF)
#   MODEL_FILE        target shard 1 name (default UD-Q4_K_XL; set UD-Q8_K_XL for the larger target)
#   MODEL_REL_DIR     optional subdirectory of the shards (default empty: files sit directly in MODEL_HOST_DIR)
#   MTP_FILE          MTP sidecar name inside MODEL_HOST_DIR ("off": none (default), "auto": auto-detect)
#   MMPROJ_FILE       mmproj name inside MODEL_HOST_DIR (empty: auto-detect, "off": none)
#   MMPROJ_DEVICE     auto or cpu (default cpu)
#   LLMX_IMAGE        runtime image with the fork binary (default llmx-gfx906:local)
#   STRATA_CONTAINER  container to stop while llmx runs
#   LAYER_SHARES      layers per card (default 21,19 with MTP, 20,20 without)
#   DTYPE             default int8
#   KV_TOKENS         generate/bench default 32768; serve override of SERVE_KV_TOKENS
#   SERVE_KV_TOKENS   serve KV pool (default 4194304 = 8 chats x 512k)
#   UBATCH            default 512
#   N_CPU_MOE        default 0; set 1.. to move the first N layers' experts to RAM
#   TENSOR_WIDTH     default 2 (one tensor group over both cards); 1 uses layer split
#   KV_HOST          default 1; keeps the active KV cache in pinned host memory (--kv-host)
#   KV_TYPE          default int8; set f16, f32 or native for both --cache-type-k and --cache-type-v
#   PORT             default 8090 (serve)
#   CTX_SIZE         serve default 524288 (512k per chat)
#   MAX_SEQS         serve requests served at once (default 8)
#   STATE_CHECKPOINTS serve recurrent-state checkpoints (default 32)
#   PASSES           serve batches in flight (default: fit)
#   IMAGE_MAX_TOKENS optional --image-max-tokens for the CPU vision encoder

set -euo pipefail

MODEL_HOST_DIR="${MODEL_HOST_DIR:-/opt/models/NemoChonk-Nano-95B-A7B-Preview-GGUF}"
MODEL_REL_DIR="${MODEL_REL_DIR:-}"
MODEL_FILE="${MODEL_FILE:-NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
MTP_FILE="${MTP_FILE:-off}"
MMPROJ_FILE="${MMPROJ_FILE:-}"
MMPROJ_DEVICE="${MMPROJ_DEVICE:-cpu}"

LLMX_IMAGE="${LLMX_IMAGE:-llmx-gfx906:local}"
STRATA_CONTAINER="${STRATA_CONTAINER:-strata-gfx906}"
GPU_HIP_IDS="${GPU_HIP_IDS:-1,3}"

DTYPE="${DTYPE:-int8}"
KV_TOKENS="${KV_TOKENS:-}"
KV_DEFAULT="${KV_DEFAULT:-32768}"
SERVE_KV_TOKENS="${SERVE_KV_TOKENS:-4194304}"
UBATCH="${UBATCH:-512}"
N_CPU_MOE="${N_CPU_MOE:-0}"
TENSOR_WIDTH="${TENSOR_WIDTH:-2}"
KV_HOST="${KV_HOST:-1}"
KV_TYPE="${KV_TYPE:-int8}"
LOAD_MODE="${LOAD_MODE:-auto}"
PORT="${PORT:-8090}"
CTX_SIZE="${CTX_SIZE:-524288}"
HOST_CACHE="${HOST_CACHE:-16g}"
MAX_SEQS="${MAX_SEQS:-8}"
STATE_CHECKPOINTS="${STATE_CHECKPOINTS:-32}"
PASSES="${PASSES:-}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-}"

die() { echo "run-llmx: $*" >&2; exit 1; }

docker image inspect "$LLMX_IMAGE" >/dev/null 2>&1 || die "missing image $LLMX_IMAGE (build it with contrib/gfx906-image/build-image.sh)"
[[ -d "$MODEL_HOST_DIR" ]] || die "missing model directory $MODEL_HOST_DIR"

check_size() {
  local path="$1" want="$2" what="$3"
  [[ -f "$path" ]] || die "missing $what $path"
  local have
  have=$(stat -c %s "$path")
  [[ "$have" == "$want" ]] || die "$what has $have bytes, expected $want: download not finished?"
}

HOST_SUB="${MODEL_REL_DIR:+${MODEL_REL_DIR}/}"
TARGET="${MODEL_HOST_DIR}/${HOST_SUB}${MODEL_FILE}"
SHARD2="${MODEL_HOST_DIR}/${HOST_SUB}${MODEL_FILE/-00001-of-00002/-00002-of-00002}"
case "$MODEL_FILE" in
  *UD-Q8_K_XL*) SHARD1_BYTES=49963182176; SHARD2_BYTES=8061577568 ;;
  *UD-Q4_K_XL*) SHARD1_BYTES=49524185280; SHARD2_BYTES=3858659584 ;;
  *) die "MODEL_FILE=$MODEL_FILE: expected an UD-Q8_K_XL or UD-Q4_K_XL two-shard target" ;;
esac
check_size "$TARGET" "$SHARD1_BYTES" "target shard 1"
check_size "$SHARD2" "$SHARD2_BYTES" "target shard 2"
MODEL_IN_CONTAINER="/models/${HOST_SUB}${MODEL_FILE}"

MTP_PATH=""
if [[ "$MTP_FILE" == "off" ]]; then
  :
elif [[ "$MTP_FILE" == "auto" ]]; then
  if [[ -f "${MODEL_HOST_DIR}/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" ]]; then
    check_size "${MODEL_HOST_DIR}/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" 3530492736 "MTP sidecar"
    MTP_PATH="/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
  fi
elif [[ -n "$MTP_FILE" ]]; then
  check_size "${MODEL_HOST_DIR}/${MTP_FILE}" 3530492736 "MTP sidecar"
  MTP_PATH="/models/${MTP_FILE}"
fi
# With the MTP block on card 1, 21/19 balances the two cards and more than triples the fitted KV pool.
if [[ -z "${LAYER_SHARES:-}" ]]; then
  if [[ -n "$MTP_PATH" ]]; then LAYER_SHARES="21,19"; else LAYER_SHARES="20,20"; fi
fi

MMPROJ_PATH=""
if [[ "$MMPROJ_FILE" == "off" ]]; then
  :
elif [[ -n "$MMPROJ_FILE" ]]; then
  MMPROJ_PATH="/models/${MMPROJ_FILE}"
elif [[ -f "${MODEL_HOST_DIR}/mmproj-BF16.gguf" ]]; then
  check_size "${MODEL_HOST_DIR}/mmproj-BF16.gguf" 3375479264 "mmproj BF16"
  MMPROJ_PATH="/models/mmproj-BF16.gguf"
elif [[ -f "${MODEL_HOST_DIR}/mmproj-F16.gguf" ]]; then
  check_size "${MODEL_HOST_DIR}/mmproj-F16.gguf" 3339516384 "mmproj F16"
  MMPROJ_PATH="/models/mmproj-F16.gguf"
fi

if (( N_CPU_MOE > 0 && TENSOR_WIDTH > 1 )); then
  die "N_CPU_MOE=$N_CPU_MOE cannot be combined with TENSOR_WIDTH=$TENSOR_WIDTH"
fi
case "$MMPROJ_DEVICE" in
  auto|cpu) ;;
  *) die "MMPROJ_DEVICE=$MMPROJ_DEVICE: expected auto or cpu" ;;
esac

COMMON=(
  --device rocm:0,rocm:1
  --tensor-width "$TENSOR_WIDTH"
  --dtype "$DTYPE"
  --ubatch "$UBATCH"
  --n-cpu-moe "$N_CPU_MOE"
  --load-mode "$LOAD_MODE"
)
if [[ "$KV_HOST" == 1 ]]; then
  COMMON+=(--kv-host)
fi
if [[ -n "$KV_TYPE" ]]; then
  COMMON+=(--cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE")
fi
if (( TENSOR_WIDTH == 1 )); then
  COMMON+=(--layer-shares "$LAYER_SHARES")
fi
if [[ -n "$MTP_PATH" ]]; then
  COMMON+=(--drafter "$MTP_PATH")
fi
MMPROJ_ARGS=()
if [[ -n "$MMPROJ_PATH" ]]; then
  MMPROJ_ARGS=(--mmproj "$MMPROJ_PATH" --mmproj-device "$MMPROJ_DEVICE")
  if [[ -n "$IMAGE_MAX_TOKENS" ]]; then
    MMPROJ_ARGS+=(--image-max-tokens "$IMAGE_MAX_TOKENS")
  fi
fi
args_have_image() {
  local a
  for a in "$@"; do
    case "$a" in --image|-im) return 0 ;; esac
  done
  return 1
}

# Stop Strata only when it is running, and always bring it back on exit.
STRATA_WAS_RUNNING=0
LLMX_CONTAINER="llmx-gfx906-$$"
CHILD_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$CHILD_PID" ]]; then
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
  docker run --rm --name "$LLMX_CONTAINER" \
    --device /dev/kfd --device /dev/dri \
    -p "${PORT}:${PORT}" \
    -e "HIP_VISIBLE_DEVICES=${GPU_HIP_IDS}" \
    -v "${MODEL_HOST_DIR}:/models:ro" \
    "$LLMX_IMAGE" "$@" &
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
    extra=()
    if [[ -n "$MMPROJ_PATH" ]] && { [[ "${WITH_MMPROJ:-0}" == 1 ]] || args_have_image "$@"; }; then
      extra=("${MMPROJ_ARGS[@]}")
    fi
    run_llmx generate "$MODEL_IN_CONTAINER" "$prompt" \
      "${COMMON[@]}" "${extra[@]}" --kv-tokens "${KV_TOKENS:-$KV_DEFAULT}" "$@"
    ;;
  bench)
    run_llmx bench --model "$MODEL_IN_CONTAINER" \
      "${COMMON[@]}" --kv-tokens "${KV_TOKENS:-$KV_DEFAULT}" "$@"
    ;;
  serve)
    serve_kv="${KV_TOKENS:-$SERVE_KV_TOKENS}"
    extra=()
    if [[ -n "$PASSES" ]]; then extra=(--passes "$PASSES"); fi
    run_llmx serve "$MODEL_IN_CONTAINER" \
      "${COMMON[@]}" "${MMPROJ_ARGS[@]}" --kv-tokens "$serve_kv" "${extra[@]}" \
      --host 0.0.0.0 --port "$PORT" --no-auth \
      --ctx-size "$CTX_SIZE" --max-seqs "$MAX_SEQS" --state-checkpoints "$STATE_CHECKPOINTS" \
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
