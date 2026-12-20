# Qwen3.8-Flash-Next UD-IQ4_XS on two 32 GB gfx906 cards

This is the deployment recipe for running `unsloth/Qwen3.8-Flash-Next-GGUF`
`UD-IQ4_XS` with llmx on the two 32 GB MI60/MI50 cards of host `ai`
(ROCm/HIP devices 1 and 3, PCI `06:00.0` and `46:00.0`). The host's two 16 GB
cards are not used.

## Why this fits

The four UD-IQ4_XS shards are 93.66 GB:

| Part | Size |
| --- | ---: |
| 48 layers (experts + attention, norms, hyper-connections) | 63.99 GB |
| embedding, output head, output hyper-connection | 0.87 GB |
| PLE lookup table `per_layer_token_embd.weight` (IQ4_NL, 320M rows) | 28.80 GB |

The PLE table is kept in its file with `--lookup-storage file`, so only
64.86 GB (60.4 GiB) of weights have to live in VRAM. The two cards provide
63.97 GiB in total.

The default `layer` profile is a layer split pinned with `--layer-shares
25,23`: card 0 gets layers 0-24 plus the embedding (about 30.67 GiB estimated
with allocation rounding), card 1 gets layers 25-47 plus the output head
(about 30.34 GiB). With `--dtype int8`, `--ubatch 512` and a 30720-token KV
budget, the fit uses about 0.54 GiB cache and 0.55 GiB activations/scratch per
card and fits. Without `--layer-shares` the fit prefers 24/24 and is very
tight on card 1, so the launcher pins 25/23.

The model's quant types are all in the gfx906 kernel table: F32, Q8_0, Q6_K,
Q5_0, IQ4_NL, IQ4_XS, IQ3_XXS, IQ2_S, Q2_0 and BF16. Every routed layer has the
same type for `ffn_gate_exps` and `ffn_up_exps`, so the `mixed_experts` op is
not requested; the down-projection type differs per layer and is handled by
the normal routed kernels.

The optional `tp2` profile is a single tensor group of both cards
(`--tensor-width 2`). It fits only with a small prompt batch: with
`--ubatch 32` and int8 it leaves room for 4096 KV tokens; `--ubatch 128` fits
but leaves about 1500 KV tokens, and `--ubatch 256` or a larger KV budget does
not fit. Expert offload (`--n-cpu-moe`) is refused with a tensor width by
upstream llmx.

## Build

The build container only needs the ROCm 10.1 SDK and a C++ compiler; no GPU is
used during the build.

```sh
contrib/gfx906-qwen38-iq4-xs/build-in-container.sh \
  /home/ai/llmx/src /home/ai/llmx/build-gfx906 audio906/rocm-gfx906:10.1-build
```

This builds `LLMX_HAS_BACKEND_ROCM=ON` with `LLMX_ROCM_ARCHS=gfx906`,
`BUILD_TESTING=OFF`, using `/opt/rocm/lib/llvm/bin/clang++`. To build the
self-contained Docker runtime image `llmx-gfx906:local` that the launcher runs
(ROCm 10.2 runtime plus the binary, no host bind-mount of the binary), use:

```sh
contrib/gfx906-image/build-image.sh
```

## Run

The model is expected at:

```text
/opt/docker/strata50/models/qwen3.8-flash-next/UD-IQ4_XS/
  Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf
```

`run-llmx.sh` checks the shard sizes, stops the `strata-gfx906` container while
llmx runs (it holds both 32 GB cards), waits for their VRAM to be released,
runs the `llmx-gfx906:local` Docker image with `HIP_VISIBLE_DEVICES=1,3` and
the model directory mounted read-only, publishes the serve port, and restarts
Strata on exit.

```sh
# Layer split, long context (default)
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh generate \
  "The capital of France is" --temp 0 -n 32 --verbose

# Kernel/model benchmark
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh bench -p 512 -n 128

# OpenAI-compatible server on port 8090 (context 30720)
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh serve

# Tensor-group speed profile, 4096-token context
PROFILE=tp2 contrib/gfx906-qwen38-iq4-xs/run-llmx.sh serve
```

The common flags of the default `layer` profile are:

```text
--device rocm:0,rocm:1 --layer-shares 25,23 --tensor-width 1
--dtype int8 --ubatch 512 --n-cpu-moe 0
--lookup-storage file --load-mode auto
```

`generate` and `bench` pass `--kv-tokens 30720` by default; `serve` lets the
fit size the KV pool (30720 tokens observed) and caps a request at
`--ctx-size 30720`, serves one sequence at a time (`--max-seqs 1`) and keeps no
extra state checkpoints. The `tp2` profile uses `--tensor-width 2`,
`--ubatch 32`, `--kv-tokens 4096` and `--ctx-size 4096` by default.

Override `PROFILE`, `KV_TOKENS`, `CTX_SIZE`, `UBATCH`, `LAYER_SHARES`,
`N_CPU_MOE`, `DTYPE`, `PORT` or `HOST_CACHE` through the environment. Extra
flags after the command go to llmx unchanged; do not pass `--port` again, use
`PORT=...` instead.

## Measured on host `ai`

Both 32 GB cards, ROCm 10.1 gfx906 build, model on local disk, `--dtype int8`,
`--lookup-storage file`, `--load-mode auto`, Strata stopped. Greedy decode.

| Profile / settings | Prompt tok/s | Decode tok/s | Context |
| --- | ---: | ---: | ---: |
| `layer`, ubatch 512, KV 30720, pp512/tg128, 3 runs | 958.5 +- 14.8 | 49.29 +- 0.12 | 30720 |
| `layer`, ubatch 512, KV 16384, pp4096/tg64 | 1280.9 | 47.87 | 16384 |
| `layer`, ubatch 512, KV 16384, pp8192/tg32 | 1333.8 | 48.88 | 16384 |
| `layer`, ubatch 768, KV 16384, pp4096/tg64 | 1330.4 | 48.15 | 16384 |
| `layer`, ubatch 1024, KV 8192, pp1024/tg64 | 1151.3 | 50.06 | 8192 |
| `tp2`, ubatch 32, KV 4096, pp512/tg128 | 346.0 | 67.42 | 4096 |
| `tp2`, ubatch 128, KV 1024, pp64/tg16 | 568.7 | 73.0 | 1472 (serve auto) |
| `layer`, `--dtype f16`, pp512/tg128 | 660.3 | 41.86 | 16384 |

`serve` on the `layer` profile reported `kv_tokens: 30720`,
`request_tokens: 30720`, answered a no-thinking chat request with `Paris`, and
its completions matched `generate` (49.3 tok/s decode on the short test).
`serve` on `tp2` reported 4096 KV/request tokens and decoded at 67.7 tok/s.

MTP with the shared `Q4_K_M` head was tried with two CPU expert layers
(`--n-cpu-moe 2 --layer-shares 27,21`): it fits and produces the same greedy
text, but the CPU layers cost more than drafting returns on natural text
(41.1 tok/s on a short prompt against 49.5 without MTP). It is not the default.
TP2 does not leave room for the MTP head.

## Files

- `run-llmx.sh`: stop Strata, run `llmx` on the two 32 GB cards, restart Strata.
- `build-in-container.sh`: build the gfx906 ROCm binary in a container.
