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
63.97 GiB in total. A plain 24/24 split puts the output head on the second card
and is tight; `--layer-shares 25,23` gives card 0 layers 0-24 plus the
embedding (about 30.35 GiB) and card 1 layers 25-47 plus the head (about
30.06 GiB). With `--dtype int8` and `--ubatch 512`, after the activation arena
and kernel scratch about 0.6 to 1.0 GiB per card remain for KV and recurrent
state, which is enough for 8K-16K tokens. Without `--layer-shares` the fit
prefers 24/24 and is very tight on card 1, so the launcher pins 25/23.

The model's quant types are all in the gfx906 kernel table: F32, Q8_0, Q6_K,
Q5_0, IQ4_NL, IQ4_XS, IQ3_XXS, IQ2_S, Q2_0 and BF16. Every routed layer has the
same type for `ffn_gate_exps` and `ffn_up_exps`, so the `mixed_experts` op is
not requested; the down-projection type differs per layer and is handled by
the normal routed kernels.

A tensor group (`--tensor-width 2`) is not the default: it replicates about
1 GB of hyper-connection, router, QSA-indexer and PLE weights on each card and
adds tensor-group scratch, which is expected to exceed the free VRAM on 32 GB
cards. The layer split is the configuration that fits.

If even the layer split does not fit (for example with a larger KV budget),
set `N_CPU_MOE=1` or `2` to keep the first one or two layers' experts in host
RAM (the host has 115 GB). Expert offload and `--tensor-width 2` cannot be
combined.

## Build

The build container only needs the ROCm 10.1 SDK and a C++ compiler; no GPU is
used during the build.

```sh
contrib/gfx906-qwen38-iq4-xs/build-in-container.sh \
  /home/ai/llmx/src /home/ai/llmx/build-gfx906 audio906/rocm-gfx906:10.1-build
```

This builds `LLMX_HAS_BACKEND_ROCM=ON` with `LLMX_ROCM_ARCHS=gfx906`,
`BUILD_TESTING=OFF`, using `/opt/rocm/lib/llvm/bin/clang++`.

## Run

The model is expected at:

```text
/opt/docker/strata50/models/qwen3.8-flash-next/UD-IQ4_XS/
  Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf
  Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf
```

`run-llmx.sh` stops the `strata-gfx906` container while llmx runs (it holds
both 32 GB cards), waits for their VRAM to be released, runs llmx in the ROCm
container with `HIP_VISIBLE_DEVICES=1,3`, and restarts Strata on exit.

```sh
# One completion
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh generate \
  "The capital of France is" --temp 0 -n 32 --verbose

# Kernel/model benchmark
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh bench -p 512 -n 128

# OpenAI-compatible server on port 8090
contrib/gfx906-qwen38-iq4-xs/run-llmx.sh serve
```

The common flags are:

```text
--device rocm:0,rocm:1 --layer-shares 25,23 --tensor-width 1
--dtype int8 --ubatch 512 --n-cpu-moe 0
--lookup-storage file --load-mode auto
```

`generate` and `bench` pass `--kv-tokens 8192` by default. `serve` lets the fit
size the KV pool from free VRAM, caps a request at `--ctx-size 16384`, serves
one sequence at a time (`--max-seqs 1`) and keeps no extra state checkpoints so
the recurrent state stays small. Override `KV_TOKENS`, `CTX_SIZE`, `UBATCH`,
`LAYER_SHARES`, `N_CPU_MOE`, `DTYPE` or `PORT` through the environment.

## Files

- `run-llmx.sh`: stop Strata, run `llmx` on the two 32 GB cards, restart Strata.
- `build-in-container.sh`: build the gfx906 ROCm binary in a container.
