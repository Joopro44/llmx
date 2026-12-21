# NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL on two 32 GB gfx906 cards

Deployment recipe for running `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
with the default `UD-Q4_K_XL` target and Pixtral `mmproj` on the two 32 GB
MI60/MI50 cards of host `ai` (ROCm/HIP devices 1 and 3). `UD-Q8_K_XL` is still
supported with `MODEL_FILE`; the Q8_0 MTP sidecar is optional and off by
default (`MTP_FILE=auto` or a filename enables it). The default server uses
tensor parallel over both cards, int8 KV in pinned host memory, 512k context
per chat, 8 parallel requests, and the Pixtral vision tower on the CPU with
`--mmproj-device cpu`, so vision takes no VRAM from the text model.

## Files and sizes

Downloaded directly under `/opt/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/`
(the wget list saves each file under its basename; set `MODEL_REL_DIR` if they
sit in a subdirectory):

| File | Bytes | Notes |
| --- | ---: | --- |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` | 49,524,185,280 | **default** target: Q8_0 trunk + MXFP4 experts |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` | 3,858,659,584 | remainder |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` | 49,963,182,176 | optional larger target: BF16 trunk + MXFP4 experts |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf` | 8,061,577,568 | remainder |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3,530,492,736 | optional MTP block (off by default); its private `token_embd`/`output` copies are unused |
| `mmproj-BF16.gguf` or `mmproj-F16.gguf` | 3,375,479,264 / 3,339,516,384 | Pixtral tower, run on CPU |

The launcher checks either target's two shard sizes and auto-detects the
mmproj; the MTP sidecar is only used when requested. `UD-Q4_K_XL` is the
default; select `UD-Q8_K_XL` with
`MODEL_FILE=NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`.

`UD-Q4_K_XL` is 49.72 GiB of weights (53,382,844,864 bytes): Q8_0 trunk and
embedding/head with the same MXFP4 routed experts. `UD-Q8_K_XL` is 54.02 GiB
(embedding + output head 3.00 GiB, 40 layers 51.02 GiB) with a BF16 trunk.
The MTP block adds about 1.68 GiB once its duplicate globals are not loaded.
With the vision encoder on the CPU and TP2, `UD-Q4_K_XL` uses 25.86 GiB per
member without MTP (26.72 GiB with the Q8_0 MTP sidecar). A 20/20 layer split
gives about 27.0 GiB on card 0 (embedding side) and 28.7 GiB on card 1 (output
head + MTP block) for `UD-Q8_K_XL`; KV is about 8 KiB per token at f16, so
long contexts fit and the server auto-fits the pool.

The Q8_0 trunk/head and the Q8_0 MTP sidecar take the gfx906 block-int8 dot
paths; the routed experts are MXFP4 in both files. The four NemoChonk-only ops
(`delta_product`, `norm_gate_first`, `clamped_relu_sq`, `logit_bias_routing`)
are implemented in the GPU core. The shared-key indexer and top-k optimizations
apply to both targets; the BF16 wide tile (`llmx_bf16_tile_wide`) applies only
to the optional BF16-trunk `UD-Q8_K_XL`, not to the default Q4_K_XL.

## Engine changes in this fork

- `nemochonk::normalize_drafter`: Unsloth's MTP sidecar repeats the target's
  embedding and head under the global names and adds `blk.40.*`. The hook
  renames those private copies into `blk.40.nextn.*` so `--drafter FILE` pairs
  it as an MTP block (the drafter reads the target's globals).
- `--mmproj-device auto|cpu` (`-mmd`): `cpu` opens the vision encoder on its
  own CPU backend at F32. It is not charged to the GPU fit; its rows are
  uploaded to the text model's embedding device through the existing media
  path. Works for `generate --chat`, `logits --chat` and `serve`.
- `add_text_rows` and `role_fits` accept trailing singleton matrix axes
  (`[width, vocab, 1, 1]`, `[in, out, experts, 1]`) as Unsloth writes them.
- `GGUFModel::release_payload` keeps the file spans (without mappings) after a
  GPU-only load, so the CPU vision encoder can still read the `[IMG_BREAK]` and
  `[IMG_END]` marker rows of the target's `token_embd.weight`; `tensor_data`
  returns null after release and `payload_size` stays 0.
- `nemochonk` reads the `[IMG]` token id from the vocabulary and sets
  `ModelPlan::text_position_images`, enabling image rows at text positions.
- `nemochonk` runs the trunk and its MTP drafter on a tensor group
  (`--tensor-width 2`): heads, GDP projections, dense/shared/routed experts,
  the output head and the MTP block's sparse MQA and MoE split over the group;
  the embedding table and the small indexer/router weights stay replicated.
  A member's partial rows hold the latent MoE's routed latent (768) then its
  shared update (3072); the group sum is closed by `Architecture::join`, and
  the drafter's two sums report `Part::mixer` / `Part::ffn` from
  `Model::draft_record`.
- `--kv-host` (`-kh`, `ModelOptions::kv_host`) keeps the active KV cache's K, V
  and auxiliary blocks in pinned host-visible memory the device streams in
  place, charged to host memory instead of VRAM. The fit keeps the model
  context as the server default; `--kv-tokens` and `--ctx-size` still bound
  the pool and request. Default device-backed KV is unchanged.
- `--cache-type-k int8` / `--cache-type-v int8`: symmetric int8 KV storage with
  one F32 scale per (KV head, token) row (`scale = amax / 127`), dequantized
  in F32 attention arithmetic. Implemented on the CPU and ROCm backends: the
  generic int8 write and attention kernels cover dense and sparse attention,
  mixed K/V types, tensor groups and host-backed blocks, and 256-wide sparse
  attention over int8 K and V takes grouped phased kernels
  (`llmx_sparse_attention_i8_phased`, `_g2`, `_g4`, `_g8`) that reuse each
  selected row across up to 8 query heads and read its scale once per slot.
  Vulkan refuses int8 by name and native-format models refuse it in
  `settle_cache`. The per-row scales add 4 bytes per head row, so an int8 side
  is about 0.53x an f16 side for NemoChonk (256-wide heads).

## Build

```sh
contrib/gfx906-image/build-image.sh
```

This builds the gfx906 ROCm binary in the build container and then builds the
self-contained runtime image `llmx-gfx906:local` from upstream's
`docker/release/Dockerfile` `rocm10` target (ROCm 10.2 runtime plus the fork
binary, entrypoint `llmx`). The build is CPU-only; it needs no GPU.

## Run

`run-llmx.sh` checks the shard sizes, auto-detects `mmproj-BF16.gguf`/
`mmproj-F16.gguf`, stops `strata-gfx906` while llmx runs, waits for the two
32 GB cards to free their VRAM, runs the `llmx-gfx906:local` Docker image with
`HIP_VISIBLE_DEVICES=1,3` and the model directory mounted read-only, publishes
port 8090, and restarts Strata on exit.

```sh
# Text only (defaults: Q4_K_XL, TP2, int8 KV in host memory, no MTP)
contrib/gfx906-nemochonk-q8/run-llmx.sh generate "The capital of France is" --temp 0 -n 32 --verbose

# Benchmark (same defaults)
contrib/gfx906-nemochonk-q8/run-llmx.sh bench -p 512 -n 128

# Default server on port 8090: 512k context per chat, 8 parallel,
# 4M-token host KV pool (8 x 512k), int8 KV, vision on CPU, no MTP
contrib/gfx906-nemochonk-q8/run-llmx.sh serve

# Optional 1M per-chat limit with a smaller shared pool (the 8-parallel
# default pool is 4M tokens; 8 x 1M would need ~129 GiB of KV alone)
CTX_SIZE=1048576 SERVE_KV_TOKENS=6291456 \
  contrib/gfx906-nemochonk-q8/run-llmx.sh serve

# Optional MTP for single-stream use (not for parallel serving)
MTP_FILE=auto contrib/gfx906-nemochonk-q8/run-llmx.sh serve
```

Defaults: `MODEL_FILE` is the `UD-Q4_K_XL` target shard 1 (set
`MODEL_FILE=NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
for the BF16-trunk target); `MTP_FILE=off`, `MMPROJ_DEVICE=cpu`,
`DTYPE=int8`, `TENSOR_WIDTH=2`, `UBATCH=512`, `KV_TYPE=int8`, `KV_HOST=1`,
`--n-cpu-moe 0`, `--load-mode auto`. For `generate`/`bench`, `KV_TOKENS`
defaults to 32768. For `serve`, the defaults are `CTX_SIZE=524288` (512k per
chat), `MAX_SEQS=8`, `SERVE_KV_TOKENS=4194304` (4M tokens = 8 x 512k, 64.5 GiB
of host KV + 16 GiB host cache), `STATE_CHECKPOINTS=32` and `HOST_CACHE=16g`.
`KV_TOKENS` overrides `SERVE_KV_TOKENS` for serve too. `KV_HOST=0` switches
back to device-backed KV (limited to ~460k tokens at 8 parallel), and
`KV_TYPE=f16`/`f32`/`native` overrides int8. Override `DTYPE`, `MODEL_FILE`,
`MTP_FILE`, `MMPROJ_FILE`, `MMPROJ_DEVICE`, `UBATCH`, `LAYER_SHARES`,
`TENSOR_WIDTH`, `KV_HOST`, `KV_TYPE`, `KV_TOKENS`, `SERVE_KV_TOKENS`,
`CTX_SIZE`, `MAX_SEQS`, `STATE_CHECKPOINTS`, `HOST_CACHE`, `PASSES`, `PORT`
and `IMAGE_MAX_TOKENS` through the environment.

## Measured on host `ai`

### UD-Q8_K_XL target (optional)

NemoChonk-Nano UD-Q8_K_XL, 2x32 GB gfx906, `--layer-shares 20,20`,
`--dtype int8`, `--ubatch 512`, `--load-mode auto`, Q8_0 MTP sidecar and
`mmproj-F16.gguf` with `--mmproj-device cpu`:

- Text only (KV 32768): rocm:0 27.11 GiB weights, 0.23 GiB cache, 0.84 GiB
  scratch; rocm:1 30.30 GiB weights, 0.28 GiB cache, 0.84 GiB scratch;
  5-token prompt 60.3 tok/s, 32-token decode 44.8 tok/s.
- `bench -p 512 -n 128` without MTP: prompt 606.3 tok/s, decode 42.0 tok/s.
- With the Q8_0 MTP sidecar: `bench -p 512 -n 128` prompt 597.3 tok/s,
  decode **73.0 tok/s** (+74% over plain; the forced plain arm in the same run
  reads 43.2 tok/s). On a 5-token prompt MTP accepts fewer drafts (2/4, 1/4,
  1/4) and decodes at 45.6 tok/s, still matching plain text.
- `serve` with MTP and CPU vision: ready in 18 s, fit `kv_tokens: 69632` at
  20/20, `request_tokens: 32768`; the CPU vision encoder opened in 3.2 s; a
  134-token image chat prompt answered "A solid pink square." at 61.6 tok/s
  (MTP kept 18/25 drafts); a text completion decoded at 44.6 tok/s.

### Split, KV pool and long context

The layer shares decide how much KV room the fit leaves:

| Split / MTP | rocm:0 weights | rocm:1 weights | KV pool | Request limit at `--ctx-size 1m` |
| --- | ---: | ---: | ---: | ---: |
| 20/20 with MTP | 27.11 GiB | 30.30 GiB | 69,632 | 69,632 |
| **21/19 with MTP (default)** | 28.89 GiB | 28.52 GiB | **264,448** | **264,448** |
| 21/19 without MTP | 28.89 GiB | 25.34 GiB | 278,528 | 278,528 |
| **20/20 without MTP** | 27.11 GiB | 27.11 GiB | **512,000** | **512,000** |

At 21/19 with MTP the fit is rocm:0 28.89 GiB weights + 1.57 GiB cache +
1.30 GiB scratch, rocm:1 28.52 GiB weights + 1.94 GiB cache + 1.31 GiB scratch,
both just inside 31.78 GiB free. Without MTP, 20/20 gives 27.11 GiB weights +
2.94 GiB cache + 1.71 GiB scratch per card.

The full 1,048,576-token model context does not fit in VRAM with Q8_K_XL:
the KV cache alone needs about 12 GiB per member (8 KiB/token K+V at f16 plus
4 KiB/token F32 indexer keys) and the recurrent state adds more, while only
about 2.6 GiB of device memory remains for KV per card on a layer split (about
2.4 GiB with MTP). The largest device-backed contexts on these cards are
therefore 264,448 tokens with MTP and 512,000 tokens without MTP on a layer
split.

A 65,536-token prompt stress test with MTP at 21/19 (`bench -p 65536 -n 16`,
KV 262144) passed: prefill 619.1 tok/s, decode 42.2 tok/s at depth 65,536.

### Tensor parallel (`TENSOR_WIDTH=2`)

One tensor group over both cards replaces the layer split. With `--dtype int8`
and `--ubatch 512`, the fit reports 28.28 GiB weights per member without MTP
(29.15 GiB with the Q8_0 MTP sidecar) and 31.71 GiB free per member.

| Run (`bench -p 512 -n 128 -r 2`) | Layer split | Tensor group 2 |
| --- | ---: | ---: |
| Prompt, no MTP | 606.3 tok/s | 612.9 tok/s |
| Decode, no MTP | 42.0 tok/s | **64.1 tok/s** (+53%) |
| Prompt, Q8_0 MTP | 597.3 tok/s | 617.2 tok/s |
| Decode, Q8_0 MTP | 73.0 tok/s | **117.9 tok/s** (+61%) |
| Forced plain arm with MTP loaded | 43.2 tok/s | 64.2 tok/s |

A 16,384-token prompt stress test with TP and MTP (`bench -p 16384 -n 16`,
KV 32768) passed: prefill 581.9 tok/s, decode 52.9 tok/s at depth 16,384
(forced plain 63.8 tok/s). A 131,072-token prompt with TP and MTP was started
but its quadratic indexer prefill was still running after 15 minutes, so the
128k context was tested through `serve` instead: with `TENSOR_WIDTH=2`,
`CTX_SIZE=131072`, `KV_TOKENS=131200` and `UBATCH=256`, the fit was 29.15 GiB
weights + 1.78 GiB cache + 0.67 GiB scratch of 31.73 GiB free per member, the
server was ready in 18 s with `context_length: 131072`, a text completion
decoded at 61.6 tok/s, and a pink-square image chat decoded at 62.1 tok/s
(the vision encoder ran on the CPU and described the image).

### Host-backed streaming KV cache (`KV_HOST=1`)

With `--kv-host`, K/V/auxiliary blocks live in pinned host memory and the
device streams them in place, so the KV pool is charged to host RAM instead of
VRAM. On the tensor group with MTP and `KV_TOKENS=32768`, the fit becomes
29.15 GiB weights + 0.05 GiB device cache + 0.87 GiB scratch per member and
0.85 GiB host KV. `bench -p 512 -n 128` gives 595.7 tok/s prompt and
105.4 tok/s MTP decode (forced plain 63.2 tok/s), about 3.5% and 10.6% below
device-backed KV at depth 512.

With `KV_HOST=1 TENSOR_WIDTH=2 CTX_SIZE=131072 KV_TOKENS=131200` the server
was ready in 16 s and decoded the same text and image requests at 61.0 and
61.6 tok/s. With `KV_HOST=1 TENSOR_WIDTH=2 CTX_SIZE=1048576` and no
`--kv-tokens`, the fit holds the full 1,048,576-token context in 27.01 GiB of
host KV (plus 0.05 GiB device cache and 1.59 GiB scratch per member), is ready
in 32 s and serves a text completion at 55.9 tok/s.

### int8 KV cache (`KV_TYPE=int8`)

Both KV sides are stored as signed bytes with one F32 scale per (KV head,
token) row, cutting the value bytes in half; the F32 indexer keys stay F32.
Sparse attention over 256-wide int8 K and V takes the phased builds in
`kernels/f32.gpu` (`llmx_sparse_attention_i8_phased`, `_g2`, `_g4`, `_g8`),
which reuse each selected K/V row across up to 8 query heads of its KV head
and load each row scale once per slot into shared memory; other shapes and
mixed sides use the generic int8 attention kernel. Measurements below use
the Q8_K_XL target with the MTP sidecar and CPU vision encoder disabled
(`MTP_FILE=off MMPROJ_FILE=off`).

- Tensor parallel, `bench -p 512 -n 128 -r 2`: prompt 614.2 tok/s and decode
  63.94 tok/s with int8 KV, against f16 KV's 617.5 and 64.10 tok/s (within
  0.5% prompt and 0.25% decode). In the profile, the prefill's
  `llmx_sparse_attention_i8_g8_phased` is 11.7 ms of 848 ms device time
  (1.4%, f16 10.7 ms), and decode attention plus merge is 0.67 ms of 65.3 ms
  (1.0%, f16 0.66 ms). The remaining cost is BF16 matmul (66% prefill, 33%
  decode), not attention.
- Perplexity on a 1,452-token technical excerpt (no drafter, `--dtype int8`,
  `TENSOR_WIDTH=2`, `-c 2048`): 12.2922 with f16 KV and 12.2894 with int8 KV.
  Greedy text for "The capital of France is" matched the f16 output, and
  eight concurrent requests at `MAX_SEQS=8` matched the solo output.
- `serve` with `TENSOR_WIDTH=2 CTX_SIZE=131072 KV_TOKENS=131200 UBATCH=256`
  and device-backed int8 KV: fit cache 1.06 GiB per member (no MTP weights),
  ready in 10 s, text completion 63.9 tok/s.
- `KV_HOST=1 KV_TYPE=int8` at 128k: 2.28 GiB host KV+staging and 0.05 GiB
  device cache; at `CTX_SIZE=1048576` with no `--kv-tokens`, the full 1M
  context fits in 18.15 GiB of host KV+staging (down from 27.01 GiB with f16
  KV). Host-backed blocks use the same int8 layout and phased kernel; a
  5-token prompt with `KV_HOST=1 KV_TYPE=int8` matched the device-backed
  output.
- Dense ROCm smoke test on a tiny F32 model with 32-wide heads: int8/int8 KV
  allocates 9,216 bytes against 16,384 for f16/f16, and greedy ids match f16
  and f32. Mixed int8/f16 sides also run (12,800 bytes) through the generic
  int8 kernel.

### 1M context with 16k resident KV, 4 parallel requests, no MTP or vision

`CTX_SIZE=1048576` sets the model's 1M context; `KV_TOKENS=16384` keeps the
KV pool at 16k resident tokens; `MAX_SEQS=4` serves four requests at once:

```sh
TENSOR_WIDTH=2 MTP_FILE=off MMPROJ_FILE=off KV_TYPE=int8 \
  CTX_SIZE=1048576 KV_TOKENS=16384 MAX_SEQS=4 \
  contrib/gfx906-nemochonk-q8/run-llmx.sh serve
```

With int8 KV and no MTP or vision, the fit is 28.28 GiB weights, 0.22 GiB
cache and 0.77 GiB activations/scratch per member; `/v1/health` reports
`context_tokens: 1048576`, `request_tokens: 16384`, `kv_tokens: 16384`.
Four concurrent 128-token completions from ~90-token prompts complete in
4.31 s (512 tokens): **aggregate decode 139.2 tok/s** (completion tokens over
the longest request's decode time), sum of per-request decode rates
150.1 tok/s, wall including prefill 118.9 tok/s; `drafted: 0`.
`bench -p 512 -n 128 -r 1 -sq 4` reports `x4 tg-forced-batched128 161.6 tok/s`.

A KV resident sweep with the same settings (MTP/vision off, 90-token prompts,
128 generated tokens, aggregate decode tok/s):

| KV_TOKENS | p1 | p2 | p4 | p8 |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 65.8 | 88.7 | 139.5 | 177.5 |
| **16384** | 64.5 | 88.2 | **139.2** | 178.2 |
| 32768 | 64.4 | 88.0 | 139.1 | 177.8 |
| 65536 | 64.5 | 88.0 | 139.4 | 178.1 |

At these short prompts the KV size does not change decode speed; 16384 keeps
the pool small while leaving room for longer histories. Longer prompts add
prefill time and sparse-attention work: with ~167-token prompts the p4 sum of
per-request decode rates is 144.5 tok/s, and with ~487-token prompts 132.8
tok/s, still above 120.

### Long-context indexer and top-k optimization

NemoChonk's eight sparse-MQA layers score every visible token with a 4 x 128
F32 indexer before selecting top-2048. At 64k context this dominated decode:
the old row kernel read each key once per query head and once per sequence, so
p8's shared prefix was read 32 times over. The GPU backend now routes f32 token
keys with no candidate blocks or first positions to two shared-key kernels:

- `llmx_indexer_scores_batch` for decode's few rows: a block 8 rows by 16
  positions of 256 threads loads each position's key once for all rows and
  heads, loading a row's own block only where the tile's rows disagree.
- `llmx_indexer_scores_rows` for prefill: one view's rows in supergroups of
  256, a block 32 rows by 16 positions of 256 threads loads a key tile once and
  reuses it over chunks of 32 rows, staging one head's queries at a time.

Both keep every dot one `fmaf` chain in d order and the head sum in h order, so
every score keeps the old kernel's bits. `llmx_topk_rows` now uses an 8-bit
radix select (four passes instead of eight), and `topk_select` runs one block
per row when the rows fill the device and splits shorter row batches into
enough chunks for about two blocks a compute unit.

With `TENSOR_WIDTH=2 MTP_FILE=off MMPROJ_FILE=off KV_TYPE=int8 KV_HOST=1
CTX_SIZE=1048576 KV_TOKENS=1048576 MAX_SEQS=8` and `--state-checkpoints 8`
(chat route, shared base document, no MTP or vision), 64k depth:

| Workload (depth 64k) | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| `tg512` p4, aggregate decode | 27.6 tok/s (77.4 s) | **87.1 tok/s (24.1 s)** | 3.2x |
| `tg512` p8, aggregate decode | 30.5 tok/s (135.6 s) | **137.5 tok/s (31.9 s)** | 4.5x |
| `pp4096` p4, aggregate prefill | 343.5 tok/s (48.5 s) | **414.1 tok/s (40.1 s)** | 1.2x |
| `pp4096` p8, aggregate prefill | 341.6 tok/s (96.5 s) | **407.8 tok/s (80.7 s)** | 1.2x |

The profiled p8 64k decode indexer dropped from 2.22 s to 0.21 s per member
(1.75 s `llmx_indexer_scores` plus 0.47 s tile to 0.21 s batch), from 56% of
device time to 8.7%; base BF16 matmul and MoE remain the decode limit. Prefill
at 64k is now led by the exact BF16 matmuls (44.5% of profiled device time),
with the row indexer at 16.7% and sparse int8 attention at 14.5%. Greedy
outputs match the old build at depth 0 (distinct prompts) and depth 4k (shared
prefix), and p4/p8 prefix reuse is unchanged (`cache_n` 66048 at depth 64k).

The exact default path keeps BF16 weights widened to F32 with F32 fma chains
(`llmx_matmul_rows_staged_bf16`); `--numerics relaxed` instead takes the BF16
wide prompt tile (`llmx_bf16_tile_wide`), now 128 outputs by 64 rows on 256
threads (a thread 8 outputs by 4 rows), still F32 sums in k order. Measured
with the same model and `KV_HOST=1`: `bench -p 512` 945 tok/s and `-p 4096`
797 tok/s at `UBATCH=512` (890 at `UBATCH=2048`), against 863/729 before the
128-output tile and 600/540 exact; at 64k `pp4096` p4 is 564 tok/s (28.9 s)
against exact 414 tok/s (40.1 s). Greedy outputs at depth 0 and 4k match the
previous relaxed build; the default exact path is unchanged.

### UD-Q4_K_XL target (default)

The default target is Q8_0 trunk and embedding/head with the same MXFP4 routed
experts: 25.86 GiB weights per member in the TP2 full-1M host-KV setup
(0.25 GiB cache, 2.84 GiB scratch, 31.70 GiB free), leaving about 2.75 GiB of
fit headroom (~3 GiB free per card by `rocm-smi`). With the Q8_0 MTP sidecar
it is 26.72 GiB weights, 0.45 GiB cache and 3.19 GiB scratch, so MTP fits at
`UBATCH=512`, `MAX_SEQS=8`, 8 state checkpoints and the full 1M context
(~1.35 GiB fit headroom, ~1.66 GiB free per card).

Same benchmark setup as above (chat route, shared base document, no MTP or
vision), Q4_K_XL against Q8_K_XL:

| Workload | Depth | Q4_K_XL p4 | Q8_K_XL p4 | Q4_K_XL p8 | Q8_K_XL p8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tg512` decode (tok/s) | 0 | **213.7** | 154.2 | **314.1** | 215.8 |
| | 16k | **145.0** | 116.5 | **230.5** | 174.0 |
| | 64k | **102.8** | 87.1 | **173.5** | 137.5 |
| `pp4096` prefill (tok/s) | 0 | **1124.5** | 547.6 | **1111.3** | 543.4 |
| | 16k | **904.3** | 491.4 | **835.5** | 482.9 |
| | 64k | **687.0** | 414.1 | **675.1** | 407.8 |

The 64k prompt warm-up also drops from ~141 s to ~80 s (833 tok/s). The Q8_0
trunk weights take the int8-dot paths instead of the exact BF16/F32 staged
matmuls, which is where the prefill gain comes from. The shared-key indexer
and top-k kernels apply to Q4_K_XL too; the BF16 wide tile does not (its trunk
is Q8_0, not BF16). In the Q4 `pp512` profile the leading kernels are
`llmx_q8_0_tile8_tall` (22.1%), `llmx_gated_delta_product` (9.7%),
`llmx_mxfp4_routed_tile8` (8.4%), `llmx_group_shares` (8.2%),
`llmx_mxfp4_routed_stream32_8` (6.6%), `llmx_sparse_attention_i8_g8_phased`
(6.4%) and `llmx_matmul_rows_f32` (5.8%).

#### MTP with Q4_K_XL (checked)

MTP fits comfortably with Q4_K_XL but does **not** help parallel p4/p8
serving; keep `MTP_FILE=off` for parallel serving and use MTP for single-stream
chat. With the Q8_0 MTP sidecar on the same full-1M setup, 128-token
completions: p4 depth 0 is 215.1 tok/s aggregate against 213.7 without MTP
(drafted 366, kept 253), p8 depth 0 298.8 against 314.1 (drafted 27, kept 23);
at depth 64k p4 is 96.4 against 102.8 (drafted 38, kept 26) and p8 149.4
against 173.5 (drafted 31, kept 29). With `--draft-max 1` p4 is 204 and p8
282 tok/s.

This is not a scheduler bug: the price rule deliberately rests MTP at p4/p8.
Forced always-draft p8 (`--draft-max 3`, 128 tokens) gave 195.7 tok/s wall
(216 steady), with 1028 drafts fed and 669 kept (65%); each verify pass carries
32 rows (8 requests x 4 rows) and takes ~86 ms against ~25 ms for a plain
8-row pass. The 32-row verify costs 3.46x a plain pass for at most 4x tokens,
so even a free draft chain would only reach ~277 tok/s with 65% acceptance.
The reason is NemoChonk's 28 routed-MoE layers (512 experts, top-10): each
verify row routes to mostly different experts, so extra rows read nearly fresh
expert weights instead of reusing the shared trunk weights. A single stream
wins because its plain 1-row pass is dominated by fixed weight reads (MTP
bench decode 104.6 tok/s against 67.8 forced plain); at p8 the plain 8-row
pass already amortizes the trunk. Allowing graph runs for generated verify
rows (up to 64 rows) was also tested and changed nothing, confirming the
bottleneck is device compute/expert memory, not launch overhead.

#### Larger prefill batch (`UBATCH=1024`)

With Q4_K_XL and no MTP, `UBATCH=1024` fits the full 1M host-KV server:
25.86 GiB weights + 0.25 GiB cache + 5.36 GiB activations/scratch = 31.47 GiB
of 31.67 GiB free (~0.20 GiB fit headroom). `UBATCH=2048` and `4096` do not
fit, and MTP with `UBATCH=1024` does not fit either (keep `UBATCH=512` with
MTP). Same setup as the table above, p4/p8 at `UBATCH=1024`:

| Workload | Depth | UBATCH=512 p4 | UBATCH=1024 p4 | UBATCH=512 p8 | UBATCH=1024 p8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp4096` (tok/s) | 0 | 1124.5 | **1187.2** | 1111.3 | **1163.4** |
| | 16k | 904.3 | **955.7** | 835.5 | **927.3** |
| | 64k | 687.0 | **695.5** | 675.1 | **697.1** |
| `tg512` (tok/s) | 0 | 213.7 | 213.5 | 314.1 | 315.0 |
| | 16k | 145.0 | 144.2 | 230.5 | 233.7 |
| | 64k | 102.8 | 102.0 | 173.5 | 171.4 |

`UBATCH=1024` buys ~5-11% prefill at depth 0/16k and 1-3% at 64k, and leaves
decode unchanged, at the cost of only ~0.20 GiB fit headroom and no room for
MTP. Keep 512 when MTP is loaded or when more VRAM reserve is wanted.

#### Resident (device-backed) KV at 32k

With `KV_HOST=0 KV_TYPE=int8 KV_TOKENS=32768 CTX_SIZE=1048576` (device-backed
32k KV pool, `MAX_SEQS=8`, 8 state checkpoints, `UBATCH=512`, no MTP), the fit
is 25.86 GiB weights + 0.53 GiB cache + 0.84 GiB scratch = 27.23 GiB of
31.71 GiB free. It is noticeably faster than the streamed 1M host-KV config
for contexts that fit in 32k, but it caps the request/context limit at 32768
tokens and cannot serve the 64k/1M streamed workloads:

| Workload | Depth | Streamed 1M p4 | Resident 32k p4 | Streamed 1M p8 | Resident 32k p8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tg512` (tok/s) | 0 | 213.7 | **220.2** | 314.1 | **321.4** |
| | 16k | 145.0 | **197.2** | 230.5 | **290.1** |
| `pp4096` (tok/s) | 0 | 1124.5 | **1465.8** | 1111.3 | - |
| | 16k | 904.3 | **1529.3** | 835.5 | - |

(The p8 `pp4096` cells and the depth-16k p8 `pp4096` are skipped because they
do not fit a 32768-token resident pool; the depth-16k p4 `pp4096` ran with
shared prefix reuse.) The resident cache is worth it only if 32k context is enough;
with the required 1M context per chat/parallel, keep the streamed host KV
(`KV_HOST=1 KV_TOKENS=1048576`).

#### Default 512k context / 8 parallel configuration

The default server serves 8 parallel chats with a 512k context limit each
(`CTX_SIZE=524288`, `MAX_SEQS=8`), a 4M-token host KV pool
(`SERVE_KV_TOKENS=4194304` = 8 x 512k, 64.52 GiB), int8 K/V, `KV_HOST=1`,
`UBATCH=512`, 32 state checkpoints, vision on the CPU and MTP off. Host KV is
mandatory: device-backed KV fits only 471,104 tokens at p4 / 459,712 at p8 with
`UBATCH=512` (and 348,160 / 339,008 with `UBATCH=1024`; 193,536 with
`UBATCH=2048` p4), far below 512k x 8. Eight simultaneous 1M chats would need
8,388,608 KV tokens (~129 GiB) and are refused on this 115 GiB host; the largest
pool that fits with an 8 GiB host cache is 6,291,456 tokens (96.77 GiB host
KV), which is enough for six 1M chats or eight shorter ones.

`UBATCH=512` leaves ~2.2 GiB VRAM headroom per card with the 4M pool and fits
even with a small second process on a 32 GB card. With both cards free,
`UBATCH=640`/`768` also fit (1.55 / 0.92 GiB headroom) and speed prefill:
p8 0k `pp4096` is 1109.2 / 1164.5 tok/s against 1066.3 at 512, and 64k is
709.1 / 702.0 against 678.4; decode is unchanged (~295 tok/s at 0k, ~160 tok/s
at 64k). `UBATCH=1024` does not fit with 8 parallel requests.

Measured with the default 4M pool, int8 host KV, vision CPU, MTP off, p8 server
(8 parallel, and 4 parallel on the same server):

| Depth | p8 `pp4096` tok/s | p8 `tg1024` wall / steady | p8_4 `pp4096` tok/s | p8_4 `tg1024` wall / steady |
| ---: | ---: | ---: | ---: | ---: |
| 0k | 1066.3 | 293.4 / 300.9 | 1049.7 | 199.0 / 204.1 |
| 32k | 785.4 | 184.9 / 191.0 | 752.4 | 115.5 / 120.9 |
| 64k | 678.4 | 161.1 / 166.2 | 639.2 | 96.2 / 100.1 |
| 128k | 522.1 | 113.1 / 116.6 | 514.5 | 67.6 / 69.7 |
| 256k | 366.8 | 71.2 / 75.4 | 359.3 | 40.6 / 41.6 |
| 512k | 225.8 | 16.3 / 21.2 | 223.4 | 17.0 / 21.6 |

Prefill is shared/serialized across concurrent requests, so p8 and p8_4 are
nearly identical there. Decode scales with parallel requests up to ~256k (p8
is ~1.8x p8_4), but at the 512k limit eight parallel requests no longer beat
four: aggregate steady decode is ~21 tok/s in both cases, while p8 per-request
rates become uneven (3.1-6.2 tok/s against 5.1-6.2 for p8_4). The default
therefore keeps 8 parallel for shorter conversations, with 512k available per
chat; at full 512k contexts the host-KV path is already saturated with four
requests. Earlier p4 vs p8_4 runs at 0k/32k/64k showed the same pattern:
decode was equal (+/-1-2%) and p8_4 prefill was ~3-5% lower than p4.

### Parallel requests (p4 / p8) and MTP

`serve` with `MAX_SEQS=4` (`CTX_SIZE=32768`) and `MAX_SEQS=8` (`CTX_SIZE=16384`),
8 concurrent completions of 128 tokens each from ~245-token prompts:

| Requests | MTP / split | KV pool | Aggregate decode | Per-request median | Drafts kept |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | MTP, 21/19 | 241,984 | 78.2 tok/s | 26.3 tok/s | 17/17 |
| 4 | off, 20/20 | 503,424 | 75.5 tok/s | 25.8 tok/s | - |
| 8 | MTP, 21/19 | 213,952 | 104.7 tok/s | 19.6 tok/s | 34/34 |
| 8 | off, 20/20 | 491,456 | 104.3 tok/s | 18.8 tok/s | - |

MTP is a large win for one stream (73.0 against 42.0 tok/s decode) and a small
win at p4 (+3.5% aggregate), but at p8 it is level with plain decoding while
halving the KV pool. Use MTP for single-stream chat and disable it
(`MTP_FILE=off`) when many parallel requests or the largest context matter.

The fork's CPU tests (`tests/run_tests.py --only cli,docs`) and the native
`gguf-shards`, `model-validation`, `load-progress` and `arch-nemochonk`
tests pass. The CPU vision path was also checked end to end with the Qwen3.8
model and its `mmproj-F16.gguf` before the NemoChonk files finished
downloading.
