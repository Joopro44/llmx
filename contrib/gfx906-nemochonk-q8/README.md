# NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL on two 32 GB gfx906 cards

Deployment recipe for running `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
`UD-Q8_K_XL` with its Q8_0 MTP sidecar and Pixtral `mmproj` on the two 32 GB
MI60/MI50 cards of host `ai` (ROCm/HIP devices 1 and 3). The Pixtral vision
tower runs on the CPU with `--mmproj-device cpu`, so it takes no VRAM from the
text model.

## Files and sizes

Downloaded directly under `/opt/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/`
(the wget list saves each file under its basename; set `MODEL_REL_DIR` if they
sit in a subdirectory):

| File | Bytes | Notes |
| --- | ---: | --- |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` | 49,963,182,176 | 40 layers, BF16 trunk + MXFP4 experts |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf` | 8,061,577,568 | remainder |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3,530,492,736 | MTP block; its private `token_embd`/`output` copies are unused |
| `mmproj-BF16.gguf` or `mmproj-F16.gguf` | 3,375,479,264 / 3,339,516,384 | Pixtral tower, run on CPU |

The target is 54.02 GiB of weights (embedding + output head 3.00 GiB, 40 layers
51.02 GiB). The MTP block adds about 1.68 GiB once its duplicate globals are
not loaded. With the vision encoder on the CPU, the GPU weights are about
55.7 GiB of the 63.5 GiB free across both cards. A 20/20 layer split gives
about 27.0 GiB on card 0 (embedding side) and 28.7 GiB on card 1 (output head +
MTP block), leaving room for activations, scratch and KV. KV is about 8 KiB per
token, so long contexts fit; the server auto-fits the pool.

The Q8_K_XL file uses BF16, F32, Q8_0 (MTP sidecar) and MXFP4 (routed experts)
weights. All are in the ROCm gfx906 kernel table. The four NemoChonk-only ops
(`delta_product`, `norm_gate_first`, `clamped_relu_sq`, `logit_bias_routing`)
are implemented in the GPU core.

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

## Build

```sh
contrib/gfx906-image/build-image.sh
```

This builds the gfx906 ROCm binary in the build container and then builds the
self-contained runtime image `llmx-gfx906:local` from upstream's
`docker/release/Dockerfile` `rocm10` target (ROCm 10.2 runtime plus the fork
binary, entrypoint `llmx`). The build is CPU-only; it needs no GPU.

## Run

`run-llmx.sh` checks the shard sizes, auto-detects the MTP sidecar and
`mmproj-BF16.gguf`/`mmproj-F16.gguf`, stops `strata-gfx906` while llmx runs,
waits for the two 32 GB cards to free their VRAM, runs the
`llmx-gfx906:local` Docker image with `HIP_VISIBLE_DEVICES=1,3` and the model
directory mounted read-only, publishes port 8090, and restarts Strata on exit.

```sh
# Text only, layer split 20/20
contrib/gfx906-nemochonk-q8/run-llmx.sh generate "The capital of France is" --temp 0 -n 32 --verbose

# Benchmark
contrib/gfx906-nemochonk-q8/run-llmx.sh bench -p 512 -n 128

# Server on port 8090; images are encoded on the CPU
contrib/gfx906-nemochonk-q8/run-llmx.sh serve
```

Defaults: `--layer-shares 20,20 --dtype int8 --ubatch 512 --n-cpu-moe 0
--load-mode auto --kv-tokens 32768` for `generate`/`bench`; `serve` lets the
fit size the KV pool with `--ctx-size 32768 --max-seqs 1 --state-checkpoints 0`.
If the MTP sidecar or an mmproj is present it is added automatically; set
`MTP_FILE=off` or `MMPROJ_FILE=off` to leave it out. `MMPROJ_DEVICE=auto` puts
the encoder on the embedding device instead of the CPU. Override `DTYPE`,
`UBATCH`, `LAYER_SHARES`, `KV_TOKENS`, `CTX_SIZE`, `PORT` and
`IMAGE_MAX_TOKENS` through the environment.

## Measured on host `ai`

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
- `serve` with MTP and CPU vision: ready in 18 s, fit `kv_tokens: 69632`,
  `request_tokens: 32768`; the CPU vision encoder opened in 3.2 s; a
  134-token image chat prompt answered "A solid pink square." at 61.6 tok/s
  (MTP kept 18/25 drafts); a text completion decoded at 44.6 tok/s.

The fork's CPU tests (`tests/run_tests.py --only cli,docs`) and the native
`gguf-shards`, `model-validation`, `load-progress` and `arch-nemochonk`
tests pass. The CPU vision path was also checked end to end with the Qwen3.8
model and its `mmproj-F16.gguf` before the NemoChonk files finished
downloading.
