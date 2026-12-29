# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Milestone M0 of [docs/PLAN.md](docs/PLAN.md): build scaffold and baselines. There is no inference code yet. [docs/BASELINE.md](docs/BASELINE.md) holds the llama.cpp numbers to beat (27.6 tok/s at 2K context, 11.2 at 60K). The plan holds the milestones, performance budget and experiments.

## Commands

```sh
cmake --preset release && cmake --build --preset release   # also: debug (ASan + UBSan)
ctest --preset release                                      # all tests
ctest --preset release -R membw_contiguous                  # tests matching a name
./build/release/lune-tests membw_contiguous_reads_own_block # one test, without CTest
./build/release/lune-microbench                             # GPU bandwidth, a few seconds
```

- Every `kernels/*.metal` file is compiled into one `lunelight.metallib`. Shader warnings are errors.
- Tests are `TEST(name)` blocks in `tests/`. Each must start at column 0, because CMake finds them by regex.

Baseline scripts drive a llama.cpp build in `third_party/` with GGUFs in `models/` (both gitignored). Run them alone, since they use most of the memory and the whole GPU.

```sh
python3 scripts/bench_llama.py bench/OUT.json draft   # 2K prompts across drafting settings
python3 scripts/bench_llama.py bench/OUT.json long    # 16K and 60K prompts
python3 scripts/make_prompts.py                       # regenerates bench/prompts.json, slow; results stop being comparable
```

## What this is

Lunelight is a single-model, single-user inference engine for text-completion roleplay through SillyTavern. It runs `zerofata/G4-LuneLight-v1.1-31B` (Gemma 4 31B dense) with the `NeuR0mancR/Scotoma-2-31B-MTP` drafter on one machine: M5 Max, 40 GPU cores, 48 GB, macOS 27.3+.

Hardcode for this model and chip. Generality (other models, older Macs, multi-user batching) is a non-goal. Decode tok/s at temperature 0.8-1.0 on roleplay text is the metric that matters most; greedy or coding benchmarks overstate speculative decoding.

Decided with the user:
- C++ with Objective-C++ and hand-written Metal kernels. M5-only, no fallback paths.
- Custom mixed quant averaging about 5 bits, tuned by KL divergence against bf16.
- 64K context, everything preallocated at startup.
- Text only (skip `model.vision_tower.*` and `model.embed_vision.*`). Grammar / JSON schema, parallel swipes and DRY/XTC are out of scope.
- SSD prompt cache, and a web UI for settings and statistics.
- A small SillyTavern extension that trims old messages in large blocks and refreshes the chat summary at the same moment, so both prompt changes cost one re-prefill. Chats are expected to exceed 64K.

## Model facts that are easy to get wrong

Verified against the published weights and the `transformers` source (`gemma4`, `gemma4_assistant`).

- 60 layers. Layers 5, 11, 17, ... 59 are global attention (32 heads, 4 KV heads, head_dim 512). The other 50 are sliding (window 1024, 32 heads, 16 KV heads, head_dim 256).
- Global layers have no `v_proj`: V is the same projection as K. `k_norm` and `q_norm` are a single repeated scalar on all 60 layers. So on global layers `K = c * RoPE(V)`.
- Global RoPE is "proportional": theta 1e6, only a quarter of the dims rotate, and the exponent divides by the full 512. In the HF `rotate_half` layout the rotated dims are 0-63 and 256-319, not a contiguous block. If the converter permutes them to be contiguous, it must apply the same permutation to `q_proj`, `k_proj` and `o_proj` of the target's global layers **and** to `q_proj`/`o_proj` of drafter layer 3, which reads the target's KV.
- Sliding RoPE: theta 1e4, all dims rotate.
- Attention scale is 1.0, not `1/sqrt(d)`. V gets an RMSNorm without scale.
- Each layer's output is multiplied by `layer_scalar` (0.04 to 0.88 in the layers sampled). Embeddings are scaled by `sqrt(5376)`. Embedding and LM head are tied.
- Final logits are soft-capped, `30 * tanh(x / 30)`. This changes min-p and temperature results, so it cannot be skipped when sampling. The drafter has no cap.
- Use bf16 or f32 for the residual stream, not fp16, until range has been measured.
- Special tokens: BOS 2, `<|turn>` 105, `<turn|>` 106, `<|channel>` 100, `<channel|>` 101. Stop on 1, 106 and 50.

### Drafter

- 4 layers (3 sliding, 1 global), hidden size 1024. It has no KV cache and needs no prefill: its layers read the KV of the target's last sliding layer (58) and last global layer (59).
- Input is `concat(target_embedding(last_token), last_hidden_state)`, 2 x 5376 wide. The first step uses the target's hidden state from the position *before* the last token. Later steps use the drafter's own `post_projection` output.
- The position id stays constant for a whole draft round (index of the last token).
- `use_ordered_embeddings` is false, so there is no centroid shortlist; the full 262144-entry head runs every step.

## Architecture constraints

- **Decode is bandwidth-bound.** Every pass reads all weights once. Measured GPU read bandwidth is ~593 GB/s when the 32 lanes of a simdgroup read adjacent 16-byte vectors, but only 380-450 GB/s when each thread walks its own contiguous block. Weight layout and kernel access pattern must follow the first form.
- **Verification has a free width.** On M5 Neural Accelerators, a pass over up to about 8 rows costs nearly the same as over 2 and jumps after that (published for M5 Pro; re-measure here). llama.cpp shows a matching jump here between 7 and 9 rows. Design drafting around filling 8 rows.
- **Speculation must be exact under sampling.** Accept or reject against the target's post-sampler distribution and resample from the residual on rejection. Apply the same sampler chain to the drafter. Greedy-match acceptance is a bug here, not a simplification.
- **Sliding KV cannot be rewound past its ring.** SillyTavern edits the prompt near the end on most turns (author's note, lorebook, swipes), so rings are larger than 1024 and full sliding-state snapshots are taken at turn boundaries. Global KV is append-only and can be truncated freely. The SSD cache mirrors this: a shared append-only global log plus sliding snapshots.
- **Long context changes the balance.** At 60K, llama.cpp's draft round costs 2.8x a plain step and speculation becomes a net loss. Benchmark every decode change at 60K as well as 2K.
- **No allocation after startup.** All weights, KV, scratch and I/O staging are reserved up front. `maxBufferLength` is 30.15 GB, so weights may need more than one buffer. `iogpu.wired_limit_mb` is set to 49152 (all of RAM) on this machine, so Metal will not protect the system from overcommit: enforce the budget in our own code.
- **Quality checks need layer streaming.** The bf16 model is 61 GB and does not fit in RAM. Reference logits are computed by streaming layers from SSD over a batch of sequences.

## Metal notes

- Neural Accelerators are programmed through `MetalPerformancePrimitives` `matmul2d` in shaders. Read the header in the installed SDK before writing kernels (`xcrun --show-sdk-path`, then `System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h`). It lists the supported type combinations, including `bfloat x int4b_format -> bfloat` and `int8 x int4b_format`.
- Native scale planes on tensors (macOS 27) support only one power-of-two (`UE8M0`) scale per 32 elements. Affine or fp16 group scales must be applied in the shader.
- Prior art worth reading first: MLX `quantized_nax.h` and `steel_gemm_thin_nax.h`, and the MIT-licensed `kekke-9NC/m5progemma4`, an M5 Pro engine for Gemma 4 12B.

## SillyTavern contract

The server imitates llama.cpp's server, with SillyTavern's API type set to "llama.cpp".

- Endpoints it calls: `GET /v1/models` (must return a `data` array), `GET /props` (must include `chat_template`), `POST /tokenize` with `{content}` returning `{tokens}`, `POST /completion`, and `/slots`.
- Streaming is SSE. Each event carries `content`; `index` > 0 means an extra swipe.
- `/completion` prompts contain literal control tokens such as `<|turn>`, which must parse as special tokens. Do not add a second BOS. `/tokenize` parses special tokens but adds none by default.
- Requests carry many samplers at once and several aliases for the same value. `samplers` gives the order, `logit_bias` is an array of `[id, value]` pairs where `false` means ban. Fields for unsupported features (DRY, XTC, `grammar`, `json_schema`) can be present; if a request sets one to a non-neutral value, report it in the log and web UI instead of ignoring it silently.
- A closed connection is the stop button. Cancel within one round and keep the KV.
