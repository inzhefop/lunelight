# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

All milestones of [docs/PLAN.md](docs/PLAN.md) are built. Server and extension were tested in SillyTavern 1.20.2 with chats up to 64K, but not in group chats. In quality, `quality.bin` (21.7 GB) is on par with llama.cpp's Q5_K_M (21.85 GB); the faster default (20 GB) is slightly below. Section 6 of the plan has the status of each milestone and the result of every experiment, including those that did not help, so read it before trying an idea again. [docs/BASELINE.md](docs/BASELINE.md) holds our speed and quality next to llama.cpp and MLX.

## Commands

```sh
cmake --preset release && cmake --build --preset release   # also: debug (ASan + UBSan)
ctest --preset release                                      # all tests
ctest --preset release -R membw_contiguous                  # tests matching a name
./build/release/lune-tests membw_contiguous_reads_own_block # one test, without CTest
./build/release/lune-microbench                             # GPU bandwidth, a few seconds
```

- Every `kernels/*.metal` file is compiled into one `lunelight.metallib`. Shader warnings are errors.
- `src/model/reference.mm` with `kernels/reference.metal` is the f32 ground truth, streaming bf16 weights from SSD. Fast kernels are checked against it. Keep it simple, do not optimize it.
- The tokenizer tests need `models/lunelight/tokenizer.bin`, which `make_tokenizer.py` generates.
- GPU tools other than the tests load up to 30 GB. Run them through `lab/g TOOL ARGS`, which uses `build/work` and stops the tool before memory runs out (`cmake -B build/work -DCMAKE_BUILD_TYPE=Release`). Never run two of them at once.
- For long jobs, copy the tool and `lunelight.metallib` elsewhere and set `LUNE_METALLIB`, so that rebuilding does not disturb them.
- Tests are `TEST(name)` blocks in `tests/`. Each must start at column 0, because CMake finds them by regex.

Model files and checks against Hugging Face (run from the repo root):

```sh
scripts/fetch.sh OWNER/REPO [NAME]      # resumable download into models/, verifies SHA256
python3 scripts/make_tokenizer.py models/G4-LuneLight-v1.1-31B/tokenizer.json models/lunelight/tokenizer.bin
uv run --no-project --with tokenizers scripts/check_tokenizer.py
uv run --no-project --python 3.13 --with torch --with transformers --with safetensors --with tokenizers scripts/reference.py
                                        # writes per-layer HF outputs to build/reference/, about 2 minutes
./build/release/lune-verify layers      # each layer alone against HF; also: draft | full CHUNK
```

The engine's own tools:

```sh
./start.sh [lunelight.json]                          # the server on port 8765; builds it if needed, never starts a second one
lab/g lune-check models/lunelight/X.bin kl 0         # quality: KL against unquantized logits in build/eval (made by lune-teacher)
lab/g lune-check models/lunelight/X.bin layers 1     # each layer against the HF outputs; also: trace, logits, draft, repeat, tree (all with ROWS, usually 16), greedy 600
lab/try.sh X 2k 256 "--cells 8192" "--cells 8192 --think"   # speed with sets of options; sizes 2k, 16k, 60k
./build/work/lune-convert OUT.bin RECIPE.json        # bits per matrix, see recipes/
python3 lab/server_test.py PORT                      # drives a running server like SillyTavern does
node --test extension/                               # tests of the SillyTavern extension
```

Baseline scripts drive a llama.cpp build in `third_party/` with GGUFs in `models/` (both gitignored). Run them alone, since they use most of the memory and the whole GPU.

```sh
python3 scripts/bench_llama.py bench/OUT.json draft   # 2K prompts across drafting settings
python3 scripts/bench_llama.py bench/OUT.json long    # 16K and 60K prompts
python3 scripts/make_prompts.py                       # regenerates bench/prompts.json, slow; results stop being comparable
third_party/mlx-venv/bin/python scripts/bench_mlx.py bench/OUT.json 2k 0,5 nothink   # MLX: sizes, draft blocks, modes
```

Making a weight file (`models/lunelight/lunelight.bin`, 20 GB, is the default; `fast.bin`, 18 GB, is about 6% faster and `quality.bin`, 21.7 GB, about 5% slower; `"weights"` in `lunelight.json` selects one):

```sh
lab/g lune-layout WEIGHTS.bin models/lunelight/layout.bin TOKENS.i32...     # order of dims and neurons; every weight file depends on it
uv run --no-project --with tokenizers --with numpy scripts/make_draft_words.py models/lunelight/draft_words.bin build/calibration/*.i32
./build/work/lune-convert models/lunelight/teacher.bin recipes/teacher.json # 6-bit file that provides real inputs, about a minute
lab/g lune-calibrate measure models/lunelight/teacher.bin MAX_TOKENS build/calibration/*.i32 > measure.txt
python3 scripts/mix.py recipes/X.json GIGABYTES measure.txt                 # spends the bytes where they remove the most KL
./build/work/lune-convert models/lunelight/X.bin recipes/X.json             # plain rounding
lab/g lune-calibrate write models/lunelight/teacher.bin 50000 calibration/*.i32 models/lunelight/X.bin   # calibrated rounding, 45-50 minutes
```

- `layout.bin` and `draft_words.bin` in `models/lunelight/` and the texts in `calibration/` are in git, so a fresh clone needs only the two `lune-convert` steps and `lune-calibrate write` ([README.md](README.md)). `lune-layout`, `make_draft_words.py`, `measure` and `mix.py` are only for changing the layout or the mix. `lune-selfplay` writes new texts to `build/calibration/`.
- Compare versions by the "best 95%" KL of `lune-check kl`. The unquantized model itself is unstable at a few words (KL up to 20 from rounding alone, confirmed with HF's code), and they dominate the plain mean.
- The same goes for `lune-check tree` and `greedy`: single outliers are normal. Drafting is only wrong if it differs more from plain passes than single tokens do, over several weight files.
- Speed drops by up to 20% when the machine is hot. Compare versions in alternating runs with 45 s breaks, never one after the other.

## What this is

Lunelight is a single-model, single-user inference engine for text-completion roleplay through SillyTavern. It runs `zerofata/G4-LuneLight-v1.1-31B` (Gemma 4 31B dense) with the `NeuR0mancR/Scotoma-2-31B-MTP` drafter on one machine: M5 Max, 40 GPU cores, 48 GB, macOS 27.3+.

Hardcode for this model and chip. Generality (other models, older Macs, multi-user batching) is a non-goal. Decode tok/s at temperature 0.8-1.0 on roleplay text is the metric that matters most; greedy or coding benchmarks overstate speculative decoding.

Decided with the user:
- C++ with Objective-C++ and hand-written Metal kernels. M5-only, no fallback paths.
- Custom mixed quant averaging about 5 bits, tuned by KL divergence against bf16.
- 64K context, everything preallocated at startup.
- Text only (skip `model.vision_tower.*` and `model.embed_vision.*`). Grammar / JSON schema, parallel swipes and XTC are out of scope. DRY was added later, against repeated phrases.
- Nothing is written to the SSD while the server runs, and there is no web UI: there were an SSD prompt cache and a web page, and the user had both removed (the cache because of the wear). Settings are only in `lunelight.json`, statistics only in the terminal.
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
- Its sliding layers see 1,025 target keys, positions p-1025 to p-1, because HF's drafter mask is inclusive. Using 1,024 gives an error of only about 1e-4, which is easy to miss.
- `use_ordered_embeddings` is false, so there is no centroid shortlist; the full 262144-entry head runs every step.

## Architecture

- `src/engine/engine.mm` with `kernels/engine.metal`: the target and the drafter as `Block`s that share kernels and buffers. `Engine::round` encodes a whole round in one command buffer: draft steps, then one target pass over the draft tree.
- `src/engine/generator.mm`: text, KV reuse and acceptance. `Generator::park` copies the current chat's KV out of the engine before the idle server frees it, and `unpark` puts it into the next one. `src/sample/`: the sampler chain and the exact acceptance rule (`accept_draft`).
- `src/server/`: HTTP, llama.cpp's API and the settings, which `ServerSettings::parse` checks at startup. All terminal output of the server goes through `src/server/console.cpp`, because a status line may have to be erased first.
- `extension/` is the SillyTavern extension. It is plain JavaScript and only talks to SillyTavern's own functions.
- `sillytavern/` has the settings to import into SillyTavern, with and without thinking. They follow the model author's templates. `docs/guide/build.py` builds `docs/lunelight-sillytavern.pdf` from them, `docs/summary/build.py` the project summary.
- `src/model/quant.h` defines the weight format, `src/model/calibrate.cpp` the calibrated rounding, `src/model/source.cpp` the renaming and reordering of the published weights.

**The draft tree is chosen on the GPU.** Each drafter step samples up to 4 siblings without replacement per node, `draft_grow` keeps the 16 most promising nodes, and the target checks all of them in one pass. The estimate that ranks nodes may depend only on the drafter's distribution, never on which token was sampled. Otherwise acceptance is no longer exact.

**The KV cache has 8 bits** and one float scale per vector. K is int8. V is uint8 (value + 128), divided by fixed factors per dim (`kv_factors`), because a few dims are much larger than the rest. Attention runs in chunks of 64 keys: 8-bit scores, then `exp(score) * scale of V` rounded to uint8, then an 8-bit product with V. `matmul2d` only multiplies signed with signed or unsigned with unsigned, so sums stored next to the vectors correct for the added 128.

**Weights are 4-bit with 6 bits for what matters.** `layout.bin` sorts the 5376 residual dims (one order for all layers) and each layer's neurons by importance, ascending. A matrix then keeps 6 bits only in its last input tiles or last output panels: `[4, IN, OUT]` in a recipe. Everything that compares with published weights must apply this order (`src/model/source.cpp`).

**The drafter scores only common tokens in English text.** Its output matrix is stored with 86,944 common tokens first (`scripts/make_draft_words.py`, `Engine::draft_tokens()`), and `Generator::english` decides per prompt whether they are enough. Draft logits are in that order, not in the order of token ids.

**DRY differs from llama.cpp in two ways** (`Sampler::find_repeats`): control tokens are never penalized, and thoughts are left out on both sides. A range of 0 turns it off, which is SillyTavern's default. The presets use an allowed length of 3: with 2 it pushes against 15% of the tokens of an ordinary chat and breaks phrases such as "as soon as".

**Rounds are encoded ahead.** While the GPU runs a round, the CPU encodes the next one for all start positions it could have (`Pass::slack`). Whatever depends on the result is read from `RoundArgs` and `PassArgs` buffers, so do not put such values into `setBytes`.

## Architecture constraints

- **Decode is bandwidth-bound.** Every pass reads all weights once. Measured GPU read bandwidth is ~593 GB/s when the 32 lanes of a simdgroup read adjacent 16-byte vectors, but only 380-450 GB/s when each thread walks its own contiguous block. Weight layout and kernel access pattern must follow the first form.
- **Verification has a free width of 16 rows.** With our kernels a pass over 1 to 16 rows costs the same (measured), because an accelerator tile is 16 rows high. The draft tree therefore has 16 nodes (`LUNE_NODES`).
- **Speculation must be exact under sampling.** Accept or reject against the target's post-sampler distribution and resample from the residual on rejection. Apply the same sampler chain to the drafter. Greedy-match acceptance is a bug here, not a simplification.
- **Sliding KV cannot be rewound past its ring.** SillyTavern edits the prompt near the end on most turns (author's note, lorebook, swipes), so the rings have 4096 cells: an edit up to 3072 tokens back costs only what follows it, an earlier one a full prefill. After an idle unload it is 1536 tokens, because `park` keeps only the newest 2560 sliding slots. Global KV is append-only and can be truncated freely.
- **Long context changes the balance.** At 60K, llama.cpp's draft round costs 2.8x a plain step and speculation becomes a net loss. Benchmark every decode change at 60K as well as 2K.
- **No allocation after startup**, except that the server frees the whole model after `idle_minutes` without a request (default 10, 0: never) and loads it again for the next one. In between it keeps the KV of the current chat in ordinary memory, up to 2.8 GB at 64K. All weights, KV, scratch and I/O staging are reserved up front. `maxBufferLength` is 30.15 GB, so weights may need more than one buffer. Enforce the budget in our own code, because Metal will not protect the system from overcommit: `iogpu.wired_limit_mb` is raised on this machine (43008, earlier 49152, which is all of RAM).
- **Wiring nearly all RAM panics the kernel** ("watchdog timeout: no checkins from watchdogd"). It happened twice when an MLX script wired 47 GB. Any script that puts a large model on the GPU must cap its own memory and call `guard.start()` from `scripts/guard.py`.
- **Quality checks need layer streaming.** The bf16 model is 61 GB and does not fit in RAM. Reference logits are computed by streaming layers from SSD over a batch of sequences.

## Metal notes

- Neural Accelerators are programmed through `MetalPerformancePrimitives` `matmul2d` in shaders. Read the header in the installed SDK before writing kernels (`xcrun --show-sdk-path`, then `System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h`). It lists the supported type combinations, including `bfloat x int4b_format -> bfloat` and `int8 x int4b_format`.
- A cooperative tensor's elements are spread over the 32 lanes in an undocumented order. `Lane`, `vector_row` and `vector_col` in `kernels/engine.metal` encode it, and the test `engine_lane_layout` fails if a macOS update changes it.
- Native scale planes on tensors (macOS 27) support only one power-of-two (`UE8M0`) scale per 32 elements. Affine or fp16 group scales must be applied in the shader.
- Prior art worth reading first: MLX `quantized_nax.h` and `steel_gemm_thin_nax.h`, and the MIT-licensed `kekke-9NC/m5progemma4`, an M5 Pro engine for Gemma 4 12B.

## SillyTavern contract

The server imitates llama.cpp's server, with SillyTavern's API type set to "llama.cpp".

- Endpoints it calls: `GET /v1/models` (must return a `data` array), `GET /props` (must include `chat_template`), `POST /tokenize` with `{content}` returning `{tokens}`, `POST /completion`, and `/slots`.
- Streaming is SSE. Each event carries `content`; `index` > 0 means an extra swipe.
- `/completion` prompts contain literal control tokens such as `<|turn>`, which must parse as special tokens. Do not add a second BOS. `/tokenize` parses special tokens but adds none by default.
- Requests carry many samplers at once and several aliases for the same value. `samplers` gives the order, `logit_bias` is an array of `[id, value]` pairs where `false` means ban. Fields for unsupported features (XTC, `grammar`, `json_schema`) can be present; if a request sets one to a non-neutral value, report it in the log instead of ignoring it silently.
- SillyTavern shows the model's empty thought block as text unless the reasoning template "Gemma 4" and Auto-Parse are on.
- A character's lorebook changes the *start* of the prompt whenever other entries match, which costs a new prefill. The extension therefore continues the last prompt word for word for its summary. `generateRaw` puts the user's name in front of a plain string, so pass a system message.
- To test, run a copy of SillyTavern with `--dataRoot` and `--configPath` in a scratch folder. Never use the user's own data.
- A closed connection is the stop button. Cancel within one round and keep the KV.
