# Lunelight plan

Goal: the fastest roleplay generation possible for LuneLight v1.1 31B on an M5 Max (40-core GPU, 48 GB), at a quality close to the original weights.

Numbers are marked **measured** (on this machine), **published** (someone else's hardware or model) or **projected** (our arithmetic, to be replaced by measurements).

## 1. Where the speed comes from

A decode pass has to read every weight once, so bandwidth divided by model size is a hard ceiling for plain decoding.

| Model file | Size | Ceiling at 593 GB/s |
|---|---:|---:|
| IQ4_XS | 16.7 GB | 35 tok/s |
| Q4_K_M | 18.7 GB | 32 tok/s |
| **Our mix, ~5.2 bits** | **~20 GB** | **~30 tok/s** |
| Q5_K_M | 21.9 GB | 27 tok/s |
| Q6_K | 25.2 GB | 24 tok/s |
| Q8_0 | 32.6 GB | 18 tok/s |

Bandwidth is **measured**: 593 GB/s with simd-interleaved reads, 380-450 GB/s with per-thread contiguous reads. File sizes are the published GGUFs.

The only way past the ceiling is to get more than one token out of each pass. That makes speculative decoding the main lever, and everything else supports it.

**Why MTP is the primary drafter.** Scotoma-2 is the base of the merge behind LuneLight, so its drafter is a close match. It shares the target's KV, so it adds no prefill or KV memory.

| Evidence | Roleplay result | Source |
|---|---|---|
| This drafter, temperature 1, 4 drafts | 11.0 to 23.1 tok/s (2.1x), 39% accepted | published, DGX Spark, Scotoma-2 |
| DFlash2, greedy | 1.74x, 2.65 tokens per pass | published, RTX 4090, stock Gemma 4 |
| N-gram lookup | 0.998x overall | published, same RTX 4090 run |

The first two rows come from different setups, so they suggest an order and do not prove it. Section 6 has our own test of DFlash.

**Projection.** One round is about 37 ms to read 20 GB at 90% efficiency, 3-6 ms for long-context KV, and 3-5 ms of drafting: roughly 45-50 ms. At about 2.5 tokens per round that is **about 50 tok/s** at temperature 1. **Measured since:** 54 tok/s without thinking and 74 with thinking at 2K, 36 at 60K. A round takes longer than projected (57 ms at 2K) but yields more tokens (3.1 instead of 2.5). See [BASELINE.md](BASELINE.md).

## 2. Model-specific wins

1. **Global KV cut by 37%, without loss.** Global layers share one projection for K and V, and the K norm is a plain scalar. Storing V plus only the rotated quarter of K takes 5 KB per token per layer instead of 8 KB. At 64K that is 3.4 GB instead of 5.4 GB, and each pass reads that much less.
2. **Fill the free verification width.** An M5 Pro engine measured 39.6 ms for 2 rows, 40.3 ms for 8 and 60.5 ms for 12 (published). Our 8 rows can hold a short chain plus alternative branches (a token tree).
3. **Fused kernels.** Gate, up-projection and GeGLU run in one kernel. The K and Q norms collapse into one scalar.
4. **Small final candidate set.** With min-p 0.05 only a few tokens survive, so the GPU can reduce 262144 logits to a shortlist before sampling.

## 3. Memory budget at 64K

| Item | Size |
|---|---:|
| Target weights, ~5.2 bits | ~20 GB |
| Global KV, V plus rotated K, fp16 (now 8 bits: half) | 3.4 GB |
| Sliding KV, 4096-cell rings, fp16 (now 8 bits: half) | 3.4 GB |
| Drafter, 8-bit | 0.5 GB |
| Scratch, logits, I/O staging | ~1.5 GB |
| **Total** | **~29 GB** (measured now: 24.2 GB at 64K, 26.1 GB at 128K) |

That leaves about 19 GB for macOS, SillyTavern and a browser. A 4096-cell ring allows rewinding up to 3072 tokens without recomputing anything. A plain 1024-cell ring would allow none.

## 4. Prompt cache

*2027-01-01:* the SSD part was built (M5) and later removed at the user's request, to spare the SSD. The server now keeps only the current chat, in memory, also while the model is unloaded.

Cold prefill of a full 64K prompt is projected at 1.5 to 2 minutes, scaled from published M5 Pro results. llama.cpp needs 3.9 minutes for 59K tokens here (measured). Avoiding prefill matters as much as making it fast.

- **In memory:** longest-common-prefix match against the live state. Swipes and regenerations need no prefill.
- **Snapshots:** the sliding state (0.84 GB in fp16) is saved at the end of the system prompt and at turn boundaries. Global KV needs no snapshot, only a length.
- **On SSD:** a content-addressed tree keyed by token-prefix hash, model hash and format version. Global KV is stored in append-only blocks shared by all branches of a chat. Writes happen in the background after generation and never delay a token. Size cap with least-recently-used eviction.
- **Test 8-bit KV** for snapshots, and for live KV, by KL divergence.

Several prefixes must stay resumable at once, because SillyTavern extensions (summaries, expression classification) send unrelated prompts between chat turns.

## 5. Components

| Component | Role |
|---|---|
| Converter | Streams bf16 safetensors to our page-aligned file: permuted, interleaved for the kernels, quantized |
| Tokenizer | Gemma BPE with byte fallback, incremental UTF-8 detokenizer, stop strings |
| Metal core | Pipelines, residency set, argument tables, preallocated arena, prebuilt command buffers |
| Decoder | Draft, verify, accept and rollback loop |
| Sampler | Ordered chain, penalties, bias, exact speculative acceptance |
| KV manager | Rings, the parked chat while idle |
| Server | llama.cpp-compatible HTTP and SSE, one generation at a time, cancel on disconnect |
| SillyTavern extension | Trims old messages in blocks and refreshes the summary at the same moment |
| Bench and eval | Roleplay prompts, per-kernel timing, KL against bf16 |

## 6. Milestones

Each one ends at a gate that must pass before the next starts.

**M0. Baselines and scaffold.** CMake with precompiled Metal libraries, test runner, roleplay benchmark set (with and without thinking; 2K, 16K and 60K context; temperature 1, min-p 0.05). Measure llama.cpp with Q5_K_M and this drafter, and MLX if it loads the pair.
*Gate:* a repeatable baseline table for this machine. This is the number to beat.

**M1. Correct forward pass.** Converter, tokenizer, and simple kernels for target and drafter. Reference logits come from a layer-streaming bf16 script.
*Gate:* tokenizer matches HF on a large mixed corpus. bf16 layer outputs and logits match the reference within float tolerance, including past position 1024 and after a ring wraps.
*Status, 2026-12-30:* gate met. Tokenizer: 26,254 texts, 35.7M tokens, no mismatches. Each layer alone is within 1e-5 of HF and the drafter within 4e-6. A full 1,400-token pass, in one chunk or in chunks of 128 with the ring wrapping, gives logits within 2.4e-4 (KL 5e-9). The reference path reads the published bf16 files directly, so the weight converter moves to M2, where the interleaved layout is defined.

**M2. Fast kernels.** Interleaved weight layout, 1-row and 2-to-8-row matmul, large-batch prefill on the Neural Accelerators, single-pass global attention.
*Gate:* 1-row decode reaches at least 85% of measured bandwidth, and 8 rows cost at most 1.2x of 1 row, both measured at 2K and at 60K. Same outputs as M1.
*Status, 2026-12-30:* kernels done, gate partly met. A pass costs the same for 1 to 16 rows, which beats the second condition. Matrix products reach 450-490 GB/s, 76-83% of the measured bandwidth instead of 85%. A pass takes 44 ms with the 18 GB file and 47-48 ms with the 20 GB file at 2K, and about 22% more at 60K (`lune-bench`, which now fills the KV with random numbers; with an empty KV it skipped the value sums and made 60K look faster).

**M3. Usable in SillyTavern.** Server, sampler chain, streaming, cancel, in-memory prefix reuse, basic statistics page.
*Gate:* a long real chat works, including swipe, edit, continue and stop.
*Status, 2026-12-30:* server, samplers, streaming, stop, edits, swipes and continue work in a test that sends what SillyTavern sends (`lab/server_test.py`). Also tried in SillyTavern 1.20.2 (a copy with empty data, driven through Chrome): connecting, replies, swipe, continue, edit and stop work.

**M4. Speculative decoding.** Drafter loop, exact sampled acceptance, rollback, draft length chosen from drafter confidence.
*Gate:* a statistical test shows the output distribution is unchanged, greedy output matches non-speculative output (apart from documented near-ties), and roleplay speed beats the M0 baseline.
*Status, 2026-12-30:* works, with one correction to the gate. A statistical test covers the exact acceptance, and speed is 2.2x to 3.2x llama.cpp's best setting. Greedy output is not identical with and without drafts: at a few places the model reacts so strongly to rounding that even two passes without drafts disagree. `lune-check greedy` therefore compares drafted rounds, single tokens and plain passes on the same text. Over three weight files, drafted rounds differ from plain passes by a mean KL of 0.007 to 0.017, single tokens by 0.012 to 0.013, so drafting adds no measurable error.

**M5. SSD prompt cache.** Snapshots, block store, eviction, crash safety.
*Gate:* reopening a 60K chat after a restart shows the first token in about a second, and results match a cold prefill within float tolerance.
*Status, 2026-12-30:* works. After a restart, a 16K chat shows its first token in 1.2 s and a 60K chat in 2.3 s instead of over two minutes. The gate asked for about a second at 60K. *2027-01-01:* removed at the user's request, to spare the SSD. Instead the idle server keeps the current chat's KV in memory (`Generator::park`): 1.5 GB at 16K, 2.6 GB at 60K. The next reply starts after 2.1 to 2.2 s including loading the model, with the same text as without the break. A restart or another chat now costs a full prefill.

**M6. Quant tuning.** Measure each tensor group's KL cost per GB, solve for the best mix at ~20 GB, and compare with Q4_K_M, Q5_K_M and Q6_K at equal size. The imatrix uses roleplay text, not generic text.
*Gate:* lower KL than Q5_K_M at a smaller size.
*Status, 2026-12-30:* reached only just, and only with a separate file. `quality.bin` has a KL of 0.0151 with 21.7 GB of target weights, Q5_K_M 0.0154 with 21.85 GB (best 95% of positions). Over all positions it is worse (0.093 against 0.052), so call it on par. The default, `lunelight.bin`, is faster with 20.0 GB and 0.0218. About 0.010 of ours comes from the 8-bit activations and KV that make the engine fast; 6 bits everywhere (24.5 GB) gave 0.0120. An 8-bit head beat a 6-bit head at equal size (0.0151 against 0.0169). `mix.py` estimates 0.0139 for this file, 0.001 too low; at 20 GB it was 0.005 too low.

**M7. SillyTavern extension and full web UI.** The extension keeps the prompt start fixed until the chat nears the limit, then drops a large block (proposed: 16K tokens) and updates the summary in the same turn. The web UI gets settings, a cache browser, and acceptance and timing charts.
*Gate:* in a simulated chat that runs well past 64K, a full prefill happens only on trim turns, and the summary covers every dropped message.
*Status, 2026-12-30:* the extension works in SillyTavern 1.20.2, at 8K and at 64K with 645 messages: the character still knew facts from dropped messages. At 64K the summary prompt reused 64,069 of 64,431 tokens and started after 1.2 s; reading the shortened chat (48.8K tokens) then took 150 s, once, and the next replies started within a second. Not yet run in group chats. The web page shows statistics and changes the settings, including the cache folder and its size; tested in Chrome. It has no cache browser and no charts. *2026-12-31:* the web page was removed at the user's request; settings are only in `lunelight.json`, and the terminal shows the statistics of each reply.

**M8. Experiments.** Keep only what wins on the roleplay benchmark.

| Experiment | Idea | Result |
|---|---|---|
| Token trees | Spend spare verify rows on alternative branches | **Kept.** 16 nodes, chosen on the GPU: 3.2 tokens per round, 4.1 with thinking |
| GPU-resident loop | Accept and start the next round without a CPU round trip | **Kept in part.** Drafting and checking share one command buffer and the next round is encoded ahead. About 0.4 ms of CPU time per round is left |
| 8-bit KV | Halve KV reads at long context | **Kept.** Half the memory. Fixed factors per dim and unsigned attention weights brought the quality back |
| 6 bits for important rows only | Sort dims and neurons, spend bits on the important end | **Kept** |
| Calibrated rounding | Round with real inputs in mind | **Kept** |
| Best guesses instead of sampled ones | Draft the drafter's top tokens | No: the first guess is accepted in 56% of cases instead of 61% (thinking: 71% and 75%) |
| Drafter tuned on LuneLight | Distill on LuneLight's own replies (58 scenes) | No, tried twice. Judged offline with a tree of the likeliest tokens (`lab/drafter_compare.py`) it gains 2.0% tokens per round on the benchmark chats and 3.8% on held-out scenes. In the engine, which samples its guesses, it lost in all four comparisons of 8 seeds (3-14% fewer tokens per round), and other drafter temperatures did not bring it past the original. Half the training texts gave nearly the same offline gain, so more data would not help. Judge drafters in the engine, not offline |
| Drafter with 6 or 4 bits | Read less per draft step | No: over five seeds, 4 bits gave 51.9 instead of 54.7 tok/s without thinking and 55.0 instead of 54.0 with it. 6 bits was slower in both |
| Drafter head shortlist | Avoid the full 262144-token head per draft step | **Kept.** 86,944 tokens cover 99.8% of the target's probability in English. Saves 0.35 ms per draft step, about 3% per round, at the same acceptance (0.633 and 0.634). Texts in which more than 2% of the tokens are missing, such as German or code, use the full head |
| DFlash | Draft a whole block in one pass, from hidden states of six target layers | No, judged offline and not built in. The published drafter for stock Gemma 4 31B on 12 self-play scenes (temperature 1, min-p 0.05), with trees of 16 nodes: 3.01 tokens per round against 3.07 with 4 MTP steps. With measured times for our passes and an assumed 5 ms for a DFlash pass, it is slower in 10 of 12 scenes (median -3.4 tok/s at 2K). The mean is 2 tok/s higher only because of two scenes, one of them stuck in a loop. On a code answer it beats MTP (7.7 against 7.0 with a single chain). Not tested above 2K. DFlash2 has no weights for this model |
| Visibility per chunk | Test which slots a row sees only in chunks at the edges, and use 16 queries per product where that is faster | **Kept.** The test took as long as the product. In three alternating runs against the old engine, rounds at 2K took about 55 instead of 61 ms, with the same tokens |
| Value sums in parts | At 60K, let 4 simdgroups share the values of a chunk, sum 16 parts apart | **Kept** from 25.6K tokens on: 1.4 ms per pass and 5% of prefill time at 60K. With the row above, rounds at 60K took about 73 instead of 86 ms |
| Reading weights ahead | Load the next matrix into the chip's cache during attention | No: the same speed or slower, although a second read of up to 48 MB is about 1.6 times as fast |
| Two weight tiles at once | Start two products before using either | No: 4-7% faster for small matrices alone, slower for large ones, no gain in the engine |
| Skipping more chunks | Raise the limit below which attention ignores a chunk of old tokens (1e-6) | No: at 60K nothing gets faster up to 1e-4, and from 3e-4 on the KL rises to 0.06 and more |
| Scales in 8 bits | One byte (sign and logarithm) instead of fp16 per 64 weights | No: the file is 2.4% smaller, but a round only 1.2% faster (50.5 instead of 51.1 ms at 2K, four alternating runs), and the KL (best 95%) rises from 0.0218 to 0.0290. `fast.bin` buys 6% for 0.0319. New calibration would win back some of it (not tried), at 45-50 minutes per weight file. Next to the weights, the scales break the alignment of the tiles and cost 3%, so they have to sit at the end of each panel. Code: `lab/scales8.patch` |
| DFlash and MTP together | Mix both distributions for the first levels of the tree | No: up to 3.45 tokens per round, but the extra pass costs more than that gains (median -1.9 tok/s for the best mix). Scripts: `lab/dflash.py`, `lab/dflash_mix.py` |

Not planned: Neural Engine or CPU offload (they share the same memory bandwidth), and layer skipping (changes the output).

## 7. Risks

- **Drafting can lose at long context.** At 60K, llama.cpp is slower with the drafter than without. Acceptance falls only a little (30% at 2K, 23% at 60K, without thinking); the cost of each round is what explodes. Multi-row global attention at 60K is therefore a first-class target in M2, and draft length must adapt to context length.
- **Context overflow defeats every prompt cache.** Once a chat exceeds 64K, SillyTavern drops the oldest messages on each turn, which changes the prompt right after the system block and forces a near-complete prefill every time. The extension in M7 trims in large steps instead.
- **Early-prompt changes do the same.** A summary that updates on its own schedule, lorebook entries placed before the chat, vector storage and random macros all invalidate the cache from that point.
- **Thermals.** Long sessions may throttle. Benchmarks must report sustained speed as well as the first run.
- **Wired memory limit.** It was raised on this Mac (43 GB now, earlier all 48 GB), so an oversized allocation can freeze it. The engine checks its own budget at startup.

## 8. Open questions

1. Local only, or reachable from a phone or other devices on the network? The second needs an API key and a bind setting.
2. Are lorebooks, vector storage or group chats in regular use? This decides how many prefixes to keep resident.
3. Is English the only language? It decides the calibration text for the quant.
4. ~~How much SSD space may the cache use?~~ None, the SSD cache was removed.
5. Start at login as a background service, or start by hand?
