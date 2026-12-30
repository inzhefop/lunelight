# Lunelight against llama.cpp

Measured 2026-12-30 on the same machine with the same prompts and sampling (temperature 1, min-p 0.05, 256 tokens, two seeds). Lunelight with `lunelight.bin` (20.5 GB including the drafter), llama.cpp with its best setting per row. Details on llama.cpp below.

| Context | Reply type | llama.cpp | Lunelight | Factor |
|---|---|---:|---:|---:|
| 2K | no thinking | 24.2 | **50.5** | 2.1x |
| 2K | thinking | 32.3 | **65.6** | 2.0x |
| 16K | no thinking | 17.6 | **45.9** | 2.6x |
| 16K | thinking | 24.6 | **58.9** | 2.4x |
| 60K | no thinking | 11.2 | **32.5** | 2.9x |
| 2K | no thinking, without drafter | 15.9 | 18.6 | 1.2x |

- The table is from before two attention speedups on the same day (docs/PLAN.md, M8). In alternating runs against that version, with a browser also using the GPU, replies at 2K are 6% faster (53.6 against 50.6 tok/s, three runs each). At 60K the round time in `lune-bench` is about 15% lower; real replies there gained 1 to 16% in three noisy comparisons. The table has not been measured again on a quiet machine.
- Prompt reading over the full 59K prompt: 403-446 tok/s against 252, so about 2.3 instead of 3.9 minutes.
- Heat matters. With breaks between runs, 2K without thinking reaches 52-53 tok/s, right after a long job 44-49. With thinking, five seeds in a row (minutes of full load) averaged 54 instead of 61-66. Earlier 60K runs on a hotter machine gave 27.3 to 30.0.
- `fast.bin` (18.8 GB): 56 tok/s where `lunelight.bin` reaches 52 in alternating runs.

## Quality

KL divergence from the unquantized model on six texts, lower is better. "Best 95%" leaves out the few words where the model itself is unstable (see CLAUDE.md).

| Version | Size | KL, best 95% | KL, all | Same top token |
|---|---:|---:|---:|---:|
| llama.cpp Q5_K_M | 21.9 GB | 0.0154 | **0.0519** | **93.7%** |
| `quality.bin` | 22.2 GB | **0.0151** | 0.0933 | 93.3% |
| `lunelight.bin` | 20.5 GB | 0.0218 | 0.0886 | 93.0% |
| `fast.bin` | 18.8 GB | 0.0319 | 0.1252 | 91.1% |

Our sizes include the drafter (0.5 GB), llama.cpp's does not. `quality.bin` is on par with Q5_K_M rather than better: it leads by 0.0003 in one measure, after picking the better of two candidates on the same texts, and trails in the other two. It takes 65 ms per round where `lunelight.bin` takes 61.5 (alternating runs at 2K). To use it, set `"weights": "models/lunelight/quality.bin"` in `lunelight.json`. On real text the difference is small: `lunelight.bin` loses 2.7817 nats per token, the unquantized model 2.7797.

# Baseline: llama.cpp on this machine

Measured 2026-12-29/30 on the M5 Max (40-core GPU, 48 GB, macOS 27.3.1, high power mode).
llama.cpp fb37e36ad, 2026-12-29, Metal tensor API on. Target: LuneLight v1.1 Q5_K_M (21.85 GB). Drafter: Scotoma-2 MTP Q8_0.
Temperature 1, min-p 0.05, 256 tokens per run, fp16 KV, micro-batch 2048. Prompts: `bench/prompts.json`.
Raw data: `bench/baseline-*.json`. Scripts: `scripts/bench_llama.py`.

## Decode speed (tok/s)

| Context | Reply type | No drafter | 4 drafts | 6 drafts | 8 drafts |
|---|---|---:|---:|---:|---:|
| 2K | no thinking | 15.9 | 22.4 | **24.2** | 16.9 |
| 2K | thinking | 16.1 | 30.0 | **32.3** | 24.8 |
| 16K | no thinking | 14.9 | | **17.6** | |
| 16K | thinking | | | **24.6** | |
| 60K | no thinking | **11.2** | | 9.4 | |

Drafts are sampled (`--spec-draft-sampling probabilistic`). Greedy drafting was slower at 3, 4 and 6 drafts (6 drafts: 22.7 against 27.6 tok/s over all 2K runs).

## Cost per round

| Context | No drafter | 6 drafts | Ratio | Tokens per round, no thinking |
|---|---:|---:|---:|---:|
| 2K | 63 ms | 114 ms | 1.8x | 2.75 |
| 16K | 67 ms | 149 ms | 2.2x | 2.61 |
| 60K | 89 ms | 248 ms | 2.8x | 2.34 |

## Prefill

About 390 tok/s at 2K, 370-405 at 16K, and 252 over the full 59K prompt, which takes 3.9 minutes.

## Reading the numbers

- Plain decoding reaches 16-17 tok/s where bandwidth allows about 27. llama.cpp uses roughly 60% of the measured 593 GB/s.
- Going from 6 to 8 drafts raises the round from 114 to about 148 ms. That fits a step in cost once a pass has more than 8 rows.
- At 60K the drafter makes llama.cpp slower. Acceptance drops only from 30% to 23%, so the cause is mainly the cost of a round.

## Limits

- One or two seeds per prompt, and both long contexts come from the same story. Treat differences under about 10% as noise.

# Baseline: MLX

mlx-vlm with the same prompts, sampling and drafter, 2K only, one seed. 4-bit weights with a scale and bias per 32 (21 GB). Raw data: `bench/baseline-mlx-2k.json`, script: `scripts/bench_mlx.py`.

| Reply type | No drafter | Block of 5 | Block of 7 |
|---|---:|---:|---:|
| no thinking | **18.5** | 16.3 | 16.4 |
| thinking | 17.9 | **19.9** | 19.8 |

- Plain decoding is a little faster than llama.cpp's, drafting much slower (llama.cpp: 24.2 and 32.3).
- A blog post reports 44.5 tok/s with MLX plus MTP for Gemma 4 31B on an M5 Max. Its quant, prompts and sampling are unknown. On our prompts at temperature 1 we could not reproduce anything close to it.
- MLX wired 47 GB in two early runs and made the Mac restart. Always run it with a memory limit and `scripts/guard.py`.
