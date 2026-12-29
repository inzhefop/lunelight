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
- llama.cpp may not be the strongest rival. A blog post reports 18.6 tok/s with llama.cpp and 44.5 with MLX plus MTP for Gemma 4 31B on an M5 Max. Quant, prompts and sampling are unknown to us, and we have not reproduced it.
