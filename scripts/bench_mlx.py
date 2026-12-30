"""Measures mlx-vlm on bench/prompts.json with the same settings as bench_llama.py.

Usage: third_party/mlx-venv/bin/python scripts/bench_mlx.py OUT.json SIZES BLOCKS [MODES]
  SIZES: comma-separated, e.g. 2k or 16k,60k    BLOCKS: draft block sizes, 0 = no drafter, e.g. 0,5,7
  MODES: nothink,think (default) or one of them
"""
import json, pathlib, sys, time

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate.ar import generate_step
from mlx_vlm.speculative.drafters import load_drafter

import guard
from llama import ROOT, render

TOKENS = 256
GB = 10**9


def run(model, drafter, ids, block, seed):
    mx.random.seed(seed)
    extra = {"draft_model": drafter, "draft_kind": "mtp", "draft_block_size": block} if block else {}
    start, first, n = time.perf_counter(), None, 0
    for _ in generate_step(mx.array([ids]), model, None, None, max_tokens=TOKENS, temperature=1.0, min_p=0.05,
                           top_p=1.0, top_k=0, **extra):
        n += 1
        if first is None:
            first = time.perf_counter()
    return n, time.perf_counter() - first, first - start


def main():
    out, sizes = sys.argv[1], tuple(sys.argv[2].split(","))
    blocks = [int(b) for b in sys.argv[3].split(",")]
    modes = (sys.argv[4] if len(sys.argv) > 4 else "nothink,think").split(",")
    # Pin the model like stream_generate does, but with a cap. MLX's own wired_limit() allows all of RAM, and its
    # buffer cache is unlimited by default. Together they wired 47 GB and panicked the kernel.
    guard.start()
    mx.set_memory_limit(38 * GB)
    mx.set_cache_limit(2 * GB)
    mx.set_wired_limit(36 * GB)
    model, processor = load(str(ROOT / "models/G4-LuneLight-v1.1-31B-mlx-4bit-gs32"))
    drafter, kind = load_drafter(str(ROOT / "models/Scotoma-2-31B-MTP"), "mtp")
    tokenizer = getattr(processor, "tokenizer", processor)
    prompts = [p for p in json.loads((ROOT / "bench/prompts.json").read_text()) if p["name"].endswith(sizes)]
    rows = []
    run(model, drafter, [2, 9259, 1902], 5, 0)  # warm up both models
    measure(model, drafter, tokenizer, prompts, modes, blocks, rows)
    (ROOT / out).write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "rows": rows}, indent=1) + "\n")


def measure(model, drafter, tokenizer, prompts, modes, blocks, rows):
    for p in prompts:
        for mode in modes:
            ids = [2] + tokenizer.encode(render(p["system"], p["turns"], mode), add_special_tokens=False)
            for block in blocks:
                n, seconds, prefill = run(model, drafter, ids, block, 7)
                rows.append({"block": block, "prompt": p["name"], "mode": mode, "seed": 7, "n": n,
                             "decode_tps": (n - 1) / seconds, "prefill_n": len(ids), "prefill_tps": len(ids) / prefill})
                x = rows[-1]
                print(f"block={block} {x['prompt']:12} {mode:8} {x['decode_tps']:6.1f} tok/s  n={n}  "
                      f"prefill {len(ids)} @ {x['prefill_tps']:.0f}  peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
                mx.clear_cache()


main()
