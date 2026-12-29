"""Measures llama.cpp on bench/prompts.json. Usage: bench_llama.py OUT.json SUITE  (SUITE: draft | long)

draft: 2K prompts across drafting settings. long: 16K and 60K prompts, with and without the drafter.
An optional third argument such as 8:probabilistic replaces the suite's configurations.

Plain decoding speed does not depend on thinking, so it is measured without. At 60K, two seeds without
thinking replace the thinking run, because that would need a second full prefill.
"""
import json, sys, time
from llama import ROOT, Server, render

SUITES = {
    "draft": ([(None, "-")] + [(n, s) for s in ("greedy", "probabilistic") for n in (3, 4, 6, 8)], ("2k",), 2048 * 2),
    "long": ([(None, "-"), (6, "probabilistic")], ("16k", "60k"), 65536),
}
TOKENS = 256


def main():
    out, suite = sys.argv[1], sys.argv[2]
    configs, sizes, ctx = SUITES[suite]
    if len(sys.argv) > 3:
        n, s = sys.argv[3].split(":")
        configs = [(int(n), s)]
    prompts = [p for p in json.loads((ROOT / "bench/prompts.json").read_text()) if p["name"].endswith(sizes)]
    rows = []
    for draft, sampling in configs:
        with Server(ctx=ctx, draft=draft, sampling=sampling) as srv:
            srv.complete("Hello", 16)  # warm up pipelines
            for p in prompts:
                runs = [("nothink", 7), ("nothink", 8)] if draft is None or p["name"].endswith("60k") else \
                       [("nothink", 7), ("think", 7)]
                for mode, seed in runs:
                    r = srv.complete(render(p["system"], p["turns"], mode), TOKENS, seed=seed, ignore_eos=True)
                    t = r["timings"]
                    rows.append({"draft": draft, "sampling": sampling, "prompt": p["name"], "mode": mode, "seed": seed,
                                 "decode_tps": t["predicted_per_second"], "prefill_n": t["prompt_n"],
                                 "prefill_tps": t["prompt_per_second"], "drafted": t.get("draft_n", 0),
                                 "accepted": t.get("draft_n_accepted", 0), "n": t["predicted_n"]})
                    x = rows[-1]
                    print(f"draft={draft} {sampling:13} {x['prompt']:12} {mode:8} {x['decode_tps']:6.1f} tok/s  "
                          f"accept {x['accepted']}/{x['drafted']}  prefill {x['prefill_n']} @ {x['prefill_tps']:.0f}", flush=True)
    (ROOT / out).write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "rows": rows}, indent=1) + "\n")


main()
