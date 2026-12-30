"""Compares two MTP drafters position by position: tokens per round with a tree of 16 nodes and the overlap per draft.
Usage: drafter_compare.py EXPORT_DIR DRAFTER_A DRAFTER_B   (folders with model.safetensors; third_party/mlx-venv/bin/python)"""
import json, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

import dflash as d
from dflash import guard, length, mtp, tree_mtp

mtp.STEPS = STEPS = 12
guard.start()
mx.set_memory_limit(22 << 30), mx.set_cache_limit(2 << 30), mx.set_wired_limit(22 << 30)
index = json.loads((mtp.ROOT / "models/G4-LuneLight-v1.1-31B/model.safetensors.index.json").read_text())["weight_map"]
name = "model.language_model.embed_tokens.weight"
embed = mx.load(str(mtp.ROOT / "models/G4-LuneLight-v1.1-31B" / index[name]))[name]
drafters = []
for folder in sys.argv[2:4]:
    w = mx.load(f"{folder}/model.safetensors")
    drafters.append((w, w.pop("model.embed_tokens.weight")))
every = []
for path in sorted(Path(sys.argv[1]).glob("*.bin")):
    t = mtp.load(path)
    both = []
    for w, head in drafters:
        lengths, overlap = [], []
        for part in range(6):  # 6 x 256 start positions, the same for both
            batch = mtp.make_batch(t, np.random.default_rng(part), 256)
            real = t["tokens"][np.array(batch["positions"])[:, None] + 1 + np.arange(STEPS)].tolist()
            real = [r + [-1] * (d.STEPS - STEPS) for r in real]
            lengths += [length(n, r) for n, r in zip(tree_mtp(w, head, embed, batch, 8), real)]
            o = mtp.overlaps(w, (head, embed), batch)
            mx.eval(o)
            overlap.append(np.array(o)[:5])
        both.append((np.array(lengths, float), np.concatenate(overlap, 1)))
    a, b = both
    every.append((a[0], b[0]))
    print(f"{path.stem:12} tokens per round {a[0].mean():.3f} -> {b[0].mean():.3f}  overlap {a[1].mean(1).round(3).tolist()} -> {b[1].mean(1).round(3).tolist()}", flush=True)
a, b = (np.concatenate([e[i] for e in every]) for i in (0, 1))
diff = [(y - x).mean() for x, y in every]
print(f"all {a.mean():.3f} -> {b.mean():.3f} ({100 * (b.mean() / a.mean() - 1):+.1f}%), per text {[round(float(x), 3) for x in diff]}, standard error over positions about {(b - a).std() / len(a) ** 0.5:.3f}")
