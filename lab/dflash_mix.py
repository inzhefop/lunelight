"""Would drafting with DFlash and the MTP drafter together beat either alone? Usage: dflash_mix.py EXPORT_DIR STATES_DIR NAME...
The first `steps` levels of the tree come from the MTP drafter, mixed with DFlash's guess for that position (weight a, in log
space, renormalized); deeper levels come from DFlash alone. Prints tokens per round and the speed that a cost model gives.
"""
import json, math, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

import dflash as d
from dflash import STEPS, best, dflash, guard, keep, length, mtp

TARGET, STEP, BLOCK = 51.0, 2.1, 5.0  # ms at 2K: target pass with 16 rows, one MTP step (both measured), one DFlash pass (estimate)


def tree(w, head, embed, batch, block, steps, a, common=None):
    """block: DFlash logits [anchors, STEPS, vocab] or None. Returns the trees and the mean number of MTP steps that ran."""
    count = len(batch["positions"])
    trees, ran = [[] for _ in range(count)], np.zeros(count)
    level, state = [(i, 1.0, (), int(batch["tokens"][0][i])) for i in range(count)], batch["state"]
    alone = best(block) if block is not None else None
    for depth in range(STEPS if block is not None else steps):
        found = []
        if depth < steps:
            parts = []
            for at in range(0, len(level), 256):
                part = level[at:at + 256]
                rows = mx.array([i for i, *_ in part])
                x = mx.concatenate([embed[mx.array([t for *_, t in part])].astype(mx.float32) * math.sqrt(5376), state[at:at + 256]], -1)
                h, new = mtp.drafter(w, x, batch["kv"], [m[rows] for m in batch["masks"]], batch["positions"][rows])
                logits = mtp.matmul(h, head)
                if block is not None and a:
                    logits = (1 - a) * logits + a * (block[rows, depth] - mx.logsumexp(block[rows, depth], -1, keepdims=True))
                found += zip(*best(logits))
                mx.eval(new)
                parts.append(new)
            new = mx.concatenate(parts)
            ran[sorted({i for i, *_ in level})] += 1
        else:
            found = [(alone[0][i][depth], alone[1][i][depth]) for i, *_ in level]
        source = {}
        for at, ((i, c, path, _), (ids, q)) in enumerate(zip(level, found)):
            for k in range(8):
                trees[i].append((c * q[k], path + (ids[k],)))
                source[i, path + (ids[k],)] = at
        trees = [keep(t) for t in trees]
        # the engine stops when the new nodes together promise less than 0.2 tokens
        level = [(i, c, path, path[-1]) for i, t in enumerate(trees) if sum(c for c, p in t if (i, p) in source) >= 0.2 for c, path in t if (i, path) in source]
        if not level:
            break
        if depth < steps:
            state = new[mx.array([source[i, path] for i, _, path, _ in level])]
    return trees, ran.mean()


def main():
    exports, saved = Path(sys.argv[1]), Path(sys.argv[2])
    guard.start()
    mx.set_memory_limit(22 << 30), mx.set_cache_limit(2 << 30), mx.set_wired_limit(22 << 30)
    base = mx.load(str(mtp.BASE / "model.safetensors"))
    head = base.pop("model.embed_tokens.weight")
    index = json.loads((mtp.ROOT / "models/G4-LuneLight-v1.1-31B/model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    embed = mx.load(str(mtp.ROOT / "models/G4-LuneLight-v1.1-31B" / index[name]))[name]
    w = mx.load(str(mtp.ROOT / "models/gemma-4-31B-it-DFlash/model.safetensors"))
    setups = [(False, s, 0) for s in (2, 3, 4, 6, 12)] + [(True, 0, 0)] + [(True, s, a) for s in (1, 2, 3, 4, 6) for a in (0, 0.3, 0.5)]
    result = {s: [] for s in setups}
    for name in sys.argv[3:]:
        t = mtp.load(exports / f"{name}.bin")
        batch = mtp.make_batch(t, np.random.default_rng(0), 96)
        anchors = np.array(batch["positions"])
        states = mx.array(np.fromfile(saved / f"{name}.states", np.float16).reshape(6, -1, 5376)).astype(mx.float32)
        blocks = []
        for part in np.array_split(np.arange(len(anchors)), 4):
            blocks.append((30 * mx.tanh(mtp.matmul(dflash(w, embed, states, t["tokens"], anchors[part], True, True), embed) / 30)).astype(mx.float16))
            mx.eval(blocks)
        block = mx.concatenate(blocks)
        real = t["tokens"][anchors[:, None] + 1 + np.arange(STEPS)].tolist()
        for s in setups:
            trees, ran = tree(base, head, embed, batch, block if s[0] else None, s[1], s[2])
            result[s].append((np.mean([length(n, r) for n, r in zip(trees, real)]), ran))
        print(name, " ".join(f"{np.mean([x[0] for x in result[s]]):.2f}" for s in setups), flush=True)
    for s in setups:
        tokens, ran = np.mean(result[s], 0)
        ms = TARGET + STEP * ran + BLOCK * s[0]
        print(f"{'DFlash' if s[0] else '      '} {s[1]:2} MTP steps, weight {s[2]}: {tokens:.3f} tokens, {ran:.1f} steps ran, {ms:.1f} ms, {tokens / ms * 1e3:.1f} tok/s")


if __name__ == "__main__":
    main()
