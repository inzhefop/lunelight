"""Compares the DFlash block drafter with our MTP drafter on the same texts: how likely the target accepts sampled drafts.

Needs `scripts/fetch.sh z-lab/gemma-4-31B-it-DFlash`. Usage: dflash.py EXPORT_DIR STATES_DIR [NAME...]   (third_party/mlx-venv/bin/python; data from lune-export and lune-states)
For each start position both draft along the real text, which the target sampled itself. The overlap sum(min(p, q)) is the
chance that a sampled draft is accepted; "tokens" is the expected length of a round with a single chain of drafts.
"tree" is the length of a round with the drafter's 15 most likely continuations as a tree: how far the real text stays in it.
"""
import json, math, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import guard
import train_drafter as mtp

ROOT, STEPS, ANCHORS = mtp.ROOT, 15, 192
mtp.STEPS = STEPS
norm = mtp.norm


def rope(x, positions):
    f = 1e6 ** (-2.0 * mx.arange(64) / 128)
    angle = positions[..., None].astype(mx.float32) * f
    c, s = mx.cos(angle), mx.sin(angle)
    a, b = x[..., :64], x[..., 64:]
    return mx.concatenate([a * c - b * s, b * c + a * s], -1)


def dflash(w, embed, states, tokens, anchors, scaled, causal):
    """The authors' two implementations differ in the scale of the embeddings; the result is the same.
    Hidden states [anchors, STEPS, 5376] of the block's masked positions. The context is everything before the anchor."""
    n, size = states.shape[1], STEPS + 1
    context = norm(mtp.matmul(mx.concatenate(list(states), -1), w["fc.weight"]), w["hidden_norm.weight"])
    block = np.full((len(anchors), size), 4)
    block[:, 0] = tokens[anchors]
    h = embed[mx.array(block)].astype(mx.float32) * (math.sqrt(5376) if scaled else 1)
    at = mx.array(anchors)[:, None] + mx.arange(size)
    see = mx.broadcast_to((mx.arange(n) < mx.array(anchors)[:, None])[:, None], (len(anchors), size, n))
    for i in range(5):
        p = f"layers.{i}."
        x = norm(h, w[p + "input_layernorm.weight"])
        heads = lambda x, name: mtp.matmul(x, w[p + f"self_attn.{name}_proj.weight"]).reshape(*x.shape[:-1], -1, 128)
        q = rope(norm(heads(x, "q"), w[p + "self_attn.q_norm.weight"]).transpose(0, 2, 1, 3), at[:, None])
        kb = rope(norm(heads(x, "k"), w[p + "self_attn.k_norm.weight"]).transpose(0, 2, 1, 3), at[:, None])
        kc = rope(norm(heads(context, "k"), w[p + "self_attn.k_norm.weight"]).transpose(1, 0, 2), mx.arange(n)[None])
        vb, vc = heads(x, "v").transpose(0, 2, 1, 3), heads(context, "v").transpose(1, 0, 2)
        k, v = (mx.concatenate([mx.broadcast_to(c, (len(anchors), *c.shape)), b], 2) for c, b in ((kc, kb), (vc, vb)))
        own = mx.tril(mx.ones((size, size), mx.bool_)) if causal and i < 4 else mx.ones((size, size), mx.bool_)
        mask = mx.concatenate([see, mx.broadcast_to(own, (len(anchors), size, size))], -1)[:, None]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5, mask=mask)
        h = h + mtp.matmul(a.transpose(0, 2, 1, 3).reshape(len(anchors), size, -1), w[p + "self_attn.o_proj.weight"])
        x = norm(h, w[p + "post_attention_layernorm.weight"])
        g = mtp.matmul(x, w[p + "mlp.gate_proj.weight"])
        h = h + mtp.matmul(g * mx.sigmoid(g) * mtp.matmul(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
        mx.eval(h)
    return norm(h, w["norm.weight"])[:, 1:]


def score(logits, ids, p):
    """Overlap after the engine's sampler chain (temperature 1, min-p 0.05), and whether both agree on the best token."""
    q = mx.softmax(logits, -1)
    q = mx.where(q >= 0.05 * q.max(-1, keepdims=True), q, 0)
    q = q / q.sum(-1, keepdims=True)
    same = q.argmax(-1) == mx.take_along_axis(ids, p.argmax(-1, keepdims=True), -1)[..., 0]
    return mx.minimum(mx.take_along_axis(q, ids, -1), p).sum(-1), same


def keep(nodes):
    """The 15 most likely nodes. A node is (chance, path); a parent is never less likely than its child."""
    return sorted(nodes, reverse=True)[:15]


def length(nodes, real):
    paths = {path for _, path in nodes}
    d = 0
    while d < STEPS and tuple(real[:d + 1]) in paths:
        d += 1
    return 1 + d


def best(logits, count=8):
    q = mx.softmax(logits, -1)
    ids = mx.argpartition(-q, count, -1)[..., :count]
    q = mx.take_along_axis(q, ids, -1)
    mx.eval(ids, q)
    return np.array(ids).tolist(), np.array(q).tolist()


def tree_dflash(logits):
    """One tree per anchor. Each position is drafted independently of the others, so all paths share their candidates."""
    trees = []
    for ids, q in zip(*best(logits)):
        nodes = level = [(1.0, ())]
        for d in range(STEPS):
            level = keep([(c * q[d][k], path + (ids[d][k],)) for c, path in level for k in range(8)])
            nodes = nodes + level
        trees.append(keep([n for n in nodes if n[1]]))
    return trees


def tree_mtp(w, head, embed, batch, steps=12):
    anchors = len(batch["positions"])
    trees = [[] for _ in range(anchors)]
    level = [(a, 1.0, (), int(batch["tokens"][0][a])) for a in range(anchors)]
    state = batch["state"]
    for _ in range(steps):
        parts, found = [], []
        for at in range(0, len(level), 256):
            part = level[at:at + 256]
            rows = mx.array([a for a, *_ in part])
            x = mx.concatenate([embed[mx.array([t for *_, t in part])].astype(mx.float32) * math.sqrt(5376), state[at:at + 256]], -1)
            h, new = mtp.drafter(w, x, batch["kv"], [m[rows] for m in batch["masks"]], batch["positions"][rows])
            found += zip(*best(mtp.matmul(h, head)))
            mx.eval(new)
            parts.append(new)
        new = mx.concatenate(parts)
        source = {}
        for i, ((a, c, path, _), (ids, q)) in enumerate(zip(level, found)):
            for k in range(8):
                trees[a].append((c * q[k], path + (ids[k],)))
                source[a, path + (ids[k],)] = i
        trees = [keep(t) for t in trees]
        level = [(a, c, path, path[-1]) for a, t in enumerate(trees) for c, path in t if (a, path) in source]
        if not level:
            break
        state = new[mx.array([source[a, path] for a, _, path, _ in level])]
    return trees


def main():
    exports, saved, only = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    guard.start()
    mx.set_memory_limit(22 << 30)
    mx.set_cache_limit(2 << 30)
    mx.set_wired_limit(22 << 30)
    base = mx.load(str(mtp.BASE / "model.safetensors"))
    head = base.pop("model.embed_tokens.weight")
    index = json.loads((ROOT / "models/G4-LuneLight-v1.1-31B/model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    embed = mx.load(str(ROOT / "models/G4-LuneLight-v1.1-31B" / index[name]))[name]
    w = mx.load(str(ROOT / "models/gemma-4-31B-it-DFlash/model.safetensors"))
    variants = {f"DFlash {'scaled' if s else 'raw'} {'causal' if c else 'full'}": (s, c) for s, c in ((True, True), (True, False))}
    total = {}
    for path in sorted(exports.glob("*.bin")):
        if only and path.stem not in only:
            continue
        t = mtp.load(path)
        rng = np.random.default_rng(0)
        batch = mtp.make_batch(t, rng, ANCHORS)
        anchors = np.array(batch["positions"])
        states = np.fromfile(saved / f"{path.stem}.states", np.float16).reshape(6, -1, 5376)[:, :t["n"]]
        assert np.isfinite(states).all() and states.shape[1] == t["n"]
        result, state = {}, batch["state"]
        rows = []
        for d in range(STEPS):
            x = mx.concatenate([embed[batch["tokens"][d]].astype(mx.float32) * math.sqrt(5376), state], -1)
            h, state = mtp.drafter(base, x, batch["kv"], batch["masks"], batch["positions"])
            rows.append(score(mtp.matmul(h, head), batch["ids"][d], batch["p"][d]))
            mx.eval(rows, state)
        result["MTP"] = [np.stack([np.array(r[k]) for r in rows], 1) for k in (0, 1)]
        real = t["tokens"][anchors[:, None] + 1 + np.arange(STEPS)].tolist()
        lengths = {"MTP": [length(n, r) for n, r in zip(tree_mtp(base, head, embed, batch), real)]}
        for name, options in variants.items():
            rows, trees = [], []
            for part in np.array_split(np.arange(len(anchors)), 6):
                h = dflash(w, embed, mx.array(states).astype(mx.float32), t["tokens"], anchors[part], *options)
                logits = 30 * mx.tanh(mtp.matmul(h, embed) / 30)
                rows.append(score(logits, batch["ids"][:, mx.array(part)].transpose(1, 0, 2), batch["p"][:, mx.array(part)].transpose(1, 0, 2)))
                mx.eval(rows)
                trees += tree_dflash(logits)
            lengths[name] = [length(n, r) for n, r in zip(trees, real)]
            result[name] = [np.concatenate([np.array(r[k]) for r in rows]) for k in (0, 1)]
        print(path.stem, t["n"], " ".join(f"{k}: {1 + np.cumprod(v[0], 1).sum(1).mean():.2f} tree {np.mean(lengths[k]):.2f}" for k, v in result.items()), flush=True)
        for k, v in result.items():
            total.setdefault(k, []).append([*v, np.array(lengths[k])])
    print("\nall texts: tokens per round sampled | greedy | tree | overlap at drafts 1-8")
    for k, v in total.items():
        o, same, tree = (np.concatenate([x[i] for x in v]) for i in range(3))
        print(f"{k:22} {1 + np.cumprod(o, 1).sum(1).mean():.3f} | {1 + np.cumprod(same, 1).sum(1).mean():.3f} | {tree.mean():.3f} | {o.mean(0)[:8].astype(float).round(3).tolist()}")


if __name__ == "__main__":
    main()
