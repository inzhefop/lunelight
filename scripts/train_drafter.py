"""Fine-tunes the drafter on LuneLight's own outputs, for more accepted drafts. Every draft is still checked exactly, so this
changes speed only, never the text's distribution.

Usage: train_drafter.py DATA_DIR OUT_DIR MINUTES [LR]    (third_party/mlx-venv/bin/python; data from lune-export)
The loss is -log of the overlap sum(min(p, q)), which is the chance that a sampled draft is accepted, over chains of drafts.
"""
import json, math, random, shutil, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "models/Scotoma-2-31B-MTP"
STEPS, ANCHORS, WINDOW = 5, 256, 1025
HELD_OUT = 6
DECAY = 0.01  # weight decay
CANDIDATES = 24  # most target candidates per position that enter the loss

# Stored dim d of a global head is dim SOURCE[d] in Hugging Face's order.
SOURCE = np.array([d if d < 64 else d + 192 if d < 128 else d - 64 if d < 320 else d for d in range(512)])


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    at = 0

    def take(dtype, *shape):
        nonlocal at
        count = int(np.prod(shape))
        size = count * np.dtype(dtype).itemsize
        out = np.frombuffer(raw, dtype, count, at).reshape(shape)
        at += size
        return out

    n = int(take(np.int32, 1)[0])
    text = {"n": n, "tokens": take(np.int32, n), "hidden": take(np.float16, n, 5376)}
    text["k0"], text["v0"] = take(np.float16, 16, n, 256), take(np.float16, 16, n, 256)
    k, v = take(np.float16, 4, n, 128), take(np.float16, 4, n, 512)
    scale = float(take(np.float32, 1)[0])
    k = np.concatenate([k, v[:, :, 128:] * np.float16(scale)], -1)
    text["k1"], text["v1"] = np.empty_like(k), np.empty_like(v)
    text["k1"][:, :, SOURCE], text["v1"][:, :, SOURCE] = k, v
    start = take(np.int32, n + 1)
    ids, p = take(np.int32, int(start[-1])), take(np.float32, int(start[-1]))
    text["ids"], text["p"] = np.zeros((n, CANDIDATES), np.int32), np.zeros((n, CANDIDATES), np.float32)
    for i in range(n):
        m = min(int(start[i + 1] - start[i]), CANDIDATES)
        text["ids"][i, :m], text["p"][i, :m] = ids[start[i]:start[i] + m], p[start[i]:start[i] + m]
    return text


def norm(x, w=None):
    x = x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + 1e-6)
    return x if w is None else x * w


def rope(q, positions, dim, theta, rotated):
    """q: [heads, rows, dim] in Hugging Face's order: dim i pairs with i + dim / 2."""
    f = theta ** (-2.0 * mx.arange(rotated // 2) / dim)
    f = mx.concatenate([f, mx.zeros(dim // 2 - rotated // 2)])
    angle = positions[:, None].astype(mx.float32) * f
    c, s = mx.cos(angle), mx.sin(angle)
    a, b = q[..., : dim // 2], q[..., dim // 2:]
    return mx.concatenate([a * c - b * s, b * c + a * s], -1)


def matmul(x, w):
    return (x.astype(mx.bfloat16) @ w.astype(mx.bfloat16).T).astype(mx.float32)


def drafter(w, x, kv, masks, positions):
    h = matmul(x, w["pre_projection.weight"])
    for i in range(4):
        p = f"model.layers.{i}."
        full = i == 3
        dim, heads = (512, 4) if full else (256, 16)
        q = matmul(norm(h, w[p + "input_layernorm.weight"]), w[p + "self_attn.q_proj.weight"]).reshape(-1, 32, dim).transpose(1, 0, 2)
        q = norm(q, w[p + "self_attn.q_norm.weight"])
        q = rope(q, positions, dim, 1e6 if full else 1e4, 128 if full else 256)
        k, v = kv[full]
        q = q.reshape(1, heads, -1, dim)  # queries of the heads that share KV: [kv head, per kv * rows, dim]
        mask = mx.tile(masks[full], (32 // heads, 1))
        a = mx.fast.scaled_dot_product_attention(q.astype(mx.float16), k[None], v[None], scale=1.0, mask=mask).astype(mx.float32)
        a = a.reshape(32, -1, dim).transpose(1, 0, 2).reshape(-1, 32 * dim)
        h = h + norm(matmul(a, w[p + "self_attn.o_proj.weight"]), w[p + "post_attention_layernorm.weight"])
        y = norm(h, w[p + "pre_feedforward_layernorm.weight"])
        g = matmul(y, w[p + "mlp.gate_proj.weight"])
        g = 0.5 * g * (1 + mx.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g * g * g)))
        y = matmul(g * matmul(y, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
        h = (h + norm(y, w[p + "post_feedforward_layernorm.weight"])) * w[p + "layer_scalar"]
    h = norm(h, w["model.norm.weight"])
    return h, matmul(h, w["post_projection.weight"])


def overlaps(w, frozen, batch, temperature=1.0):
    """[steps, anchors]: chance that the target accepts a draft sampled at each step of a chain along the real text."""
    head, embed = frozen
    state, out = batch["state"], []
    for d in range(STEPS):
        x = mx.concatenate([embed[batch["tokens"][d]].astype(mx.float32) * math.sqrt(5376), state], -1)
        h, state = drafter(w, x, batch["kv"], batch["masks"], batch["positions"])

        def score(h, ids, p):
            q = matmul(h, head) / temperature
            q = mx.exp(mx.take_along_axis(q, mx.stop_gradient(ids), 1) - mx.logsumexp(q, -1, keepdims=True))
            return mx.minimum(q, p).sum(-1)

        out.append(mx.checkpoint(score)(h, batch["ids"][d], batch["p"][d]))
    return mx.stack(out)


def make_batch(t, rng, count=ANCHORS):
    n = t["n"]
    anchors = np.sort(rng.choice(np.arange(32, n - STEPS), min(count, n - STEPS - 32), replace=False))
    slots = np.arange(n)[None]
    see = slots < anchors[:, None]
    masks = [mx.array(see & (slots >= anchors[:, None] - WINDOW)), mx.array(see)]
    rows = anchors[None] + np.arange(STEPS)[:, None]
    return {"state": mx.array(t["hidden"][anchors - 1].astype(np.float32)), "positions": mx.array(anchors), "masks": masks,
            "kv": [(mx.array(t["k0"]), mx.array(t["v0"])), (mx.array(t["k1"]), mx.array(t["v1"]))],
            "tokens": mx.array(t["tokens"][rows]), "ids": mx.array(t["ids"][rows]), "p": mx.array(t["p"][rows])}


def main():
    data, out, minutes = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    rate = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-5
    guard.start()
    mx.set_memory_limit(22 << 30)
    mx.set_cache_limit(2 << 30)
    mx.set_wired_limit(22 << 30)
    files = sorted(data.glob("*.bin"))
    random.Random(1).shuffle(files)
    test, train = files[:HELD_OUT], files[HELD_OUT:]
    if len(sys.argv) > 5:  # another folder with the held-out texts
        test, train = sorted(Path(sys.argv[5]).glob("*.bin")), [f for f in files if not (Path(sys.argv[5]) / f.name).exists()]
    w = mx.load(str(BASE / "model.safetensors"))
    head = w.pop("model.embed_tokens.weight")
    index = json.loads((ROOT / "models/G4-LuneLight-v1.1-31B/model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    embed = mx.load(str(ROOT / "models/G4-LuneLight-v1.1-31B" / index[name]))[name]
    frozen = (head, embed)
    w = {k: v.astype(mx.float32) for k, v in w.items()}
    fixed = {k: w.pop(k) for k in list(w) if k.endswith("layer_scalar")}
    mx.eval(w, fixed, frozen)

    def evaluate(w):
        rng, total = np.random.default_rng(0), 0
        for f in test:
            o = overlaps({**w, **fixed}, frozen, make_batch(load(f), rng))
            mx.eval(o)
            total = total + np.array(o.mean(1))
        return total / len(test)

    weights = mx.array([0.75 ** d for d in range(STEPS)])[:, None]

    def loss(w, batch):
        o = overlaps({**w, **fixed}, frozen, batch)
        return (-mx.log(o + 0.01) * weights).mean() / weights.mean(), o.mean(1)

    # The average over the last few hundred steps generalizes better than the newest weights.
    average = {k: v + 0 for k, v in w.items()}
    m1, m2 = ({k: mx.zeros_like(v) for k, v in w.items()} for _ in range(2))
    grad = mx.value_and_grad(loss)

    def save(w):
        out.mkdir(parents=True, exist_ok=True)
        full = {k: v.astype(mx.bfloat16) for k, v in {**w, **fixed}.items()} | {"model.embed_tokens.weight": head}
        mx.save_safetensors(str(out / "model.safetensors"), full, {"format": "pt"})
        shutil.copy(BASE / "config.json", out / "config.json")

    best = evaluate(w)
    print(f"{len(train)} texts, before: overlap per step", best.round(3).tolist(), flush=True)
    rng, start, step, recent = np.random.default_rng(1), time.time(), 0, []
    warmup, last_check = 40, time.time()
    order = []
    while (done := (time.time() - start) / 60 / minutes) < 1:
        if not order:
            order = random.Random(step).sample(train, len(train))
        (value, o), g = grad(w, make_batch(load(order.pop()), rng))
        step += 1
        size = mx.sqrt(sum((v * v).sum() for v in g.values()))
        clip = mx.minimum(1.0, 1.0 / (size + 1e-6))
        lr = rate * min(1, step / warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
        for k in w:
            gk = g[k] * clip
            m1[k] = 0.9 * m1[k] + 0.1 * gk
            m2[k] = 0.99 * m2[k] + 0.01 * gk * gk
            move = (m1[k] / (1 - 0.9 ** step)) / (mx.sqrt(m2[k] / (1 - 0.99 ** step)) + 1e-8)
            w[k] = w[k] - lr * (move + DECAY * w[k])
            average[k] = average[k] + (w[k] - average[k]) * max(0.004, 1 / (step + 1))
        mx.eval(w, average, m1, m2, value, o, size)
        recent.append(np.array(o))
        if time.time() - last_check > min(180, minutes * 15):
            now = evaluate(average)
            print(f"{(time.time() - start) / 60:.0f} min, step {step}, train {np.mean(recent, 0).round(3).tolist()}, held out {now.round(3).tolist()}", flush=True)
            recent, last_check = [], time.time()
            if now.sum() > best.sum():
                best = now
                save(average)
    now = evaluate(average)
    print("end: held out", now.round(3).tolist(), flush=True)
    if now.sum() > best.sum():
        save(average)


if __name__ == "__main__":
    main()
