"""Relative squared error of 4-bit formats on real LuneLight weights."""
import json, pathlib, numpy as np, sys
root = pathlib.Path("models/G4-LuneLight-v1.1-31B")
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
def load(name, rows=512):
    f = open(root / index[name], "rb"); n = int.from_bytes(f.read(8), "little"); h = json.loads(f.read(n))[name]
    o, w = h["shape"]; rows = min(rows, o); step = o // rows
    m = np.memmap(root / index[name], np.uint16, "r", 8 + n + h["data_offsets"][0], (o, w))[::step][:rows]
    return (np.asarray(m).astype(np.uint32) << 16).view(np.float32)
def sym(w, g, lo, hi, scales):  # best scale per group out of a grid of multiples of max/|lo|
    b = w.reshape(w.shape[0], -1, g); m = np.abs(b).max(-1, keepdims=True) / -lo + 1e-12
    best = np.full(b.shape[:2], np.inf)
    for s in scales:
        for sign in (1, -1):
            d = m * s * sign; q = np.clip(np.round(b / d), lo, hi)
            num = (q * b).sum(-1, keepdims=True); den = (q * q).sum(-1, keepdims=True) + 1e-12
            best = np.minimum(best, ((q * num / den - b) ** 2).sum(-1))
    return best.sum() / (w ** 2).sum()
def affine(w, g, bits, scales):
    b = w.reshape(w.shape[0], -1, g); lo, hi = b.min(-1, keepdims=True), b.max(-1, keepdims=True); n = 2 ** bits - 1
    best = np.full(b.shape[:2], np.inf)
    for s in scales:
        c = (lo + hi) / 2; d = (hi - lo) * s / n + 1e-12; q = np.clip(np.round((b - c) / d + n / 2), 0, n)
        qm = q.mean(-1, keepdims=True); bm = b.mean(-1, keepdims=True); a = ((q - qm) * (b - bm)).sum(-1, keepdims=True) / (((q - qm) ** 2).sum(-1, keepdims=True) + 1e-12)
        best = np.minimum(best, (((q - qm) * a + bm - b) ** 2).sum(-1))
    return best.sum() / (w ** 2).sum()
def pow2(w, g, lo, hi, tries=8):  # row scale S times 2^e per group, S searched over one octave
    b = w.reshape(w.shape[0], -1, g); rms = np.sqrt((w ** 2).mean(-1))[:, None, None]; best = np.full(w.shape[0], np.inf)
    for t in range(tries):
        S = rms * 2 ** (t / tries); err = np.full(b.shape[:2], np.inf)
        for e in range(-6, 4):
            d = S * 2.0 ** e
            for sign in ((1, -1) if False else (1,)):
                q = np.clip(np.round(b / d), lo, hi); err = np.minimum(err, ((q * d - b) ** 2).sum(-1))
        best = np.minimum(best, err.sum(-1))
    return best.sum() / (w ** 2).sum()
grid = np.linspace(0.6, 1.05, 14)
names = [f"model.language_model.layers.{l}.{t}.weight" for l in (3, 29, 53) for t in ("mlp.gate_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.o_proj")]
print(f"{'tensor':34}" + "".join(f"{c:>12}" for c in ("p2 g32", "sym g32", "sym g64", "aff g64", "sym g128", "p2 6b g32", "sym 6b g64")))
rows = []
for n in names:
    w = load(n, 128)
    r = [pow2(w, 32, -8, 7), sym(w, 32, -8, 7, grid), sym(w, 64, -8, 7, grid), affine(w, 64, 4, grid), sym(w, 128, -8, 7, grid), pow2(w, 32, -34, 29), sym(w, 64, -34, 29, grid)]
    rows.append(r); print(f"{n[28:-7]:34}" + "".join(f"{x:12.2e}" for x in r))
print(f"{'geometric mean':34}" + "".join(f"{x:12.2e}" for x in np.exp(np.log(rows).mean(0))))
