"""Chooses how many inputs or neurons of every matrix get 6 bits instead of 4, and writes a recipe for lune-convert.

Usage: mix.py OUT.json GIGABYTES MEASURED.txt [--head 6] [--draft 8] [--drafter DIR]
MEASURED.txt comes from `lune-calibrate measure`; layers that it lacks copy the nearest measured layer of the same kind.
Always takes the step that removes the most KL per byte, until the target's matrices reach GIGABYTES.
"""
import argparse, json, re

p = argparse.ArgumentParser()
p.add_argument("out"), p.add_argument("gigabytes", type=float), p.add_argument("measured")
p.add_argument("--head", type=int, default=6), p.add_argument("--draft", type=int, default=8), p.add_argument("--drafter")
a = p.parse_args()

FRACTIONS = [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
# KL (best 95%) that 6 bits for all matrices of these types removed, with whole matrices at 4 or 6 bits.
# This turns output errors, which are not comparable between types, into KL.
GAIN = {("attn.v",): 0.0067, ("attn.q", "attn.k", "attn.o"): 0.0096, ("ffn.gateup",): 0.0150, ("ffn.down",): 0.0142}
LAYERS = range(60)


def params(layer, name):
    wide = layer % 6 == 5  # global: 512 dims per head, 4 KV heads, no V
    return {"attn.q": 16384 if wide else 8192, "attn.k": 2048 if wide else 4096, "attn.v": 0 if wide else 4096, "attn.o": 16384 if wide else 8192,
            "ffn.gateup": 43008, "ffn.down": 21504}[name] * 5376


measured = {}
for line in open(a.measured):
    if m := re.match(r"layer (\d+) \(\d+ s\): (.+)", line):
        measured[int(m[1])] = {n: [float(x) for x in e.split()] for n, e in re.findall(r"([a-z]+\.[a-z]+) ([-0-9.e ]+)", m[2])}
errors = {}
for layer in LAYERS:
    near = min((k for k in measured if (k % 6 == 5) == (layer % 6 == 5)), key=lambda k: abs(k - layer))
    for name, e in measured[near].items():
        errors[layer, name] = e
scale = {}
for names, gain in GAIN.items():
    total = sum(e[0] - e[-1] for (_, name), e in errors.items() if name in names)
    for name in names:
        scale[name] = gain / total

at = {key: 0 for key in errors}
size = sum(params(*key) for key in errors) * 4.25 / 8 + 262144 * 5376 * (a.head + 0.25) / 8
removed = 0
while True:
    best = None
    for key, i in at.items():
        for j in range(i + 1, len(FRACTIONS)):
            grow = params(*key) * 2 / 8 * (FRACTIONS[j] - FRACTIONS[i])
            gain = (errors[key][i] - errors[key][j]) * scale[key[1]]
            if size + grow <= a.gigabytes * 1e9 and gain > 0 and (best is None or gain / grow > best[0]):
                best = gain / grow, key, j, grow, gain
    if best is None:
        break
    at[best[1]] = best[2]
    size += best[3]
    removed += best[4]

recipe = {"default": 4, "head": a.head, "draft": a.draft}
if a.drafter:
    recipe["drafter"] = a.drafter
for (layer, name), i in at.items():
    if i == 0:
        continue
    if name == "ffn.gateup":
        panels = int(21504 / 32 * FRACTIONS[i])
        recipe[f"layers.{layer}.ffn.gate"] = recipe[f"layers.{layer}.ffn.up"] = [4, 0, panels]
    else:
        tiles = {"attn.o": 256 if layer % 6 == 5 else 128, "ffn.down": 336}.get(name, 84)
        recipe[f"layers.{layer}.{name}"] = [4, int(tiles * FRACTIONS[i]), 0]
json.dump(recipe, open(a.out, "w"), indent=1)
total = 0.0455  # KL removed by 6 bits everywhere
print(f"{size / 1e9:.2f} GB, expected KL about {0.0120 + total - removed:.4f}")
for name in scale:
    count = [sum(1 for (_, n), i in at.items() if n == name and i == k) for k in range(len(FRACTIONS))]
    print(f"  {name:10} layers with 6 bits for 0, 1/16, 1/8, 1/4, 1/2, all: {count}")
