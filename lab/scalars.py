import json, pathlib, numpy as np
root = pathlib.Path("models/G4-LuneLight-v1.1-31B"); index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
def load(name):
    f = open(root / index[name], "rb"); n = int.from_bytes(f.read(8), "little"); h = json.loads(f.read(n))[name]; f.seek(8 + n + h["data_offsets"][0])
    return (np.frombuffer(f.read(h["data_offsets"][1] - h["data_offsets"][0]), np.uint16).astype(np.uint32) << 16).view(np.float32)
for l in range(60):
    p = f"model.language_model.layers.{l}."
    q, k = load(p + "self_attn.q_norm.weight"), load(p + "self_attn.k_norm.weight"); d = 512 if l % 6 == 5 else 256
    if l % 5 == 0 or l % 6 == 5: print(l, "q_norm", q[0], "k_norm", k[0], "max score", round(float(q[0] * k[0]) * d, 1), "scalar", load(p + "layer_scalar"))
