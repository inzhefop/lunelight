import json, pathlib, numpy as np
root = pathlib.Path("models/G4-LuneLight-v1.1-31B"); index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
def load(name):
    f = open(root / index[name], "rb"); n = int.from_bytes(f.read(8), "little"); h = json.loads(f.read(n))[name]; f.seek(8 + n + h["data_offsets"][0])
    return (np.frombuffer(f.read(h["data_offsets"][1] - h["data_offsets"][0]), np.uint16).astype(np.uint32) << 16).view(np.float32)
for l in (1, 6, 12, 21, 25, 33, 41, 47, 53, 58):
    h = np.fromfile(f"build/reference/layer_{l-1:02d}.f32", np.float32).reshape(-1, 5376)[::7]
    w = load(f"model.language_model.layers.{l}.input_layernorm.weight")
    x = h / np.sqrt((h ** 2).mean(-1, keepdims=True)) * w
    b = x.reshape(len(x), -1, 64); s = np.abs(b).max(-1, keepdims=True) / 127; e = ((np.rint(b / s) * s - b) ** 2).sum((1, 2)) / (x ** 2).sum(-1)
    top = np.argsort(-np.abs(h).mean(0))[:3]; share = (h[:, top] ** 2).mean(0) / (h ** 2).sum(-1).mean()
    print(f"layer {l:2d} int8 error: median {np.median(e):.1e} max {e.max():.1e}   biggest dims {top} energy {np.round(share, 2)}  after norm {np.round((x[:, top] ** 2).mean(0) / (x ** 2).sum(-1).mean(), 4)}  row peak/rms {np.median(np.abs(x).max(-1) / np.sqrt((x ** 2).mean(-1))):.0f}")
