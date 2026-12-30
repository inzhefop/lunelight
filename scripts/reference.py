"""Runs LuneLight and its drafter with Hugging Face code, one layer at a time, and saves every layer's output.

The bf16 model does not fit in memory, so each layer is loaded, run on the whole sequence in float32 and dropped.
Usage: uv run --no-project --python 3.13 --with torch --with transformers --with safetensors --with tokenizers scripts/reference.py [N_TOKENS]

Writes build/reference/: tokens.i32, embed.f32, layer_00.f32 ... layer_59.f32, hidden.f32 (after the final norm),
logits.f32 (last 8 positions), draft_tokens.i32, draft_logits.f32, draft_hidden.f32, meta.json.
Activations are [n_tokens, 5376].
"""
import json, pathlib, sys, time

import torch
from safetensors import safe_open
from transformers import AutoConfig, Gemma4AssistantForCausalLM
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4 import modeling_gemma4 as g4

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/G4-LuneLight-v1.1-31B"
DRAFTER = ROOT / "models/Scotoma-2-31B-MTP"
OUT = ROOT / "build/reference"
PREFIX = "model.language_model."
LOGIT_ROWS, DRAFT_STEPS = 8, 6


class Weights:
    def __init__(self, path):
        self.path = path
        self.map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def load(self, prefix):
        out = {}
        for name, file in self.map.items():
            if name.startswith(prefix):
                with safe_open(self.path / file, "pt") as f:
                    out[name[len(prefix):]] = f.get_tensor(name).float()
        return out


def save(name, tensor):
    tensor.detach().contiguous().numpy().tofile(OUT / name)


@torch.no_grad()
def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    from llama import render
    from tokenizers import Tokenizer
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
    OUT.mkdir(parents=True, exist_ok=True)

    prompt = next(p for p in json.loads((ROOT / "bench/prompts.json").read_text()) if p["name"] == "marrow-16k")
    text = render(prompt["system"], prompt["turns"], "nothink")
    ids = [2] + Tokenizer.from_file(str(MODEL / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    ids = torch.tensor([ids[:n]])
    save("tokens.i32", ids[0].int())

    config = AutoConfig.from_pretrained(MODEL).text_config
    config._attn_implementation = "sdpa"
    weights = Weights(MODEL)
    embed = weights.load(PREFIX + "embed_tokens.")["weight"]
    scale = torch.tensor(config.hidden_size**0.5)
    h = embed[ids] * scale
    save("embed.f32", h[0])

    positions = torch.arange(n)[None]
    rotary = g4.Gemma4TextRotaryEmbedding(config)
    kinds = ("full_attention", "sliding_attention")
    rope = {k: rotary(h, positions, k) for k in kinds}
    args = {"config": config, "inputs_embeds": h, "attention_mask": None, "past_key_values": None, "position_ids": positions}
    mask = {"full_attention": create_causal_mask(**args), "sliding_attention": create_sliding_window_causal_mask(**args)}

    shared, start = {}, time.time()
    for i in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = g4.Gemma4TextDecoderLayer(config, i)
        missing = layer.load_state_dict(weights.load(f"{PREFIX}layers.{i}."), strict=True, assign=True)
        assert not missing.missing_keys and not missing.unexpected_keys
        kind = config.layer_types[i]
        out = layer.eval()(h, shared_kv_states=shared, position_embeddings=rope[kind], attention_mask=mask[kind],
                           position_ids=positions)
        h = out[0] if isinstance(out, tuple) else out
        save(f"layer_{i:02}.f32", h[0])
        print(f"layer {i:2} {time.time() - start:6.1f} s  rms {h.pow(2).mean().sqrt():.3f}  max {h.abs().max():.1f}", flush=True)

    norm = g4.Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict(weights.load(PREFIX + "norm."))
    h = norm(h)
    save("hidden.f32", h[0])
    cap = config.final_logit_softcapping
    logits = torch.tanh(h[0, -LOGIT_ROWS:] @ embed.T / cap) * cap
    save("logits.f32", logits)

    # Draft greedily from the target's choice at the last position, as the reference generation loop does.
    drafter = Gemma4AssistantForCausalLM.from_pretrained(DRAFTER, dtype=torch.float32).eval()
    token, state = logits[-1].argmax()[None, None], h[:, -1:]
    tokens, draft_logits, states = [token.item()], [], []
    for _ in range(DRAFT_STEPS):
        out = drafter(inputs_embeds=torch.cat([embed[token] * scale, state], -1), position_ids=torch.tensor([[n]]),
                      shared_kv_states=shared)
        token, state = out.logits[:, -1].argmax(-1, keepdim=True), out.last_hidden_state
        tokens.append(token.item())
        draft_logits.append(out.logits[0, -1])
        states.append(state[0, -1])
    save("draft_tokens.i32", torch.tensor(tokens).int())
    save("draft_logits.f32", torch.stack(draft_logits))
    save("draft_hidden.f32", torch.stack(states))
    (OUT / "meta.json").write_text(json.dumps({"n_tokens": n, "logit_rows": LOGIT_ROWS, "draft_steps": DRAFT_STEPS}))
    print("target argmax", logits.argmax(-1).tolist(), "draft", tokens)


main()
