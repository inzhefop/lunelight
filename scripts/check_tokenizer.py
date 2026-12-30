"""Compares lune-tokenize with Hugging Face `tokenizers` on a large mixed corpus.

Usage: uv run --no-project --with tokenizers scripts/check_tokenizer.py [EXTRA_FILE_OR_DIR ...]
"""
import json, pathlib, random, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HF = ROOT / "models/G4-LuneLight-v1.1-31B/tokenizer.json"
OURS = [ROOT / "build/release/lune-tokenize", ROOT / "models/lunelight/tokenizer.bin"]


def corpus():
    sys.path.insert(0, str(ROOT / "scripts"))
    from llama import render
    texts = []
    for p in json.loads((ROOT / "bench/prompts.json").read_text()):
        texts += [render(p["system"], p["turns"], m) for m in ("think", "nothink")]
        texts += [t for _, t in p["turns"]]
    rng = random.Random(1)
    # Random strings from ranges that exercise byte fallback, spaces, controls, scripts, emoji and markup.
    pools = [" \n\t\r", "abcdefghijklmnopqrstuvwxyz ", "0123456789.,- ", "*\"'`_~#<>|/ ", "äöüßéñçøåł ", "привет мир ",
             "日本語漢字かな。", "مرحبا بالعالم ", "नमस्ते ", "😀👩‍👩‍👧‍👦🏳️‍🌈🜁", "\u2581 ", "\x00\x01\x7f\u200b\ufeff\u2028".replace("\x00", ""),
             "".join(map(chr, range(0x1D400, 0x1D480))), "<|turn>", "<turn|>", "<|channel>"]
    for _ in range(20000):
        parts = []
        for _ in range(rng.randint(1, 8)):
            pool = rng.choice(pools)
            parts.append(pool if pool.startswith("<") and len(pool) > 5 else "".join(rng.choices(pool, k=rng.randint(1, 12))))
        texts.append("".join(parts))
    for _ in range(5000):
        chars = (rng.randrange(1, 0x110000) for _ in range(rng.randint(1, 20)))
        texts.append("".join(chr(c) for c in chars if not 0xD800 <= c < 0xE000))
    for arg in map(pathlib.Path, sys.argv[1:]):
        for f in ([arg] if arg.is_file() else sorted(q for q in arg.rglob("*") if q.is_file())):
            try:
                texts.append(f.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                pass
    return [t for t in texts if t and "\0" not in t]


def main():
    from tokenizers import Tokenizer
    texts = corpus()
    ref = [e.ids for e in Tokenizer.from_file(str(HF)).encode_batch(texts, add_special_tokens=False)]
    run = subprocess.run(OURS, input="\0".join(texts).encode(), stdout=subprocess.PIPE, check=True)
    ours = [[int(x) for x in line.split()] for line in run.stdout.decode().splitlines()]
    assert len(ours) == len(ref), (len(ours), len(ref))
    bad = [i for i, (a, b) in enumerate(zip(ours, ref)) if a != b]
    for i in bad[:5]:
        print("MISMATCH", repr(texts[i][:120]), "\n  ours", ours[i][:30], "\n  ref ", ref[i][:30])
    print(f"{len(texts)} texts, {sum(map(len, ref))} tokens, {len(bad)} mismatches")
    sys.exit(bool(bad))


main()
