"""Bakes a Hugging Face tokenizer.json (Gemma BPE) into the flat file the engine loads.

Usage: make_tokenizer.py models/G4-LuneLight-v1.1-31B/tokenizer.json models/lunelight/tokenizer.bin

Layout, little endian: magic "LTOK", u32 version, u32 n_vocab, u32 n_merges, u32 n_special, u32 blob_bytes,
u32 offsets[n_vocab + 1], u32 merges[n_merges][3] (left, right, result; in rank order), u32 special[n_special],
blob. A blob entry is the token's literal text; "<0xAB>" byte tokens are stored as that single byte.
"""
import array, json, pathlib, re, struct, sys


def main():
    src, dst = map(pathlib.Path, sys.argv[1:3])
    t = json.loads(src.read_text(encoding="utf-8"))
    model = t["model"]
    # The C++ side hardcodes these rules. Fail loudly if a different tokenizer shows up.
    assert model["type"] == "BPE" and model["byte_fallback"] and not model["ignore_merges"]
    assert t["normalizer"] == {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
    assert all(not (a["single_word"] or a["lstrip"] or a["rstrip"] or a["normalized"]) for a in t["added_tokens"])

    vocab = model["vocab"]
    pieces = [b""] * len(vocab)
    for text, i in vocab.items():
        byte = re.fullmatch(r"<0x([0-9A-F]{2})>", text)
        pieces[i] = bytes([int(byte[1], 16)]) if byte else text.encode()
    offsets = array.array("I", [0])
    for p in pieces:
        offsets.append(offsets[-1] + len(p))
    merges = array.array("I")
    for a, b in model["merges"]:
        merges.extend((vocab[a], vocab[b], vocab[a + b]))
    special = array.array("I", sorted(a["id"] for a in t["added_tokens"]))
    assert all(vocab.get(a["content"], a["id"]) == a["id"] for a in t["added_tokens"])
    for a in t["added_tokens"]:
        assert pieces[a["id"]] == a["content"].encode()

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(struct.pack("<4s5I", b"LTOK", 1, len(pieces), len(merges) // 3, len(special), offsets[-1]))
        for a in (offsets, merges, special):
            f.write(a.tobytes())
        f.write(b"".join(pieces))
    print(dst, dst.stat().st_size, "bytes")


main()
