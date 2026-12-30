"""Chooses the tokens that the drafter suggests in English text, so that it does not have to score all 262144 on every step.

Usage: uv run --no-project --with tokenizers --with numpy scripts/make_draft_words.py models/lunelight/draft_words.bin [TOKENS.i32...]
Takes English words, short ASCII tokens, frequent characters and whatever occurs in TOKENS. The file holds their number, then all
token ids with the chosen ones first. lune-convert stores the drafter's output matrix in this order.
"""
import sys
import numpy as np
from tokenizers import Tokenizer

VOCAB, CHARACTERS = 262144, 236743  # single characters start here, most frequent first
tokenizer = Tokenizer.from_file("models/G4-LuneLight-v1.1-31B/tokenizer.json")
words = set()
for name in ("words", "propernames"):
    words |= {line.strip().lower() for line in open(f"/usr/share/dict/{name}")}


def english(token):
    w = token.lstrip("▁").lower()
    if not (w.isalpha() and w.isascii()):
        return False
    return any(form in words for form in (w, *(w[: -len(end)] + add for end, add in (("s", ""), ("ed", ""), ("d", ""), ("ing", ""), ("ing", "e")) if w.endswith(end))))


tokens = [tokenizer.id_to_token(i) or "" for i in range(VOCAB)]
chosen = np.array([(t.replace("▁", "").isascii() and i < 65536) or english(t) for i, t in enumerate(tokens)])
chosen[:300] = True
chosen[CHARACTERS : CHARACTERS + 512] = True
for path in sys.argv[2:]:
    chosen[np.fromfile(path, np.int32)] = True
missing = -int(chosen.sum()) % 32  # the matrix is stored in groups of 32
chosen[np.flatnonzero(~chosen)[:missing]] = True
np.concatenate([[chosen.sum()], np.flatnonzero(chosen), np.flatnonzero(~chosen)]).astype(np.int32).tofile(sys.argv[1])
print(f"{chosen.sum()} of {VOCAB} tokens")
