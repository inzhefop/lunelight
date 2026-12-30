#!/bin/sh
# Downloads a Hugging Face repo into models/NAME and verifies its checksums. Resumes if interrupted.
# Usage: scripts/fetch.sh OWNER/REPO [NAME]
set -eu
repo=$1
dir="$(cd "$(dirname "$0")/.." && pwd)/models/${2:-$(basename "$repo")}"
mkdir -p "$dir"
cd "$dir"
curl -sfL "https://huggingface.co/api/models/$repo/tree/main" | python3 -I -c '
import json, re, sys
keep = re.compile(r"\.(safetensors|json|jinja|model)$")
with open("SHA256SUMS", "w") as sums, open("FILES", "w") as files:
    for f in json.load(sys.stdin):
        if f["type"] == "file" and re.fullmatch(r"[\w.-]+", f["path"]) and keep.search(f["path"]):
            print(f["path"], file=files)
            if "lfs" in f:
                print(f["lfs"]["oid"] + "  " + f["path"], file=sums)'
xargs -P 4 -I{} curl -sfL -C - --retry 5 -o {} "https://huggingface.co/$repo/resolve/main/{}" < FILES
shasum -a 256 -c SHA256SUMS
