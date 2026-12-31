<p align="center"><img src="docs/icon.png" width="160" alt="Lunelight icon: a glowing crescent moon and a star"></p>

<h1 align="center">Lunelight</h1>

A fast inference engine for one model on one chip: [LuneLight v1.1 31B](https://huggingface.co/zerofata/G4-LuneLight-v1.1-31B), a Gemma 4 finetune for roleplay, on an Apple M5 Max. It runs as a local server for [SillyTavern](https://github.com/SillyTavern/SillyTavern) and generates text 2.2 to 3.2 times as fast as llama.cpp.

It is written in C++ with hand-written Metal kernels, and everything is built around this one model and chip. It does not run other models.

## Speed

Tokens per second on an M5 Max (40 GPU cores, 48 GB), at temperature 1 and min-p 0.05 on roleplay chats. Both engines use the same drafter for speculative decoding, except llama.cpp at 60K, where it is faster without one. Each llama.cpp number is from its best setting for that row.

| Context | Reply | llama.cpp | Lunelight | Factor |
|---|---|---:|---:|---:|
| 2K | no thinking | 24.2 | **54.1** | 2.2x |
| 2K | thinking | 32.3 | **74.0** | 2.3x |
| 16K | no thinking | 17.6 | **50.1** | 2.8x |
| 16K | thinking | 24.6 | **65.7** | 2.7x |
| 60K | no thinking | 11.2 | **35.6** | 3.2x |

llama.cpp used Q5_K_M (21.9 GB). Lunelight used its default weights (20.5 GB with the drafter), which are slightly less exact: a KL divergence from the unquantized model of 0.022 instead of 0.015, without the 5% least stable words. A larger, about 5% slower version is on par with Q5_K_M. [docs/BASELINE.md](docs/BASELINE.md) has the method, all measurements and their limits.

## Features

- **llama.cpp's API**, as far as SillyTavern needs it: streaming, swipes, edits, continue and stop.
- **Speculative decoding that does not change the output distribution**, also at high temperatures.
- **64K context.** Longer chats work with the included SillyTavern extension, which summarizes and drops old messages in large blocks.
- **Prompt cache on the SSD.** A 60K chat continues 2.3 s after a restart instead of after more than two minutes.
- **Samplers:** temperature, min-p, top-p, top-k, typical-p, penalties, DRY and logit bias.
- **Frees its memory when idle** (24 GB down to 45 MB after 10 minutes) and loads again in about 2 seconds.

Not supported: images, grammars and JSON schemas, XTC, Mirostat, and several requests at the same time.

## Requirements

- A Mac with an **M5 Max**. Only the version with 40 GPU cores and 48 GB of memory was tested. Older chips lack the GPU's Neural Accelerators that the kernels are written for.
- About 25 GB of free memory while it runs
- macOS 27.3 or later
- Xcode 27.3 with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`), and CMake and Ninja (`brew install cmake ninja`)
- About 110 GB of disk space during setup, 21 GB afterwards, plus up to 60 GB for the prompt cache (adjustable)

## Setup

There is no download of the finished weights. You make them from the published models, which takes about an hour plus the 63 GB download. Close other large programs first, and run all commands from the repository's folder.

**1. Download the model and the drafter.** If the download stops, run the same command again.

```sh
git clone https://github.com/inzhefop/lunelight.git
cd lunelight
scripts/fetch.sh zerofata/G4-LuneLight-v1.1-31B
scripts/fetch.sh NeuR0mancR/Scotoma-2-31B-MTP
```

**2. Build.**

```sh
cmake --preset release && cmake --build --preset release
```

**3. Make the tokenizer and the weights** (about two minutes).

```sh
python3 scripts/make_tokenizer.py models/G4-LuneLight-v1.1-31B/tokenizer.json models/lunelight/tokenizer.bin
./build/release/lune-convert models/lunelight/teacher.bin recipes/teacher.json
./build/release/lune-convert models/lunelight/lunelight.bin recipes/lunelight.json
```

**4. Calibrate the weights** (45 to 50 minutes). This rounds them again, with real chats in mind. Lunelight already runs without this step, but clearly further from the original model.

```sh
python3 scripts/guard.py run ./build/release/lune-calibrate write models/lunelight/teacher.bin 50000 \
    calibration/*.i32 models/lunelight/lunelight.bin
```

**5. Start it.**

```sh
./start.sh
```

The terminal shows the speed of every reply and how much of the prompt was reused. Stop the server with Ctrl+C.

Afterwards you can delete `models/lunelight/teacher.bin` and the `.safetensors` files. Keep `chat_template.jinja` in the model's folder, because the server reads it.

### Other sizes

| Recipe | Size with drafter | Speed | KL divergence, best 95% |
|---|---:|---:|---:|
| `recipes/fast.json` | 18.8 GB | about 6% faster | 0.032 |
| `recipes/lunelight.json` (default) | 20.5 GB | | 0.022 |
| `recipes/quality.json` | 22.2 GB | about 5% slower | 0.015 |

Use the recipe and a new file name in steps 3 and 4, then select the file with `"weights"` in `lunelight.json`.

## SillyTavern

1. Under the plug icon, choose *Text Completion*, the API type *llama.cpp* and the address `http://127.0.0.1:8765`.
2. Under the **A** icon, use *Master Import* with [Lunelight-Think.json](sillytavern/Lunelight-Think.json) or [Lunelight-NoThink.json](sillytavern/Lunelight-NoThink.json).
3. Turn on Instruct Template, Auto-Parse and Streaming.

The [illustrated guide](docs/lunelight-sillytavern.pdf) explains every setting. It assumes that this repository is in `~/Code/lunelight`.

For chats longer than 64K, copy the `extension` folder to `SillyTavern/data/default-user/extensions/lunelight` and reload the page.

Tested with SillyTavern 1.20.2 in one-on-one chats, not in group chats.

## Settings

They are in `lunelight.json` in the repository's folder. The file and all its fields are optional. Restart the server after a change.

```json
{
  "context": 65536,
  "cache_folder": "~/lunelight-cache",
  "cache_gb": 24
}
```

| Field | Default | |
|---|---|---|
| `weights` | `models/lunelight/lunelight.bin` | |
| `context` | 65536 | Tokens. More needs more memory: 128K takes about 2 GB extra |
| `host`, `port` | `127.0.0.1`, 8765 | The host `0.0.0.0` lets other devices in your network connect |
| `cache_folder`, `cache_gb` | `cache`, 60 | Prompt cache on the SSD. 0 GB turns it off; the files already in the folder stay there |
| `idle_minutes` | 10 | Frees the memory after this time without a request. 0: never |

**The server has no password.** By default only your own Mac can reach it. Open it to other devices only in a network you trust. The prompt cache keeps your chats unencrypted on the disk.

## How it works

Every step has to read all 20 GB of weights from memory, which limits plain decoding to about 30 tokens per second. Most of the design follows from that:

- **Token trees.** The drafter proposes a tree of 16 tokens, chosen on the GPU, and the model checks all of them in one pass. On this chip that costs the same as checking one. About three tokens per pass are accepted, four with thinking.
- **Mixed 4 and 6 bits.** Dimensions and neurons are sorted by importance, so that each matrix keeps 6 bits only where they matter most.
- **8-bit KV cache.** It halves what has to be read in long chats.
- **No waiting.** The CPU prepares the next round while the GPU works on the current one.

[docs/PLAN.md](docs/PLAN.md) has the design and the result of every experiment, including those that did not help. [CLAUDE.md](CLAUDE.md) describes the architecture and the development tools, and [docs/lunelight-summary.pdf](docs/lunelight-summary.pdf) is a short illustrated overview.

## Tests

```sh
ctest --preset release
node --test extension/
```

The tests need `models/lunelight/tokenizer.bin` from step 3, but not the weights.

## License and credits

The code is under the [MIT License](LICENSE). It includes [JSON for Modern C++](https://github.com/nlohmann/json) by Niels Lohmann, also [MIT](vendor/nlohmann/LICENSE.MIT).

The models are not part of this repository. Both are published under Apache 2.0:

- [G4-LuneLight-v1.1-31B](https://huggingface.co/zerofata/G4-LuneLight-v1.1-31B) by zerofata. The SillyTavern presets follow its author's templates.
- [Scotoma-2-31B-MTP](https://huggingface.co/NeuR0mancR/Scotoma-2-31B-MTP), the drafter, by NeuR0mancR

Lunelight was written with [Claude Code](https://claude.com/claude-code). It is an independent project and not affiliated with the authors of the models, SillyTavern or Google.
