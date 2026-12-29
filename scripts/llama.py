"""Runs a pinned local llama-server and formats Gemma 4 roleplay prompts."""
import json, pathlib, subprocess, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
SERVER = ROOT / "third_party/llama.cpp/build/bin/llama-server"
MODEL = ROOT / "models/G4-LuneLight-v1.1-31B-Q5_K_M.gguf"
DRAFTER = ROOT / "models/Scotoma-2-31B-MTP-Q8_0.gguf"
LAST_TURN = {"nothink": "<|turn>model\n<|channel>thought\n<channel|>", "think": "<|turn>model\n"}


class Server:
    """Context manager for one llama-server process. draft=None disables speculation."""

    def __init__(self, ctx, slots=1, draft=None, sampling="greedy", port=8931, log=None, extra=()):
        self.url = f"http://127.0.0.1:{port}"
        # Each sliding-window checkpoint is ~0.8 GB, and the RAM prompt cache defaults to 8 GB.
        self.args = [SERVER, "-m", MODEL, "-c", ctx, "-np", slots, "-ngl", 999, "-fa", "on", "-b", 2048,
                     "-ub", 2048, "--cache-ram", 0, "--ctx-checkpoints", 2, "--no-mmproj",
                     "--host", "127.0.0.1", "--port", port]
        if draft:
            self.args += ["--spec-type", "draft-mtp", "-md", DRAFTER, "--spec-draft-n-max", draft,
                          "--spec-draft-p-min", 0, "--spec-draft-sampling", sampling]
        self.args += extra  # later flags override earlier ones
        self.log = open(log or ROOT / "build/llama-server.log", "w")

    def __enter__(self):
        self.proc = subprocess.Popen([str(a) for a in self.args], stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {self.log.name}")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).read()
                return self
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("llama-server did not become ready")

    def __exit__(self, *_):
        self.proc.terminate()
        self.proc.wait()
        self.log.close()

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=1800))

    def count(self, text):
        return len(self.post("/tokenize", {"content": text})["tokens"])

    def complete(self, prompt, n, **kw):
        body = {"prompt": prompt, "n_predict": n, "temperature": 1.0, "min_p": 0.05, "top_k": 0, "top_p": 1.0,
                "samplers": ["min_p", "temperature"], "cache_prompt": True}
        return self.post("/completion", body | kw)


def system(style, card):
    text = f"{style}\n\n{card['description']}".replace("{{user}}", card["user"])
    return text


def render(system_text, turns, mode):
    """turns: list of [role, text]. Ends with an open model turn. mode None leaves it unopened."""
    think = "<|think|>\n" if mode == "think" else ""
    out = f"<|turn>system\n{think}{system_text}<turn|>\n"
    out += "".join(f"<|turn>{role}\n{text}<turn|>\n" for role, text in turns)
    return out + LAST_TURN.get(mode, "")
