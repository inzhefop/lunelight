"""Creates bench/prompts.json: fixed roleplay chats at about 2K, 16K and 60K tokens.

LuneLight plays both sides. The long chat is built from eight scenes of one story, written in parallel.
Run once; the result is committed so that every engine sees the same prompts.
"""
import concurrent.futures as cf, json, re, sys
from llama import ROOT, Server, render, system

LIMITS = {"16k": 16000, "60k": 60000}
SCENE_TOKENS = 7900
SLOTS = 8


SCRIPT = """You are writing a long fictional roleplay between {char} and {user} as a script.
Start every turn with a line that is exactly "### {char}" or "### {user}", and alternate strictly.
{user}'s turns are one short paragraph. {char}'s turns are two to four paragraphs.
Actions are plain text, dialogue is in "quotes", thoughts are in *asterisks*.
Keep the plot moving: new events, places and people, no repetition, and no ending. The current scene never wraps up.

{description}"""


def parse(text, card):
    """Splits a labelled script into turns. Drops the last turn if it is unfinished."""
    names = {card["user"]: "user", card["char"]: "model"}
    parts = re.split(r"^### (.+?)\s*$", text, flags=re.M)
    turns = []
    for name, body in zip(parts[1::2], parts[2::2]):
        role, body = names.get(name.strip()), body.strip()
        if role is None or not body:
            continue
        if turns and turns[-1][0] == role:
            turns[-1][1] += "\n\n" + body
        else:
            turns.append([role, body])
    if turns and not re.search(r"""[.!?\u2026]["*\u201d]*$""", turns[-1][1]):
        turns.pop()
    return turns


def play(srv, card, opening, budget, slot):
    """The model writes both sides as one script, in several requests that share a prefix."""
    chat = [["user", f"Write the first 14 turns. This is the first one:\n\n### {card['char']}\n{opening}"]]
    turns, written = [["model", opening]], 0
    for step in range(12):
        r = srv.complete(render(SCRIPT.format(**card), chat, "nothink"), 3000, id_slot=slot, seed=slot * 100 + step)
        new = parse(r["content"], card)
        if new and new[0][1][:80] == opening[:80]:
            new = new[1:]
        while new and new[0][0] == turns[-1][0]:  # keep strict alternation across requests
            new = new[1:]
        turns += new
        written += r["tokens_predicted"]
        print(f"scene {slot}: request {step}, +{len(new)} turns, {written} tokens", file=sys.stderr, flush=True)
        if written >= budget:
            return turns
        chat += [["model", r["content"].strip()], ["user", "Write the next 14 turns. Introduce something unexpected."]]
    raise RuntimeError(f"scene {slot} stayed too short: {written} tokens")


def cut(srv, sys_text, turns, limit):
    """Longest prefix that ends with a user turn and fits the limit."""
    total, best = srv.count(render(sys_text, [], "think")), 0
    for i, (role, text) in enumerate(turns):
        total += srv.count(f"<|turn>{role}\n{text}<turn|>\n")
        if total > limit:
            break
        if role == "user":
            best = i + 1
    return turns[:best]


def main():
    data = json.loads((ROOT / "bench/scenes.json").read_text())
    prompts = []
    # Batching eight scenes beats drafting here. 8-bit KV keeps the total near 30 GB.
    lean = ["-ctk", "q8_0", "-ctv", "q8_0", "-ub", 512, "--ctx-checkpoints", 1]
    with Server(ctx=SLOTS * 11264, slots=SLOTS, extra=lean) as srv, cf.ThreadPoolExecutor(SLOTS) as pool:
        long = data["cards"]["marrow"]
        long_sys = system(data["style"], long)
        scenes = list(pool.map(lambda a: play(srv, long, a[1], SCENE_TOKENS, a[0]), enumerate(long["scenes"])))
        jobs = [(i, data["cards"][n]) for i, n in enumerate(("ilse", "kestrel"))]
        short = list(pool.map(lambda j: play(srv, j[1], j[1]["scenes"][0], 2600, j[0]), jobs))

        joined = [t for scene in scenes for t in scene]
        # A scene may end on a model turn and the next one opens with one. Keep the later.
        story = [t for t, nxt in zip(joined, joined[1:] + [["user", ""]]) if not t[0] == nxt[0] == "model"]
        assert all(a[0] != b[0] for s in scenes for a, b in zip(s, s[1:]))
        prompts.append({"name": "marrow-2k", "system": long_sys, "turns": cut(srv, long_sys, story, 2000)})
        for (_, card), turns in zip(jobs, short):
            s = system(data["style"], card)
            prompts.append({"name": f"{card['char'].split()[0].lower()}-2k", "system": s, "turns": cut(srv, s, turns, 2000)})
        for name, limit in LIMITS.items():
            prompts.append({"name": f"marrow-{name}", "system": long_sys, "turns": cut(srv, long_sys, story, limit)})
        for p in prompts:
            p["tokens"] = srv.count(render(p["system"], p["turns"], "nothink"))
            print(p["name"], p["tokens"], "tokens,", len(p["turns"]), "turns")
    (ROOT / "bench/prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1) + "\n")


main()
