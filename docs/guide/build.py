"""Builds docs/lunelight-sillytavern.pdf. Usage: python3 docs/guide/build.py   (needs Google Chrome)
Templates, prompt and samplers come from sillytavern/*.json, the style from docs/summary/template.html. The pictures were taken in SillyTavern 1.20.2."""
import html, json, pathlib, re, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
think, plain = (json.loads((ROOT / "sillytavern" / f"Lunelight-{m}.json").read_text()) for m in ("Think", "NoThink"))
mark = lambda s: f'<b class="mark">{s}</b>'
shown = lambda s: html.escape(s).replace("\n", '<i class="nl">↵</i>\n').rstrip("\n") if s else '<span class="soft">empty</span>'

story = think["context"]["story_string"]
assert story.replace("<|think|>\n", "") == plain["context"]["story_string"]
story = html.escape(story).replace("&lt;|think|&gt;", mark("&lt;|think|&gt;"))

FIELDS = [("User Message", "input"), ("Assistant Message", "output"), ("System Message", "system")]
assert all(think["instruct"][k] == plain["instruct"][k] for k in plain["instruct"] if k not in ("name", "last_output_sequence"))
fields = "".join(f"<tr><td>{n}</td>" + "".join(f"<td><code>{shown(think['instruct'][f'{k}_{end}'])}</code></td>" for end in ("sequence", "suffix")) + "</tr>" for n, k in FIELDS)
last = lambda m: f"<code>{shown(m['instruct']['last_output_sequence'])}</code>"
p, q = plain["preset"], think["preset"]
assert {k: v for k, v in p.items() if k not in ("name", "genamt")} == {k: v for k, v in q.items() if k not in ("name", "genamt")}

page = (HERE / "template.html").read_text()
style = re.search(r"<style>.*?</style>", (HERE.parent / "summary/template.html").read_text(), re.S)[0]
for key, value in {"STYLE": style, "STORY": story, "FIELDS": fields, "LAST_THINK": last(think), "LAST_PLAIN": last(plain), "SYSTEM": html.escape(think["sysprompt"]["content"]).replace("\n\n", "<br><br>"),
                   "TEMP": p["temp"], "MIN_P": p["min_p"], "DRY": p["dry_multiplier"], "DRY_BASE": p["dry_base"], "DRY_LENGTH": p["dry_allowed_length"], "DRY_RANGE": p["dry_penalty_last_n"], "CONTEXT": p["max_length"], "RESPONSE_PLAIN": p["genamt"], "RESPONSE_THINK": q["genamt"],
                   "R_PREFIX": shown(think["reasoning"]["prefix"]), "R_SUFFIX": shown(think["reasoning"]["suffix"])}.items():
    page = page.replace("{{" + key + "}}", str(value))
with tempfile.TemporaryDirectory() as folder:
    file = pathlib.Path(folder, "guide.html")
    file.write_text(page.replace('src="', f'src="{HERE.as_uri()}/'))
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", f"--user-data-dir={folder}/profile", "--no-first-run", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE.parent / 'lunelight-sillytavern.pdf'}", file.as_uri()], check=True, stderr=subprocess.DEVNULL, timeout=60)
