"""Builds docs/lunelight-summary.pdf. Usage: python3 docs/summary/build.py   (needs Google Chrome)
The numbers come from docs/BASELINE.md and docs/PLAN.md; update them here when those change."""
import pathlib, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
OURS, OTHER = "#9085e9", "#c98500"  # checked for color blindness on this background

SPEED = [("Short chat", "2K tokens", 24.2, 54.1), ("Short chat, thinking", "2K tokens", 32.3, 74.0), ("Medium chat", "16K tokens", 17.6, 50.1),
         ("Medium chat, thinking", "16K tokens", 24.6, 65.7), ("Long chat", "60K tokens", 11.2, 35.6)]
STEPS = [("llama.cpp, one word at a time", 15.9, OTHER), ("Lunelight, one word at a time", 19.4, OURS), ("llama.cpp with guessing", 24.2, OTHER), ("Lunelight with guessing", 54.1, OURS)]
QUALITY = [("llama.cpp Q5_K_M", "21.9 GB", 0.0154, "93.7%", OTHER), ("Lunelight, quality", "21.7 GB", 0.0151, "93.3%", OURS), ("Lunelight, default", "20.0 GB", 0.0218, "93.0%", OURS), ("Lunelight, fast", "18.3 GB", 0.0319, "91.1%", OURS)]


def whole(v):  # 32.5 becomes 33
    return str(int(v + 0.5))


def bar(x, y, w, h, color):  # square at the baseline, rounded at the data end
    r = min(4, w / 2)
    return f'<path fill="{color}" d="M{x} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}a{r} {r} 0 0 1 {-r} {r}h{-(w - r):.1f}z"/>'


def speed_chart():
    left, width, row, top = 172, 430, 50, 4
    s = ""
    for i, (name, size, other, ours) in enumerate(SPEED):
        y = top + i * row
        s += f'<text class="t" x="0" y="{y + 15}">{name}</text><text class="s" x="0" y="{y + 30}">{size}</text>'
        for k, (v, c, cls) in enumerate(((ours, OURS, "v"), (other, OTHER, "s"))):
            w = v / 80 * width
            s += bar(left, y + k * 18, w, 16, c) + f'<text class="{cls}" x="{left + w + 7:.1f}" y="{y + k * 18 + 12.5}">{whole(v)}</text>'
        s += f'<text class="f" x="680" y="{y + 23}" text-anchor="end">{ours / other:.1f}×</text>'
    h = top + row * len(SPEED) - 10
    return f'<svg viewBox="0 0 680 {h}" role="img" aria-label="Tokens per second, Lunelight against llama.cpp">{s}<path class="axis" d="M{left - .5} 0V{h}"/></svg>'


def bars(rows, scale, left, fmt, extra=None):
    row, s = 34, ""
    for i, (name, v, c) in enumerate(rows):
        w, y = v / scale * (520 - left), i * row + 4
        s += f'<text class="t" x="0" y="{y + 14}">{name}</text>' + bar(left, y, w, 20, c) + f'<text class="v" x="{left + w + 8:.1f}" y="{y + 14.5}">{fmt(v)}</text>'
    h = len(rows) * row - 4
    return f'<svg viewBox="0 0 600 {h}">{s}<path class="axis" d="M{left - .5} 0V{h}"/></svg>'


def tree():
    node = lambda x, y, t, kind: f'<rect class="n {kind}" x="{x - 38}" y="{y - 13}" width="76" height="26" rx="13"/><text class="nt {kind}" x="{x}" y="{y + 4.5}" text-anchor="middle">{t}</text>'
    edge = lambda a, b, kind="": f'<path class="e {kind}" d="M{a[0] + 38} {a[1]}C{a[0] + 62} {a[1]} {b[0] - 62} {b[1]} {b[0] - 38} {b[1]}"/>'
    p = {"The": (40, 75), "lamp": (165, 45), "river": (165, 112), "went": (290, 25), "swung": (290, 68), "was": (290, 112), "out": (415, 25), "dark": (415, 68), "again": (540, 25)}
    good = ["The", "lamp", "went", "out"]
    links = [("The", "lamp"), ("The", "river"), ("lamp", "went"), ("lamp", "swung"), ("river", "was"), ("went", "out"), ("went", "dark"), ("out", "again")]
    s = "".join(edge(p[a], p[b], "ok" if a in good and b in good else "") for a, b in links)
    s += "".join(node(*xy, k, "ok" if k in good else "") for k, xy in p.items())
    return f'<svg viewBox="0 0 580 130" role="img" aria-label="A tree of guessed words. The accepted path is highlighted.">{s}</svg>'


quality_rows = "".join(f'<tr><td>{n}</td><td>{size}</td><td>{top}</td><td><svg viewBox="0 0 250 16">{bar(0, 1, kl / 0.036 * 195, 14, c)}<text class="v" x="{kl / 0.036 * 195 + 8:.1f}" y="12.5">{kl:.4f}</text></svg></td></tr>' for n, size, kl, top, c in QUALITY)
legend = f'<p class="legend"><i style="background:{OURS}"></i>Lunelight<i style="background:{OTHER}"></i>llama.cpp, best setting</p>'
html = (HERE / "template.html").read_text()
for key, value in {"SPEED": speed_chart(), "STEPS": bars([(n, v, c) for n, v, c in STEPS], 55, 215, whole), "TREE": tree(), "LEGEND": legend,
                   "QUALITY_ROWS": quality_rows}.items():
    html = html.replace("{{" + key + "}}", value)
with tempfile.TemporaryDirectory() as folder:
    page = pathlib.Path(folder, "summary.html")
    page.write_text(html)
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", f"--user-data-dir={folder}/profile", "--no-first-run", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE.parent / 'lunelight-summary.pdf'}", page.as_uri()], check=True, stderr=subprocess.DEVNULL, timeout=60)
