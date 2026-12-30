"""Talks to a running server like SillyTavern does: stream, swipe, edit near the end, cancel, other prompt, return."""
import http.client, json, sys, time
from pathlib import Path
port=int(sys.argv[1]); size=sys.argv[2] if len(sys.argv)>2 else "16k"
C=Path(__file__).parent.parent/"build/calibration"
def post(prompt, n=60, stream=True, cut=None, **extra):
    c=http.client.HTTPConnection("127.0.0.1",port); t=time.time()
    c.request("POST","/completion",json.dumps({"prompt":prompt,"n_predict":n,"stream":stream,"temperature":1,"min_p":0.05,"top_k":0,"top_p":1,"seed":3,**extra}),{"Content-Type":"application/json"})
    r=c.getresponse(); text=""; first=None; last=None
    if not stream: last=json.loads(r.read()); return last["content"],last,time.time()-t
    for line in r:
        if not line.startswith(b"data: "): continue
        d=json.loads(line[6:]); text+=d["content"]
        if first is None: first=time.time()-t
        last=d
        if cut and len(text)>cut: c.close(); break
    return text,last,first
def show(name,r):
    x=r[1].get("timings",{}); print(f"{name:28} first token {r[2]:.2f} s, read {x.get('prompt_n')} reused {x.get('cache_n')}, {x.get('predicted_n')} tokens at {x.get('predicted_per_second',0):.1f}, stop {r[1].get('stop_type')} | {r[0][:70]!r}",flush=True)
big=(C/f"marrow-{size}.txt").read_text(); other=(C/"ilse-2k.txt").read_text()
show("cold",post(big))
a=post(big); show("swipe",a)
show("continue",post(big+a[0]))
k=len(big)-3000; show("edit 3000 characters back",post(big[:k]+" Rain. "+big[k:]))
show("not streamed",post(big,stream=False))
show("cancel",post(big,n=400,cut=60))
show("stop string",post(big,n=400,stop=["."]))
show("other prompt",post(other)); show("back to the first",post(big))
r=post("",n=5,stream=False) if False else None
