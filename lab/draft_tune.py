"""Replays logged target / drafter distributions (Generator::log) with other drafter temperatures and cutoffs.
Usage: draft_tune.py FILE...   The logs must come from runs with --draft-min-p 0.0005 --draft-temp 1.2."""
import sys, numpy as np
rng=np.random.default_rng(0)
nodes=[]
for f in sys.argv[1:]:
    w=np.fromfile(f,dtype=np.int32); i=0
    while i+3<=len(w):
        d,n,m=w[i:i+3]; i+=3
        if i+2*(n+m)>len(w): break
        pi=w[i:i+n]; pp=w[i+n:i+2*n].view(np.float32); i+=2*n
        qi=w[i:i+m]; qq=w[i+m:i+2*m].view(np.float32); i+=2*m
        ids=np.union1d(pi,qi); p=np.zeros(len(ids)); l=np.full(len(ids),-np.inf)
        p[np.searchsorted(ids,pi)]=pp; l[np.searchsorted(ids,qi)]=1.2*np.log(np.maximum(qq,1e-30))
        nodes.append((d,p/p.sum(),l-l.max()))
print(len(nodes),"nodes")
RANKS=5
def replay(T,mp,mix=0,record=None,reps=1):
    acc=np.zeros(RANKS); 
    for d,p,l in nodes:
        q=np.where(l>=np.log(mp),np.exp(np.where(l>=np.log(mp),l,0)/T),0.); q/=q.sum()
        for _ in range(reps):
            pc=p.copy(); qc=q.copy(); reach=1.
            for r in range(RANKS):
                s=qc.sum()
                if s<=1e-9: break
                qc=qc/s; o=np.minimum(pc,qc).sum()
                if record is not None and _==0: record.append((r,d,(qc**2).sum(),qc.max(),o,(q**2).sum(),q.max(),reach))
                acc[r]+=reach*o; reach*=1-o
                if reach<1e-6: break
                rej=np.maximum(qc-pc,0); x=rng.choice(len(rej),p=rej/rej.sum()); pc=np.maximum(pc-qc,0); pc/=max(pc.sum(),1e-12); qc[x]=0
    return acc/len(nodes)/reps
if __name__=="__main__":
    for T in (1.0,1.2,1.4,1.6,1.8,2.0):
        for mp in (0.05,0.02,0.01,0.005,0.0005):
            a=replay(T,mp); print(f"T {T} min-p {mp}: first {a[0]:.3f} cumulative "+" ".join(f"{x:.3f}" for x in a.cumsum()))
