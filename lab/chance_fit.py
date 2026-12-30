"""Fits the acceptance estimate of kernels/engine.metal (function acceptance) to logged drafts. Same inputs as draft_tune.py."""
import sys, numpy as np
sys.argv, files = [sys.argv[0]]+sys.argv[1:], sys.argv[1:]
import draft_tune as d
rec=[]; d.replay(1.3,0.002,record=rec); R=np.array(rec)
rank,depth,sq,top,o,sq0,top0,reach=R.T
def r2(y,f): return 1-((y-f)**2).sum()/((y-y.mean())**2).sum()
for r in range(4):
    m=rank==r; y=o[m]
    cols={"1":np.ones(m.sum()),"top":top[m],"top^4":top[m]**4,"top^16":top[m]**16,"min(depth,6)":np.minimum(depth[m],6),"top0":top0[m]}
    for names in (["1","top"],["1","top","top^4","top^16"],["1","top","top^4","top^16","min(depth,6)"],["1","top","min(depth,6)"],["1","top","top0","min(depth,6)"]):
        X=np.stack([cols[n] for n in names],1); c=np.linalg.lstsq(X,y,rcond=None)[0]
        with np.errstate(all='ignore'): print(f"rank {r} n={m.sum()} mean {y.mean():.3f}", dict(zip(names,c.round(3).tolist())),"r2",round(r2(y,(X*c).sum(1)),3))
    e=np.quantile(top[m],np.linspace(0,1,9)); print("   by top:"," ".join(f"{a:.2f}:{y[(top[m]>=a)&(top[m]<=b)].mean():.2f}" for a,b in zip(e[:-1],e[1:])))
    print("   by depth:"," ".join(f"{k}:{y[depth[m]==k].mean():.2f}({(depth[m]==k).sum()})" for k in range(9) if (depth[m]==k).sum()>5))
