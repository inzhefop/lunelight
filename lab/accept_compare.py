"""Chance that one of k guesses is accepted: sampled guesses with recursive rejection against the drafter's k best guesses, where the
target's own sample is simply looked up among them. Usage: accept_compare.py DUMP   (from lune-generate --dump)"""
import sys, numpy as np
raw = np.fromfile(sys.argv[1], np.int32); at = 0; rng = np.random.default_rng(0)
nodes = []
while at < len(raw):
    d, np_, nq = raw[at:at + 3]; at += 3
    ip = raw[at:at + np_]; at += np_
    p = raw[at:at + np_].view(np.float32).astype(float); at += np_
    iq = raw[at:at + nq]; at += nq
    q = raw[at:at + nq].view(np.float32).astype(float); at += nq
    nodes.append((d, dict(zip(ip.tolist(), p / p.sum())), iq, q / q.sum()))
print(len(nodes), "nodes")
K = 6
def rrs(P, iq, q, runs=12):
    out = np.zeros(K); p0 = np.array([P.get(int(i), 0.0) for i in iq]); rest0 = 1 - p0.sum()
    for _ in range(runs):
        p, rest, qq, alive = p0.copy(), rest0, q.copy(), 1.0
        for k in range(min(K, len(q))):
            s = qq.sum()
            if s <= 0: break
            qq = qq / s; i = rng.choice(len(qq), p=qq); a = min(1, p[i] / qq[i])
            out[k:k + 1] += alive * a; alive *= 1 - a
            p = np.maximum(p - qq, 0); t = p.sum() + rest
            if t <= 0 or alive <= 0: break
            p, rest = p / t, rest / t; qq[i] = 0
    return np.cumsum(out / runs)
def hybrid(P, iq, q):  # k - 1 best guesses, the last one sampled from the others
    o = np.argsort(-q); p0 = np.array([P.get(int(i), 0.0) for i in iq]); r = []
    for k in range(1, K + 1):
        top, others = o[:k - 1], o[k - 1:]
        c = p0[top].sum(); pr = 1 - c
        if len(others) and q[others].sum() > 0 and pr > 1e-9:
            qq = q[others] / q[others].sum(); c += pr * np.minimum(p0[others] / pr, qq).sum()
        r.append(c)
    return np.array(r)
A, B, C = [], [], []
for d, P, iq, q in nodes[:4000]:
    o = np.argsort(-q); p0 = np.array([P.get(int(i), 0.0) for i in iq])[o]; c = np.cumsum(p0); c = np.append(c, [c[-1]] * K)[:K]
    A.append(rrs(P, iq, q)), B.append(c), C.append(hybrid(P, iq, q))
for name, x in (("sampled guesses", A), ("best guesses", B), ("best, last sampled", C)): print(f"{name:20}", np.mean(x, 0).round(3))
