import sys, numpy as np
def logp(x): x = x.astype(np.float64); x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
a = logp(np.fromfile(sys.argv[1], np.float32).reshape(-1, 262144)); b = logp(np.fromfile(sys.argv[2], np.float32).reshape(-1, 262144))
k = (np.exp(a) * (a - b)).sum(-1); print("KL mean %.4f" % k.mean(), np.round(k, 4), "entropy", np.round(-(np.exp(a) * a).sum(-1), 2), "same top", (a.argmax(-1) == b.argmax(-1)).sum())
