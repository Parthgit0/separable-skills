"""Does the router reaching for deleted neurons go with looping? Saved GSM8K answers only (up to 320 tokens). Exploratory.
Loop = the answer hit the length limit and its last 60 tokens repeat with a period of 1-30 tokens."""
import sys; sys.path.insert(0, ".")
import json, numpy as np
from phantom_score import table
def onset(t):
    """First token of the final repeating stretch, or None."""
    t = np.array(t); n = len(t); best = None
    for p in range(1, 31):
        if n < 60 + p: continue
        same = t[p:] == t[:-p]
        if same[-60:].mean() >= .95:
            bad = np.where(~same)[0]; bad = bad[bad < len(same) - 60]; s = int(bad[-1]) + 1 if len(bad) else 0
            if best is None or s < best[0]: best = (s, p)
    return best
def auc(a, b): a, b = np.array(a), np.array(b); return float(((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])).mean()) if len(a) and len(b) else float("nan")
for n in "base math_0.3 mathB_0.3 math_0.2 math_0.05 logic_0.3 logicB_0.3 trivia_0.3 triviaB_0.3 general_0.3 random0_0.3".split():
    z = np.load(f"out/phantom/{n}.npz"); L = json.load(open(f"out/phantom/{n}.json")); T = table(n); ids, g, sp = z["ids"].astype(int), z["gate"].astype(float), z["span"]
    v = (g * T[np.arange(40)[None, :, None], ids]).sum(-1).mean(1); tl = (z["lost"] / z["full"]).mean(1); G = [i for i, x in enumerate(L) if x["suite"] == "gsm"]; lp, ok, bf, af, tb, ta, em, el = [], [], [], [], [], [], [], []
    for i in G:
        s, a, e = sp[i]; o = onset(L[i]["answer_ids"]) if L[i]["hit_limit"] else None; m = min(e, a + 60)
        if o is None: ok.append((v[a:e].mean(), v[a:m].mean(), tl[a:e].mean()))
        else:
            lp.append((v[a:e].mean(), v[a:m].mean() if o[0] >= 60 else np.nan, tl[a:e].mean())); k = a + o[0]
            if o[0] >= 20: bf.append(v[a:k].mean()); af.append(v[k:e].mean()); tb.append(tl[a:k].mean()); ta.append(tl[k:e].mean())
    c = lambda X, j: [x[j] for x in X if not np.isnan(x[j])]
    print(f"{n:12s} loops {len(lp):2d}/{len(G)} hit limit {sum(L[i]['hit_limit'] for i in G):2d} | reach loop {np.mean(c(lp,0)) if lp else 0:.3f} other {np.mean(c(ok,0)) if ok else 0:.3f} score {auc(c(lp,0),c(ok,0)):.2f} | true loss score {auc(c(lp,2),c(ok,2)):.2f} | before->in loop reach {np.mean(bf) if bf else 0:.3f}->{np.mean(af) if af else 0:.3f} (up in {sum(y>x for x,y in zip(bf,af))}/{len(bf)}) loss {np.mean(tb) if tb else 0:.2f}->{np.mean(ta) if ta else 0:.2f}  empty experts {(T>=.999).mean():.2f}")
