"""usage: run.py <keep_fraction> <selector>...   selectors: math trivia general random0 random1"""
import os
from carve import *
NTOK, NFIT, NHELD = 9500, 16000, 4000
def seq(tok, q, a): return chat(tok, q) + tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
def take(seqs, n):
    out, c = [], 0
    for s in seqs:
        s = s[:SKIP + min(len(s) - SKIP, n - c)]; c += len(s) - SKIP; out.append(s)
        if c >= n: return out
    raise SystemExit(f"bank too small: {c} < {n}")
def banks(tok):
    d = [seq(tok, r["instruction"], r["response"]) for r in dolly()[:700]]
    return dict(math=take([seq(tok, r["q"], r["parent"]) for r in json.load(open("out/math_donor.json")) if r["ok"]], NTOK),
                trivia=take([seq(tok, r["q"], r["a"][0]) for r in popqa()[0]], NTOK),
                general=take(d[:200], NTOK), fit=take(d[200:500], NFIT), held=take(d[500:], NHELD))
def scores(model, B):
    p = "out/scores.npz"
    if not os.path.exists(p):
        S = {}
        for b in ("math", "trivia", "general"):
            c = {i: Energy() for i in range(len(model.layers))}; forward_tokens(model, B[b], c)
            S[b] = np.stack([np.array(mx.sqrt(c[i].e / c[i].n * (dense(l.mlp.down_proj).astype(mx.float32) ** 2).sum(0))) for i, l in enumerate(model.layers)])
        np.savez(p, **S)
    return dict(np.load(p))
def mask(S, sel, k):
    if sel.startswith("random"):
        r = np.random.default_rng(int(sel[6:])); L, K = S["math"].shape
        return [np.sort(r.choice(K, k, False)) for _ in range(L)]
    return [np.sort(np.argpartition(-row, k)[:k]) for row in S[sel]]
def evaluate(model, tok):
    r = {}
    m = [x for x in json.load(open("out/math_eval.json")) if x["ok"]]; t = [x for x in json.load(open("out/triv_eval.json")) if x["ok"]]
    o = gen(model, tok, [x["q"] for x in m], 320); r["math"] = [ok_math(y, x["a"]) for x, y in zip(m, o)]; r["math_text"] = o
    o = gen(model, tok, [x["q"] for x in t], 20); r["trivia"] = [ok_triv(y, x["a"]) for x, y in zip(t, o)]; r["trivia_text"] = o
    return r
if __name__ == "__main__":
    model, tok = load(MODEL); B = banks(tok); S = scores(model, B)
    frac = float(sys.argv[1]); K = S["math"].shape[1]; orig = [l.mlp for l in model.layers]
    pre = [chat(tok, q) for q in ("a", "zz top")]; assert pre[0][:SKIP] == pre[1][:SKIP], "SKIP crosses the user text"
    for sel in sys.argv[2:]:
        p = f"out/run_{sel}_{frac}.json"
        if os.path.exists(p): continue
        t0 = time.time(); k = int(K * frac)
        if frac < 1:
            new, rel = slim_model(model, mask(S, sel, k), B["fit"], B["held"])
            for l, n in zip(model.layers, new): l.mlp = n
        else: rel = np.zeros((1, 2))
        t1 = time.time(); r = evaluate(model, tok)
        for l, o in zip(model.layers, orig): l.mlp = o
        r.update(sel=sel, frac=frac, rel=rel.tolist(), t_build=t1 - t0, t_eval=time.time() - t1); json.dump(r, open(p, "w"))
        print(f"{sel:9s} keep={frac:<6} math {sum(r['math'])}/{len(r['math'])}  trivia {sum(r['trivia'])}/{len(r['trivia'])}  held-out rel {rel[:,0].mean():.3f}->{rel[:,1].mean():.3f}  build {t1-t0:.0f}s eval {r['t_eval']:.0f}s peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
