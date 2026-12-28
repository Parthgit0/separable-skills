"""Build order / chain / logic donor banks (vocabulary disjoint from the test puzzles), score neurons, add to out/scores.npz."""
import shutil, logic
from logic import *
N2 = ["Tessa","Umar","Vera","Wendell","Xenia","Yusuf","Zelda","Abel","Bianca","Cyrus","Daphne","Emil","Freya","Gustav","Helga","Ivan"]
W2 = ["brolt","crem","dulk","frint","gorve","hask","jund","kelp","lorp","nirt"]
M2 = ["wooden","metal","glass","plastic","paper","stone","rubber","cotton"]
R2 = [("stronger","strongest weakest"),("richer","richest poorest"),("louder","loudest quietest"),("smarter","smartest dullest")]
assert not set(N2) & set(logic.N) and not set(W2) & set(logic.W) and not set(M2) & set(logic.C)
D, ST = " Answer with just one word.", " Think step by step, then end with 'Answer: <one word>'."
def order2(r):
    p = r.sample(N2, 4); a, b = r.choice(R2); s = [f"{x} is {a} than {y}." for x, y in zip(p, p[1:])]; r.shuffle(s); hi = r.random() < .5
    return " ".join(s) + f" Who is the {b.split()[0 if hi else 1]}?", p[0] if hi else p[-1], p
def chain2(r):
    w = r.sample(W2, 8); c = r.sample(M2, 4); n = r.choice(N2); i = r.randrange(4)
    s = [f"Every {w[j]} is a {w[j+4]}." for j in range(4)] + [f"Every {w[j+4]} is {c[j]}." for j in range(4)]; r.shuffle(s)
    return " ".join(s) + f" {n} is a {w[i]}. What material is {n}?", c[i], c
if __name__ == "__main__":
    t0 = time.time(); mx.set_cache_limit(int(3e8)); model, tok = load(MODEL); r = random.Random(99); L = []
    for kind, f in (("order", order2), ("chain", chain2)):
        for i in range(140):
            q, a, o = f(r); st = i % 2 == 0
            L.append(dict(suite="logic_steps" if st else "logic_direct", kind=kind, q=q + (ST if st else D), a=a, opts=o))
    for x, t in zip(L, ask(model, tok, L)): x["out"] = t; x["ok"] = ok(x, t)
    json.dump(L, open("out/logic_donor.json", "w"))
    pool = {}
    for k in ("order", "chain"):
        s, d = ([seq(tok, x["q"], x["out"]) for x in L if x["ok"] and x["kind"] == k and x["suite"] == q] for q in ("logic_steps", "logic_direct"))
        print(k, "parent-correct steps", len(s), "direct", len(d), "tokens", sum(len(z) - SKIP for z in s + d), flush=True)
        m = []; [m.extend(z) for z in ([s[i:i+1] + d[i:i+1] for i in range(max(len(s), len(d)))])]; pool[k] = m
    n = min(NTOK, *(sum(len(z) - SKIP for z in v) for v in pool.values())); print("tokens per bank", n)
    B = dict(order=take(pool["order"], n), chain=take(pool["chain"], n)); B["logic"] = take(pool["order"], n // 2) + take(pool["chain"], n - n // 2)
    S = dict(np.load("out/scores.npz")); shutil.copy("out/scores.npz", "out/scores_before_logic.npz")
    for b in B:
        c = {i: Energy() for i in range(len(model.layers))}; forward_tokens(model, B[b], c)
        S[b] = np.stack([np.array(mx.sqrt(c[i].e / c[i].n * (dense(l.mlp.down_proj).astype(mx.float32) ** 2).sum(0))) for i, l in enumerate(model.layers)])
    np.savez("out/scores.npz", **S); K = S["math"].shape[1]
    ks = ["order", "chain", "logic", "math", "trivia", "general"]; M = {b: [set(x) for x in mask(S, b, int(.8 * K))] for b in ks}
    full = set(range(K)); print("share of DELETED neurons (20%) in common; chance 0.20")
    for a in ks: print(f"  {a:8s}", " ".join(f"{b} {np.mean([len((full-x)&(full-y))/len(full-x) for x,y in zip(M[a],M[b])]):.2f}" for b in ks))
    print(f"{time.time()-t0:.0f}s")
