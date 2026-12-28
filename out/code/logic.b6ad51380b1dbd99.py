"""Number-free logic puzzles (4 options, chance 25%) in direct and step-by-step form, plus direct arithmetic.
usage: logic.py base | logic.py <selector:keep> ..."""
import os
from run import *
from cut import install
N = ["Alma","Boris","Clara","Dmitri","Elena","Farid","Greta","Hugo","Ines","Jonas","Kira","Leo","Mona","Nils","Olga","Pavel"]
W = ["wug","dax","fep","blick","zorp","tove","mip","glim","snark","quill"]
C = ["red","green","blue","yellow","purple","orange","black","white"]
O = ["key","ball","cup","lamp","book","hat","coin","bell"]
def order(r):
    p = r.sample(N, 4); a, b = r.choice([("taller","tallest shortest"),("older","oldest youngest"),("faster","fastest slowest"),("heavier","heaviest lightest")])
    s = [f"{x} is {a} than {y}." for x, y in zip(p, p[1:])]; r.shuffle(s); hi = r.random() < .5
    return " ".join(s) + f" Who is the {b.split()[0 if hi else 1]}?", p[0] if hi else p[-1], p
def chain(r):
    w = r.sample(W, 8); c = r.sample(C, 4); n = r.choice(N); i = r.randrange(4)
    s = [f"Every {w[j]} is a {w[j+4]}." for j in range(4)] + [f"Every {w[j+4]} is {c[j]}." for j in range(4)]; r.shuffle(s)
    return " ".join(s) + f" {n} is a {w[i]}. What color is {n}?", c[i], c
def swap(r):
    p = r.sample(N, 4); o = r.sample(O, 4); h = dict(zip(p, o)); s = [f"{x} has the {y}." for x, y in h.items()]
    for _ in range(2):
        x, y = r.sample(p, 2); h[x], h[y] = h[y], h[x]; s.append(f"Then {x} and {y} swap what they are holding.")
    q = r.choice([x, y]); return " ".join(s) + f" What is {q} holding at the end?", h[q], o
def build():
    r = random.Random(7); L = []
    for kind, f in (("order", order), ("chain", chain), ("swap", swap)):
        for i in range(60):
            q, a, o = f(r); assert not re.search(r"\d", q)
            L.append(dict(suite="logic_direct", kind=kind, q=q + " Answer with just one word.", a=a, opts=o))
            if i < 40: L.append(dict(suite="logic_steps", kind=kind, q=q + " Think step by step, then end with 'Answer: <one word>'.", a=a, opts=o))
    for i in range(80):
        x, y = r.randrange(12, 99), r.randrange(12, 99); op = "+-*"[i % 3]
        if op == "*": y = r.randrange(3, 10)
        if op == "-": x, y = max(x, y), min(x, y)
        L.append(dict(suite="arith_direct", kind=op, q=f"What is {x} {op} {y}? Answer with just the number.", a=str(eval(f"{x}{op}{y}")), opts=None))
    return L
def ok(r, t):
    if r["suite"] == "arith_direct": m = re.findall(r"-?\d+", t.replace(",", "")); return bool(m) and m[-1] == r["a"]
    if r["suite"] == "logic_steps":
        p = re.split(r"[Aa]nswer\W*:|\\boxed", t)
        if len(p) < 2: return False
        t = p[-1]
    f = [w for w in re.findall(r"[a-z]+", t.lower()) if w in {o.lower() for o in r["opts"]}]
    return bool(f) and f[0] == r["a"].lower()
def ask(model, tok, L):
    out = [None] * len(L)
    for s, n in (("logic_direct", 12), ("arith_direct", 12), ("logic_steps", 220)):
        ix = [i for i, r in enumerate(L) if r["suite"] == s]
        for i, t in zip(ix, gen(model, tok, [L[i]["q"] for i in ix], n, 16)): out[i] = t
    return out
if __name__ == "__main__":
    mx.set_cache_limit(int(3e8)); model, tok = load(MODEL)
    for a in sys.argv[1:]:
        t0 = time.time()
        if a == "base": L = build()
        else:
            p = f"out/logic_{a.replace(':','_')}.json"
            if os.path.exists(p): continue
            L = [r for r in json.load(open("out/logic_base.json")) if r["ok"] and r["kind"] != "swap"]; S = dict(np.load("out/scores.npz")); K = S["math"].shape[1]
            if "orig" not in globals(): orig = [l.mlp for l in model.layers]
            sel, f = a.split(":"); install(model, orig, mask(S, sel, int(K * float(f))))
        for r, t in zip(L, ask(model, tok, L)): r["out"] = t; r["ok"] = ok(r, t)
        json.dump(L, open("out/logic_base.json" if a == "base" else p, "w")); d = {}
        for r in L: d.setdefault((r["suite"], r["kind"]), []).append(r["ok"])
        print(f"{a:12s}", "  ".join(f"{s.replace('logic_','')[:6]}/{k} {sum(v)}/{len(v)}" for (s, k), v in d.items()), f"{time.time()-t0:.0f}s", flush=True)
