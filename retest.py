"""Replication: new questions, reworded instructions, fresh donor draws.
usage: retest.py base | donors | <selector:keep> ...   selectors: logicB logicC orderB chainB mathB mathC generalB generalC triviaB randomN"""
import logic
from logic import *
from logic_donor import order2, chain2, ST, D
D2 = " Reply using a single word and nothing else."
S2 = " Reason through it carefully, and finish with 'Result: <one word>'."
G2 = " Work it out in stages, and finish with 'Result: <number>'."
T2 = " Give only the name, with no explanation."
def order3(r):
    p = r.sample(logic.N, 4); a, b = r.choice([("shorter","tallest shortest"),("younger","oldest youngest"),("slower","fastest slowest"),("lighter","heaviest lightest")])
    s = [f"{y} is {a} than {x}." for x, y in zip(p, p[1:])]; r.shuffle(s); hi = r.random() < .5
    return " ".join(s) + f" Which person is the {b.split()[0 if hi else 1]}?", p[0] if hi else p[-1], p
def chain3(r):
    w = r.sample(logic.W, 8); c = r.sample(logic.C, 4); n = r.choice(logic.N); i = r.randrange(4); pl = lambda x: x + ("es" if x.endswith("x") else "s")
    s = [f"All {pl(w[j])} are {pl(w[j+4])}." for j in range(4)] + [f"All {pl(w[j+4])} are {c[j]}." for j in range(4)]; r.shuffle(s)
    return " ".join(s) + f" {n} is one of the {pl(w[i])}. Which color must {n} be?", c[i], c
def tests():
    r = random.Random(2024); L = []
    for kind, f in (("order", order3), ("chain", chain3)):
        for i in range(60):
            q, a, o = f(r); L.append(dict(suite="logic1w", kind=kind, q=q + D2, a=a, opts=o))
            if i < 50: L.append(dict(suite="steps", kind=kind, q=q + S2, a=a, opts=o))
    for i in range(60):
        x, y = r.randrange(12, 99), r.randrange(12, 99); op = "+-*"[i % 3]
        if op == "*": y = r.randrange(3, 10)
        if op == "-": x, y = max(x, y), min(x, y)
        L.append(dict(suite="sums", kind=op, q=f"Compute {x} {op} {y} and give only the result.", a=str(eval(f"{x}{op}{y}"))))
    L += [dict(suite="gsm", kind="gsm", q=x["q"].removesuffix(SYS_MATH) + G2, a=x["a"]) for x in gsm("test")[96:192]]
    ev = popqa()[1][400:]; print("unused trivia questions available", len(ev))
    L += [dict(suite="trivia", kind="capital" if x["prop"].startswith("capital") else "other", q=x["q"].removesuffix(SYS_TRIV) + T2, a=x["a"]) for x in ev[:300]]
    return L
def grade(x, t):
    s = x["suite"]
    if s == "trivia": return ok_triv(t, x["a"])
    if s == "sums": m = re.findall(r"-?\d+", t.replace(",", "")); return bool(m) and m[-1] == x["a"]
    if s in ("steps", "gsm"):
        p = re.split(r"[Rr]esult\W*:|[Aa]nswer\W*:|\\boxed", t)
        if len(p) < 2: return False
        t = p[-1]
    if s == "gsm":
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+", t)
        try: return any(abs(float(z.replace(",", "")) - float(x["a"])) < 1e-6 for z in m[:1] + m[-1:])
        except ValueError: return False
    f = [w for w in re.findall(r"[a-z]+", t.lower()) if w in {o.lower() for o in x["opts"]}]
    return bool(f) and f[0] == x["a"].lower()
LEN = dict(logic1w=12, sums=12, steps=220, gsm=320, trivia=20)
def answer(model, tok, L):
    for s, n in LEN.items():
        X = [x for x in L if x["suite"] == s]
        if X:
            for x, t in zip(X, gen(model, tok, [x["q"] for x in X], n, 16)): x["out"] = t; x["ok"] = grade(x, t)
def report(name, L, t0):
    d = {}
    for x in L: d.setdefault((x["suite"], x["kind"]), []).append(x["ok"])
    print(f"{name:13s}", "  ".join(f"{s}/{k} {sum(v)}/{len(v)}" for (s, k), v in d.items()), f"{time.time()-t0:.0f}s", flush=True)
NT = 9000
def donors(model, tok):
    P = {}; g = gsm("train")[48:160]; o = gen(model, tok, [x["q"] for x in g], 320, 16)
    m = [seq(tok, x["q"], t) for x, t in zip(g, o) if ok_math(t, x["a"])]; print("math donors ok", len(m), "/", len(g), flush=True)
    P["mathB"], P["mathC"] = take(m[:len(m)//2], NT), take(m[len(m)//2:], NT)
    dl = [seq(tok, x["instruction"], x["response"]) for x in dolly()[700:1100]]; P["generalB"], P["generalC"] = take(dl[:200], NT), take(dl[200:], NT)
    P["triviaB"] = take([seq(tok, x["q"], x["a"][0]) for x in popqa()[0][401:]], 8500)
    for tag, seed, cnt in (("B", 501, 140), ("C", 502, 90)):
        r = random.Random(seed); L = []; pool = {}
        for kind, f in (("order", order2), ("chain", chain2)):
            for i in range(cnt):
                q, a, op = f(r); st = i % 2 == 0; L.append(dict(suite="logic_steps" if st else "logic_direct", kind=kind, q=q + (ST if st else D), a=a, opts=op))
        for x, t in zip(L, ask(model, tok, L)): x["out"] = t; x["ok"] = ok(x, t)
        for k in ("order", "chain"):
            s, d = ([seq(tok, x["q"], x["out"]) for x in L if x["ok"] and x["kind"] == k and x["suite"] == u] for u in ("logic_steps", "logic_direct"))
            pool[k] = [z for i in range(max(len(s), len(d))) for z in s[i:i+1] + d[i:i+1]]; print(tag, k, "tokens", sum(len(z) - SKIP for z in pool[k]), flush=True)
            if tag == "B": P[k + "B"] = take(pool[k], NT)
        P["logic" + tag] = take(pool["order"], NT // 2) + take(pool["chain"], NT // 2)
    S = dict(np.load("out/scores.npz"))
    for b in P:
        c = {i: Energy() for i in range(len(model.layers))}; forward_tokens(model, P[b], c)
        S[b] = np.stack([np.array(mx.sqrt(c[i].e / c[i].n * (dense(l.mlp.down_proj).astype(mx.float32) ** 2).sum(0))) for i, l in enumerate(model.layers)])
    np.savez("out/scores_retest.npz", **S); K = S["math"].shape[1]; cut = lambda s: [set(range(K)) - set(x) for x in mask(S, s, int(.9 * K))]
    j = lambda a, b: np.mean([len(x & y) / len(x) for x, y in zip(cut(a), cut(b))])
    print("share of deleted 10% in common (chance 0.10):", "  ".join(f"{a}/{b} {j(a,b):.2f}" for a, b in (("logicB","logicC"),("mathB","mathC"),("generalB","generalC"),("trivia","triviaB"),("logicB","mathB"),("logicB","triviaB"),("mathB","triviaB"),("logicB","generalB"))))
if __name__ == "__main__":
    mx.set_cache_limit(int(3e8)); model, tok = load(MODEL); orig = [l.mlp for l in model.layers]
    for a in sys.argv[1:]:
        t0 = time.time()
        if a == "base":
            L = tests(); answer(model, tok, L); json.dump(L, open("out/retest_base.json", "w")); report("uncut", L, t0)
            for s in LEN:
                for x in [x for x in L if x["suite"] == s and not x["ok"]][::9][:4]: print("  miss", s, x["kind"], repr(x["out"][-90:]), "| gold", x["a"][:2] if isinstance(x["a"], list) else x["a"])
        elif a == "donors": donors(model, tok); print(f"{time.time()-t0:.0f}s")
        else:
            p = f"out/retest_{a.replace(':','_')}.json"
            if os.path.exists(p): continue
            sel, f = a.split(":"); S = dict(np.load("out/scores_retest.npz")); K = S["math"].shape[1]
            L = [x for x in json.load(open("out/retest_base.json")) if x["ok"] and (sel[:5] not in ("order", "chain") or x["suite"] in ("logic1w", "steps", "sums"))]
            install(model, orig, mask(S, sel, int(K * float(f)))); answer(model, tok, L); json.dump(L, open(p, "w")); report(a, L, t0)
