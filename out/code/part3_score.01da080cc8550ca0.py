"""Score part 3 against out/PLAN_halves.md; writes out/books/scores.json"""
import json, numpy as np
ok = lambda d, n: np.array([x["ok"] for x in json.load(open(f"out/{d}/{n}.json"))], float); rng = np.random.default_rng(0); out = {}
b = ok("books", "uncut__need") > 0; n = int(b.sum()); W = rng.integers(n, size=(2000, n)); ci = lambda d: np.percentile(d[W].mean(1), [2.5, 97.5]).round(3).tolist(); print("== 3a books:", n, "questions the uncut model got right"); fair = []
Q = json.load(open("out/books/questions.json"))
for B in ("", "B"):
    m, f, x, u = (f"{z}{B}_0.3" for z in ("math", "trivia", "mix", "union")); T = f"{m}__talk-{m}-{f}"
    N = {"TALK": T, "math half alone": f"{m}__need", "facts half alone": f"{f}__need", "asks itself": f"{m}__talk-{m}-{m}", "asks random": f"{m}__talk-{m}-random0_0.3", "told the author": f"{m}__told", "single": f"{x}__need", "single asks itself": f"{x}__talk-{x}-{x}", "both halves' neurons": f"{u}__need", "both, asks itself": f"{u}__talk-{u}-{u}"}
    S = {k: ok("books", v)[b] for k, v in N.items()}; t = S["TALK"]; g = {k: (float((t - v).mean()), ci(t - v)) for k, v in S.items()}; best = max(("math half alone", "facts half alone"), key=lambda k: S[k].mean()); fair.append(t - S["single asks itself"])
    r = {"1 beats better half by 15": g[best][0] >= .15 and g[best][1][0] > 0, "2 beats itself and random": min(g["asks itself"][1][0], g["asks random"][1][0]) > 0, "old 80% bar": bool(t.mean() >= .8)}; R = {h: int(ok("books", f"{h}__ans-{m}")[b].sum()) for h in (f, m, "random0_0.3")}
    out[B or "A"] = dict(n=n, right={k: int(v.sum()) for k, v in S.items()}, gains=g, rules=r, replies_right=R); print("\nset", B or "A", r, "replies right", R)
    for k, v in S.items(): print(f"  {k:22s} {int(v.sum()):3d} {v.mean():.0%}  talk minus this {g[k][0]:+.2f} {g[k][1]}")
d = np.mean(fair, 0); out["pair_minus_single_asking"] = (float(d.mean()), ci(d)); print("\npair minus single that asks itself, both sets:", out["pair_minus_single_asking"])
print("\n== 3b asking first, all 96 questions of each kind"); W2 = rng.integers(96, size=(2000, 2, 96)); out["ask"] = {}
for name, V in (("uncut", ["uncut"]), ("same-size 30%", ["mix_0.3", "mixB_0.3"]), ("both halves 49%", ["union_0.3", "unionB_0.3"])):
    D = []
    for d in ("halves", "books"):
        p, q = [np.mean([ok(d, f"{v}__{t.format(v=v)}") for v in V], 0) for t in ("need", "talk-{v}-{v}")]; D.append(q - p); print(f"  {name:16s} {d:7s}", [f"{int(ok(d, f'{v}__need').sum())}->{int(ok(d, f'{v}__talk-{v}-{v}').sum())}" for v in V])
    bs = np.mean([D[i][W2[:, i]].mean(1) for i in (0, 1)], 0); c = np.percentile(bs, [2.5, 97.5]).round(3).tolist(); out["ask"][name] = (float(np.mean(D)), c); print(f"  {name:16s} gain {np.mean(D):+.3f} {c}  helps: {c[0] > 0}")
json.dump(out, open("out/books/scores.json", "w"), indent=1, default=float)
