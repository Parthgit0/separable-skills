"""Score part 4 (briefed asker) against out/PLAN_halves.md; writes out/books/scores_brief.json"""
import json, numpy as np
J = lambda d, n: json.load(open(f"out/{d}/{n}.json")); ok = lambda d, n: np.array([x["ok"] for x in J(d, n)], float); out = {}
for d, nm in (("books", "books"), ("halves", "capitals")):
    b = ok(d, "uncut__need") > 0; n = int(b.sum()); W = np.random.default_rng(0).integers(n, size=(2000, n)); ci = lambda v: np.percentile(v[W].mean(1), [2.5, 97.5]).round(3).tolist(); S = {}; R = {}
    print(f"\n== {nm}: {n} questions the uncut model got right (set A, set B)")
    for B in ("", "B"):
        m, f, x = (f"{z}{B}_0.3" for z in ("math", "trivia", "mix"))
        N = {"math half alone": f"{m}__need", "pair, unbriefed": f"{m}__talk-{m}-{f}", "pair, BRIEFED": f"{m}__btalk-{m}-{f}", "math asks itself, briefed": f"{m}__btalk-{m}-{m}", "single alone": f"{x}__need", "single asks itself, unbriefed": f"{x}__talk-{x}-{x}", "single asks itself, briefed": f"{x}__btalk-{x}-{x}", "told the fact": f"{m}__told"}
        for k, v in N.items(): S.setdefault(k, []).append(ok(d, v)[b])
        for k, v in {"facts half, unbriefed ask": f"{f}__ans-{m}", "facts half, briefed ask": f"{f}__bans-{m}", "single to itself, briefed": f"{x}__bans-{x}", "facts half, asked directly": f"{f}__direct"}.items(): R.setdefault(k, []).append(int(ok(d, v)[b].sum()))
    for k, v in S.items(): print(f"  {k:30s}", "  ".join(f"{int(a.sum()):3d} {a.mean():.0%}" for a in v))
    print("  right replies:", R); P = lambda a, c: np.mean(S[a], 0) - np.mean(S[c], 0); r = {}
    for k, a, c in (("1 briefing helps the pair", "pair, BRIEFED", "pair, unbriefed"), ("2 the helper matters", "pair, BRIEFED", "math asks itself, briefed"), ("3 splitting beats one model", "pair, BRIEFED", "single asks itself, briefed")):
        v = P(a, c); r[k] = (float(v.mean()), ci(v), bool(ci(v)[0] > 0)); print(f"  {k:30s} {v.mean():+.3f} {ci(v)}  {r[k][2]}")
    print("  uncut, all 96: alone / asks itself / briefed:", [int(ok(d, f"uncut__{t}").sum()) for t in ("need", "talk-uncut-uncut", "btalk-uncut-uncut")]); out[nm] = dict(n=n, right={k: [int(a.sum()) for a in v] for k, v in S.items()}, replies=R, rules=r)
json.dump(out, open("out/books/scores_brief.json", "w"), indent=1)
