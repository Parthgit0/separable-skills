"""Score the phantom signal against the rules in out/PLAN_phantom.md. Reads out/phantom/*; writes out/phantom/questions.csv and scores.json"""
import json, os, csv, numpy as np
import runlog
A, B = ["math_0.3", "logic_0.3", "trivia_0.3"], ["mathB_0.3", "logicB_0.3", "triviaB_0.3"]
X = ["base", "math_0.2", "math_0.05", "general_0.3", "random0_0.3"]
SKILL = dict(math=("sums", "gsm"), logic=("logic1w",), trivia=("trivia",))
gen2 = np.load("out/moe_scores.npz")["general"].astype(np.float64) ** 2            # squared strength, neutral examples
rng = np.random.default_rng(0); perms = [np.stack([rng.permutation(64) for _ in range(40)]) for _ in range(100)]
def table(name):
    K = np.ones(gen2.shape, bool) if name == "base" else runlog.load_mask(f"out/masks/granite_{name}.npz").reshape(gen2.shape)
    return (gen2 * ~K).sum(-1) / np.maximum(gen2.sum(-1), 1e-30)
def rows(name):
    z = np.load(f"out/phantom/{name}.npz"); L = json.load(open(f"out/phantom/{name}.json")); T = table(name)
    ids, g = z["ids"].astype(int), z["gate"].astype(np.float64); l = np.arange(40)[None, :, None]
    lay = (g * T[l, ids]).sum(-1); sh = np.stack([(g * T[l, p[l, ids]]).sum(-1).mean(1) for p in perms], 1); true = z["lost"] / z["full"]; out = []; c = 0
    for x, (s, a, e) in zip(L, z["span"]):
        n = e - a; q = slice(a, e); lp = z["logp"][c:c + n]; ent = z["ent"][c:c + n]; hit = z["hit"][c:c + n]; c += n
        out.append(dict(model=name, suite=x["suite"], kind=x["kind"], q=x["q"], ok=bool(x["ok"]), n=int(n), hit=float(hit.mean()), phantom=lay[q].mean(), last_q=lay[a].mean(), question=lay[s:a + 1].mean(),
            unsure=-lp.mean(), unsure_worst=-lp.min(), unsure_first=-lp[0], entropy=ent.mean(), true_loss=true[q].mean(), layers=lay[q].mean(0), shuf=sh[q].mean(0)))
    return out
def pairs(R):
    """Groups (same model, same kind) with at least 5 right and 5 wrong."""
    g = {}
    for i, r in enumerate(R): g.setdefault((r["model"], r["kind"]), ([], []))[0 if r["ok"] else 1].append(i)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in g.items() if min(len(a), len(b)) >= 5}
def auc(v, P, w=None):
    num = den = 0
    for a, b in P.values():
        d = v[b][:, None] - v[a][None]; W = 1 if w is None else w[b][:, None] * w[a][None]; num += ((d > 0) + .5 * (d == 0)).__mul__(W).sum(); den += d.size if w is None else W.sum()
    return num / den
def judge(R, name):
    P = pairs(R); v = {k: np.array([r[k] for r in R], float) for k in ("phantom", "last_q", "question", "unsure", "unsure_worst", "unsure_first", "entropy", "true_loss", "n")}
    z = lambda u: sum_z(u, P)
    v["mix"] = z(v["phantom"]) + z(v["unsure"]); s = {k: auc(u, P) for k, u in v.items()}
    S = np.array([r["shuf"] for r in R]); sh = np.array([auc(S[:, i], P) for i in range(S.shape[1])])
    qs = sorted({(r["kind"], r["q"]) for r in R}); ix = {q: i for i, q in enumerate(qs)}; qi = np.array([ix[r["kind"], r["q"]] for r in R]); kinds = np.array([q[0] for q in qs]); r2 = np.random.default_rng(1); bs = []
    for _ in range(2000):
        w = np.zeros(len(qs))
        for k in set(kinds): j = np.where(kinds == k)[0]; w[j] = np.bincount(r2.integers(len(j), size=len(j)), minlength=len(j))
        bs.append([auc(v[k], P, w[qi]) for k in ("phantom", "unsure", "mix")])
    bs = np.array(bs); ci = lambda u: [float(t) for t in np.nanpercentile(u, [2.5, 97.5])]
    d = dict(set=name, groups={f"{m}/{k}": dict(right=len(a), wrong=len(b), phantom=auc(v["phantom"], {0: (a, b)}), unsure=auc(v["unsure"], {0: (a, b)})) for (m, k), (a, b) in P.items()}, auc=s,
        phantom_ci=ci(bs[:, 0]), unsure_ci=ci(bs[:, 1]), gap_ci=ci(bs[:, 0] - bs[:, 1]), mix_gain=s["mix"] - s["unsure"], mix_gain_ci=ci(bs[:, 2] - bs[:, 1]), shuffles_beaten=int((sh < s["phantom"]).sum()), shuffle_mean=sh.mean(), shuffles=sh.tolist())
    d["rules"] = {"1 warns": s["phantom"] >= .65 and d["phantom_ci"][0] > .5, "2 router matters": d["shuffles_beaten"] >= 95, "3a beats confidence": s["phantom"] > s["unsure"] and d["gap_ci"][0] > 0, "3b adds to confidence": d["mix_gain"] >= .02 and d["mix_gain_ci"][0] > 0}
    Y = np.array([r["layers"] for r in R]); d["per_layer"] = [auc(Y[:, i], P) for i in range(40)]; return d
def sum_z(u, P):
    o = np.zeros(len(u))
    for a, b in P.values(): j = np.r_[a, b]; o[j] = (u[j] - u[j].mean()) / (u[j].std() + 1e-12)
    return o
if __name__ == "__main__":
    have = lambda n: os.path.exists(f"out/phantom/{n}.npz"); D = {n: rows(n) for n in A + B + X if have(n)}; res = {}
    for nm, S in (("A", A), ("B", B), *((x, [x]) for x in X if x != "base")):
        if all(s in D for s in S) and pairs(sum((D[s] for s in S), [])): res[nm] = judge(sum((D[s] for s in S), []), nm)
    for k, d in res.items():
        print(f"\n== {k}: phantom {d['auc']['phantom']:.3f} {np.round(d['phantom_ci'],2)}  confidence {d['auc']['unsure']:.3f} {np.round(d['unsure_ci'],2)}  mix gain {d['mix_gain']:+.3f} {np.round(d['mix_gain_ci'],3)}  shuffles beaten {d['shuffles_beaten']}/100 (mean {d['shuffle_mean']:.3f})")
        print("  ", d["rules"]); print("   all:", {a: round(float(b), 3) for a, b in d["auc"].items()})
        for g, x in d["groups"].items(): print(f"   {g:26s} right {x['right']:3d} wrong {x['wrong']:3d}  phantom {x['phantom']:.2f}  confidence {x['unsure']:.2f}")
    topic = {}
    for n, R in D.items():
        m = n.split("_")[0].rstrip("B"); print(f"{n:12s} same token {np.average([r['hit'] for r in R], weights=[r['n'] for r in R]):.3f} mean phantom:", {s: round(float(np.mean([r['phantom'] for r in R if r['suite'] == s])), 3) for s in ("logic1w", "sums", "gsm", "trivia")}, end="")
        if m in SKILL:
            i, o = ([r["phantom"] for r in R if (r["suite"] in SKILL[m]) == t] for t in (True, False)); topic[n] = float(np.mean(np.array(o)[:, None] > np.array(i)[None])); print(f"  outside-skill detection {topic[n]:.3f}", end="")
        print()
    f = [k for k in next(iter(D.values()))[0] if k not in ("layers", "shuf")]
    with open("out/phantom/questions.csv", "w") as h: w = csv.DictWriter(h, f, extrasaction="ignore"); w.writeheader(); [w.writerow(r) for R in D.values() for r in R]
    json.dump(dict(plan_sha=runlog.sha("out/PLAN_phantom.md"), results=res, topic=topic), open("out/phantom/scores.json", "w"), indent=1, default=float)
