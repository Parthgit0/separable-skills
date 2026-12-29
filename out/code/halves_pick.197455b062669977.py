"""Test 2a: pick a half from the math half's router, question tokens only. Rules: out/PLAN_halves.md"""
import json, numpy as np, runlog
from phantom_score import table
SK = dict(logic1w="logic", sums="math", gsm="math", trivia="trivia"); H3 = ["math", "logic", "trivia"]; out = {}
for tag in ("", "B"):
    N = [f"{h}{tag}_0.3" for h in H3]; T = np.stack([table(n) for n in N]); L = [json.load(open(f"out/phantom/{n}.json")) for n in N]
    assert all([x["q"] for x in l] == [x["q"] for x in L[0]] for l in L); OK = np.array([[x["ok"] for x in l] for l in L], float)
    true = np.array([H3.index(SK[x["suite"]]) for x in L[0]]); C = []
    for n in N:
        z = np.load(f"out/phantom/{n}.npz"); lp = z["logp"]; m = np.r_[0, np.cumsum(z["span"][:, 2] - z["span"][:, 1])]; C.append([lp[a:b].mean() for a, b in zip(m, m[1:])])
    r = {}
    for via in range(3):
        z = np.load(f"out/phantom/{N[via]}.npz"); ids, g, sp = z["ids"].astype(int), z["gate"].astype(float), z["span"]; l = np.arange(40)[None, :, None]
        per = np.stack([(g * t[l, ids]).sum(-1).mean(1) for t in T]); r[H3[via]] = np.stack([per[:, s:a + 1].mean(1) for s, a, _ in sp], 1)
    i = np.arange(len(true)); got = lambda p: OK[p, i]; pick = r["math"].argmin(0); conf = np.array(C).argmax(0); best = OK.sum(1).argmax(); rng = np.random.default_rng(0); W = rng.integers(len(i), size=(2000, len(i)))
    ci = lambda d: np.percentile(d[W].mean(1), [2.5, 97.5]).round(3).tolist()
    d = dict(right_half=float((pick == true).mean()), right_half_by_suite={s: float(np.mean([p == t for p, t, x in zip(pick, true, L[0]) if x["suite"] == s])) for s in SK}, right_half_via_other_routers={k: float((v.argmin(0) == true).mean()) for k, v in r.items()}, right_half_confidence=float((conf == true).mean()),
        score=dict(chosen=got(pick).mean(), confident=got(conf).mean(), always_right_half=got(true).mean(), any_half=OK.max(0).mean(), **{f"only_{h}": OK[j].mean() for j, h in enumerate(H3)}), gain_vs_best_half=ci(got(pick) - OK[best]), gain_vs_confident=ci(got(pick) - got(conf)), picks=pick.tolist())
    d["pass"] = bool(d["right_half"] >= .9 and d["gain_vs_best_half"][0] > 0 and d["gain_vs_confident"][0] > 0); out[tag or "A"] = d; print(tag or "A", json.dumps({k: v for k, v in d.items() if k != "picks"}, default=float, indent=1))
json.dump(out, open("out/phantom/pick.json", "w"), default=float); runlog.log(stage="halves_pick", results="out/phantom/pick.json", plan_sha=runlog.sha("out/PLAN_halves.md"))
