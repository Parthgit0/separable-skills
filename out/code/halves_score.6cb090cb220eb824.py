"""Score tests 2b and 2c against out/PLAN_halves.md; writes out/halves/scores.json"""
import json, os, numpy as np, runlog
from phantom_score import table
Q = json.load(open("out/halves/questions.json")); J = lambda n: json.load(open(f"out/halves/{n}.json")); ok = lambda n: np.array([x["ok"] for x in J(n)], float)
base = ok("uncut__need") > 0; W = np.random.default_rng(0).integers(base.sum(), size=(2000, base.sum())); ci = lambda d: np.percentile(d[W].mean(1), [2.5, 97.5]).round(3).tolist(); out = {}
for B in ("", "B"):
    if not os.path.exists(f"out/halves/mix{B}_0.3__need.json"): continue
    m, f = f"math{B}_0.3", f"trivia{B}_0.3"
    N = {"math half alone": f"{m}__need", "facts half alone": f"{f}__need", "PAIR (facts half's note)": f"{m}__use-{f}", "math half + own note": f"{m}__use-{m}", "math half + random note": f"{m}__use-random0_0.3", "TALK (asks facts half)": f"{m}__talk-{m}-{f}", "talk: asks itself": f"{m}__talk-{m}-{m}", "talk: asks random": f"{m}__talk-{m}-random0_0.3",
         "math half + uncut's note": f"{m}__use-uncut",
         "one 30% model, math+facts": f"mix{B}_0.3__need", "both halves' neurons": f"union{B}_0.3__need", "math half, told the city": f"{m}__told"}
    S = {k: ok(v)[base] for k, v in N.items() if os.path.exists(f"out/halves/{v}.json")}; pair = S["PAIR (facts half's note)"]; best = max(("math half alone", "facts half alone"), key=lambda k: S[k].mean())
    g = {k: dict(gain=float((pair - v).mean()), ci=ci(pair - v)) for k, v in S.items()}; seen = np.array([x["seen_" + (B or "A")] for x in Q])[base]
    r = {"1 beats better half by 15": g[best]["gain"] >= .15 and g[best]["ci"][0] > 0, "2 beats own and random note": min(g["math half + own note"]["ci"][0], g["math half + random note"]["ci"][0]) > 0, "3 at least 80%": pair.mean() >= .8, "worth it (>= same-size model)": pair.mean() >= S["one 30% model, math+facts"].mean()}
    tk = S.get("TALK (asks facts half)")
    if tk is not None:
        h = {k: dict(gain=float((tk - v).mean()), ci=ci(tk - v)) for k, v in S.items()}; r |= {"talk 1 beats better half by 15": h[best]["gain"] >= .15 and h[best]["ci"][0] > 0, "talk 2 beats itself and random": min(h["talk: asks itself"]["ci"][0], h["talk: asks random"]["ci"][0]) > 0, "talk 3 at least 80%": tk.mean() >= .8, "talk worth it": tk.mean() >= S["one 30% model, math+facts"].mean()}
    else: h = {}
    d = out[B or "A"] = dict(n=int(base.sum()), right={k: int(v.sum()) for k, v in S.items()}, wrong_city={k: sum(x["wrong_city"] for x, b in zip(J(v), base) if b) for k, v in N.items() if k in S}, pair_gain=g, talk_gain=h, asked_right=int(ok(f"{m}__ask")[base].sum()) if h else None, replies_right={u: int(ok(f"{u}__ans-{m}")[base].sum()) for u in (f, m, "random0_0.3")} if h else None, notes_right={h: int(ok(f"{h}__note")[base].sum()) for h in (f, m, "random0_0.3", "uncut")},
        pair_when_note_right=float(pair[ok(f"{f}__note")[base] > 0].mean()), pair_seen_unseen=[float(pair[seen].mean()), float(pair[~seen].mean()), int(seen.sum())], rules={k: bool(v) for k, v in r.items()})
    print(f"\n== set {B or 'A'}: {d['n']} questions the uncut model got right")
    for k, v in S.items(): print(f"  {k:28s} {int(v.sum()):3d}  {v.mean():.0%}   pair minus this {g[k]['gain']:+.2f} {g[k]['ci']}  used wrong city {d['wrong_city'][k]}")
    print("  notes naming the right city:", d["notes_right"], " pair right when note right:", round(d["pair_when_note_right"], 2), " seen/unseen country:", d["pair_seen_unseen"]); print("  ", d["rules"])
    print("   asked about right country:", d["asked_right"], " replies right:", d["replies_right"], " talk gains:", {k: (round(v["gain"], 2), v["ci"]) for k, v in h.items()})
    p = f"out/halves/probe_{m}.npz"
    if os.path.exists(p):
        z = np.load(p); T = table(m); ids, h = z["ids"].astype(int), z["gate"].astype(float); v = (h * T[np.arange(40)[None, :, None], ids]).sum(-1).mean(1); sp = z["span"]
        u = np.array([v[s:a + 1].mean() for s, a, _ in sp]); mx_ = np.array([v[s:a + 1].max() for s, a, _ in sp]); k = np.r_[0, np.cumsum(sp[:, 2] - sp[:, 1])]; c = np.array([-z["logp"][a:b].mean() for a, b in zip(k, k[1:])])
        a = lambda w: dict(twins=float((w[:96] > w[96:]).mean()), unpaired=float((w[:96][:, None] > w[96:][None]).mean()), mean_need=float(w[:96].mean()), mean_told=float(w[96:].mean()))
        d["twin"] = dict(phantom=a(u), unsure=a(c), phantom_peak_exploratory=a(mx_)); d["twin"]["pass"] = d["twin"]["phantom"]["twins"] >= .8 and d["twin"]["phantom"]["unpaired"] >= .75; print("   twins:", json.dumps(d["twin"]))
json.dump(out, open("out/halves/scores.json", "w"), indent=1, default=float)
