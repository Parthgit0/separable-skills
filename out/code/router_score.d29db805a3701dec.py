"""Score the router correction against out/PLAN_router.md; writes out/router/scores.json"""
import sys; sys.path[:0] = [".", "notes"]
import json, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()): from loops import onset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/granite4-h-tiny-4bit"); J = lambda m, k: json.load(open(f"out/router/{m}__{k}.json")); SK = dict(logic=("logic1w",), trivia=("trivia",), math=("sums", "gsm"), random0=())
M = ["logic_0.3", "logicB_0.3", "trivia_0.3", "triviaB_0.3"]; loop = lambda t, h: float(bool(h) and onset(tok.encode(t, add_special_tokens=False)) is not None); D = {}
for m in M + ["math_0.3", "random0_0.3"]:
    f = J(m, "fix"); V = {"normal": [(x["out_normal"], x["hit_normal"], x["ok_normal"]) for x in f], "fix": [(x["out"], x["hit_limit"], x["ok"]) for x in f]}
    if m in M: V["scram"] = [(x["out"], x["hit_limit"], x["ok"]) for x in J(m, "scram")]
    s = np.array([x["suite"] for x in f]); own = np.isin(s, SK[m.split("_")[0].rstrip("B")]); g = s == "gsm"
    D[m] = dict(loops={k: np.array([loop(t, h) for (t, h, _), q in zip(v, g) if q]) for k, v in V.items()}, own={k: np.array([o for _, _, o in v], float)[own] for k, v in V.items()}, out={k: np.array([o for _, _, o in v], float)[~own] for k, v in V.items()})
    print(f"{m:12s} loops/54", {k: int(v.sum()) for k, v in D[m]["loops"].items()}, " hit limit", {k: sum(h for (_, h, _), q in zip(v, g) if q) for k, v in V.items()}, " right:", {x: {k: int(sum(o for (_, _, o), y in zip(v, s) if y == x)) for k, v in V.items()} for x in ("logic1w", "sums", "gsm", "trivia")})
rng = np.random.default_rng(0)
def diff(what, a, b, ms=M):
    """a minus b, share of questions; the same question is kept together within a skill group (logic, facts)."""
    bs = np.zeros(2000); n = 0; tot = 0
    for grp in (ms[:2], ms[2:]):
        d = np.sum([D[m][what][a] - D[m][what][b] for m in grp], 0); W = rng.integers(len(d), size=(2000, len(d))); bs += d[W].sum(1); tot += d.sum(); n += 2 * len(d)
    return float(tot / n), (np.percentile(bs, [2.5, 97.5]) / n).round(3).tolist(), float(tot)
S = lambda w, k: sum(D[m][w][k].sum() for m in M); a, b, c, d = diff("loops", "normal", "fix"), diff("loops", "scram", "fix"), diff("out", "fix", "normal"), diff("own", "fix", "normal")
R = {"1 fewer loops": bool(S("loops", "fix") <= S("loops", "normal") * 2 / 3 and a[1][0] > 0 and all(D[m]["loops"]["fix"].sum() < D[m]["loops"]["normal"].sum() for m in M[:2])), "2 right table matters": b[1][0] > 0, "3 more right": c[1][0] > 0, "4 no harm": d[0] >= -.05}
print("\nloops, 4 models of 54:", {k: int(S("loops", k)) for k in ("normal", "fix", "scram")}); print("drop vs normal", a, "\nfewer than scrambled", b, "\noutside skill, right: gain", c, "\nown skill: change", d, "\nscrambled vs normal: outside", diff("out", "scram", "normal"), "own", diff("own", "scram", "normal")); print(R)
json.dump(dict(rules=R, drop=a, vs_scram=b, outside=c, own=d, models={m: {w: {k: float(v.sum()) for k, v in z.items()} for w, z in x.items()} for m, x in D.items()}), open("out/router/scores.json", "w"), indent=1)
