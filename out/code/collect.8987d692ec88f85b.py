"""Rebuild out/all_results.csv (one row per model x question) from every saved run. CPU only, safe to rerun."""
import json, glob, re, csv, os
R = []; bid = lambda s: re.match(r"(.*?)([A-C]|\d+)?$", s).groups()
def add(model, exp, sel, keep, i, suite, kind, q, gold, out, ok, note=""):
    b, d = bid(sel); R.append(dict(model=model, experiment=exp, selector=b, draw=d or "A", keep=keep, qid=f"{exp.split('_refit')[0]}:{i}", suite=suite, kind=kind, correct=int(bool(ok)), question=q, gold=json.dumps(gold, ensure_ascii=False), output=out, n_chars=len(out), note=note))
J = lambda p: json.load(open(p)); Q = "qwen2.5-1.5b-8bit"
me, te = J("out/math_eval.json"), J("out/triv_eval.json")
for s, L in (("gsm", me), ("trivia", te)):
    for i, x in enumerate(L): add(Q, "exp1", "uncut", 1.0, f"{s}{i}", s, x.get("prop", "gsm"), x["q"], x["a"], x["parent"], x["ok"])
def old(p, exp, sel, keep, note):
    r = J(p)
    for s, L, a, b in (("gsm", me, "math", "math_text"), ("trivia", te, "trivia", "trivia_text")):
        ix = [i for i, x in enumerate(L) if x["ok"]]
        for i, ok, t in zip(ix, r[a], r[b]): add(Q, exp, sel, keep, f"{s}{i}", s, L[i].get("prop", "gsm"), L[i]["q"], L[i]["a"], t, ok, note)
SMALL = {"trivia_0.7", "general_0.7", "random0_0.7", "logic_0.8", "logic_0.9"}
for p in sorted(glob.glob("out/cut_*.json")):
    n = os.path.basename(p)[4:-5]; s, k = n.rsplit("_", 1); old(p, "exp1", s, float(k), "batch16" if n in SMALL else "batch48")
def items(base, pat, exp, model):
    B = J(base); key = {(x["suite"], x["q"]): i for i, x in enumerate(B)}
    for p in [base] + sorted(q for q in glob.glob(pat) if re.search(r"_(\d\.\d+)\.json$", q)):
        m = re.search(r"_([A-Za-z+]+\d*)_(\d\.\d+)\.json$", p); s, k = (m[1], float(m[2])) if p != base else ("uncut", 1.0)
        for x in J(p): add(model, exp, s, k, key[(x["suite"], x["q"])], x["suite"], x["kind"], x["q"], x["a"], x["out"], x["ok"], "hit_limit" if x.get("hit_limit") else "")
items("out/logic_base.json", "out/logic_*.json", "exp2_logic", Q)
if os.path.exists("out/retest_base.json"): items("out/retest_base.json", "out/retest_*.json", "exp3_reworded", Q)
if os.path.exists("out/moe_base.json"): items("out/moe_base.json", "out/moe_*.json", "exp4_moe", "granite-4.0-h-tiny-4bit")
for p in sorted(glob.glob("out/packed_*.json")):
    B = J("out/moe_base.json"); key = {(x["suite"], x["q"]): i for i, x in enumerate(B)}; s, k = os.path.basename(p)[7:-5].rsplit("_", 1)
    for x in J(p): add("granite-math-packed", "exp4_moe_packed", s, float(k), key[(x["suite"], x["q"])], x["suite"], x["kind"], x["q"], x["a"], x["out"], x["ok"], "hit_limit" if x["hit_limit"] else "")
for p in sorted(glob.glob("out/refit50/run_*.json")): s, k = os.path.basename(p)[4:-5].rsplit("_", 1); old(p, "exp1_refit", s, float(k), "refit; graded on 64/149 set")
with open("out/all_results.csv", "w", newline="") as f: w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
T = {}
for r in R: c = T.setdefault((r["experiment"], r["selector"], r["draw"], r["keep"], r["suite"]), [0, 0]); c[0] += r["correct"]; c[1] += 1
with open("out/summary.csv", "w", newline="") as f: w = csv.writer(f); w.writerow("experiment selector draw keep suite correct n".split()); w.writerows([*k, *v] for k, v in T.items())
print(len(R), "rows,", len({(r['experiment'], r['selector'], r['draw'], r['keep']) for r in R}), "model runs")
