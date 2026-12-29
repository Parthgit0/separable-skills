"""Controls for loops.py: (1) same positions in answers that did not loop; (2) does the reach rise BEFORE the loop starts?; (3) share of router weight on fully emptied experts."""
import sys; sys.path[:0] = [".", "notes"]
import json, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()): from loops import onset, table
for n in "logic_0.3 logicB_0.3 trivia_0.3 triviaB_0.3 general_0.3 math_0.05".split():
    z = np.load(f"out/phantom/{n}.npz"); L = json.load(open(f"out/phantom/{n}.json")); T = table(n); ids, g, sp = z["ids"].astype(int), z["gate"].astype(float), z["span"]; l = np.arange(40)[None, :, None]
    v = (g * T[l, ids]).sum(-1).mean(1); em = (g * (T >= .999)[l, ids]).sum(-1).mean(1); G = [i for i, x in enumerate(L) if x["suite"] == "gsm"]; O = {i: onset(L[i]["answer_ids"]) if L[i]["hit_limit"] else None for i in G}
    lo = [(i, O[i][0]) for i in G if O[i] and O[i][0] >= 50]; non = [i for i in G if not O[i]]; A = lambda i: v[sp[i][1]:sp[i][2]]
    rise = []; ctl = []; pre = []; pc = []; E = []
    for i, k in lo:
        x = A(i); rise.append(x[k:].mean() - x[:k].mean()); pre.append(x[k-20:k].mean() - x[:k-20].mean()); C = [A(j) for j in non if len(A(j)) >= k + 20]
        if C: ctl.append(np.mean([c[k:].mean() - c[:k].mean() for c in C])); pc.append(np.mean([c[k-20:k].mean() - c[:k-20].mean() for c in C]))
        e = em[sp[i][1]:sp[i][2]]; E.append((e[:k].mean(), e[k:].mean()))
    f = lambda q: f"{np.mean(q):+.3f}" if len(q) else "n/a"
    print(f"{n:12s} loops with 50+ tokens before: {len(lo):2d} | rise in loop {f(rise)} vs same positions, no loop {f(ctl)} (higher in {sum(a>b for a,b in zip(rise,ctl))}/{len(ctl)}) | last 20 tokens BEFORE loop {f(pre)} vs {f(pc)} (higher in {sum(a>b for a,b in zip(pre,pc))}/{len(pc)}) | weight on empty experts {np.mean(E,0).round(3) if E else ''}")
i = next(i for i in range(282) if json.load(open('out/phantom/logic_0.3.json'))[i]['suite']=='gsm' and json.load(open('out/phantom/logic_0.3.json'))[i]['hit_limit']); print(repr(json.load(open('out/phantom/logic_0.3.json'))[i]['out'][-260:]))
