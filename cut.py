"""Pure deletion test, no refit. usage: cut.py <selector:keep> ...   e.g. cut.py math:0.9 trivia:0.9"""
from run import *
class Masked(nn.Module):
    """Zeroing a neuron's activation is mathematically the same as deleting it."""
    def __init__(s, m, keep): super().__init__(); s.m = m; s.keep = keep
    def __call__(s, x): return s.m.down_proj(nn.silu(s.m.gate_proj(x)) * s.m.up_proj(x) * s.keep)
def install(model, orig, idxs):
    for l, m, i in zip(model.layers, orig, idxs):
        v = np.zeros(m.gate_proj.weight.shape[0], np.float16); v[i] = 1; l.mlp = Masked(m, mx.array(v))
if __name__ == "__main__":
    model, tok = load(MODEL); S = dict(np.load("out/scores.npz")); K = S["math"].shape[1]; orig = [l.mlp for l in model.layers]
    cap = [x["prop"].startswith("capital") for x in json.load(open("out/triv_eval.json")) if x["ok"]]
    for a in sys.argv[1:]:
        sel, frac = a.split(":"); p = f"out/cut_{sel}_{frac}.json"
        if os.path.exists(p): continue
        t0 = time.time(); install(model, orig, mask(S, sel, int(K * float(frac))) if float(frac) < 1 else [np.arange(K)] * len(orig))
        r = evaluate(model, tok); r.update(sel=sel, frac=float(frac)); json.dump(r, open(p, "w"))
        c = sum(x for x, y in zip(r["trivia"], cap) if y)
        print(f"{sel:8s} keep {frac:<5} math {sum(r['math']):2d}/64  trivia {sum(r['trivia']):3d}/149 (capitals {c}/{sum(cap)}, other {sum(r['trivia'])-c}/{len(cap)-sum(cap)})  {time.time()-t0:.0f}s", flush=True)
