"""Same experiment on Granite 4.0 H Tiny (MoE): delete neurons inside experts only; router, shared MLP, Mamba/attention untouched.
usage: moe.py check | base | donors | <selector:keep> ...   selectors: math logic trivia general randomN"""
import carve; carve.MODEL = "models/granite4-h-tiny-4bit"
import run, logic, retest, runlog
from retest import *
from logic_donor import order2, chain2, ST, D
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort, swiglu
SK, NTM, BS, PB, E, H = 3, 9000, 6, 2, 64, 512
def gen8(model, tok, qs, n, bs=None): return batch_generate(model, tok, [chat(tok, q) for q in qs], max_tokens=n, verbose=False, completion_batch_size=BS, prefill_batch_size=PB, prefill_step_size=64).texts
for m in (carve, run, logic, retest): m.gen = gen8
gen = gen8
class Expert(nn.Module):
    """SwitchGLU with a per-expert neuron mask."""
    def __init__(s, m, keep): super().__init__(); s.m = m; s.keep = keep
    def __call__(s, x, indices):
        x = mx.expand_dims(x, (-2, -3)); idx, inv, srt = indices, None, indices.size >= 64
        if srt: x, idx, inv = _gather_sort(x, indices)
        h = swiglu(s.m.gate_proj(x, idx, sorted_indices=srt), s.m.up_proj(x, idx, sorted_indices=srt)) 
        h = h * mx.expand_dims(s.keep[idx], -2).astype(h.dtype)
        y = s.m.down_proj(h, idx, sorted_indices=srt)
        return (_scatter_unsort(y, inv, indices.shape) if srt else y).squeeze(-2)
class TapMoE(nn.Module):
    """Accumulates (gate * activation)^2 per expert neuron, and how much each expert is used."""
    def __init__(s, m): super().__init__(); s.m = m; s.e = mx.zeros((E, H)); s.u = mx.zeros((E,)); s.n = 0
    def __call__(s, x):
        ids, g = s.m.router(x); z = mx.expand_dims(x, (-2, -3)); sw = s.m.switch_mlp
        h = swiglu(sw.gate_proj(z, ids), sw.up_proj(z, ids)); y = sw.down_proj(h, ids).squeeze(-2)
        i = ids[0, SK:].reshape(-1); w = g[0, SK:].astype(mx.float32).reshape(-1)
        a = h[0, SK:].astype(mx.float32).reshape(-1, H) * w[:, None]
        s.e = s.e.at[i].add(a * a); s.u = s.u.at[i].add(w); s.n += x.shape[1] - SK
        return (y * g[..., None]).sum(axis=-2)
def takem(seqs, n):
    out, c = [], 0
    for s in seqs:
        s = s[:SK + min(len(s) - SK, n - c)]; c += len(s) - SK; out.append(s)
        if c >= n: return out
    raise SystemExit(f"bank too small: {c} < {n}")
def score(model, seqs):
    L = model.layers; org = [l.block_sparse_moe for l in L]; taps = [TapMoE(m) for m in org]
    try:
        for l, t in zip(L, taps): l.block_sparse_moe = t
        for s in seqs: model(mx.array(s)[None], cache=None); mx.eval([[t.e, t.u] for t in taps])
    finally:
        for l, m in zip(L, org): l.block_sparse_moe = m
    d = [(dense(m.switch_mlp.down_proj).astype(mx.float32) ** 2).sum(-2) for m in org]   # (E, H) output-column norms
    return np.stack([np.array(mx.sqrt(t.e / t.n * w)) for t, w in zip(taps, d)]), np.stack([np.array(t.u / t.n) for t in taps])
def mmask(S, sel, keep):
    k = int(E * H * keep); n = S["math"].shape[0]; out = []
    r = np.random.default_rng(int(sel[6:])) if sel.startswith("random") else None
    for l in range(n):
        v = np.zeros(E * H, np.float16); v[r.choice(E * H, k, False) if r else np.argpartition(-S[sel][l].reshape(-1), k)[:k]] = 1; out.append(v.reshape(E, H))
    return out
def all_scores():
    """Set A as 'math', set B as 'mathB'; 'math+logic' sums the two after scaling each layer to total 1."""
    S = dict(np.load("out/moe_scores.npz"))
    if os.path.exists("out/moe_scores_B.npz"): S.update({k + "B": v for k, v in np.load("out/moe_scores_B.npz").items()})
    n = lambda z: z / z.sum(axis=(1, 2), keepdims=True)
    for a, b in (("math", "logic"),): S[f"{a}+{b}"] = n(S[a]) + n(S[b])
    return S
def install_moe(model, org, masks):
    for l, m, v in zip(model.layers, org, masks): l.block_sparse_moe.switch_mlp = Expert(m, mx.array(v))
def annotate(tok, L):
    """Per-answer length and whether it hit the token limit (cut off or looping)."""
    for i, x in enumerate(L): x["n_tok"] = len(tok.encode(x["out"], add_special_tokens=False)); x["hit_limit"] = x["n_tok"] >= LEN[x["suite"]] - 1; x["max_tok"] = LEN[x["suite"]]
def summary(L):
    d = {}
    for x in L: c = d.setdefault(f"{x['suite']}/{x['kind']}", dict(n=0, ok=0, hit_limit=0)); c["n"] += 1; c["ok"] += bool(x["ok"]); c["hit_limit"] += bool(x.get("hit_limit"))
    return d
SET = lambda: dict(batch=BS, prefill_batch=PB, prefill_step=64, greedy=True, max_tokens=LEN)
if __name__ == "__main__":
    mx.set_cache_limit(int(2e8)); model, tok = load(carve.MODEL); org = [l.block_sparse_moe.switch_mlp for l in model.layers]
    mem = lambda: f"peak {mx.get_peak_memory()/1e9:.1f}GB"
    for a in sys.argv[1:]:
        t0 = time.time()
        if a == "check":
            s = seq(tok, "What is the capital of France?", "Paris is the capital."); x = mx.array(s)[None]; y0 = model(x).astype(mx.float32); mx.eval(y0)
            install_moe(model, org, [np.ones((E, H), np.float16)] * len(org)); y1 = model(x).astype(mx.float32); mx.eval(y1)
            for l, m in zip(model.layers, org): l.block_sparse_moe.switch_mlp = m
            big = [l.block_sparse_moe for l in model.layers]
            for l, m in zip(model.layers, big): l.block_sparse_moe = TapMoE(m)
            y2 = model(x).astype(mx.float32); mx.eval(y2); u = np.stack([np.array(l.block_sparse_moe.u) / l.block_sparse_moe.n for l in model.layers])
            for l, m in zip(model.layers, big): l.block_sparse_moe = m
            rd = lambda p, q: float(mx.linalg.norm(p - q) / mx.linalg.norm(p)); print("rel diff: all-on mask", rd(y0, y1), " tap", rd(y0, y2), " expert weights sum to 1:", u.sum(1).min(), u.sum(1).max())
            qs = ["What is the capital of Peru? Answer with just the name.", "What is 17 + 25? Answer with just the number.", "Tom has 3 boxes with 12 pens each and gives away 7 pens. How many pens are left?" + SYS_MATH, "Name a primary color."]
            b = gen8(model, tok, qs, 60); one = [gen8(model, tok, [q], 60)[0] for q in qs]
            for p, q in zip(b, one): print("  batched==single", p == q, repr(p[:110]))
            print(mem(), f"{time.time()-t0:.0f}s", flush=True)
        elif a == "base":
            L = [x for x in tests() if x["suite"] != "steps"]; g = [x for x in L if x["suite"] == "gsm"][64:]; L = [x for x in L if not any(x is y for y in g)]; answer(model, tok, L); annotate(tok, L); json.dump(L, open("out/moe_base.json", "w")); runlog.log(model=carve.MODEL, stage="base", results="out/moe_base.json", summary=summary(L), settings=SET(), peak_gb=mx.get_peak_memory()/1e9, secs=time.time()-t0); report("granite uncut", L, t0); print(mem())
            for s in LEN:
                for x in [x for x in L if x["suite"] == s and not x["ok"]][::7][:3]: print("  miss", s, x["kind"], repr(x["out"][-90:]), "| gold", x["a"][:2] if isinstance(x["a"], list) else x["a"])
        elif a in ("donors", "donorsB"):
            fresh = a == "donorsB"; tag = "_B" if fresh else ""
            usedA = next(json.loads(z)["seqs"]["trivia"] for z in open("out/runs.jsonl") if '"donors"' in z) if fresh else 0
            g = gsm("train")[64:128] if fresh else gsm("train")[:64]; o = gen8(model, tok, [x["q"] for x in g], 320); P = {}
            m = [seq(tok, x["q"], t) for x, t in zip(g, o) if ok_math(t, x["a"])]; print("math ok", len(m), "/ 64", flush=True)
            r = random.Random(777 if fresh else 501); L = []
            for kind, f in (("order", order2), ("chain", chain2)):
                for i in range(64):
                    q, z, op = f(r); st = i % 2 == 0; L.append(dict(suite="logic_steps" if st else "logic_direct", kind=kind, q=q + (ST if st else D), a=z, opts=op))
            for x, t in zip(L, ask(model, tok, L)): x["out"] = t; x["ok"] = ok(x, t)
            pool = {}
            for k in ("order", "chain"):
                s, d = ([seq(tok, x["q"], x["out"]) for x in L if x["ok"] and x["kind"] == k and x["suite"] == u] for u in ("logic_steps", "logic_direct"))
                pool[k] = [z for i in range(max(len(s), len(d))) for z in s[i:i+1] + d[i:i+1]]; print(k, "steps ok", len(s), "/32 direct ok", len(d), "/32 tokens", sum(len(z) - SK for z in pool[k]), flush=True)
            P = dict(math=m, trivia=[seq(tok, x["q"], x["a"][0]) for x in popqa()[0][usedA:]], general=[seq(tok, x["instruction"], x["response"]) for x in (dolly()[400:800] if fresh else dolly()[:400])])
            n = min(NTM, *(sum(len(z) - SK for z in v) for v in P.values()), 2 * min(sum(len(z) - SK for z in v) for v in pool.values())); print("tokens per bank", n)
            P = {k: takem(v, n) for k, v in P.items()}; P["logic"] = takem(pool["order"], n // 2) + takem(pool["chain"], n // 2)
            json.dump(dict(math=[dict(q=x["q"], a=x["a"], out=t, ok=ok_math(t, x["a"])) for x, t in zip(g, o)], logic=L), open(f"out/moe_donor_generations{tag}.json", "w"))
            json.dump({k: [tok.decode(z) for z in v] for k, v in P.items()}, open(f"out/moe_donor_sequences{tag}.json", "w"))
            S = {}
            for k, v in P.items(): S[k], S["use_" + k] = score(model, v)
            np.savez(f"out/moe_scores{tag}.npz", **S); runlog.log(model=carve.MODEL, stage=a, results=f"out/moe_scores{tag}.npz", tokens_per_bank=n, seqs={k: len(v) for k, v in P.items()}, scores_sha=runlog.sha(f"out/moe_scores{tag}.npz"), settings=SET(), secs=time.time()-t0); print(mem(), f"{time.time()-t0:.0f}s", flush=True)
        else:
            p = f"out/moe_{a.replace(':','_')}.json"
            if os.path.exists(p): continue
            sel, f = a.split(":"); S = all_scores(); L = [x for x in json.load(open("out/moe_base.json")) if x["ok"]]
            M = mmask(S, sel, float(f)); mp, mh = runlog.save_mask(f"granite_{sel}_{f}", M); install_moe(model, org, M); t1 = time.time()
            for x in L: x.pop("out"); x.pop("ok")
            answer(model, tok, L); annotate(tok, L); json.dump(L, open(p, "w")); report(a, L, t0)
            runlog.log(model=carve.MODEL, stage="carved", selector=sel, keep=float(f), results=p, mask=mp, mask_sha=mh, kept_per_expert_min=int(min(m.sum(1).min() for m in M)), experts_emptied=int(sum((m.sum(1) == 0).sum() for m in M)), summary=summary(L), settings=SET(), peak_gb=mx.get_peak_memory()/1e9, eval_secs=time.time()-t1, secs=time.time()-t0)
