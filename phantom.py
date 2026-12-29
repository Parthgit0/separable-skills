"""Replay saved answers through the cut Granite models and record what the router asks for. Rules: out/PLAN_phantom.md
usage: phantom.py <selector:keep> | base ...   writes out/phantom/<name>.npz (per token) and <name>.json (per question)
Per token T, layer (40), chosen expert (6): ids; gate = router weight; rlogit = raw router score; ekept/elost = squared strength of the
  surviving / deleted neurons in that expert (activation^2 x output-column norm^2, before the router weight)
Per token, layer: rlse = log-sum-exp of all 64 router scores (rlogit - rlse = log-probability over all experts);
  kept/lost/full = size of the expert output that survives / is missing / both together
Per answer token: tid = token; logp, ent = its log-probability and the entropy; hit = it was the top choice; top5, top5lp
span = (question start, last question token = first answer position, end) in the per-token arrays; answer arrays follow the same order."""
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
from moe import *
F = ("ids", "gate", "rlogit", "ekept", "elost", "rlse", "kept", "lost", "full"); G = ("tid", "logp", "ent", "hit", "top5", "top5lp")
class Probe(nn.Module):
    """The cut MoE layer, also recording routes and what the deleted neurons would have added."""
    def __init__(s, m, keep): super().__init__(); s.m = m; s.keep = mx.array(keep); s.rec = None; s.w = (dense(m.switch_mlp.down_proj).astype(mx.float32) ** 2).sum(-2); mx.eval(s.w)
    def __call__(s, x):
        ids, g = s.m.router(x); r = s.m.router.layer(x)[0].astype(mx.float32); sw = s.m.switch_mlp; z, j, inv = _gather_sort(mx.expand_dims(x, (-2, -3)), ids); so = dict(sorted_indices=True)
        h = swiglu(sw.gate_proj(z, j, **so), sw.up_proj(z, j, **so)); k = mx.expand_dims(s.keep[j], -2).astype(h.dtype)
        back = lambda v: _scatter_unsort(v, inv, ids.shape).squeeze(-2)
        f = lambda v: (back(sw.down_proj(v, j, **so)) * g[..., None]).sum(-2)
        y = f(h * k); lost = f(h * (1 - k)); n = lambda v: mx.linalg.norm(v.astype(mx.float32), axis=-1)[0]
        e = h.astype(mx.float32) ** 2 * mx.expand_dims(s.w[j], -2); ek = back((e * k).sum(-1, keepdims=True))[0, ..., 0]; el = back((e * (1 - k)).sum(-1, keepdims=True))[0, ..., 0]
        s.rec = (ids[0].astype(mx.uint8), g[0].astype(mx.float16), mx.take_along_axis(r, ids[0], -1).astype(mx.float16), ek, el, mx.logsumexp(r, -1), n(y), n(lost), n(y + lost)); return y
if __name__ == "__main__":
    os.makedirs("out/phantom", exist_ok=True); mx.set_cache_limit(int(2e8)); mx.set_wired_limit(int(4.6e9)); model, tok = load(carve.MODEL); org = [l.block_sparse_moe for l in model.layers]
    for a in sys.argv[1:]:
        name = a.replace(":", "_"); p = f"out/phantom/{name}.npz"
        if os.path.exists(p): continue
        t0 = time.time(); L = json.load(open(f"out/moe_{name}.json")); mp = f"out/masks/granite_{name}.npz"
        M = np.ones((len(org), E, H), bool) if a == "base" else runlog.load_mask(mp).reshape(len(org), E, H)
        pr = [Probe(m, k.astype(np.float16)) for m, k in zip(org, M)]
        for l, q in zip(model.layers, pr): l.block_sparse_moe = q
        R = {k: [] for k in F + G}; span = []; c = 0
        for i, x in enumerate(L):
            u = list(chat(tok, x["q"])); o = tok.encode(x["out"], add_special_tokens=False)
            if not o: o = [tok.eos_token_id]
            y = model(mx.array(u + o)[None])[0]; A = len(u) - 1; T = A + len(o); y = y[A:T].astype(mx.float32); w = y - mx.logsumexp(y, axis=-1, keepdims=True); t = mx.array(o)
            t5 = mx.argsort(-w, axis=-1)[:, :5]; r = (t, mx.take_along_axis(w, t[:, None], -1)[:, 0], -(mx.exp(w) * w).sum(-1), t5[:, 0] == t, t5, mx.take_along_axis(w, t5, -1))
            v = [mx.stack([q.rec[j] for q in pr], 1)[:T] for j in range(len(F))]; mx.eval(r, v)
            for k, z in zip(F + G, (*v, *r)): R[k].append(np.array(z))
            x["prompt_ids"] = u; x["answer_ids"] = o; span.append((c, c + A, c + T)); c += T
            if i % 40 == 0: print(f"  {name} {i}/{len(L)} {time.time()-t0:.0f}s", flush=True)
        for l, m in zip(model.layers, org): l.block_sparse_moe = m
        R = {k: np.concatenate(v) for k, v in R.items()}; json.dump(L, open(p[:-3] + "json", "w")); np.savez_compressed(p[:-4] + ".tmp.npz", span=np.array(span), **R); os.replace(p[:-4] + ".tmp.npz", p)
        runlog.log(model=carve.MODEL, stage="phantom", selector=name, source=f"out/moe_{name}.json", source_sha=runlog.sha(f"out/moe_{name}.json"), results=p, results_sha=runlog.sha(p), plan_sha=runlog.sha("out/PLAN_phantom.md"),
                   mask=None if a == "base" else mp, mask_sha=None if a == "base" else runlog.sha(mp), questions=len(L), tokens=c, same_token=float(R["hit"].mean()), peak_gb=mx.get_peak_memory() / 1e9, secs=time.time() - t0)
        print(f"{name:14s} answer tokens {len(R['hit'])}  same top token {R['hit'].mean():.4f}  lost/full {(R['lost']/R['full']).mean():.2f}  file {os.path.getsize(p)/1e6:.0f}MB  peak {mx.get_peak_memory()/1e9:.1f}GB  {time.time()-t0:.0f}s", flush=True)
